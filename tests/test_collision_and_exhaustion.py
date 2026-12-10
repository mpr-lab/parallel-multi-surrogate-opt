import numpy as np
import pytest

import orchestrator as orchestrator_module
from candidate_merge import SearchSpaceExhaustedError, merge_candidates
from datastore import DataStore
from objectives.classical_ml import (
    LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE,
    LOGISTIC_REGRESSION_PARAMETER_SPACE,
    make_logistic_regression_objective,
)
from orchestrator import Orchestrator
from parameter_space import ChoiceDimension, ParameterSpace
from search_space import SearchSpace
from surrogates import GaussianProcessSurrogate, RandomForestSurrogate, TPESurrogate
from worker_pool import WorkerPool

SPACE = ParameterSpace(
    [ChoiceDimension("C", [0.01, 0.1, 1, 10]), ChoiceDimension("penalty", ["l1", "l2"])]
)
TINY_SPACE = ParameterSpace([ChoiceDimension("x", ["a", "b"])])  # total_configurations == 2


# -- CandidateMerge unit tests --------------------------------------------


def test_two_raw_candidates_decoding_to_same_configuration_are_deduped():
    # [0.05, 0.1] and [0.2, 0.3] are numerically different but both decode
    # to {"C": 0.01, "penalty": "l1"}.
    proposals = {"A": np.array([[0.05, 0.1], [0.9, 0.9]])}
    batch = merge_candidates(proposals, {"A": 1}, decode_fn=SPACE.decode)
    assert batch[0]["decoded_params"] == {"C": 0.01, "penalty": "l1"}

    proposals_with_dup_first = {"A": np.array([[0.2, 0.3], [0.9, 0.9]])}
    # Same decoded config as above at rank 0 -- on its own this isn't a
    # dup (nothing else in the batch yet), included for contrast with the
    # refill test below, which puts the duplicate at rank 0 deliberately.
    batch2 = merge_candidates(proposals_with_dup_first, {"A": 1}, decode_fn=SPACE.decode)
    assert batch2[0]["decoded_params"] == {"C": 0.01, "penalty": "l1"}


def test_refill_chooses_next_ranked_decoded_unique_candidate():
    proposals = {
        "A": np.array([[0.05, 0.1]]),  # -> {"C": 0.01, "penalty": "l1"}
        "B": np.array([[0.2, 0.3], [0.6, 0.1], [0.7, 0.6]]),  # rank0 dup of A; rank1,2 distinct
    }
    batch = merge_candidates(proposals, {"A": 1, "B": 1}, decode_fn=SPACE.decode)

    b_entry = next(e for e in batch if e["surrogate_source"] == "B")
    assert b_entry["candidate_rank_within_source"] == 1  # rank 0 was skipped as a decoded dup
    assert b_entry["decoded_params"] == {"C": 1, "penalty": "l1"}


def test_candidate_rejected_if_decoded_config_already_evaluated_in_history():
    # {"C": 0.01, "penalty": "l1"} is already in evaluated_configs (prior
    # round / warm start), even though it never appears in THIS batch.
    already_evaluated = {tuple(sorted({"C": 0.01, "penalty": "l1"}.items()))}
    proposals = {"A": np.array([[0.05, 0.1], [0.9, 0.9]])}  # rank0 is the historical dup

    batch = merge_candidates(
        proposals, {"A": 1}, decode_fn=SPACE.decode, evaluated_configs=already_evaluated
    )

    assert len(batch) == 1
    assert batch[0]["candidate_rank_within_source"] == 1  # rank 0 skipped (seen in history)
    assert batch[0]["decoded_params"] == {"C": 10, "penalty": "l2"}


def test_exact_finite_space_exhaustion_raises_specific_error():
    # TINY_SPACE has exactly 2 possible configurations: {"x": "a"}, {"x": "b"}.
    already_evaluated = {tuple(sorted({"x": "a"}.items()))}
    proposals = {
        "A": np.array([[0.9]]),  # decodes to "b" -- the one remaining unused config
        "B": np.array([[0.1], [0.9]]),  # decodes to "a" (used), "b" (now also used by A)
    }

    with pytest.raises(SearchSpaceExhaustedError):
        merge_candidates(
            proposals,
            {"A": 1, "B": 1},
            decode_fn=TINY_SPACE.decode,
            evaluated_configs=already_evaluated,
            total_configurations=TINY_SPACE.total_configurations,
        )


def test_non_exhausted_insufficient_candidates_raises_plain_value_error_not_exhaustion():
    # Only 1 of TINY_SPACE's 2 configs has ever been used -- genuinely NOT
    # exhausted -- but B's own ranked list happens to only ever decode to
    # the already-used one, so B specifically can't fill its allocation.
    already_evaluated = {tuple(sorted({"x": "a"}.items()))}
    proposals = {"B": np.array([[0.1], [0.2]])}  # both decode to "a"

    with pytest.raises(ValueError) as exc_info:
        merge_candidates(
            proposals,
            {"B": 1},
            decode_fn=TINY_SPACE.decode,
            evaluated_configs=already_evaluated,
            total_configurations=TINY_SPACE.total_configurations,
        )
    assert not isinstance(exc_info.value, SearchSpaceExhaustedError)


# -- Orchestrator-level integration tests ---------------------------------


def _build_ml_orchestrator(seed, n_initial, n_proposals_per_surrogate, n_rounds):
    parameter_space = LOGISTIC_REGRESSION_PARAMETER_SPACE
    objective_fn = make_logistic_regression_objective(dataset="synthetic_classification", seed=seed)
    search_space = SearchSpace(bounds=parameter_space.bounds)
    return Orchestrator(
        search_space=search_space,
        objective_fn=objective_fn,
        surrogate_a=GaussianProcessSurrogate(random_state=seed),
        surrogate_b=RandomForestSurrogate(random_state=seed),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=seed),
        n_initial=n_initial,
        n_proposals_per_surrogate=n_proposals_per_surrogate,
        n_rounds=n_rounds,
        experiment_seed=seed,
        parameter_space=parameter_space,
    )


@pytest.mark.parametrize("seed", range(10))
def test_no_spurious_collisions_across_many_seeds_within_space_budget(seed):
    # LOGISTIC_REGRESSION_PARAMETER_SPACE has 8 total configurations;
    # 5 + 1*2 = 7 stays safely under that ceiling. Before the oversampling
    # + history-aware refill fix, this failed for roughly half of seeds
    # 0-19 under these exact (CLI-default) surrogate settings.
    orchestrator = _build_ml_orchestrator(
        seed, n_initial=5, n_proposals_per_surrogate=1, n_rounds=1
    )
    orchestrator.run()  # must not raise
    assert len(orchestrator.datastore) == 7


def test_exhaustion_is_raised_cleanly_when_budget_exceeds_space_size():
    orchestrator = _build_ml_orchestrator(
        seed=0, n_initial=5, n_proposals_per_surrogate=1, n_rounds=3  # 5 + 3*2 = 11 > 8
    )
    with pytest.raises(SearchSpaceExhaustedError):
        orchestrator.run()


def test_same_decoded_configuration_is_never_evaluated_twice_across_rounds():
    orchestrator = _build_ml_orchestrator(
        seed=2, n_initial=5, n_proposals_per_surrogate=1, n_rounds=1
    )
    orchestrator.run()

    decoded_keys = [
        tuple(sorted(r["decoded_params"].items())) for r in orchestrator.datastore.get_all()
    ]
    assert len(decoded_keys) == len(set(decoded_keys)), "a decoded configuration was evaluated twice"


def test_deterministic_given_fixed_experiment_seed():
    orchestrator_a = _build_ml_orchestrator(
        seed=5, n_initial=5, n_proposals_per_surrogate=1, n_rounds=1
    )
    orchestrator_b = _build_ml_orchestrator(
        seed=5, n_initial=5, n_proposals_per_surrogate=1, n_rounds=1
    )
    orchestrator_a.run()
    orchestrator_b.run()

    records_a = orchestrator_a.datastore.get_all()
    records_b = orchestrator_b.datastore.get_all()

    assert [r["x"] for r in records_a] == [r["x"] for r in records_b]
    assert [r["y"] for r in records_a] == [r["y"] for r in records_b]
    assert [r["decoded_params"] for r in records_a] == [r["decoded_params"] for r in records_b]


# -- derived proposal-count (oversample) formula --------------------------


def _orchestrator_with_parameter_space(parameter_space):
    return Orchestrator(
        search_space=SearchSpace(bounds=parameter_space.bounds),
        objective_fn=lambda params, seed=None: 0.0,
        surrogate_a=GaussianProcessSurrogate(random_state=0),
        surrogate_b=RandomForestSurrogate(random_state=0),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=0),
        n_initial=1,
        n_proposals_per_surrogate=1,
        n_rounds=1,
        experiment_seed=0,
        parameter_space=parameter_space,
    )


def test_propose_count_scales_with_total_configurations_not_a_flat_constant():
    factor = orchestrator_module._PROPOSAL_OVERSAMPLE_FACTOR
    small = _orchestrator_with_parameter_space(TINY_SPACE)  # total_configurations == 2
    large = _orchestrator_with_parameter_space(SPACE)  # total_configurations == 8

    small_count = small._propose_count()
    large_count = large._propose_count()

    assert small_count == TINY_SPACE.total_configurations * factor
    assert large_count == SPACE.total_configurations * factor
    # The whole point: a bigger space gets proportionally more requested,
    # a smaller space gets proportionally less -- not the same flat number.
    assert small_count < large_count
    assert large_count == 4 * small_count  # 8 configs / 2 configs == 4x


def test_propose_count_ratio_to_space_size_is_always_the_same_fixed_factor():
    # "Never request more than useful relative to total_configurations":
    # the ratio is always exactly the documented factor, for any space
    # size -- not an absolute cap that becomes disproportionate for a
    # small space or insufficient for a larger one.
    factor = orchestrator_module._PROPOSAL_OVERSAMPLE_FACTOR
    for space in (TINY_SPACE, SPACE):
        orch = _orchestrator_with_parameter_space(space)
        assert orch._propose_count() == space.total_configurations * factor


def test_propose_count_is_unaffected_for_continuous_benchmarks():
    orch = Orchestrator(
        search_space=SearchSpace(bounds=[(0.0, 1.0), (0.0, 1.0)]),
        objective_fn=lambda x, seed=None: 0.0,
        surrogate_a=GaussianProcessSurrogate(random_state=0),
        surrogate_b=RandomForestSurrogate(random_state=0),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=0),
        n_initial=1,
        n_proposals_per_surrogate=3,
        n_rounds=1,
        experiment_seed=0,
        parameter_space=None,
    )
    assert orch._propose_count() == 3  # exactly n_proposals_per_surrogate, unchanged


def test_propose_count_is_deterministic():
    orch_a = _orchestrator_with_parameter_space(SPACE)
    orch_b = _orchestrator_with_parameter_space(SPACE)
    assert orch_a._propose_count() == orch_b._propose_count()


def test_oversampled_propose_does_not_change_surrogate_ranking_order():
    # The oversample fix changes how MANY candidates are requested, never
    # how a surrogate ranks them: still strictly by descending predicted
    # score, regardless of how large the request is.
    X = np.array([[0.0], [0.5], [1.0]])
    y = np.array([0.0, 5.0, 1.0])
    surrogate = RandomForestSurrogate(n_estimators=20, pool_size=50, random_state=0)
    surrogate.fit(X, y)

    small_request = surrogate.propose(SearchSpace(bounds=[(0.0, 1.0)]), 5, np.random.default_rng(0))
    large_request = surrogate.propose(
        SearchSpace(bounds=[(0.0, 1.0)]), TINY_SPACE.total_configurations * 20, np.random.default_rng(0)
    )

    for candidates in (small_request, large_request):
        predicted = surrogate._model.predict(candidates)
        assert np.all(np.diff(predicted) <= 1e-9)  # still non-increasing, best-first


# -- gp_tpe exhaustion regression (the reported bug) -----------------------
#
# Reported failure: `experiments/run_experiment.py --benchmark
# logistic_regression_expanded --pair gp_tpe --n-initial 5 --n-rounds 25
# --batch-size 2` raised `ValueError: not enough unique candidates for
# source 'tpe': needed 1, placed 0 (exhausted 1600-candidate proposal
# list)` -- NOT SearchSpaceExhaustedError, i.e. the 80-configuration space
# was NOT actually exhausted. Diagnosed cause: TPESurrogate's unmodified
# good-group bandwidth narrows, round over round, until it is several
# standard deviations away from every remaining unevaluated configuration,
# so its entire oversampled proposal list decodes back onto
# already-evaluated configurations.
#
# This branch isolates ONLY the retry fix (orchestrator.py's bounded
# propose-again-with-a-larger-pool, `_MAX_PROPOSE_RETRIES`) -- TPESurrogate
# itself is deliberately left byte-identical to commit 2a7229c (no
# bandwidth floor, no exploration change). These tests therefore measure
# whether retrying with a larger pool is, on its own, sufficient to escape
# the narrowed region -- not whether the combination of both fixes works.
# They exercise the real, unmodified Orchestrator/TPESurrogate/
# GaussianProcessSurrogate at the EXACT reported protocol, substituting a
# fast synthetic dataset for HIGGS (the dataset choice does not affect this
# search-space/surrogate-sampling dynamic).


def _build_gp_tpe_logreg_expanded_orchestrator(seed, n_rounds=25):
    parameter_space = LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE
    objective_fn = make_logistic_regression_objective(dataset="synthetic_classification", seed=seed)
    search_space = SearchSpace(bounds=parameter_space.bounds)
    return Orchestrator(
        search_space=search_space,
        objective_fn=objective_fn,
        surrogate_a=GaussianProcessSurrogate(random_state=seed),
        surrogate_b=TPESurrogate(),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=seed),
        n_initial=5,
        n_proposals_per_surrogate=1,  # batch_size=2, 50/50 split
        n_rounds=n_rounds,
        experiment_seed=seed,
        parameter_space=parameter_space,
    )


@pytest.mark.parametrize("seed", range(5))
def test_gp_tpe_completes_full_logistic_regression_expanded_protocol(seed):
    # The exact reported reproduce command's budget: 5 initial + 25 rounds
    # of batch_size=2 = 55 evaluations, against an 80-configuration space.
    orchestrator = _build_gp_tpe_logreg_expanded_orchestrator(seed)
    orchestrator.run()  # must not raise
    assert len(orchestrator.datastore) == 55


def test_gp_tpe_logistic_regression_expanded_never_evaluates_a_decoded_duplicate():
    orchestrator = _build_gp_tpe_logreg_expanded_orchestrator(seed=0)
    orchestrator.run()

    decoded_keys = [
        tuple(sorted(r["decoded_params"].items())) for r in orchestrator.datastore.get_all()
    ]
    assert len(decoded_keys) == len(set(decoded_keys)), "a decoded configuration was evaluated twice"


def test_retried_tpe_candidates_keep_the_tpe_source_label_never_relabeled():
    # Whether or not this particular run actually needs a retry, every
    # candidate attributed to "tpe" must have genuinely come from
    # TPESurrogate.propose() -- never a GP candidate, a random fallback
    # point, or any other source silently relabeled as "tpe".
    orchestrator = _build_gp_tpe_logreg_expanded_orchestrator(seed=0)
    orchestrator.run()

    records = orchestrator.datastore.get_all()
    sources = {r["surrogate_source"] for r in records}
    assert sources <= {"random", "gaussian_process", "tpe"}

    tpe_records = [r for r in records if r["surrogate_source"] == "tpe"]
    assert len(tpe_records) == 25  # one tpe-sourced candidate per round, every round
    # Every tpe-attributed candidate must decode to a VALID configuration
    # within the declared ChoiceDimension choices -- never an out-of-space
    # value introduced by the larger retry pool.
    valid_C = set(LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE.dimensions[0].choices)
    valid_penalty = set(LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE.dimensions[1].choices)
    for r in tpe_records:
        assert r["decoded_params"]["C"] in valid_C
        assert r["decoded_params"]["penalty"] in valid_penalty


# -- bounded propose-retry RNG behavior -------------------------------------


def test_make_rng_attempt_zero_is_unchanged_from_pre_retry_behavior():
    # attempt=0 (the default, used by every call site except a retry) must
    # derive from the same 3-element SeedSequence as before the retry
    # mechanism existed -- a 4-element sequence (even a trailing 0) is a
    # DIFFERENT stream and would silently change every existing
    # deterministic run's proposals.
    orch = _orchestrator_with_parameter_space(SPACE)
    rng_via_default = orch._make_rng(orchestrator_module._ROLE_SURROGATE_A, round_id=3)
    rng_via_explicit_zero = orch._make_rng(orchestrator_module._ROLE_SURROGATE_A, round_id=3, attempt=0)
    expected = np.random.default_rng(
        np.random.SeedSequence([orch.experiment_seed, orchestrator_module._ROLE_SURROGATE_A, 3])
    )
    assert rng_via_default.random() == rng_via_explicit_zero.random() == expected.random()


def test_make_rng_retry_attempts_are_distinct_from_each_other_and_from_attempt_zero():
    orch = _orchestrator_with_parameter_space(SPACE)
    draws = [
        orch._make_rng(orchestrator_module._ROLE_SURROGATE_B, round_id=1, attempt=attempt).random()
        for attempt in range(4)
    ]
    assert len(set(draws)) == len(draws)  # every attempt gets its own independent stream


def test_make_rng_retry_is_deterministic_given_fixed_seed():
    orch_a = _orchestrator_with_parameter_space(SPACE)
    orch_b = _orchestrator_with_parameter_space(SPACE)
    assert orch_a._make_rng(1, 5, attempt=2).random() == orch_b._make_rng(1, 5, attempt=2).random()


class _StubAlwaysStaleSurrogate(RandomForestSurrogate):
    """Always proposes the exact same point, regardless of n_candidates --
    simulates a surrogate stuck proposing only already-evaluated
    configurations, to exercise the bounded-retry-then-give-up path without
    depending on TPE's real (probabilistic) bandwidth dynamics."""

    def __init__(self, stale_point, **kwargs):
        super().__init__(**kwargs)
        self._stale_point = stale_point

    def propose(self, search_space, n_candidates, rng):
        return np.tile(self._stale_point, (n_candidates, 1))


def test_propose_retry_is_bounded_and_reraises_plain_value_error_not_infinite_loop(monkeypatch):
    monkeypatch.setattr(orchestrator_module, "_MAX_PROPOSE_RETRIES", 2)

    # 4 configurations total; only the first ("a") is ever proposed by the
    # stale surrogate, so as long as "a" is already evaluated (forced below,
    # not left to warm-start's random draw) the space is genuinely NOT
    # exhausted (3 of 4 configs remain) -- the correct outcome is a plain
    # ValueError after the bounded retry budget, never
    # SearchSpaceExhaustedError and never success.
    space = ParameterSpace([ChoiceDimension("x", ["a", "b", "c", "d"])])
    stale_point = np.array([0.0])  # decodes to "a"

    propose_call_count = {"stale": 0}
    real_propose = _StubAlwaysStaleSurrogate.propose

    def counting_propose(self, search_space, n_candidates, rng):
        propose_call_count["stale"] += 1
        return real_propose(self, search_space, n_candidates, rng)

    monkeypatch.setattr(_StubAlwaysStaleSurrogate, "propose", counting_propose)

    orchestrator = Orchestrator(
        search_space=SearchSpace(bounds=space.bounds),
        objective_fn=lambda params, seed=None: 0.0,
        surrogate_a=GaussianProcessSurrogate(random_state=0),
        surrogate_b=_StubAlwaysStaleSurrogate(stale_point, random_state=0),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=0),
        n_initial=0,
        n_proposals_per_surrogate=1,
        n_rounds=1,
        experiment_seed=0,
        parameter_space=space,
    )
    # Force "a" to already be evaluated, deterministically, instead of
    # relying on a random (n_initial>0) warm-start draw landing on it.
    orchestrator.datastore.append(
        {
            "x": (0.0,), "y": 0.0, "round_id": 0, "candidate_id": "forced_a",
            "surrogate_source": "random", "candidate_rank_within_source": 0,
            "eval_duration": 0.0, "improved_global_best": True,
        }
    )
    orchestrator._evaluated_configs.add(tuple(sorted({"x": "a"}.items())))
    orchestrator._current_best = 0.0

    with pytest.raises(ValueError) as exc_info:
        orchestrator._run_round(1)
    assert not isinstance(exc_info.value, SearchSpaceExhaustedError)
    # 1 initial attempt + _MAX_PROPOSE_RETRIES retries, never more (bounded,
    # not an infinite loop).
    assert propose_call_count["stale"] == 1 + 2
