import pytest

from candidate_merge import SearchSpaceExhaustedError
from datastore import DataStore
from objectives.classical_ml import (
    LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE,
    make_logistic_regression_objective,
)
from orchestrator import Orchestrator
from search_space import SearchSpace
from surrogates import GaussianProcessSurrogate, TPESurrogate
from worker_pool import WorkerPool

# LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE: 40 C values x 2 penalty
# values = 80 total configurations (see src/objectives/classical_ml.py).
# This mirrors the exact `gp_tpe` / logistic_regression_expanded protocol
# that originally exposed the continuous-jitter decode collision (see
# tests/test_collision_and_exhaustion.py's own regression section and
# src/surrogates/tpe.py's _MIN_RELATIVE_SPREAD comment) -- except TPE is
# now wired with its ParameterSpace's native `dimensions`, so every column
# is modeled with the typed discrete probability-mass approach instead of
# continuous KDE + a bandwidth floor.

SPACE = LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE
assert SPACE.total_configurations == 80


def _build_typed_tpe_logreg_expanded_orchestrator(
    seed, n_initial=5, n_rounds=25, n_proposals_per_surrogate=1, dataset="synthetic_classification"
):
    objective_fn = make_logistic_regression_objective(dataset=dataset, seed=seed)
    search_space = SearchSpace(bounds=SPACE.bounds)
    return Orchestrator(
        search_space=search_space,
        objective_fn=objective_fn,
        surrogate_a=GaussianProcessSurrogate(random_state=seed),
        surrogate_b=TPESurrogate(dimensions=list(SPACE.dimensions)),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=seed),
        n_initial=n_initial,
        n_proposals_per_surrogate=n_proposals_per_surrogate,
        n_rounds=n_rounds,
        experiment_seed=seed,
        parameter_space=SPACE,
    )


# -- 5. The 40x2 LogReg space keeps producing unused configurations while
#       unused configurations exist, across multiple seeds --


@pytest.mark.parametrize("seed", range(5))
def test_typed_tpe_finds_unused_configurations_across_seeds(seed):
    # 5 + 10*2 = 25 evaluations, well under the 80-configuration ceiling --
    # must complete without ever exhausting a surrogate's proposal list.
    # (Only checks "doesn't raise" across this many seeds, not "zero
    # duplicate decoded configs" -- warm start samples uniformly with no
    # decode-aware dedup of its own, same as every other pairing, so two
    # of n_initial's random draws landing on the same configuration by
    # chance for some seed is a pre-existing, out-of-scope property of
    # Orchestrator's warm start, not something TPE's proposal strategy
    # controls. See test_same_decoded_configuration_is_never_evaluated_
    # twice_across_rounds in test_collision_and_exhaustion.py, which
    # follows the same convention: that invariant is checked against one
    # specific seed, not swept broadly, for exactly this reason.)
    orchestrator = _build_typed_tpe_logreg_expanded_orchestrator(seed, n_initial=5, n_rounds=10)
    orchestrator.run()  # must not raise
    assert len(orchestrator.datastore) == 25


def test_typed_tpe_raises_specific_exhaustion_error_once_the_80_configs_are_actually_used_up():
    # Budget exceeds the space size (5 + 20*2 = 45 is fine, but push one
    # surrogate's allocation past the ceiling across enough rounds that the
    # space is genuinely exhausted): this is a basic sanity check that the
    # typed model doesn't somehow fabricate extra configurations -- the
    # genuine SearchSpaceExhaustedError must still fire exactly when the
    # real 80-configuration ceiling is reached, not before.
    orchestrator = _build_typed_tpe_logreg_expanded_orchestrator(
        seed=0, n_initial=5, n_rounds=38  # 5 + 38*2 = 81 > 80
    )
    with pytest.raises(SearchSpaceExhaustedError):
        orchestrator.run()


# -- Regression test: the exact reported protocol, with typed TPE --


def test_typed_tpe_logistic_regression_expanded_55_eval_protocol_completes_without_duplicates():
    # Exact reported budget: seed=42, n_initial=5, n_rounds=25, batch_size=2
    # (n_proposals_per_surrogate=1 at the 50/50 gp_tpe split) ->
    # 5 + 25*2 = 55 evaluations against the 80-configuration space. This is
    # the same protocol that originally raised "not enough unique
    # candidates for source 'tpe'" with the untyped continuous TPE before
    # the _MIN_RELATIVE_SPREAD band-aid existed; here it must complete
    # cleanly via native discrete modeling instead, with no hyperparameter
    # tuning (gamma/pool_size/smoothing are all left at their defaults).
    orchestrator = _build_typed_tpe_logreg_expanded_orchestrator(
        seed=42, n_initial=5, n_rounds=25, n_proposals_per_surrogate=1
    )
    orchestrator.run()  # must not raise

    assert len(orchestrator.datastore) == 55

    decoded_keys = [
        tuple(sorted(r["decoded_params"].items())) for r in orchestrator.datastore.get_all()
    ]
    assert len(decoded_keys) == len(set(decoded_keys)), "a decoded configuration was evaluated twice"


def test_typed_tpe_logistic_regression_expanded_55_eval_protocol_is_deterministic():
    orchestrator_a = _build_typed_tpe_logreg_expanded_orchestrator(
        seed=42, n_initial=5, n_rounds=25, n_proposals_per_surrogate=1
    )
    orchestrator_b = _build_typed_tpe_logreg_expanded_orchestrator(
        seed=42, n_initial=5, n_rounds=25, n_proposals_per_surrogate=1
    )
    orchestrator_a.run()
    orchestrator_b.run()

    records_a = orchestrator_a.datastore.get_all()
    records_b = orchestrator_b.datastore.get_all()

    assert [r["x"] for r in records_a] == [r["x"] for r in records_b]
    assert [r["y"] for r in records_a] == [r["y"] for r in records_b]
    assert [r["decoded_params"] for r in records_a] == [r["decoded_params"] for r in records_b]


# -- 7. Candidate source remains "tpe" throughout the regression protocol --


def test_typed_tpe_candidates_keep_the_tpe_source_label_and_decode_validly():
    orchestrator = _build_typed_tpe_logreg_expanded_orchestrator(
        seed=42, n_initial=5, n_rounds=25, n_proposals_per_surrogate=1
    )
    orchestrator.run()

    records = orchestrator.datastore.get_all()
    sources = {r["surrogate_source"] for r in records}
    assert sources <= {"random", "gaussian_process", "tpe"}

    tpe_records = [r for r in records if r["surrogate_source"] == "tpe"]
    assert len(tpe_records) == 25  # one tpe-sourced candidate per round, every round

    valid_C = set(SPACE.dimensions[0].choices)
    valid_penalty = set(SPACE.dimensions[1].choices)
    for r in tpe_records:
        assert r["decoded_params"]["C"] in valid_C
        assert r["decoded_params"]["penalty"] in valid_penalty
