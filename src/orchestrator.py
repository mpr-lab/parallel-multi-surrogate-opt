import time
from typing import Callable

import numpy as np

from candidate_merge import SearchSpaceExhaustedError, merge_candidates
from datastore import DataStore
from metrics import MetricsLog
from parameter_space import ParameterSpace
from search_space import SearchSpace
from surrogates.base import BaseSurrogate
from worker_pool import WorkerPool

_ROLE_WARM_START = 0
_ROLE_SURROGATE_A = 1
_ROLE_SURROGATE_B = 2

# How many times the finite decoded space's own size to request from
# propose() when a ParameterSpace is active, so decode-aware refill
# (skipping in-batch AND historical duplicates) has enough ranked
# headroom. Requesting exactly total_configurations is NOT enough --
# propose() returns only the top-N of a ranked pool, and the top-N by
# predicted mean can cluster into a few buckets even when N equals the
# number of possible buckets (see candidate_merge.py Notes). Scaling with
# total_configurations (rather than a flat constant) means the oversample
# size tracks the actual space being searched instead of being either
# wasteful for a tiny space or insufficient for a larger one.
#
# Empirically verified (see conversation/commit history) at factor=20:
# 0 failures across 50 seeds on an 8-configuration space and 10 seeds on
# a 9-configuration space, versus ~50% spurious failures with no
# oversampling at all.
_PROPOSAL_OVERSAMPLE_FACTOR = 20

# Bounded retry for the case the fixed oversample factor above does not
# fully cover: a surrogate (observed with TPESurrogate on
# logistic_regression_expanded -- 80 configurations, 55 evaluations) whose
# own proposal distribution has narrowed, round over round, to the point
# where its ENTIRE oversampled list decodes back onto already-evaluated
# configurations, even though the finite space is not actually exhausted.
# TPESurrogate itself is intentionally unmodified (byte-identical to
# commit 2a7229c) on this branch -- this retry is the only mitigation
# present here; it is not paired with any change to TPE's own sampling.
#
# On a plain ValueError (never SearchSpaceExhaustedError -- that means the
# space genuinely has nothing left, and no amount of retrying changes
# that), both surrogates are asked again for a DOUBLED pool, up to this
# many times, before giving up and re-raising. This re-invokes the same
# surrogate's own propose() with a larger N -- never a different
# algorithm, never a random point mislabeled as this surrogate's output.
# Continuous (parameter_space is None) benchmarks never raise this
# ValueError in the first place (decode_fn=None means CandidateMerge's
# dedup path is not exercised at all), so this is inert for them.
_MAX_PROPOSE_RETRIES = 3


class Orchestrator:
    """Coordinates the synchronous optimization loop.

    Model-agnostic: holds `BaseSurrogate` instances and calls only
    `name`/`fit`/`propose` on them -- it never branches on which concrete
    surrogate class it is holding. Candidate allocation between the two
    surrogates is fixed and equal every round; there is no adaptive
    allocation, no fast/slow surrogate assumption, and no per-model
    special-casing anywhere in this class.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        objective_fn: Callable,
        surrogate_a: BaseSurrogate,
        surrogate_b: BaseSurrogate,
        datastore: DataStore,
        worker_pool: WorkerPool,
        n_initial: int,
        n_proposals_per_surrogate: int,
        n_rounds: int,
        experiment_seed: int | None = None,
        parameter_space: ParameterSpace | None = None,
    ):
        if surrogate_a.name == surrogate_b.name:
            raise ValueError(
                f"surrogate_a and surrogate_b must have distinct names, "
                f"both are {surrogate_a.name!r}"
            )

        self.search_space = search_space
        self.objective_fn = objective_fn
        self.surrogate_a = surrogate_a
        self.surrogate_b = surrogate_b
        self.datastore = datastore
        self.worker_pool = worker_pool
        self.n_initial = n_initial
        self.n_proposals_per_surrogate = n_proposals_per_surrogate
        self.n_rounds = n_rounds
        self.experiment_seed = experiment_seed
        # Optional encode/decode scheme (see ParameterSpace). None
        # (default) means every candidate stays a raw numeric vector end
        # to end, identical to the framework's original behavior -- no
        # decoding, no evaluated-config tracking, no oversampling.
        self.parameter_space = parameter_space

        self._current_best: float | None = None
        # Canonical decoded-config keys already evaluated (warm start +
        # every round so far). Seeded into CandidateMerge's dedup set so
        # a candidate decoding to an already-evaluated configuration is
        # skipped, not silently re-evaluated as if it were new.
        self._evaluated_configs: set[tuple] = set()
        self.metrics = MetricsLog()

    def run(self) -> None:
        self._current_best = self.datastore.best_y
        self._run_warm_start()
        for round_id in range(1, self.n_rounds + 1):
            self._run_round(round_id)

    # -- warm start ---------------------------------------------------------

    def _run_warm_start(self) -> None:
        round_start = time.perf_counter()

        rng = self._make_rng(_ROLE_WARM_START, round_id=0)
        eval_start = time.perf_counter()
        X_warm = self.search_space.sample(self.n_initial, rng)
        warm_batch = []
        for i, x in enumerate(X_warm):
            entry = {
                "candidate": x,
                "surrogate_source": "random",
                "candidate_rank_within_source": i,
            }
            if self.parameter_space is not None:
                entry["decoded_params"] = self.parameter_space.decode(x)
            warm_batch.append(entry)
        results = self.worker_pool.evaluate(warm_batch, self.objective_fn, round_id=0)
        eval_time = time.perf_counter() - eval_start

        self._append_results(results)

        self.metrics.record_warm_start(
            n_initial=self.n_initial,
            evaluation_wall_time=eval_time,
            total_round_wall_time=time.perf_counter() - round_start,
        )

    # -- one optimization round ----------------------------------------------

    def _run_round(self, round_id: int) -> None:
        round_start = time.perf_counter()

        X, y = self.datastore.get_X_y()

        fit_start = time.perf_counter()
        self.surrogate_a.fit(X, y)
        fit_a_time = time.perf_counter() - fit_start

        fit_start = time.perf_counter()
        self.surrogate_b.fit(X, y)
        fit_b_time = time.perf_counter() - fit_start

        # With a finite ParameterSpace, ask each surrogate for a much
        # longer ranked list than we actually need, so CandidateMerge has
        # enough fallback room to skip past in-batch AND historical
        # decoded duplicates without starving the batch. Continuous
        # (parameter_space is None) benchmarks are unaffected.
        propose_n = self._propose_count()

        if self.parameter_space is not None:
            decode_fn = self.parameter_space.decode
            evaluated_configs = self._evaluated_configs
            total_configurations = self.parameter_space.total_configurations
        else:
            decode_fn = None
            evaluated_configs = None
            total_configurations = None

        propose_a_time = 0.0
        propose_b_time = 0.0
        attempt = 0
        while True:
            # attempt == 0 uses the exact same rng/propose_n as before this
            # retry loop existed -- bit-identical to prior behavior for
            # every run that doesn't hit the ValueError below.
            rng_a = self._make_rng(_ROLE_SURROGATE_A, round_id, attempt)
            rng_b = self._make_rng(_ROLE_SURROGATE_B, round_id, attempt)

            propose_start = time.perf_counter()
            proposals_a = self.surrogate_a.propose(self.search_space, propose_n, rng_a)
            propose_a_time += time.perf_counter() - propose_start

            propose_start = time.perf_counter()
            proposals_b = self.surrogate_b.propose(self.search_space, propose_n, rng_b)
            propose_b_time += time.perf_counter() - propose_start

            try:
                batch = merge_candidates(
                    {
                        self.surrogate_a.name: proposals_a,
                        self.surrogate_b.name: proposals_b,
                    },
                    {
                        self.surrogate_a.name: self.n_proposals_per_surrogate,
                        self.surrogate_b.name: self.n_proposals_per_surrogate,
                    },
                    decode_fn=decode_fn,
                    evaluated_configs=evaluated_configs,
                    total_configurations=total_configurations,
                )
                break
            except SearchSpaceExhaustedError:
                # The space genuinely has nothing left -- retrying with a
                # bigger pool cannot change that outcome.
                raise
            except ValueError:
                if self.parameter_space is None or attempt >= _MAX_PROPOSE_RETRIES:
                    raise
                attempt += 1
                propose_n *= 2

        eval_start = time.perf_counter()
        results = self.worker_pool.evaluate(batch, self.objective_fn, round_id)
        eval_time = time.perf_counter() - eval_start

        self._append_results(results)

        candidates_from_a = sum(
            1 for entry in batch if entry["surrogate_source"] == self.surrogate_a.name
        )
        candidates_from_b = sum(
            1 for entry in batch if entry["surrogate_source"] == self.surrogate_b.name
        )

        self.metrics.record_round(
            round_id=round_id,
            best_y_so_far=self._current_best,
            surrogate_a_name=self.surrogate_a.name,
            surrogate_b_name=self.surrogate_b.name,
            surrogate_a_fit_time=fit_a_time,
            surrogate_b_fit_time=fit_b_time,
            surrogate_a_proposal_time=propose_a_time,
            surrogate_b_proposal_time=propose_b_time,
            surrogate_a_candidates_contributed=candidates_from_a,
            surrogate_b_candidates_contributed=candidates_from_b,
            evaluation_wall_time=eval_time,
            total_round_wall_time=time.perf_counter() - round_start,
        )

    # -- shared helpers -------------------------------------------------------

    def _append_results(self, results: list[dict]) -> None:
        for result in results:
            improved = self._current_best is None or result["y"] > self._current_best
            if improved:
                self._current_best = result["y"]
            record = dict(result)
            record["improved_global_best"] = improved
            self.datastore.append(record)

            decoded_params = result.get("decoded_params")
            if decoded_params is not None:
                self._evaluated_configs.add(tuple(sorted(decoded_params.items())))

    def _propose_count(self) -> int:
        if self.parameter_space is None:
            return self.n_proposals_per_surrogate
        # propose() ranks a pool and returns only its top-N -- requesting
        # exactly total_configurations is NOT enough to guarantee every
        # bucket is represented, since the top-N by predicted mean can
        # still cluster into a few buckets even when N == the number of
        # possible buckets (the discarded remainder of the pool may have
        # covered the rest). Scale the request with the space's own size
        # instead of a flat constant -- this also grows the underlying
        # pool for every current concrete surrogate
        # (pool_size = max(configured pool_size, N)), improving
        # decode-coverage, not just list length.
        return self.parameter_space.total_configurations * _PROPOSAL_OVERSAMPLE_FACTOR

    def _make_rng(self, role: int, round_id: int, attempt: int = 0) -> np.random.Generator:
        if self.experiment_seed is None:
            return np.random.default_rng()
        # attempt == 0 (every call site except a retried propose in
        # _run_round) seeds identically to before `attempt` existed --
        # SeedSequence([seed, role, round_id]), not a 4-tuple -- so no
        # existing deterministic run's RNG stream changes. Only a retry
        # (attempt >= 1, which previously never happened; the call would
        # have already raised) reaches the 4-element form below.
        if attempt == 0:
            return np.random.default_rng(
                np.random.SeedSequence([self.experiment_seed, role, round_id])
            )
        return np.random.default_rng(
            np.random.SeedSequence([self.experiment_seed, role, round_id, attempt])
        )
