import csv
from pathlib import Path

import numpy as np
import optuna
import pytest

import run_optuna_baseline
from orchestrator import Orchestrator
from datastore import DataStore
from run_experiment import BENCHMARK_REGISTRY as PRODUCTION_BENCHMARK_REGISTRY
from run_experiment import _resolve_dimensions
from search_space import SearchSpace
from surrogates import GaussianProcessSurrogate, TPESurrogate
from worker_pool import WorkerPool

FAST_N_OPTIMIZATION = 3


@pytest.mark.parametrize("name", ["branin", "hartmann6", "rastrigin"])
def test_shared_bounds_match_the_production_benchmark_registry_exactly(name):
    assert run_optuna_baseline.BENCHMARK_REGISTRY[name]["bounds"] == PRODUCTION_BENCHMARK_REGISTRY[name]["bounds"]


def test_optuna_initial_points_match_a_real_gp_tpe_orchestrator_warm_start():
    entry = run_optuna_baseline.BENCHMARK_REGISTRY["branin"]
    bounds, objective_fn = entry["bounds"], entry["objective"]

    search_space = SearchSpace(bounds=bounds)
    dimensions = _resolve_dimensions(search_space, parameter_space=None)
    orchestrator = Orchestrator(
        search_space=search_space,
        objective_fn=objective_fn,
        surrogate_a=GaussianProcessSurrogate(random_state=42),
        surrogate_b=TPESurrogate(dimensions=dimensions),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=42),
        n_initial=5,
        n_proposals_per_surrogate=1,
        n_rounds=0,
        experiment_seed=42,
    )
    orchestrator._current_best = orchestrator.datastore.best_y
    orchestrator._run_warm_start()
    real_X = np.array([r["x"] for r in orchestrator.datastore.get_all()])

    X_warm = run_optuna_baseline.reconstruct_warm_start(bounds, seed=42)

    assert np.allclose(real_X, X_warm)


def test_exactly_55_evaluations_and_55th_has_eval_index_55(tmp_path):
    _, records, metadata = run_optuna_baseline.run_baseline("branin", seed=42, output_dir=tmp_path)
    assert len(records) == 55
    assert metadata["total_evaluations"] == 55
    assert records[-1]["eval_index"] == 55
    assert sum(1 for r in records if r["phase"] == "initial") == 5
    assert sum(1 for r in records if r["phase"] == "optimization") == 50


def test_best_y_is_monotonically_non_decreasing(tmp_path):
    _, records, _ = run_optuna_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    best_values = [r["best_y"] for r in records]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(best_values, best_values[1:]))


def test_deterministic_given_fixed_seed(tmp_path):
    _, records_a, _ = run_optuna_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path / "a", n_optimization=FAST_N_OPTIMIZATION
    )
    _, records_b, _ = run_optuna_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path / "b", n_optimization=FAST_N_OPTIMIZATION
    )
    for ra, rb in zip(records_a, records_b):
        assert ra["x_0"] == pytest.approx(rb["x_0"])
        assert ra["y"] == pytest.approx(rb["y"])


def test_output_csv_contains_every_raw_candidate(tmp_path):
    run_dir, records, metadata = run_optuna_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    assert run_dir == tmp_path / "optuna_tpe" / "branin_seed42"
    with open(run_dir / "candidates.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(records) == 8
    assert all(row["framework"] == "optuna_tpe" for row in rows)


def test_actually_instantiates_tpesampler(monkeypatch):
    captured = {}
    real_sampler = optuna.samplers.TPESampler

    class RecordingTPESampler(real_sampler):
        def __init__(self, **kwargs):
            captured["instantiated"] = True
            captured["kwargs"] = kwargs
            super().__init__(**kwargs)

    monkeypatch.setattr(run_optuna_baseline.optuna.samplers, "TPESampler", RecordingTPESampler)

    run_optuna_baseline.run_baseline(
        "branin", seed=42, output_dir=Path("/tmp"), n_optimization=FAST_N_OPTIMIZATION
    )

    assert captured.get("instantiated") is True
    assert captured["kwargs"]["seed"] == 42
    assert captured["kwargs"]["n_startup_trials"] == 0
