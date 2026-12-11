import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from botorch.acquisition import LogExpectedImprovement
from botorch.models import SingleTaskGP

import run_botorch_baseline
import run_optuna_baseline
from datastore import DataStore
from orchestrator import Orchestrator
from run_experiment import BENCHMARK_REGISTRY as PRODUCTION_BENCHMARK_REGISTRY
from run_experiment import _resolve_dimensions
from search_space import SearchSpace
from surrogates import GaussianProcessSurrogate, TPESurrogate
from worker_pool import WorkerPool

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SCRIPT = REPO_ROOT / "baselines" / "run_botorch_baseline.py"
FAST_N_OPTIMIZATION = 3


def test_shared_bounds_match_the_production_benchmark_registry_exactly():
    for name in ("branin", "hartmann6", "rastrigin"):
        assert (
            run_botorch_baseline.BENCHMARK_REGISTRY[name]["bounds"]
            == PRODUCTION_BENCHMARK_REGISTRY[name]["bounds"]
        )


# -- shared warm-start regression test (preserved from before the rewrite,
# updated for the new reconstruct_warm_start(bounds, seed, n_warm) signature
# and cross-checked against a real Orchestrator rather than a gitignored,
# possibly-absent on-disk pilot run) -----------------------------------------


@pytest.mark.parametrize("benchmark", ["branin", "hartmann6", "rastrigin"])
def test_warm_start_matches_a_real_gp_tpe_orchestrator(benchmark):
    entry = run_botorch_baseline.BENCHMARK_REGISTRY[benchmark]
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

    X_warm = run_botorch_baseline.reconstruct_warm_start(bounds, seed=42)

    assert np.allclose(real_X, X_warm)


# -- requirement 2: first 5 points equal GP+TPE AND Optuna -------------------


@pytest.mark.parametrize("benchmark", ["branin", "hartmann6", "rastrigin"])
def test_first_five_points_match_optuna_baseline_exactly(benchmark):
    bounds = run_botorch_baseline.BENCHMARK_REGISTRY[benchmark]["bounds"]
    botorch_X_warm = run_botorch_baseline.reconstruct_warm_start(bounds, seed=42)
    optuna_X_warm = run_optuna_baseline.reconstruct_warm_start(bounds, seed=42)
    assert np.allclose(botorch_X_warm, optuna_X_warm)


def test_botorch_and_optuna_produce_identical_initial_rows_for_branin(tmp_path):
    _, botorch_records, _ = run_botorch_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    _, optuna_records, _ = run_optuna_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    botorch_initial = [r for r in botorch_records if r["phase"] == "initial"]
    optuna_initial = [r for r in optuna_records if r["phase"] == "initial"]
    assert len(botorch_initial) == len(optuna_initial) == 5
    for b, o in zip(botorch_initial, optuna_initial):
        assert b["x_0"] == pytest.approx(o["x_0"])
        assert b["x_1"] == pytest.approx(o["x_1"])
        assert b["y"] == pytest.approx(o["y"])


# -- requirement 1: exactly 55 rows ------------------------------------------


def test_exactly_55_evaluations_at_default_budget(tmp_path):
    _, records, metadata = run_botorch_baseline.run_baseline("branin", seed=42, output_dir=tmp_path)
    assert len(records) == 55
    assert metadata["total_evaluations"] == 55
    assert metadata["n_initial"] == 5
    assert metadata["n_optimization"] == 50
    assert [r["eval_index"] for r in records] == list(range(1, 56))
    assert sum(1 for r in records if r["phase"] == "initial") == 5
    assert sum(1 for r in records if r["phase"] == "optimization") == 50


# -- requirement 3: monotonic best_y -----------------------------------------


def test_best_y_is_monotonically_non_decreasing(tmp_path):
    _, records, _ = run_botorch_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    best_values = [r["best_y"] for r in records]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(best_values, best_values[1:]))
    running_max = -float("inf")
    for r in records:
        running_max = max(running_max, r["y"])
        assert r["best_y"] == pytest.approx(running_max)


# -- requirement 4: fixed-seed reproducibility -------------------------------


def test_deterministic_given_fixed_seed(tmp_path):
    _, records_a, _ = run_botorch_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path / "a", n_optimization=FAST_N_OPTIMIZATION
    )
    _, records_b, _ = run_botorch_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path / "b", n_optimization=FAST_N_OPTIMIZATION
    )
    for ra, rb in zip(records_a, records_b):
        assert ra["x_0"] == pytest.approx(rb["x_0"])
        assert ra["x_1"] == pytest.approx(rb["x_1"])
        assert ra["y"] == pytest.approx(rb["y"])


# -- requirement 5: actual SingleTaskGP + LogExpectedImprovement usage -------


def test_actually_instantiates_singletaskgp_and_logei(monkeypatch):
    captured = {"gp": 0, "acqf": 0}
    real_gp = run_botorch_baseline.SingleTaskGP
    real_acqf = run_botorch_baseline.LogExpectedImprovement

    class RecordingSingleTaskGP(real_gp):
        def __init__(self, *args, **kwargs):
            captured["gp"] += 1
            super().__init__(*args, **kwargs)

    class RecordingLogEI(real_acqf):
        def __init__(self, *args, **kwargs):
            captured["acqf"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(run_botorch_baseline, "SingleTaskGP", RecordingSingleTaskGP)
    monkeypatch.setattr(run_botorch_baseline, "LogExpectedImprovement", RecordingLogEI)

    run_botorch_baseline.run_baseline(
        "branin", seed=42, output_dir=Path("/tmp"), n_optimization=FAST_N_OPTIMIZATION
    )

    assert captured["gp"] == FAST_N_OPTIMIZATION
    assert captured["acqf"] == FAST_N_OPTIMIZATION


# -- schema / metadata / CLI --------------------------------------------------


def test_output_files_match_the_new_external_baseline_schema(tmp_path):
    run_dir, records, metadata = run_botorch_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )

    assert run_dir == tmp_path / "botorch_logei" / "branin_seed42"
    with open(run_dir / "candidates.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(records) == 8  # 5 initial + 3 optimization

    required_columns = {
        "eval_index", "phase", "x_0", "x_1", "y", "best_y",
        "objective_eval_time_s", "optimizer_time_s", "gp_fit_time_s", "acq_opt_time_s",
        "elapsed_s", "framework",
    }
    assert required_columns <= set(rows[0].keys())
    assert all(row["framework"] == "botorch_logei" for row in rows)

    loaded_metadata = json.loads((run_dir / "metadata.json").read_text())
    assert loaded_metadata["framework"] == "botorch_logei"
    assert loaded_metadata["acquisition_function"] == "LogExpectedImprovement"
    assert loaded_metadata["surrogate_model"] == "SingleTaskGP"
    assert loaded_metadata["num_restarts"] == run_botorch_baseline.NUM_RESTARTS
    assert loaded_metadata["raw_samples"] == run_botorch_baseline.RAW_SAMPLES
    assert loaded_metadata["seed"] == 42
    assert loaded_metadata["n_initial"] == 5
    assert len(loaded_metadata["initial_points"]) == 5
    assert "git_commit" in loaded_metadata
    assert "framework_package_version" in loaded_metadata


def test_proposed_points_remain_within_bounds(tmp_path):
    bounds = run_botorch_baseline.BENCHMARK_REGISTRY["branin"]["bounds"]
    _, records, _ = run_botorch_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    for r in records:
        x = np.array([r["x_0"], r["x_1"]])
        assert np.all(x >= low - 1e-9)
        assert np.all(x <= high + 1e-9)


def test_cli_runs_branin_at_default_55_eval_budget(tmp_path):
    result = subprocess.run(
        [
            sys.executable, str(BASELINE_SCRIPT),
            "--benchmark", "branin",
            "--seed", "42",
            "--output-dir", str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr

    run_dir = tmp_path / "botorch_logei" / "branin_seed42"
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["total_evaluations"] == 55


def test_rejects_unknown_benchmark(tmp_path):
    with pytest.raises(ValueError):
        run_botorch_baseline.run_baseline("not_a_real_benchmark", seed=42, output_dir=tmp_path)


def test_rastrigin_is_now_supported(tmp_path):
    _, records, metadata = run_botorch_baseline.run_baseline(
        "rastrigin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    assert len(records) == 8
    assert metadata["benchmark_dimensionality"] == 5
