import csv
import json

import numpy as np
import pytest

import _ml_shared
import run_botorch_baseline
import run_optuna_baseline
from datastore import DataStore
from orchestrator import Orchestrator
from parameter_space import ChoiceDimension, ParameterSpace
from run_experiment import PARAMETERIZED_BENCHMARK_REGISTRY, MLWorkloadConfig, _resolve_dimensions
from search_space import SearchSpace
from surrogates import GaussianProcessSurrogate, TPESurrogate
from worker_pool import WorkerPool

# Never the real HIGGS/IMDB data -- the bundled, fast, deterministic
# smoke-test dataset every other ML test in this repo already uses (see
# tests/test_classical_ml_objectives.py's FAST_DATASET).
FAST_DATASET = "synthetic_classification"
FAST_N_OPTIMIZATION = 3

ML_BENCHMARKS = list(_ml_shared.ML_BENCHMARK_NAMES)


def _ml_config():
    return MLWorkloadConfig(dataset=FAST_DATASET)


def _skip_if_deps_missing(benchmark: str) -> None:
    """xgboost_expanded/distilbert_imdb_expanded need optional packages
    (requirements-ml.txt / requirements-huggingface.txt) this dev venv
    doesn't have installed -- skip (not fail) exactly like every other
    objective-building test in this repo would for the same reason,
    rather than asserting anything about code correctness here."""
    if benchmark == "xgboost_expanded":
        pytest.importorskip("xgboost")
    elif benchmark == "distilbert_imdb_expanded":
        pytest.importorskip("transformers")
        pytest.importorskip("datasets")


# -- requirement 1: every newly supported benchmark name is registered ------


def test_ml_benchmark_names_match_the_production_registry():
    for name in ML_BENCHMARKS:
        assert name in PARAMETERIZED_BENCHMARK_REGISTRY


@pytest.mark.parametrize("name", ML_BENCHMARKS)
def test_ml_benchmark_registered_in_both_baselines(name):
    assert name in run_optuna_baseline.SUPPORTED_BENCHMARKS
    assert name in run_botorch_baseline.SUPPORTED_BENCHMARKS


def test_synthetic_benchmarks_still_registered_in_both_baselines():
    for name in ("branin", "hartmann6", "rastrigin"):
        assert name in run_optuna_baseline.SUPPORTED_BENCHMARKS
        assert name in run_botorch_baseline.SUPPORTED_BENCHMARKS


# -- requirement 2: Optuna uses suggest_categorical for every ML dimension --


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_optuna_suggests_categorical_with_exact_production_choices(benchmark, monkeypatch):
    _skip_if_deps_missing(benchmark)
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]["parameter_space"]
    captured = []

    import optuna

    real_suggest_categorical = optuna.trial.Trial.suggest_categorical

    def recording_suggest_categorical(self, name, choices):
        captured.append((name, list(choices)))
        return real_suggest_categorical(self, name, choices)

    monkeypatch.setattr(optuna.trial.Trial, "suggest_categorical", recording_suggest_categorical)

    run_optuna_baseline.run_baseline(
        benchmark, seed=42, output_dir="/tmp/_unused_optuna_suggest_test",
        n_initial=5, n_optimization=0, ml_config=_ml_config(),
    )

    names_seen = {name for name, _ in captured}
    assert names_seen == {d.name for d in parameter_space.dimensions}
    for name, choices in captured:
        expected = next(d.choices for d in parameter_space.dimensions if d.name == name)
        assert choices == list(expected)


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_optuna_never_calls_suggest_float_or_suggest_int_for_ml_benchmarks(benchmark, monkeypatch):
    _skip_if_deps_missing(benchmark)
    import optuna

    def _fail(*args, **kwargs):
        raise AssertionError("suggest_float/suggest_int must never be called for an all-ChoiceDimension benchmark")

    monkeypatch.setattr(optuna.trial.Trial, "suggest_float", _fail)
    monkeypatch.setattr(optuna.trial.Trial, "suggest_int", _fail)

    run_optuna_baseline.run_baseline(
        benchmark, seed=42, output_dir="/tmp/_unused_optuna_suggest_test2",
        n_initial=5, n_optimization=FAST_N_OPTIMIZATION, ml_config=_ml_config(),
    )


# -- requirement 3: encode/decode round trips preserve legal configurations -


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_enumerate_configurations_covers_exactly_the_finite_space(benchmark):
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]["parameter_space"]
    configs = _ml_shared.enumerate_configurations(parameter_space)
    assert len(configs) == parameter_space.total_configurations
    # every enumerated config round-trips through encode/decode to itself
    for cfg in configs:
        x = parameter_space.encode(cfg)
        assert parameter_space.decode(x) == cfg
    # no duplicates
    keys = {tuple(sorted(cfg.items())) for cfg in configs}
    assert len(keys) == len(configs)


def test_is_nominal_dimension_distinguishes_categorical_from_numeric_choices():
    assert _ml_shared.is_nominal_dimension(ChoiceDimension("penalty", ["l1", "l2"]))
    assert not _ml_shared.is_nominal_dimension(ChoiceDimension("C", [0.01, 0.1, 1.0]))
    assert not _ml_shared.is_nominal_dimension(ChoiceDimension("max_depth", [3, 5, 7]))


# -- requirement 4: external warm start exactly matches production warm start


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_ml_warm_start_matches_a_real_orchestrator_warm_start(benchmark):
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]["parameter_space"]
    search_space = SearchSpace(bounds=parameter_space.bounds)
    dimensions = _resolve_dimensions(search_space, parameter_space)

    def dummy_objective(params, seed=None):
        return 0.0

    orchestrator = Orchestrator(
        search_space=search_space,
        objective_fn=dummy_objective,
        surrogate_a=GaussianProcessSurrogate(random_state=42),
        surrogate_b=TPESurrogate(dimensions=dimensions),
        datastore=DataStore(),
        worker_pool=WorkerPool(n_workers=1, experiment_seed=42),
        n_initial=5,
        n_proposals_per_surrogate=1,
        n_rounds=0,
        experiment_seed=42,
        parameter_space=parameter_space,
    )
    orchestrator._current_best = orchestrator.datastore.best_y
    orchestrator._run_warm_start()
    real_records = orchestrator.datastore.get_all()
    real_X = np.array([r["x"] for r in real_records])
    real_decoded = [r["decoded_params"] for r in real_records]

    X_warm, decoded_warm = _ml_shared.reconstruct_ml_warm_start(parameter_space, seed=42, n_warm=5)

    assert np.allclose(real_X, X_warm)
    assert real_decoded == decoded_warm


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_optuna_and_botorch_produce_identical_warm_start_rows(benchmark, tmp_path):
    _skip_if_deps_missing(benchmark)
    _, optuna_records, _ = run_optuna_baseline.run_baseline(
        benchmark, seed=42, output_dir=tmp_path / "optuna",
        n_initial=5, n_optimization=0, ml_config=_ml_config(),
    )
    _, botorch_records, _ = run_botorch_baseline.run_baseline(
        benchmark, seed=42, output_dir=tmp_path / "botorch",
        n_initial=5, n_optimization=0, ml_config=_ml_config(),
    )
    assert len(optuna_records) == len(botorch_records) == 5
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]["parameter_space"]
    for o, b in zip(optuna_records, botorch_records):
        for d in parameter_space.dimensions:
            assert o[f"param_{d.name}"] == b[f"param_{d.name}"]
        assert o["y"] == pytest.approx(b["y"])


def test_warm_start_validation_passes_against_a_matching_canonical_run(tmp_path):
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY["logistic_regression_expanded"]["parameter_space"]
    _, decoded_warm = _ml_shared.reconstruct_ml_warm_start(parameter_space, seed=42, n_warm=5)

    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()
    with open(canonical_dir / "candidates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["param_C", "param_penalty"])
        writer.writeheader()
        for cfg in decoded_warm:
            writer.writerow({"param_C": cfg["C"], "param_penalty": cfg["penalty"]})

    _ml_shared.validate_warm_start_against_canonical_run(decoded_warm, canonical_dir)  # must not raise


def test_warm_start_validation_fails_loudly_against_a_mismatched_canonical_run(tmp_path):
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY["logistic_regression_expanded"]["parameter_space"]
    _, decoded_warm = _ml_shared.reconstruct_ml_warm_start(parameter_space, seed=42, n_warm=5)

    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()
    with open(canonical_dir / "candidates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["param_C", "param_penalty"])
        writer.writeheader()
        for cfg in decoded_warm:
            # Deliberately wrong penalty value for every row.
            writer.writerow({"param_C": cfg["C"], "param_penalty": "WRONG"})

    with pytest.raises(_ml_shared.WarmStartMismatchError):
        _ml_shared.validate_warm_start_against_canonical_run(decoded_warm, canonical_dir)


def test_canonical_run_dir_mismatch_aborts_before_any_objective_evaluation(tmp_path, monkeypatch):
    calls = []

    def spy_objective(config, seed):
        def objective(params, seed=None):
            calls.append(params)
            return 0.0
        return objective

    monkeypatch.setitem(
        PARAMETERIZED_BENCHMARK_REGISTRY["logistic_regression_expanded"], "make_objective", spy_objective
    )

    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()
    with open(canonical_dir / "candidates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["param_C", "param_penalty"])
        writer.writeheader()
        for _ in range(5):
            writer.writerow({"param_C": 999.0, "param_penalty": "WRONG"})

    with pytest.raises(_ml_shared.WarmStartMismatchError):
        run_optuna_baseline.run_baseline(
            "logistic_regression_expanded", seed=42, output_dir=tmp_path / "out",
            n_initial=5, n_optimization=3, ml_config=_ml_config(), canonical_run_dir=canonical_dir,
        )
    assert calls == []


# -- requirement 5: 55 total evaluations -------------------------------------


def test_optuna_ml_default_budget_is_55_total_evaluations(tmp_path):
    _, records, metadata = run_optuna_baseline.run_baseline(
        "logistic_regression_expanded", seed=42, output_dir=tmp_path, ml_config=_ml_config(),
    )
    assert len(records) == 55
    assert metadata["total_evaluations"] == 55
    assert metadata["n_initial"] == 5
    assert metadata["n_optimization"] == 50
    assert sum(1 for r in records if r["phase"] == "initial") == 5
    assert sum(1 for r in records if r["phase"] == "optimization") == 50


def test_botorch_ml_default_budget_is_55_total_evaluations(tmp_path):
    _, records, metadata = run_botorch_baseline.run_baseline(
        "logistic_regression_expanded", seed=42, output_dir=tmp_path, ml_config=_ml_config(),
    )
    assert len(records) == 55
    assert metadata["total_evaluations"] == 55
    assert metadata["n_initial"] == 5
    assert metadata["n_optimization"] == 50


# -- requirement 6: objective direction is consistent (maximize) ------------


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_ml_baseline_best_y_is_monotonically_non_decreasing(benchmark):
    _skip_if_deps_missing(benchmark)
    _, records, _ = run_optuna_baseline.run_baseline(
        benchmark, seed=42, output_dir="/tmp/_unused_monotonic_test",
        n_initial=5, n_optimization=FAST_N_OPTIMIZATION, ml_config=_ml_config(),
    )
    best_values = [r["best_y"] for r in records]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(best_values, best_values[1:]))


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_ml_baseline_metadata_declares_maximize(benchmark):
    _skip_if_deps_missing(benchmark)
    for module, kwargs in (
        (run_optuna_baseline, {}),
        (run_botorch_baseline, {}),
    ):
        _, _, metadata = module.run_baseline(
            benchmark, seed=42, output_dir="/tmp/_unused_direction_test",
            n_initial=5, n_optimization=1, ml_config=_ml_config(),
        )
        assert "maximize" in metadata["objective_direction"]


# -- requirement 7: BoTorch never proposes an illegal configuration ---------


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_botorch_never_proposes_an_illegal_configuration(benchmark, tmp_path):
    _skip_if_deps_missing(benchmark)
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]["parameter_space"]
    legal_configs = {
        tuple(sorted(cfg.items())) for cfg in _ml_shared.enumerate_configurations(parameter_space)
    }
    _, records, _ = run_botorch_baseline.run_baseline(
        benchmark, seed=42, output_dir=tmp_path,
        n_initial=5, n_optimization=FAST_N_OPTIMIZATION, ml_config=_ml_config(),
    )
    param_names = [d.name for d in parameter_space.dimensions]
    for r in records:
        proposed = tuple(sorted((name, r[f"param_{name}"]) for name in param_names))
        assert proposed in legal_configs


@pytest.mark.parametrize("benchmark", ML_BENCHMARKS)
def test_botorch_never_evaluates_the_same_configuration_twice(benchmark, tmp_path):
    _skip_if_deps_missing(benchmark)
    parameter_space = PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]["parameter_space"]
    param_names = [d.name for d in parameter_space.dimensions]
    _, records, _ = run_botorch_baseline.run_baseline(
        benchmark, seed=42, output_dir=tmp_path,
        n_initial=5, n_optimization=FAST_N_OPTIMIZATION, ml_config=_ml_config(),
    )
    seen = [tuple(r[f"param_{name}"] for name in param_names) for r in records]
    assert len(seen) == len(set(seen))


# -- requirement 8: seed reproducibility --------------------------------------


@pytest.mark.parametrize(
    "module", [run_optuna_baseline, run_botorch_baseline], ids=["optuna", "botorch"]
)
def test_ml_baseline_deterministic_given_fixed_seed(module, tmp_path):
    _, records_a, _ = module.run_baseline(
        "logistic_regression_expanded", seed=42, output_dir=tmp_path / "a",
        n_initial=5, n_optimization=FAST_N_OPTIMIZATION, ml_config=_ml_config(),
    )
    _, records_b, _ = module.run_baseline(
        "logistic_regression_expanded", seed=42, output_dir=tmp_path / "b",
        n_initial=5, n_optimization=FAST_N_OPTIMIZATION, ml_config=_ml_config(),
    )
    for ra, rb in zip(records_a, records_b):
        assert ra["param_C"] == rb["param_C"]
        assert ra["param_penalty"] == rb["param_penalty"]
        assert ra["y"] == pytest.approx(rb["y"])


# -- BoTorch model-choice correctness ----------------------------------------


def test_botorch_uses_mixed_model_for_logistic_regression_and_plain_gp_for_random_forest(tmp_path):
    _, _, lr_metadata = run_botorch_baseline.run_baseline(
        "logistic_regression_expanded", seed=42, output_dir=tmp_path,
        n_initial=5, n_optimization=1, ml_config=_ml_config(),
    )
    assert lr_metadata["surrogate_model"] == "MixedSingleTaskGP"
    assert lr_metadata["nominal_dimensions"] == ["penalty"]

    _, _, rf_metadata = run_botorch_baseline.run_baseline(
        "random_forest_expanded", seed=42, output_dir=tmp_path,
        n_initial=5, n_optimization=1, ml_config=_ml_config(),
    )
    assert rf_metadata["surrogate_model"] == "SingleTaskGP"
    assert rf_metadata["nominal_dimensions"] == []


# -- finite-space budget pre-check -------------------------------------------


def test_ml_baseline_rejects_over_budget_before_evaluating_objective(monkeypatch):
    calls = []

    def spy_objective(config, seed):
        def objective(params, seed=None):
            calls.append(params)
            return 0.0
        return objective

    monkeypatch.setitem(
        PARAMETERIZED_BENCHMARK_REGISTRY["logistic_regression_expanded"], "make_objective", spy_objective
    )
    with pytest.raises(ValueError, match="exceed the finite parameter space"):
        run_optuna_baseline.run_baseline(
            "logistic_regression_expanded", seed=42, output_dir="/tmp/_unused_budget_test",
            n_initial=5, n_optimization=100, ml_config=_ml_config(),
        )
    assert calls == []


# -- existing synthetic baselines are unaffected -----------------------------


def test_synthetic_baseline_schema_unchanged_by_ml_extension(tmp_path):
    _, records, _ = run_optuna_baseline.run_baseline(
        "branin", seed=42, output_dir=tmp_path, n_optimization=FAST_N_OPTIMIZATION
    )
    assert all("param_C" not in r for r in records)
    assert all(set(r) == {"eval_index", "phase", "x_0", "x_1", "y", "best_y",
                           "objective_eval_time_s", "optimizer_time_s", "elapsed_s", "framework"}
               for r in records)
