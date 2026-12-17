# Parallel Multi-Surrogate Bayesian Optimization

This repository implements a surrogate-agnostic Bayesian optimization framework for studying how multiple surrogate models can contribute under a shared evaluation budget.

The current research focus is on **heterogeneous surrogate pairs** such as:

- Gaussian Process + Random Forest (`gp_rf`)
- Gaussian Process + TPE (`gp_tpe`)

Rather than treating the optimizer as a single surrogate model, the framework allows multiple surrogates to fit the same optimization history, independently propose ranked candidates, and contribute candidates to a shared evaluation batch.

The Fall 2026 experiments use this framework to study:

- optimization quality;
- which surrogate contributes global-best improvements;
- early- versus late-stage surrogate contribution;
- surrogate fit and proposal overhead;
- workload and seed sensitivity.

The longer-term research direction is **cost-aware adaptive multi-surrogate Bayesian optimization**: dynamically deciding which surrogate should receive candidate or computational budget instead of always allocating budget equally.

For the current project checkpoint and Spring 2027 continuation plan, see:

`docs/planning/spring_2027_continuation.md`

---

## Research Question

The current fixed-allocation framework asks:

> How do heterogeneous surrogate models behave when they share the same optimization history and evaluation budget?

The emerging Spring 2027 question is:

> Given multiple surrogate models with different computational costs and different patterns of useful candidate generation, can an optimizer dynamically allocate candidate or computational budget to improve optimization quality per unit cost compared with a fixed 50/50 allocation?

Fall 2026 focuses on establishing the evidence needed to answer that second question.

---

## Architecture

The optimization loop follows this structure:

1. define a search space and objective;
2. generate a shared random warm start;
3. store evaluated configurations in a shared `DataStore`;
4. fit each surrogate to the same accumulated observations;
5. have each surrogate independently rank candidate configurations;
6. merge, deduplicate, and refill proposals through the candidate-allocation logic;
7. evaluate accepted candidates through the worker pool;
8. append results to the shared history; and
9. record candidate provenance, timing, and optimization metrics.

The architecture is intentionally surrogate-agnostic so that new surrogate models or allocation policies can be studied without rewriting the surrounding optimization system.

## Architecture Diagram

<img width="1241" height="8191" alt="Parallel multi-surrogate BO architecture" src="https://github.com/user-attachments/assets/7676c0cf-9a1a-466a-80ac-293d0fdedad1" />

---

## Supported Surrogates

### Gaussian Process

The Gaussian Process surrogate uses scikit-learn Gaussian Process Regression.

The current implementation ranks a sampled candidate pool using the model's predicted mean. It should therefore not be described as a BoTorch GP+EI implementation.

### Random Forest

The Random Forest surrogate provides a tree-based nonparametric alternative to the GP and is used in the `gp_rf` experiment family.

### Typed TPE

The TPE implementation is a lightweight internal surrogate model rather than Optuna's TPE optimizer.

It separates observations into better and worse groups and scores candidates using density estimates derived from those groups.

The current typed implementation models search-space dimensions according to their semantics:

- continuous dimensions use continuous density estimation;
- categorical / choice dimensions use smoothed probability distributions over legal values;
- integer dimensions use discrete-aware handling.

This typed representation was introduced after the original continuous-only TPE implementation produced large numbers of duplicate decoded configurations on discrete HPO spaces.

---

## Benchmarks

The canonical workload set includes both synthetic optimization problems and machine-learning hyperparameter optimization tasks.

### Synthetic

- Branin
- Hartmann6
- Rastrigin

### HIGGS

- Logistic Regression
- Random Forest
- XGBoost

Expanded HIGGS search spaces are used for the canonical long experiments.

### Hugging Face

- DistilBERT fine-tuning on IMDB

The expanded DistilBERT search space is used for the long experiment matrix.

---

## Development Setup

Clone the repository:

```bash
git clone https://github.com/mpr-lab/parallel-multi-surrogate-opt.git
cd parallel-multi-surrogate-opt
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the core and development dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Run the test suite:

```bash
python -m pytest -q
```

At the Fall 2026 checkpoint:

```text
286 tests passed
```

---

## Canonical Fall 2026 Experiment Protocol

The canonical long-run protocol is:

```text
n_initial = 5
n_rounds = 25
batch_size = 2
workers = 1
total evaluations = 55
```

Each run therefore consists of:

- 5 shared random warm-start evaluations;
- 25 optimization rounds;
- 2 evaluated candidates per round.

For a two-surrogate pair under fixed allocation, each surrogate receives one evaluated candidate slot per round.

The primary long-run seeds are:

```text
42
1000
```

Higher objective values are treated as better.

Older 7-, 11-, 13-, and 15-evaluation runs remain useful for debugging and development history, but they should not be mixed with the canonical 55-evaluation result matrix.

---

## Running an Experiment

### GP + Random Forest

Example synthetic run:

```bash
python experiments/run_experiment.py \
  --benchmark branin \
  --pair gp_rf \
  --seed 42 \
  --n-initial 5 \
  --n-rounds 25 \
  --batch-size 2 \
  --workers 1 \
  --output-dir results
```

### GP + TPE

```bash
python experiments/run_experiment.py \
  --benchmark branin \
  --pair gp_tpe \
  --seed 42 \
  --n-initial 5 \
  --n-rounds 25 \
  --batch-size 2 \
  --workers 1 \
  --output-dir results
```

A completed run writes its artifacts under a run-specific directory.

Expected core artifacts include:

```text
candidates.csv
metadata.json
round_metrics.json
plots/
```

---

## Checkpointed Long Runs

Long-running ML experiments can use the checkpointed experiment runner:

```bash
python experiments/run_experiment_checkpointed.py \
  --benchmark <benchmark> \
  --pair <pair> \
  --seed <seed> \
  --n-initial 5 \
  --n-rounds 25 \
  --batch-size 2 \
  --workers 1 \
  --output-dir results
```

The checkpointed runner is preferred for longer HIGGS and Hugging Face workloads because it preserves intermediate state and reduces the cost of cluster interruptions.

Use benchmark-specific dataset and cache arguments where required.

---

## Canonical Benchmark Names

Examples used by the current experiment runner include:

```text
branin
hartmann6
rastrigin
logistic_regression_expanded
random_forest_expanded
xgboost_expanded
distilbert_imdb_expanded
```

The expanded variants should be used when reproducing the canonical Fall long-run matrix.

---

## Analysis

Analysis is performed as a separate post-processing step. Plotting scripts read completed run artifacts and do not modify optimization behavior.

### Standard analysis without objective-evaluation time

```bash
python analysis/plot_run_no_eval.py \
  --run-dir results/<run_name>
```

This produces the main optimizer-side plots, including:

```text
best_objective_vs_evaluations.png
best_objective_vs_wall_time.png
timing_breakdown_by_round.png
surrogate_timing_by_round.png
surrogate_contribution.png
```

The timing breakdown generated by `plot_run_no_eval.py` focuses on surrogate-side optimization overhead and excludes objective-evaluation time from the stacked timing comparison.

The wall-time convergence plot still reflects real elapsed run time.

### Global-best attribution plots

```bash
python analysis/plot_run_with_global_best.py \
  --run-dir results/<run_name>
```

This generates:

```text
actual_objective_by_round_with_global_best.png
actual_objective_vs_evaluations_with_global_best.png
```

These figures make it easier to see which surrogate generated candidates that established new global bests.

---

## Fall 2026 Summary Tables

The semester closeout analysis produces canonical summary CSVs:

```text
results/fall_2026_canonical_summary.csv
results/fall_2026_contribution_overhead_summary.csv
results/fall_2026_readable_contribution_summary.csv
results/fall_2026_seed42_pair_comparison.csv
```

These summaries intentionally include only canonical 55-evaluation runs.

The analysis currently tracks:

- final best objective;
- source of the final best candidate;
- global-best improvements by surrogate;
- early versus late contribution;
- surrogate fit/proposal overhead;
- matched GP+RF versus GP+TPE comparisons where both runs exist.

---

## Fall 2026 Experiment Coverage

### GP + Random Forest

The seed-42 GP+RF matrix contains completed 55-evaluation runs for all seven canonical workloads:

- Branin
- Hartmann6
- Rastrigin
- Logistic Regression / HIGGS
- Random Forest / HIGGS
- XGBoost / HIGGS
- DistilBERT / IMDB

### GP + TPE

Completed 55-evaluation GP+TPE runs currently include:

- Branin — seeds 42 and 1000
- Hartmann6 — seeds 42 and 1000
- Rastrigin — seeds 42 and 1000
- Logistic Regression / HIGGS — seed 42
- Random Forest / HIGGS — seeds 42 and 1000
- XGBoost / HIGGS — seeds 42 and 1000

Immediate missing canonical GP+TPE runs are:

- Logistic Regression / HIGGS — seed 1000
- DistilBERT / IMDB — seed 42

See `docs/planning/spring_2027_continuation.md` for the full experiment checkpoint and continuation plan.

---

## Current Fall Findings

The Fall results suggest that surrogate usefulness is both workload- and seed-dependent.

At seed 42, GP+RF achieves a better final objective than GP+TPE on several workloads, including Branin, Hartmann6, Rastrigin, and XGBoost.

However, contribution analysis shows that final pair performance does not tell the entire story.

Examples from GP+TPE include:

- On Rastrigin seed 42, GP generates most global-best improvements.
- On Rastrigin seed 1000, GP generates no global-best improvements while TPE generates two and produces the final best candidate.
- On Random Forest HPO, TPE produces the final best configuration under both currently completed GP+TPE seeds.
- On XGBoost seed 42, GP and TPE each generate two global-best improvements.
- On XGBoost seed 1000, neither surrogate improves upon the best warm-start candidate.

Surrogate cost also differs substantially.

TPE generally requires only a few hundredths of a second of total fit/proposal overhead in the current runs, while GP may require seconds or, in some workloads, substantially more.

This motivates the project's next research question:

> When is the expected contribution of a surrogate large enough to justify its computational cost?

---

## Current Research Direction

The current implementation uses fixed candidate allocation.

For a two-surrogate batch of size two:

```text
GP      -> 1 candidate
Partner -> 1 candidate
```

The longer-term goal is to replace that rule with **adaptive, cost-aware allocation**.

Potential signals include:

- recent improvement rate;
- objective improvement attributable to each surrogate;
- candidate rank or quality;
- duplicate and collision behavior;
- candidate diversity;
- model fit time;
- proposal time;
- marginal improvement per unit optimizer overhead.

These signals have not yet been selected as a final adaptive policy.

The next experimental phase first needs matched single-surrogate baselines and additional robustness experiments to establish which signals are actually meaningful.

---

## Next Experimental Steps

Before implementing adaptive allocation, the project should complete:

1. the remaining canonical GP+TPE long runs;
2. matched GP-only, RF-only, and TPE-only experiments;
3. pair-versus-single ablations under equal evaluation budgets;
4. additional seeds on a reduced representative workload set;
5. explicit collision/diversity instrumentation;
6. worker-count and batch-size scaling experiments.

The detailed continuation plan is maintained in:

```text
docs/planning/spring_2027_continuation.md
```

---

## Result Organization

Current Fall results are distributed across several historical result directories, including:

```text
results/long_55eval_seed42_gp_tpe/
results/long_55eval_seed1871_gp_tpe/
results/typed_tpe_higgs_seed42_b094a56/
results/typed_tpe_ml_55eval/
```

The directory containing `seed1871` includes canonical seed-1000 runs; use `metadata.json` rather than directory naming as the source of truth for the recorded seed.

The committed seed-42 GP+RF long-run result set currently lives under:

```text
tests/long_55eval_seed42/
```

This historical organization may be cleaned up later. Existing artifacts should not be moved until downstream analysis paths have been checked.

---

## Historical BoTorch Reference Baselines

The repository also contains a standalone sequential GP + Expected Improvement reference implementation:

```text
baselines/run_botorch_baseline.py
```

It uses BoTorch and is separate from the multi-surrogate framework. It does not use the project's `Orchestrator`, `WorkerPool`, `DataStore`, or surrogate classes.

These runs are useful as **historical reference baselines**, but they should not be treated as matched single-surrogate baselines for the current 55-evaluation experiment matrix.

BoTorch dependencies are installed separately:

```bash
python -m pip install -r requirements-baseline.txt
```

Example:

```bash
python baselines/run_botorch_baseline.py \
  --benchmark branin \
  --seed 42 \
  --output-dir results
```

Matched GP-only, RF-only, and TPE-only experiments under the canonical Fall protocol remain part of the next validation phase.

---

## Reproducibility Notes

For final comparisons:

- use the same benchmark definition;
- use the same random seed;
- use the same warm-start budget;
- use the same total evaluation budget;
- distinguish canonical 55-evaluation runs from pilots;
- use `metadata.json` as the source of truth for run configuration;
- preserve candidate provenance;
- report optimizer overhead separately from objective-evaluation cost where appropriate.

The Fall continuation and reproducibility checkpoint is documented in:

`docs/planning/spring_2027_continuation.md`
