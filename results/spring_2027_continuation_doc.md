# Fall 2026 Code and Experiment Checkpoint / Spring 2027 Continuation Plan

## 1. Project Direction

This project studies how multiple surrogate models can be coordinated within a shared Bayesian optimization framework, with particular attention to optimization quality, surrogate contribution, and computational overhead.

The Fall 2026 work focused on building and validating a trustworthy multi-surrogate optimization framework rather than immediately implementing an adaptive allocation policy. The framework allows heterogeneous surrogate models to fit the same optimization history, independently propose ranked candidates, and contribute candidates to a shared evaluation batch. Candidate provenance, optimization progress, and surrogate timing are recorded so that the contribution of each model can be analyzed after a run.

The primary heterogeneous pairs studied during Fall were:

- Gaussian Process + Random Forest (GP+RF)
- Gaussian Process + TPE (GP+TPE)

The current system uses a fixed allocation: each surrogate receives one candidate slot per optimization round. The longer-term research direction is to replace this fixed allocation with a cost-aware adaptive policy.

The emerging Spring 2027 research question is:

> **Given multiple surrogate models with different computational costs and different patterns of useful candidate generation, can an optimizer dynamically allocate candidate or computational budget to improve optimization quality per unit cost compared with a fixed 50/50 allocation?**

The Fall experiments are therefore an evidence-building stage. Their purpose is to establish when heterogeneous surrogates complement one another, how their contribution changes across workloads and random seeds, and how much computational overhead each surrogate introduces before attempting to design an adaptive policy.

---

## 2. Fall 2026 Accomplishments

### Multi-surrogate optimization framework

The project now includes a reusable framework in which:

1. a search space and objective are defined;
2. a shared random warm start initializes the optimization history;
3. all surrogate models fit the same accumulated observations;
4. each surrogate proposes ranked candidates;
5. candidate allocation, deduplication, and refill logic determine which candidates enter the evaluation batch;
6. a worker pool evaluates selected configurations;
7. results are appended to the shared data store; and
8. candidate provenance, timing, and optimization metrics are recorded for later analysis.

This architecture makes it possible to compare surrogate models under a common evaluation budget without changing the surrounding orchestration logic.

### Supported surrogate models

The current framework supports three main surrogate families:

- Gaussian Process
- Random Forest
- typed lightweight TPE

The Gaussian Process implementation uses scikit-learn Gaussian Process Regression. Candidate proposals are produced by scoring a sampled candidate pool using predicted mean rather than a BoTorch acquisition function such as Expected Improvement.

The Random Forest surrogate provides a nonparametric tree-based alternative and serves as the partner model in the GP+RF experiments.

The TPE implementation is a lightweight internal surrogate implementation rather than Optuna's TPE optimizer. It ranks sampled candidates using a density-ratio-style score based on distributions estimated from better and worse observations.

### Typed TPE development

A major Fall engineering and research result was diagnosing and correcting a failure in the original TPE implementation.

The initial TPE implementation modeled all dimensions as continuous variables. On mixed and discrete hyperparameter spaces, particularly expanded Logistic Regression on HIGGS, this caused many continuous proposals to decode to the same small set of legal configurations. The optimizer could therefore exhaust a large proposal list without producing enough unique candidates for the assigned TPE slot.

This failure appeared during a real long-running experiment rather than a synthetic unit test:

> `ValueError: not enough unique candidates for source 'tpe'`

Increasing the candidate proposal pool reduced the immediate frequency of the failure but did not address its cause.

The corrected TPE implementation now models dimensions according to their type:

- continuous dimensions retain the existing KDE-based treatment;
- choice dimensions use smoothed categorical probability distributions over legal values;
- integer dimensions receive discrete-aware handling.

The existing split logic, ranking behavior, random-number generation, provenance, and surrogate interface were preserved.

The typed TPE implementation is associated with commit:

`b094a56a` — `Add typed dimension modeling to TPESurrogate`

Checkpointed-runner support for the typed dimensions was subsequently wired through in:

`80650718` — `Wire typed dimensions through checkpointed runner`

After this change, the previously failing 55-evaluation Logistic Regression experiment completed successfully.

### Checkpointed experiment execution

Long-running experiments can now use a checkpointed runner so that intermediate results are preserved and experiments can be resumed more safely on the HPC cluster.

This was especially important for the HIGGS and transformer workloads, where cluster interruptions or scheduling delays make restarting an entire experiment undesirable.

### Benchmark coverage

The current workload set contains seven representative optimization problems:

**Synthetic**

- Branin
- Hartmann6
- Rastrigin

**Machine-learning / hyperparameter optimization**

- Logistic Regression on HIGGS
- Random Forest on HIGGS
- XGBoost on HIGGS
- DistilBERT on IMDB

This workload set intentionally includes both continuous synthetic optimization problems and mixed/discrete machine-learning configuration spaces.

### Testing and reproducibility

At the Fall checkpoint, the full test suite completed successfully:

> **286 tests passed**

This provides a reproducibility checkpoint for the current typed-TPE branch before additional Spring changes are introduced.

---

## 3. Final Fall Experiment Matrix

### Canonical long-run protocol

The canonical Fall experiments use:

- `n_initial = 5`
- `n_rounds = 25`
- `batch_size = 2`
- `workers = 1`
- total evaluations = **55**
- higher objective values are better

Each heterogeneous pair therefore receives a shared five-point warm start followed by 25 optimization rounds with two evaluated candidates per round.

For the fixed two-surrogate configuration, each surrogate receives one candidate slot per round.

The seeds currently used for long experiments are primarily:

- `42`
- `1000`

Older 7-, 11-, 13-, and 15-evaluation runs remain useful as development or debugging artifacts but should not be mixed with the canonical 55-evaluation matrix in final analysis.

### GP+RF

The canonical GP+RF seed-42 experiment set contains seven completed 55-evaluation workloads:

| Workload | Seed | Status |
|---|---:|---|
| Branin | 42 | Complete |
| Hartmann6 | 42 | Complete |
| Rastrigin | 42 | Complete |
| Logistic Regression / HIGGS | 42 | Complete |
| Random Forest / HIGGS | 42 | Complete |
| XGBoost / HIGGS | 42 | Complete |
| DistilBERT / IMDB | 42 | Complete |

These results were contributed through the GP+RF results commit:

`9b3a0ad28e3f38e97ea3cf29e1267aaf61735488`

### GP+TPE

The canonical GP+TPE matrix currently contains eleven completed 55-evaluation runs:

| Workload | Seed | Status |
|---|---:|---|
| Branin | 42 | Complete |
| Branin | 1000 | Complete |
| Hartmann6 | 42 | Complete |
| Hartmann6 | 1000 | Complete |
| Rastrigin | 42 | Complete |
| Rastrigin | 1000 | Complete |
| Logistic Regression / HIGGS | 42 | Complete |
| Logistic Regression / HIGGS | 1000 | Pending |
| Random Forest / HIGGS | 42 | Complete |
| Random Forest / HIGGS | 1000 | Complete |
| XGBoost / HIGGS | 42 | Complete |
| XGBoost / HIGGS | 1000 | Complete |
| DistilBERT / IMDB | 42 | Pending |
| DistilBERT / IMDB | 1000 | Not yet part of the required Fall matrix |

The immediate missing GP+TPE cells are therefore Logistic Regression seed 1000 and DistilBERT seed 42.

### Canonical result summaries

The Fall closeout analysis produced the following summary files:

- `results/fall_2026_canonical_summary.csv`
- `results/fall_2026_contribution_overhead_summary.csv`
- `results/fall_2026_readable_contribution_summary.csv`
- `results/fall_2026_seed42_pair_comparison.csv`

These should be treated as the main derived tables for the Fall checkpoint rather than older pilot summaries.

---

## 4. Main Findings from Fall

### Final-objective comparison

For matched seed-42 runs, GP+RF achieved the better final objective on:

- Branin
- Hartmann6
- Rastrigin
- XGBoost

GP+TPE achieved a slightly higher final value on Logistic Regression:

- GP+RF: `0.6398`
- GP+TPE: `0.6399`

The two pairs tied on Random Forest hyperparameter optimization at `0.7218`.

The GP+TPE DistilBERT result is not yet available, so no matched comparison should be reported for that workload.

These results suggest that GP+RF is the stronger pair by final objective on several seed-42 workloads. However, final objective alone does not explain whether both surrogate models contributed useful candidates or whether the additional surrogate cost was justified.

### Contribution is workload- and seed-dependent

The contribution analysis shows that the surrogate responsible for useful improvements varies substantially across workloads and random seeds.

For Rastrigin seed 42 under GP+TPE:

- GP generated three global-best improvements;
- TPE generated one;
- GP produced the final best candidate.

For Rastrigin seed 1000:

- GP generated zero global-best improvements;
- TPE generated two;
- TPE produced the final best candidate.

The reversal across seeds indicates that surrogate contribution is not stable enough to justify assuming one model should always receive the same amount of candidate budget.

Random Forest hyperparameter optimization shows a particularly strong TPE contribution.

For seed 42:

- GP generated one global-best improvement;
- TPE generated three;
- TPE produced the final best candidate.

For seed 1000:

- GP generated two improvements;
- TPE generated two;
- TPE again produced the final best candidate.

This provides evidence that TPE can be especially useful on discrete or mixed hyperparameter spaces.

### Contribution can change across optimization stages

The early-versus-late analysis divides the 25 optimization rounds into an early and later period.

Some workloads show contributions from different surrogates at different stages.

For example, in seed-42 Rastrigin under GP+RF:

- GP generated two early and two late global-best improvements;
- RF generated its single improvement during the later portion of the run.

Under GP+TPE on the same workload:

- GP contributed in both early and late optimization;
- TPE's improvement occurred later.

Random Forest HPO shows a different pattern, with TPE contributing primarily during the early portion of the run.

The current evidence is not sufficient to define a universal early-versus-late scheduling rule, but it suggests that surrogate usefulness may depend on optimization state as well as workload.

### Surrogate computational cost differs substantially

The clearest systems result from the Fall analysis is the difference in optimizer-side cost between surrogate families.

TPE's total fit and proposal overhead is generally only a few hundredths of a second in the current workloads.

GP overhead is substantially higher and varies by workload.

For example, on Rastrigin seed 1000:

- GP overhead: approximately `2.46 s`
- GP global-best improvements: `0`
- TPE overhead: approximately `0.027 s`
- TPE global-best improvements: `2`

On XGBoost seed 42:

- GP overhead: approximately `2.75 s`
- GP improvements: `2`
- TPE overhead: approximately `0.022 s`
- TPE improvements: `2`

On XGBoost seed 1000:

- GP overhead: approximately `14.34 s`
- GP improvements: `0`
- TPE overhead: approximately `0.026 s`
- TPE improvements: `0`

This final case is particularly useful: neither surrogate improved the best random warm-start configuration, yet their computational costs were very different.

Random Forest has a different cost profile from TPE. In some workloads RF overhead is comparable to or greater than GP overhead. For example, on seed-42 Rastrigin:

- GP overhead: approximately `2.43 s`
- RF overhead: approximately `3.32 s`

These observations make surrogate-selection cost a meaningful systems variable rather than an implementation detail.

### Fall takeaway

The Fall results do not support a simple conclusion that one surrogate family is always best.

GP+RF produces stronger final objectives on several seed-42 workloads, while GP+TPE reveals strong task- and seed-dependent changes in contribution. In some runs GP dominates, in others TPE generates the final best candidate, and in some cases neither surrogate improves on the random initialization.

At the same time, surrogate models incur very different computational costs.

The key question emerging from Fall is therefore:

> **When is the expected contribution of a surrogate large enough to justify paying its computational cost?**

This question directly motivates the Spring adaptive-allocation direction.

---

## 5. Work Remaining Before Adaptive Allocation

The current heterogeneous-pair results provide evidence that contribution and cost vary, but additional validation is needed before implementing an adaptive policy.

### Matched single-surrogate baselines

The most important missing experiment family is a matched set of:

- GP-only
- RF-only
- TPE-only

runs under the same total evaluation budgets as the heterogeneous pairs.

These experiments are necessary to determine whether the heterogeneous pairs provide value beyond simply spending the same evaluation budget on one surrogate.

The key comparison should be:

> pair vs. component surrogate under an equal evaluation budget.

### Pair-vs-single ablations

Once matched single-surrogate results exist, the next analysis should answer:

- Does GP+RF outperform GP alone?
- Does GP+RF outperform RF alone?
- Does GP+TPE outperform GP alone?
- Does GP+TPE outperform TPE alone?
- Is any improvement large and consistent enough to justify maintaining heterogeneous pairs?

### Additional robustness

Current seed coverage is uneven.

GP+TPE has second-seed coverage for the synthetic workloads, Random Forest HPO, and XGBoost HPO, while GP+RF currently has primarily seed-42 coverage.

A reduced representative workload set should be repeated across additional seeds before drawing strong general conclusions.

A reasonable target is 3–5 seeds on a smaller subset rather than repeating the entire workload matrix immediately.

### Scaling and systems experiments

The current canonical protocol uses one worker.

Future validation should explore the effect of:

- worker count;
- batch size;
- candidate allocation size;
- larger or more expensive objectives.

These experiments are important because the relative importance of surrogate overhead may change when objective evaluation becomes more parallel or more expensive.

### Collision and diversity instrumentation

Duplicate and candidate-collision behavior was identified as a potentially useful signal for adaptive allocation.

However, the current final evaluated-candidate artifacts do not necessarily preserve every rejected duplicate or collision generated during proposal merging.

Before using collision rate as an adaptive signal, the framework should explicitly record:

- number of candidates proposed per surrogate;
- duplicate proposals;
- cross-surrogate collisions;
- refill attempts;
- accepted proposal rank;
- candidate diversity where appropriate.

If this information cannot be reconstructed from the existing Fall artifacts, it should be treated as new instrumentation rather than estimated retrospectively.

### Missing long runs

The remaining immediate experiment gaps are:

- GP+TPE Logistic Regression / HIGGS seed 1000
- GP+TPE DistilBERT / IMDB seed 42

These should be completed when cluster availability allows, but they should not block documentation of the existing Fall checkpoint.

---

## 6. Possible J-Term Continuation

If approved, J-term would be best used as a focused validation period rather than as the beginning of the adaptive algorithm itself.

The purpose would be to finish the experimental work that was planned for the later Fall sprints so that Spring can begin with the new research question rather than with cleanup.

A reasonable J-term priority order is:

1. complete the missing canonical GP+TPE long runs;
2. run matched GP-only, RF-only, and TPE-only baselines;
3. compare heterogeneous pairs against their component surrogates under equal evaluation budgets;
4. run additional seeds on a reduced representative workload set;
5. improve contribution, collision, and diversity instrumentation;
6. run a small worker-count / batch-size scaling study;
7. produce a short synthesis report identifying which signals are promising for adaptive allocation.

The main J-term decision criterion should be:

> **Is there sufficient evidence that heterogeneous surrogate models provide complementary value, and which measurable signals best indicate when each surrogate is worth using?**

The J-term request to Michael can be framed as:

> I would like to use J-term to finish the matched single-surrogate, robustness, and scaling experiments that we did not reach this semester. My goal would be to close that validation work before Spring so that the Spring project can begin directly with the adaptive, cost-aware allocation question rather than spending the first several weeks finishing Fall experiments.

This work is optional and depends on advisor approval and available time.

---

## 7. Spring 2027 Research Direction

The proposed Spring direction is **cost-aware adaptive multi-surrogate Bayesian optimization**.

The current optimizer uses a fixed allocation:

- one candidate from surrogate A;
- one candidate from surrogate B;
- repeated every round.

This is simple and reproducible, but the Fall results suggest it may not be efficient.

A future optimizer should instead decide how much proposal or computational budget each surrogate receives based on observed behavior.

Possible signals include:

- recent global-best improvement rate;
- quality or rank of accepted proposals;
- change in objective value caused by each surrogate's candidates;
- duplicate or collision rate;
- candidate diversity;
- surrogate fit time;
- surrogate proposal time;
- total optimizer overhead;
- marginal improvement per unit of surrogate overhead.

These are candidate signals rather than validated predictors. J-term validation should help determine which are stable enough to use.

### Potential initial adaptive policy

The first adaptive method should remain intentionally simple.

For example, an optimizer could:

1. begin with equal allocation;
2. measure recent surrogate contribution and cost over a rolling window;
3. compute a simple contribution-per-cost score;
4. shift a larger fraction of the next candidate batch toward the higher-scoring surrogate;
5. periodically allow exploration by giving budget back to the lower-scoring surrogate.

For a larger batch size, such as 4 or 8, this could produce allocations such as:

- 2/2
- 3/1
- 1/3
- 4/0

rather than permanently fixing the allocation at 50/50.

Only after establishing a reliable simple policy should more complex approaches such as bandit-based allocation or learned scheduling be considered.

### Spring evaluation

The adaptive method should eventually be compared against:

- fixed 50/50 heterogeneous allocation;
- GP-only;
- RF-only;
- TPE-only;
- potentially fixed non-50/50 allocations.

Evaluation should consider both:

- optimization quality;
- computational cost.

The primary goal is not simply to achieve the highest objective value at any cost, but to determine whether adaptive surrogate allocation improves the tradeoff between optimization progress and optimizer overhead.

---

## 8. First Sprint When Work Resumes

The first sprint should avoid immediately implementing the adaptive method.

The recommended sequence is:

### 1. Verify the Fall checkpoint

- confirm canonical branch state;
- confirm final commit hashes;
- confirm all summary CSVs and figures are preserved;
- confirm canonical result directories contain expected artifacts.

### 2. Complete missing canonical runs

Prioritize:

- GP+TPE Logistic Regression seed 1000;
- GP+TPE DistilBERT seed 42.

### 3. Run matched single-surrogate baselines

Start with a reduced representative set of workloads rather than the full matrix.

A useful initial subset could include:

- one synthetic smooth problem;
- Rastrigin;
- one discrete HIGGS workload;
- one more expensive ML workload.

### 4. Compare pair vs. singles

Measure:

- final best objective;
- convergence trajectory;
- contribution;
- overhead;
- robustness across seeds.

### 5. Decide which adaptive signals are worth prototyping

The first adaptive policy should only use signals that are supported by the validation experiments.

The sprint should end with a written decision about:

- which signal or combination of signals to use;
- what allocation action it controls;
- what fixed baseline it will be compared against.

---

## 9. Reproducibility Snapshot

### Current working branch

Current Fall development has been performed on:

`feature/typed-tpe`

The repository should be checked again at final closeout to determine whether this branch has been merged or should remain the canonical continuation branch.

### Important commits

Typed TPE implementation:

`b094a56a`

Checkpointed runner typed-dimension wiring:

`80650718`

GP+RF 55-evaluation result set:

`9b3a0ad28e3f38e97ea3cf29e1267aaf61735488`

Any additional commits used by individual ML runs should be recorded in their `metadata.json` and reconciled before final publication analysis.

### Test checkpoint

At the Fall closeout:

> **286 tests passed**

### Canonical experiment protocol

Canonical long runs use:

```text
n_initial = 5
n_rounds = 25
batch_size = 2
workers = 1
total evaluations = 55
```

### General experiment execution

The exact command depends on the workload and whether the checkpointed runner is required, but the canonical structure is:

```bash
python experiments/run_experiment.py \
  --benchmark <benchmark> \
  --pair <pair> \
  --seed <seed> \
  --n-initial 5 \
  --n-rounds 25 \
  --batch-size 2 \
  --workers 1
```

For long ML runs, use the corresponding checkpointed runner and dataset-specific options.

HIGGS workloads additionally require the HIGGS dataset location.

### Analysis

Primary Fall analysis scripts include:

```bash
python analysis/plot_run_no_eval.py --run-dir <RUN_DIR>
```

and:

```bash
python analysis/plot_run_with_global_best.py --run-dir <RUN_DIR>
```

The no-evaluation-overhead timing plot should be used when the goal is to compare optimizer-side surrogate cost rather than objective-evaluation cost.

Canonical summary generation produced:

```text
results/fall_2026_canonical_summary.csv
results/fall_2026_contribution_overhead_summary.csv
results/fall_2026_readable_contribution_summary.csv
results/fall_2026_seed42_pair_comparison.csv
```

### Expected run artifacts

A completed canonical run should contain at minimum:

```text
candidates.csv
metadata.json
round_metrics.json
plots/
```

The plots directory should include the standard convergence, timing, contribution, and global-best figures used in the Fall analysis.

---

## 10. Repository Handoff Notes

### Current branch state

Fall development and typed-TPE work currently live on `feature/typed-tpe`.

The GP+RF result commit originated separately and was brought into the Fall working branch during closeout.

Before beginning substantial Spring work, the repository should have one clearly documented canonical branch.

The final handoff should record:

- branch name;
- final commit hash;
- whether `main` has been merged;
- whether the working tree is clean;
- whether all experiment summaries are committed.

### Result locations

GP+TPE results currently span several result directories, including:

```text
results/long_55eval_seed42_gp_tpe/
results/long_55eval_seed1871_gp_tpe/
results/typed_tpe_higgs_seed42_b094a56/
results/typed_tpe_ml_55eval/
```

The historical directory name containing `seed1871` includes canonical seed-1000 runs and should be interpreted based on the run metadata rather than directory naming alone.

GP+RF results currently originate from the committed long-run result set under:

```text
tests/long_55eval_seed42/
```

This location is not ideal for long-term organization. A later cleanup may move canonical result artifacts into a dedicated results hierarchy, but files should not be moved until paths used by existing analysis or documentation have been checked.

### Fall summary artifacts

The main semester-level derived tables are:

```text
results/fall_2026_canonical_summary.csv
results/fall_2026_contribution_overhead_summary.csv
results/fall_2026_readable_contribution_summary.csv
results/fall_2026_seed42_pair_comparison.csv
```

These should be preserved alongside the raw run artifacts.

### Cleanup remaining

Repository cleanup still includes:

- stale `.ipynb_checkpoints`;
- `analysis/Untitled.ipynb`;
- other temporary notebook/checkpoint artifacts;
- outdated README language;
- any planning or architecture documentation that still describes the project as GP+RF-only;
- confirmation of experiment commit hashes where ML runs were executed from slightly different revisions.

Unity storage should not be treated as the only durable copy of final results. Important result artifacts and documentation should be committed where appropriate and copied to durable local or institutional storage.

---

## 11. Semester Checkpoint

Fall 2026 produced a functioning and tested multi-surrogate optimization framework, a full seed-42 GP+RF workload set, substantial GP+TPE coverage across two seeds, a typed TPE implementation capable of handling mixed and discrete hyperparameter spaces, and analysis infrastructure for measuring surrogate contribution and computational overhead.

The semester also changed the research question in a useful way.

The initial task was largely to determine whether heterogeneous surrogate pairs could be run and compared reliably. The experiments now show that surrogate contribution varies across workloads, seeds, and optimization stages, while modeling cost varies substantially between surrogate families.

The next phase should therefore not focus only on identifying a universally best pair.

Instead, the central research opportunity is to determine whether the optimizer can use observable contribution and cost signals to decide **which surrogate is worth using at a particular point in optimization**.

A successful J-term continuation would close the remaining validation and ablation gaps.

A successful Spring project would turn those observations into an adaptive cost-aware allocation policy and evaluate whether it provides a better quality-versus-cost tradeoff than fixed heterogeneous allocation.
