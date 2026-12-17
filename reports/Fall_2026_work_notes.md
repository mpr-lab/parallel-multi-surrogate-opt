# Fall 2026 Code and Experiment Checkpoint  
## Parallel Multi-Surrogate Bayesian Optimization

### 1. Current Project Direction

The broader goal of this project is to understand how multiple surrogate models can be used efficiently within Bayesian optimization for high-performance computing and machine-learning workloads.

Earlier work focused on profiling Bayesian optimization frameworks and identifying where optimization time is spent, particularly in surrogate fitting and candidate selection. This motivated a systems-level question: if surrogate models differ both in computational cost and in the kinds of useful candidates they generate, should every surrogate always receive the same amount of computation or candidate budget?

An earlier prototype attempted to address surrogate cost by refreshing an expensive Gaussian process on a fixed schedule. Advisor feedback exposed a fundamental weakness in that design: a rule such as "refresh the GP every five rounds" determines how often to pay for an expensive model without answering when paying that cost is actually useful.

The Fall 2026 work therefore stepped back from adaptive scheduling and first built the experimental infrastructure necessary to answer that question rigorously.

The current research direction can be summarized as:

**Cost-aware adaptive multi-surrogate Bayesian optimization:** dynamically determine how candidate or computational budget should be distributed among surrogate models based on their observed contribution, behavior, and optimization overhead rather than assigning a fixed allocation in every round.

The Fall 2026 experiments are the evidence-building phase for this longer-term question.

---

# 2. Fall 2026 Completed Work

## Framework rebuild

The original prototype was replaced with a smaller surrogate-agnostic optimization framework whose components can be understood and tested independently.

The rebuilt framework includes:

- a shared search-space representation;
- an append-only experiment datastore;
- interchangeable surrogate interfaces;
- Gaussian-process, random-forest, and TPE surrogate implementations;
- deterministic warm-start and experiment seeding;
- candidate generation and ranked proposal lists;
- fixed-allocation candidate merging;
- duplicate rejection and refill behavior;
- parallel objective evaluation through the worker pool;
- per-candidate source attribution;
- surrogate fitting and proposal timing;
- objective-evaluation timing;
- round-level and run-level metrics;
- reproducible experiment metadata; and
- post-processing and visualization scripts.

The framework was later extended beyond continuous mathematical functions to typed machine-learning hyperparameter spaces containing continuous, integer, and categorical dimensions.

## Benchmarks

The current experiment suite includes:

**Synthetic mathematical functions**

Branin  
Hartmann6  
Rastrigin

**Classical machine-learning workloads**

Logistic Regression on HIGGS  
Random Forest on HIGGS  
XGBoost on HIGGS

**Deep-learning workload**

DistilBERT fine-tuning on IMDB

All objectives exposed to the optimizer follow the convention that higher objective values are better.

## Surrogate pairs studied

The two primary heterogeneous pairs investigated during Fall 2026 were:

**Gaussian Process + Random Forest**

and

**Gaussian Process + Tree-structured Parzen Estimator**

The current pair protocol allocates one evaluated candidate to each surrogate per optimization round.

For the long experiments:

- 5 shared warm-start evaluations;
- 25 optimization rounds;
- batch size 2;
- 1 candidate from each surrogate per round;
- 55 total real objective evaluations;
- one evaluation worker for the primary matched experiments.

Runs use common benchmark/seed warm starts so that surrogate-pair comparisons begin from identical initial observations.

---

# 3. Typed TPE Development

The original lightweight TPE implementation treated all dimensions as continuous normalized coordinates.

This worked on continuous mathematical functions but produced a failure on the expanded Logistic Regression hyperparameter space. The search space contained discrete values for regularization strength and penalty type. Although TPE could generate many distinct continuous proposals, large numbers of those proposals decoded to the same small set of discrete configurations.

Eventually CandidateMerge could not obtain a new TPE candidate even though many legal hyperparameter configurations had never been evaluated.

The failure was reproduced and isolated rather than bypassed with random fallback behavior.

The TPE implementation was then extended to model parameter semantics explicitly.

Continuous dimensions retain the existing KDE-based good/bad density model.

Categorical dimensions use smoothed discrete probability masses over the actual legal choices.

Integer dimensions use discrete-aware handling rather than unconditional continuous decoding.

The candidate-ranking principle remains the TPE density ratio between good and bad observations.

The typed implementation successfully completed the previously failing 55-evaluation Logistic Regression/HIGGS experiment without proposal exhaustion.

This became an important result of the Fall work: discrete hyperparameter semantics must be represented explicitly if a lightweight TPE-style surrogate is to behave competently on realistic HPO spaces.

---

# 4. Final Fall Experiment Matrix

The primary Fall comparison is a fixed-budget evaluation of GP+RF and GP+TPE across the shared workload suite.

| Workload | GP+RF | GP+TPE Seed 42 | GP+TPE Seed 1000 | Fall status |
|---|---|---|---|---|
| Branin | completed | completed | completed | complete |
| Hartmann6 | completed | completed | completed | complete |
| Rastrigin | completed | completed | completed | complete |
| Logistic Regression / HIGGS | completed | completed | completed or final verification pending | near complete |
| Random Forest / HIGGS | completed | completed | completed | complete |
| XGBoost / HIGGS | completed | completed | completed | complete |
| DistilBERT / IMDB | completed | pending/currently launching | pending decision | compute-dependent |

The GP+RF 55-evaluation workload suite has already been produced and stored with candidates, metadata, round metrics, and plots.

The GP+TPE mathematical and classical-ML experiments now use the typed TPE implementation.

The remaining Fall compute work should be limited to closing gaps in this existing matrix rather than introducing new experiment families.

---

# 5. Analyses Completed or in Finalization

For completed runs, analysis includes:

- candidate objective value by optimization round;
- candidate objective value by cumulative evaluations;
- global-best trajectory;
- best objective versus evaluation count;
- best objective versus elapsed wall-clock time;
- number of evaluated candidates by surrogate;
- number of global-best improvements attributable to each surrogate;
- surrogate fitting time by round;
- surrogate proposal time by round; and
- surrogate-only optimization overhead by round, excluding objective-evaluation time.

The final Fall synthesis should additionally aggregate:

- final best objective;
- source of the final best candidate;
- best candidate generated by each surrogate;
- total global-best improvements by source;
- early-round versus late-round contributions;
- duplicate/collision behavior where recoverable from logs;
- total GP fit/proposal overhead;
- total partner-surrogate fit/proposal overhead; and
- behavior across the two experiment seeds.

These measurements will form the summary table used in the semester report and Spring planning.

---

# 6. Questions the Fall Results Are Intended to Answer

The Fall experiments are not intended merely to identify which pair obtains the highest final objective value.

They are intended to establish whether heterogeneous surrogates exhibit meaningfully different and potentially complementary behavior.

The main questions are:

Do both members of a pair contribute useful candidates, or does one surrogate effectively dominate?

Does contribution change over the course of optimization?

Are there workloads where a cheaper surrogate supplies useful improvements despite lower modeling cost?

Are contribution patterns stable across seeds, or strongly initialization-dependent?

Do GP+RF and GP+TPE exhibit different trade-offs between optimization quality and surrogate overhead?

Do heterogeneous pairs appear promising enough to justify replacing fixed allocation with an adaptive allocation policy?

The current evidence should be interpreted as the screening and behavioral characterization required before designing that adaptive policy.

---

# 7. Work Remaining Before Adaptive Allocation

Several experiments originally scheduled for later Fall sprints remain scientifically important.

The highest-priority missing experiment is a matched comparison between each heterogeneous pair and its component surrogates running alone.

For GP+TPE this means:

GP+TPE versus GP-only versus TPE-only.

For GP+RF this means:

GP+RF versus GP-only versus RF-only.

These experiments should use identical warm starts, evaluation budgets, objective definitions, and seeds.

This is necessary to determine whether the paired system produces a genuine benefit beyond simply including the strongest individual surrogate.

Additional evidence should then examine robustness across more seeds and systems behavior under changing batch sizes and worker counts.

These experiments should precede the design of an adaptive allocation mechanism.

---

# 8. Possible J-Term Continuation

If project work during J-term is feasible, the goal would be to finish the evidence-building experiments that were not completed during Fall so that Spring can begin directly with the adaptive research question.

The proposed J-term focus is:

matched single-surrogate ablations;

pair-versus-single comparisons;

additional seeds on a smaller representative benchmark subset;

early-versus-late contribution analysis;

candidate collision and diversity analysis;

worker-count scaling;

batch-size experiments; and

a short synthesis identifying which cost and contribution signals are promising inputs to an adaptive allocation policy.

The key J-term question would be:

**Is there sufficient evidence that heterogeneous surrogate models provide complementary value, and which measurable signals best predict when each surrogate is worth using?**

If this work can be completed before the Spring semester, Spring research can focus on the adaptive method itself rather than completing Fall screening experiments.

---

# 9. Spring 2027 Research Direction

The proposed Spring research question is:

**Given multiple surrogate models with different computational costs and different patterns of useful candidate generation, can an optimizer dynamically allocate candidate or computational budget to improve optimization quality per unit cost compared with a fixed 50/50 allocation?**

The current fixed pair framework provides the control condition.

A first adaptive policy should remain deliberately simple.

Rather than permanently assigning one candidate to each surrogate, the optimizer could maintain recent signals such as:

recent global-best improvement rate;

candidate quality;

proposal duplication or collision rate;

candidate diversity;

surrogate fit time;

surrogate proposal time; and

marginal objective improvement relative to optimization overhead.

These signals could be used to shift candidate allocation toward the surrogate that currently provides more useful optimization progress for its modeling cost.

Only after establishing a strong simple adaptive baseline should more complex learned, contextual-bandit, or portfolio-style allocation policies be considered.

---

# 10. First Sprint When Work Resumes

The first continuation sprint should not introduce new architecture.

Its purpose should be to establish the evidence needed before adaptive allocation.

The sprint question is:

**Does pairing heterogeneous surrogates provide measurable value over running those surrogates independently under the same evaluation budget?**

The sprint should produce matched GP-only, RF-only, and TPE-only experiments on a selected representative workload subset using the same warm starts and 55-evaluation budget as the paired experiments.

The resulting comparison should report optimization quality, time-to-quality, source behavior, surrogate overhead, and variation across seeds.

The sprint decision gate is:

If heterogeneous pairs show complementary behavior beyond the best individual surrogate, proceed to adaptive allocation.

If one surrogate consistently dominates, revise the motivation for adaptive allocation before adding additional scheduler complexity.

---

# 11. Reproducibility Snapshot

The canonical long-run protocol is:

```bash
python experiments/run_experiment.py \
  --benchmark <benchmark> \
  --pair <pair> \
  --seed <seed> \
  --n-initial 5 \
  --n-rounds 25 \
  --batch-size 2 \
  --workers 1 \
  --output-dir <results-directory>
```

For runs where intermediate checkpointing is desired:

```bash
python experiments/run_experiment_checkpointed.py \
  --benchmark <benchmark> \
  --pair <pair> \
  --seed <seed> \
  --n-initial 5 \
  --n-rounds 25 \
  --batch-size 2 \
  --workers 1 \
  --output-dir <results-directory>
```

For the HIGGS workloads:

```bash
HIGGS_DIR=<path-to-HIGGS-dataset>

python experiments/run_experiment_checkpointed.py \
  --benchmark logistic_regression_expanded \
  --pair gp_tpe \
  --seed 42 \
  --dataset higgs \
  --data-dir "$HIGGS_DIR" \
  --n-initial 5 \
  --n-rounds 25 \
  --batch-size 2 \
  --workers 1 \
  --output-dir results
```

Equivalent commands use:

```text
random_forest_expanded
xgboost_expanded
```

for the other HIGGS workloads.

Analysis plots excluding objective-evaluation time from the surrogate-overhead breakdown can be generated with:

```bash
python analysis/plot_run_no_eval.py --run-dir <run-directory>
```

Global-best candidate behavior can be generated with:

```bash
python analysis/plot_run_with_global_best.py --run-dir <run-directory>
```

Before freezing an experiment release:

```bash
python -m pytest -q
git status
git log -1 --oneline
```

Each final result directory should retain:

```text
candidates.csv
metadata.json
round_metrics.json
plots/
```

The metadata commit hash should be preserved so every experiment can be connected to the exact code that produced it.

---

# 12. Repository Handoff

The semester-end repository should have one clearly documented canonical implementation.

At the Fall checkpoint, GP+RF result artifacts are present on `main`, while the typed TPE implementation and newer analysis/baseline work were developed on `feature/typed-tpe`.

Before beginning new Spring architecture work, these histories should be reconciled or the continuation document should explicitly identify which branch and commit should be treated as the starting point.

The README should document:

the current surrogate implementations;

the typed parameter-space representation;

the seven-workload benchmark suite;

the 55-evaluation protocol;

HIGGS and IMDB setup;

checkpointed experiments;

analysis commands;

the location of final Fall result artifacts; and

the intended Spring continuation path.

---

# 13. Semester Checkpoint

Fall 2026 established the infrastructure required to study heterogeneous surrogate behavior rather than assuming an adaptive strategy in advance.

The semester produced a surrogate-agnostic optimization framework, expanded workload coverage, long-run pair experiments, attribution and timing analysis, a second heterogeneous surrogate family, and a typed TPE correction required for realistic discrete HPO spaces.

The next phase is not simply to add more surrogate pairs.

The next phase is to determine whether heterogeneous surrogate behavior is sufficiently complementary to justify adaptive, cost-aware allocation and, if so, which observable signals should drive that decision.
