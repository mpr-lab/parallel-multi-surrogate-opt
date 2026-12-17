## Sprint 4 — Understanding the Selected Surrogate Pairs

The goal of this stage was to move beyond final objective values and examine how the individual surrogate models behaved inside each heterogeneous pair. In particular, we analyzed which surrogate generated global-best improvements, whether those improvements occurred early or late in optimization, and how much optimizer-side computational overhead each surrogate introduced.

The primary pairs studied were Gaussian Process + Random Forest (GP+RF) and Gaussian Process + TPE (GP+TPE). Long experiments used a shared 55-evaluation protocol consisting of five warm-start evaluations followed by 25 rounds with a batch size of two. Each surrogate received one evaluated candidate per round.

### Final objective comparison

For seed 42, GP+RF achieved a better final objective than GP+TPE on Branin, Hartmann6, Rastrigin, and XGBoost. GP+TPE achieved a slightly higher final value on Logistic Regression, while the two pairs tied on Random Forest hyperparameter optimization. A matched GP+TPE DistilBERT result is still pending.

These results suggest that GP+RF was the stronger pair by final objective value on several of the seed-42 workloads. However, final objective alone does not explain how the pairs behaved internally or whether both surrogate models contributed useful information.

### Surrogate contribution varies across workloads and seeds

The contribution analysis shows that surrogate usefulness is not consistent across all workloads.

For Rastrigin with seed 42, the Gaussian Process generated three global-best improvements in the GP+TPE pair while TPE generated one. The behavior changed substantially under seed 1000: the Gaussian Process generated no global-best improvements, while TPE generated two and produced the final best candidate.

This seed-dependent reversal is important because it suggests that a surrogate that appears relatively unimportant in one run may become the primary contributor under another initialization.

A similar pattern appears in the Random Forest hyperparameter-optimization workload. In the seed-42 GP+TPE run, TPE produced three global-best improvements compared with one from GP, and the final best configuration was proposed by TPE. Under seed 1000, both GP and TPE produced two improvements, but TPE again proposed the final best configuration.

This provides stronger evidence that TPE can contribute meaningfully on discrete hyperparameter spaces rather than simply acting as an inexpensive secondary model.

### Contribution can also change over the course of optimization

The early-versus-late analysis provides some evidence that the surrogate models are not always useful at the same stage of a run.

For seed-42 Rastrigin under GP+RF, GP generated two improvements during the early portion of optimization and two later improvements, while RF generated its single improvement during the later portion of the run.

Under GP+TPE, GP again contributed in both early and late optimization, while TPE's single improvement occurred later.

For Random Forest hyperparameter optimization, TPE contributed primarily during the early portion of both seed-42 and seed-1000 runs, although the seed-42 run also contained a later TPE improvement.

These patterns are not yet sufficient to define a general early-versus-late scheduling rule, but they suggest that surrogate utility can vary both across workloads and over optimization time.

### Optimizer overhead differs substantially across surrogate families

One of the clearest findings is the difference in surrogate-side computational cost.

Across several GP+TPE runs, TPE's total fit and proposal overhead was only a few hundredths of a second, while GP overhead ranged from approximately one second to more than fourteen seconds depending on the workload and seed.

For example, on Rastrigin seed 1000, GP incurred approximately 2.46 seconds of optimizer overhead and produced no global-best improvements. TPE incurred approximately 0.027 seconds of overhead, produced two global-best improvements, and generated the final best candidate.

On XGBoost seed 42, GP and TPE each produced two global-best improvements. GP required approximately 2.75 seconds of surrogate overhead, while TPE required approximately 0.022 seconds.

On XGBoost seed 1000, neither GP nor TPE improved upon the best warm-start candidate. Nevertheless, GP incurred approximately 14.34 seconds of surrogate overhead compared with approximately 0.026 seconds for TPE.

The GP+RF experiments show a different cost profile. RF is substantially more expensive than TPE and, on some workloads, has optimizer overhead comparable to or greater than GP. For example, on seed-42 Rastrigin, GP overhead was approximately 2.43 seconds while RF overhead was approximately 3.32 seconds.

This means that replacing one surrogate with another changes not only optimization behavior but also the systems cost of each optimization round.

### What Sprint 4 tells us

The results do not support a simple rule that one surrogate family is always better.

GP+RF produced stronger final seed-42 objective values on several workloads, but GP+TPE revealed substantial variation in which surrogate actually produced useful candidates. In some runs GP dominated; in others TPE produced the final best configuration; and in some cases neither surrogate improved on the initial random design.

At the same time, the computational costs of the surrogate models differ dramatically.

This produces a more interesting systems question than simply choosing the pair with the highest final score:

**When is the expected contribution of a surrogate large enough to justify the computational cost of using it?**

The current framework always uses a fixed allocation: each surrogate receives one candidate slot per round. The Sprint 4 results suggest that this fixed allocation may be inefficient because surrogate contribution depends on the workload, random seed, and stage of optimization, while surrogate costs can differ by orders of magnitude.

These observations motivate the longer-term direction of cost-aware adaptive multi-surrogate Bayesian optimization. Rather than assigning candidate budget equally in every round, an adaptive optimizer could use recent contribution and cost information to determine which surrogate is currently worth allocating computation to.

Before implementing that mechanism, the next experimental step is to determine whether the heterogeneous pairs provide value beyond simply running their component surrogate models independently under the same evaluation budget.

