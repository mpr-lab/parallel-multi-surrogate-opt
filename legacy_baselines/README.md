# legacy_baselines

Standalone reproductions of the historical BoTorch and Ray Tune+BoTorch
optimization experiments from this repo's notebooks, for comparison against
the current `parallel-multi-surrogate-opt` repo's GP+TPE experiments. Built
from a full audit of `notebooks/`, `poster vis/`, and `results/` (see commit
history / project notes for the full audit trail). Nothing outside this
directory was modified to build it.

## Scope

Per-task scope: **BoTorch and Ray Tune+BoTorch only**. The old "Optuna"
experiment (which wraps BoTorch internally -- TPE is never actually invoked)
and "DeepHyper" experiment (uniform random sampling, not a real search
algorithm) are not reproduced here; they're documented in the audit as
secondary/not-worth-recreating. See the per-script docstrings for exact
source-notebook citations.

## Historical vs. corrected

Every script that reproduces a historical bug separates two variants:

- **`--variant historical`**: byte-for-byte the original protocol, bugs
  included. Never silently fixed.
- **`--variant corrected`**: the identical protocol with ONLY the specific
  known bug fixed (wrong optimization direction, or a missing seed) --
  nothing else changes. Never call a corrected run "the original baseline."

| Script | Benchmark(s) | Bug reproduced in `historical` | Fixed in `corrected` |
|---|---|---|---|
| `botorch_branin_hartmann6.py` | branin, hartmann6 | Optimizes the raw (un-negated) benchmark -- wrong direction | Negates the objective; nothing else changes |
| `raytune_botorch.py` | branin, hartmann6, rastrigin | No seed for BO initial points (not reproducible run-to-run) | Adds `torch.manual_seed(42)`; nothing else changes |
| `botorch_rastrigin_qei.py` | rastrigin | None (already correctly negated in the original) | N/A -- one variant only |
| `botorch_rastrigin_simple_reconstruction.py` | rastrigin | N/A -- **best-effort reconstruction, not a verified historical reproduction** (source notebook is missing from the repo; every parameter except the seed is inferred). See the module docstring before citing this run anywhere. | N/A |

## Protocols reproduced

| Method | Benchmark | Init | Iters | Total evals | Historical seed | Source |
|---|---|---:|---:|---:|---|---|
| BoTorch (analytic LogEI) | branin | 5 | 10 | 15 | 42 | `botorch_branin.ipynb` |
| BoTorch (analytic LogEI) | hartmann6 | 5 | 15 | 20 | 42 (hardcoded) | `hartman.ipynb` |
| BoTorch (qEI + Sobol) | rastrigin | 20 | 30 | 50 | 123 | `Rastrigin.ipynb` (2-D -- not dimension-matched to anything else) |
| BoTorch (reconstruction) | rastrigin | 5 | 15 | 20 | 42 (inferred) | **unverified**, see script docstring |
| Ray Tune+BoTorch, quick | branin/hartmann6/rastrigin | 3 | 5 | 8 | none (historical) | `Untitled1.ipynb`, `TEST_MODE=True` |
| Ray Tune+BoTorch, full | branin/hartmann6/rastrigin | 5 | 40 | 45 | none (historical) | `Untitled1.ipynb`, `TEST_MODE=False` |

Ray Tune itself is not invoked (no live cluster) -- see `raytune_botorch.py`'s
module docstring for why this is a faithful reproduction of the original's
own reported timing, not a shortcut around it.

## Usage

```
pip install -r legacy_baselines/requirements.txt

# individual runs
python legacy_baselines/botorch_branin_hartmann6.py --benchmark branin --variant historical
python legacy_baselines/botorch_branin_hartmann6.py --benchmark branin --variant corrected
python legacy_baselines/raytune_botorch.py --benchmark hartmann6 --config full --variant corrected
python legacy_baselines/botorch_rastrigin_qei.py
python legacy_baselines/botorch_rastrigin_simple_reconstruction.py

# everything at once + combined summary.csv
python legacy_baselines/run_all.py
```

Each run writes `legacy_baselines/results/<run_name>/candidates.csv` (full
candidate history, including per-iteration timing) and `metadata.json`
(exact protocol: seed, init/iter counts, acquisition settings, known bugs,
best_y, total wall time). `run_all.py` additionally writes
`legacy_baselines/results/summary.csv`, one row per run, for direct
comparison against the current GP+TPE repo's own run summaries.

`results/` is local output, not committed (see `.gitignore`).
