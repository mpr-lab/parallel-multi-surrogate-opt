"""Shared objective functions and small helpers for legacy_baselines/.

The old hpc-bayes-opt repo has no installable package -- every historical
experiment lives inside a standalone Jupyter notebook. The benchmark
formulas below are therefore REIMPLEMENTED here, not imported, with each
constant copied verbatim from its source notebook (cited per function).
`make_objective(raw_fn, negate=...)` is the single place that decides
MAXIMIZE-vs-MINIMIZE direction, so a "historical" (buggy) and "corrected"
(fixed) script variant differ by exactly that one flag and nothing else --
not by two independently maintained copies of the math that could drift
apart.

Evidence trail (see legacy_baselines/README.md for the full audit this is
built from):
  - botorch_branin.ipynb, hartman.ipynb: BoTorch GP + LogExpectedImprovement,
    historically NOT negated (optimizes the wrong direction).
  - Untitled1.ipynb (the real Ray Tune + BoTorch driver): same BoTorch loop,
    correctly negated, but with NO seed control for the BO initial points.
  - Rastrigin.ipynb: a different BoTorch implementation entirely (qEI +
    Sobol + Standardize), 2-D, seed=123, already correctly negated.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Callable

import torch

LEGACY_BASELINES_ROOT = Path(__file__).resolve().parent
REPO_ROOT = LEGACY_BASELINES_ROOT.parent
DEFAULT_OUTPUT_DIR = LEGACY_BASELINES_ROOT / "results"


# =============================================================================
# Benchmark formulas -- native MINIMIZE form, matching the historical
# notebooks' own constants exactly.
# =============================================================================


def branin_raw(x: torch.Tensor) -> torch.Tensor:
    """Standard Branin-Hoo, native MINIMIZE form (global minima ~0.397887).
    Matches notebooks/botorch/Synthetic math functions/botorch_branin.ipynb
    cell ce6e5215 exactly. x: (..., 2), TRUE [-5, 10] x [0, 15] scale (not
    unit cube -- the historical notebook rescales from a unit-cube GP into
    this scale before evaluating; see rescale_unit_to_true below)."""
    x1, x2 = x[..., 0], x[..., 1]
    a = 1.0
    b = 5.1 / (4 * math.pi**2)
    c = 5.0 / math.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8 * math.pi)
    return a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * torch.cos(x1) + s


BRANIN_TRUE_BOUNDS = [(-5.0, 10.0), (0.0, 15.0)]
BRANIN_MODEL_BOUNDS = [(0.0, 1.0), (0.0, 1.0)]  # historical notebook fits the GP here


def rescale_unit_to_true(x_unit: torch.Tensor, true_bounds: list[tuple[float, float]]) -> torch.Tensor:
    """x * (high - low) + low, per-dimension. Matches botorch_branin.ipynb's
    own `candidate * torch.tensor([15.0, 15.0]) + torch.tensor([-5.0, 0.0])`
    affine rescale exactly (generalized to any bounds)."""
    low = torch.tensor([b[0] for b in true_bounds], dtype=x_unit.dtype)
    high = torch.tensor([b[1] for b in true_bounds], dtype=x_unit.dtype)
    return x_unit * (high - low) + low


def hartmann6_raw(x: torch.Tensor) -> torch.Tensor:
    """Standard Hartmann-6, native MINIMIZE form (global min ~ -3.32237).
    Matches notebooks/botorch/Synthetic math functions/hartman.ipynb cell
    3b7ace79 (identical constants to BoTorch's own Hartmann(dim=6) test
    function). x: (..., 6), domain is natively [0, 1]^6 -- no rescaling
    needed (unlike Branin)."""
    dtype = x.dtype
    alpha = torch.tensor([1.0, 1.2, 3.0, 3.2], dtype=dtype)
    A = torch.tensor(
        [
            [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
            [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
            [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
            [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
        ],
        dtype=dtype,
    )
    P = 1e-4 * torch.tensor(
        [
            [1312.0, 1696.0, 5569.0, 124.0, 8283.0, 5886.0],
            [2329.0, 4135.0, 8307.0, 3736.0, 1004.0, 9991.0],
            [2348.0, 1451.0, 3522.0, 2883.0, 3047.0, 6650.0],
            [4047.0, 8828.0, 8732.0, 5743.0, 1091.0, 381.0],
        ],
        dtype=dtype,
    )
    diff = x.unsqueeze(-2) - P  # (..., 4, 6)
    inner = (A * diff**2).sum(dim=-1)  # (..., 4)
    return -(alpha * torch.exp(-inner)).sum(dim=-1)


HARTMANN6_TRUE_BOUNDS = [(0.0, 1.0)] * 6
HARTMANN6_MODEL_BOUNDS = HARTMANN6_TRUE_BOUNDS  # identical -- no rescale needed


def rastrigin_raw(x: torch.Tensor, A: float = 10.0) -> torch.Tensor:
    """Standard Rastrigin, native MINIMIZE form (global min = 0 at x = 0).
    Dimension-agnostic. Matches both Rastrigin.ipynb's qEI version (dim=2,
    cell cell-2) and deephyper_rastigan.ipynb's version (dim=10) -- same
    formula at any dimensionality."""
    d = x.shape[-1]
    return A * d + (x**2 - A * torch.cos(2 * math.pi * x)).sum(dim=-1)


def make_objective(raw_fn: Callable[[torch.Tensor], torch.Tensor], negate: bool):
    """The ONE place direction is decided.

    negate=True  (CORRECTED): y = -raw_fn(x). The true benchmark optimum is
        then the MAXIMUM of y, matching BoTorch's maximize convention.
    negate=False (HISTORICAL, preserves the original bug where it existed):
        y = raw_fn(x). train_y.max() then silently maximizes the wrong
        direction for Branin/Hartmann6's plain-BoTorch notebooks.
    """
    if negate:
        return lambda x: -raw_fn(x)
    return lambda x: raw_fn(x)


# =============================================================================
# I/O helpers
# =============================================================================


def git_commit_hash(repo_root: Path = REPO_ROOT) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def write_candidates_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("")
        return
    fieldnames = list(records[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def try_read_rss_mb() -> float | None:
    """Best-effort process RSS in MB, matching the memory_mb field the
    original Untitled1.ipynb driver recorded via psutil. Returns None
    (never raises) if psutil is not installed -- this field is a nice-to-
    have, not load-bearing for the final-objective / time-to-solution
    comparison this task is actually about."""
    try:
        import os

        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / 1024**2
    except Exception:
        return None
