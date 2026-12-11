#!/usr/bin/env python3
"""Scans results/external_baselines/{framework}/{benchmark}_seed{seed}/ and
writes results/comparisons/external_baseline_summary.csv, one row per run.

No cherry-picked "time/evaluations to reach a common target objective"
column -- that needs a non-cherry-picked, well-justified common target
defined later, not invented here.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_optimizer_comparison import Run  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINES_ROOT = REPO_ROOT / "results" / "external_baselines"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "comparisons" / "external_baseline_summary.csv"

SUMMARY_FIELDNAMES = [
    "benchmark",
    "seed",
    "method",
    "total_evaluations",
    "final_best_y",
    "eval_index_first_best",
    "elapsed_s_to_final_best",
    "total_elapsed_s",
]


def summarize_run(run_dir: Path) -> dict:
    run = Run(label=run_dir.name, path=run_dir)
    metadata = run.metadata

    final_best_y = float(run.best_y[-1])
    # First eval_index at which best_y reached its own final value (ties
    # broken by earliest occurrence).
    first_best_idx = int(np.argmax(run.best_y >= final_best_y - 1e-12)) if len(run.best_y) else 0

    return {
        "benchmark": metadata.get("benchmark", "unknown"),
        "seed": metadata.get("seed", "unknown"),
        "method": metadata.get("framework", run_dir.parent.name),
        "total_evaluations": metadata.get("total_evaluations", len(run.best_y)),
        "final_best_y": final_best_y,
        "eval_index_first_best": int(run.evaluations[first_best_idx]),
        "elapsed_s_to_final_best": (
            float(run.elapsed_s[first_best_idx]) if run.has_elapsed else None
        ),
        "total_elapsed_s": float(run.elapsed_s[-1]) if run.has_elapsed else None,
    }


def generate_summary(baselines_root: Path, output_path: Path) -> list[dict]:
    rows = []
    if baselines_root.exists():
        for framework_dir in sorted(baselines_root.iterdir()):
            if not framework_dir.is_dir():
                continue
            for run_dir in sorted(framework_dir.iterdir()):
                if (run_dir / "candidates.csv").exists():
                    rows.append(summarize_run(run_dir))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate results/comparisons/external_baseline_summary.csv "
        "from every run under results/external_baselines/."
    )
    parser.add_argument("--baselines-root", type=Path, default=DEFAULT_BASELINES_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    rows = generate_summary(args.baselines_root, args.output)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
