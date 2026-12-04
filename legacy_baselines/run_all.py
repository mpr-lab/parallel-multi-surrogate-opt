#!/usr/bin/env python3
"""Runs every legacy baseline reproduction in this directory and writes a
single summary CSV comparing final objective / runtime / evaluation budget
across all of them. Does not aggregate against the current GP+TPE repo's
own results (those live in a different repo) -- this is the historical
side of the comparison only.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_OUTPUT_DIR, write_candidates_csv  # noqa: E402
from botorch_branin_hartmann6 import run_botorch_baseline  # noqa: E402
from botorch_rastrigin_qei import run_rastrigin_qei_baseline  # noqa: E402
from botorch_rastrigin_simple_reconstruction import run_rastrigin_reconstruction  # noqa: E402
from raytune_botorch import run_raytune_botorch_baseline  # noqa: E402


def main() -> None:
    output_dir = DEFAULT_OUTPUT_DIR
    summary_rows = []

    def _add_row(metadata: dict) -> None:
        summary_rows.append(
            {
                "run_name": metadata["run_name"],
                "method": metadata["method"],
                "variant": metadata["variant"],
                "benchmark": metadata["benchmark"],
                "seed": metadata.get("seed"),
                "n_initial": metadata.get("n_initial"),
                "n_iter": metadata.get("n_iter"),
                "total_evaluations": metadata.get("total_evaluations"),
                "best_y": metadata.get("best_y"),
                "total_wall_time_s": metadata.get("total_wall_time"),
                "known_historical_bug": metadata.get("known_historical_bug"),
            }
        )

    t_all = time.perf_counter()

    print("=== BoTorch: Branin / Hartmann6 (historical + corrected) ===")
    for benchmark in ("branin", "hartmann6"):
        for variant in ("historical", "corrected"):
            print(f"  running botorch {benchmark} {variant}...")
            _, _, metadata = run_botorch_baseline(benchmark, variant, output_dir)
            _add_row(metadata)

    print("=== BoTorch: Rastrigin (qEI/Sobol, historical only -- no direction bug) ===")
    _, _, metadata = run_rastrigin_qei_baseline(output_dir)
    _add_row(metadata)

    print("=== BoTorch: Rastrigin (best-effort reconstruction, 'simple' artifact) ===")
    _, _, metadata = run_rastrigin_reconstruction(output_dir)
    _add_row(metadata)

    print("=== Ray Tune + BoTorch: all 3 benchmarks x 2 configs x 2 variants ===")
    for benchmark in ("branin", "hartmann6", "rastrigin"):
        for config in ("quick", "full"):
            for variant in ("historical", "corrected"):
                print(f"  running raytune_botorch {benchmark} {config} {variant}...")
                _, _, metadata = run_raytune_botorch_baseline(benchmark, config, variant, output_dir)
                _add_row(metadata)

    write_candidates_csv(summary_rows, output_dir / "summary.csv")

    print(f"\nAll runs complete in {time.perf_counter() - t_all:.1f}s.")
    print(f"Per-run outputs: {output_dir}/<run_name>/{{candidates.csv, metadata.json}}")
    print(f"Combined summary: {output_dir}/summary.csv")


if __name__ == "__main__":
    main()
