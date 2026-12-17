#!/usr/bin/env python3

import json
from pathlib import Path
import pandas as pd


def summarize_run(run_dir: Path):
    candidates_path = run_dir / "candidates.csv"
    metrics_path = run_dir / "round_metrics.json"
    metadata_path = run_dir / "metadata.json"

    if not (candidates_path.exists() and metrics_path.exists() and metadata_path.exists()):
        return None

    df = pd.read_csv(candidates_path)

    with open(metadata_path) as f:
        metadata = json.load(f)

    with open(metrics_path) as f:
        metrics = json.load(f)

    if len(df) == 0:
        return None

    # Basic identifiers
    benchmark = metadata.get("benchmark", run_dir.name)
    seed = metadata.get("seed")
    pair = metadata.get("surrogate_pair", "unknown")

    # Best overall
    best_idx = df["y"].idxmax()
    best_row = df.loc[best_idx]

    # Surrogate names
    sources = [
        s for s in sorted(df["surrogate_source"].dropna().unique())
        if s != "random"
    ]

    # Per-surrogate stats
    source_stats = {}
    for source in sources:
        s = df[df["surrogate_source"] == source]

        source_stats[source] = {
            "best": s["y"].max() if len(s) else None,
            "evaluated": len(s),
            "improvements": int(
                s["improved_global_best"].astype(str).str.lower().eq("true").sum()
            ),
        }

    # Early vs late:
    # rounds 1-12 = early, rounds 13-25 = late
    post_warm = df[df["round_id"] > 0].copy()

    early = post_warm[post_warm["round_id"] <= 12]
    late = post_warm[post_warm["round_id"] >= 13]

    early_improvements = {}
    late_improvements = {}

    for source in sources:
        early_improvements[source] = int(
            early[
                (early["surrogate_source"] == source)
                & early["improved_global_best"].astype(str).str.lower().eq("true")
            ].shape[0]
        )

        late_improvements[source] = int(
            late[
                (late["surrogate_source"] == source)
                & late["improved_global_best"].astype(str).str.lower().eq("true")
            ].shape[0]
        )

    # Surrogate overhead from round_metrics
    rounds = metrics.get("rounds", [])

    name_a = metadata.get("surrogate_a_name")
    name_b = metadata.get("surrogate_b_name")

    overhead = {}

    if rounds:
        overhead[name_a] = {
            "fit": sum(r.get("surrogate_a_fit_time", 0.0) for r in rounds),
            "proposal": sum(r.get("surrogate_a_proposal_time", 0.0) for r in rounds),
        }

        overhead[name_b] = {
            "fit": sum(r.get("surrogate_b_fit_time", 0.0) for r in rounds),
            "proposal": sum(r.get("surrogate_b_proposal_time", 0.0) for r in rounds),
        }

    row = {
        "benchmark": benchmark,
        "seed": seed,
        "pair": pair,
        "evaluations": len(df),
        "final_best_y": df["y"].max(),
        "final_best_source": best_row["surrogate_source"],
        "run_dir": str(run_dir),
    }

    for source in sources:
        row[f"{source}_best_y"] = source_stats[source]["best"]
        row[f"{source}_evaluated"] = source_stats[source]["evaluated"]
        row[f"{source}_global_best_improvements"] = source_stats[source]["improvements"]
        row[f"{source}_early_improvements"] = early_improvements[source]
        row[f"{source}_late_improvements"] = late_improvements[source]

        if source in overhead:
            row[f"{source}_fit_time_s"] = overhead[source]["fit"]
            row[f"{source}_proposal_time_s"] = overhead[source]["proposal"]
            row[f"{source}_optimizer_overhead_s"] = (
                overhead[source]["fit"] + overhead[source]["proposal"]
            )

    return row


roots = [
    Path("results"),
    Path("results/typed_tpe_higgs_seed42_b094a56"),
    Path("results/typed_tpe_ml_55eval"),
]

seen = set()
rows = []

for root in roots:
    if not root.exists():
        continue

    for candidates_path in root.rglob("candidates.csv"):
        run_dir = candidates_path.parent.resolve()

        if run_dir in seen:
            continue

        seen.add(run_dir)

        name = run_dir.name

        if (
            "gaussian_process_random_forest" not in name
            and "gaussian_process_tpe" not in name
        ):
            continue

        result = summarize_run(run_dir)

        if result is not None:
            rows.append(result)

if not rows:
    raise SystemExit("No GP+RF or GP+TPE runs found.")

out = pd.DataFrame(rows)

sort_cols = [c for c in ["benchmark", "seed", "pair"] if c in out.columns]
out = out.sort_values(sort_cols)

output_path = Path("results/fall_2026_pair_summary.csv")
out.to_csv(output_path, index=False)

print()
print("=" * 120)
print("FALL 2026 GP+RF / GP+TPE SUMMARY")
print("=" * 120)
print(out.to_string(index=False))
print()
print(f"Wrote: {output_path}")
