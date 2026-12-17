#!/usr/bin/env python3

from pathlib import Path
import json
import pandas as pd


def load_run(run_dir: Path):
    candidates_path = run_dir / "candidates.csv"
    metadata_path = run_dir / "metadata.json"
    metrics_path = run_dir / "round_metrics.json"

    if not candidates_path.exists() or not metadata_path.exists():
        return None

    df = pd.read_csv(candidates_path)

    # Canonical long runs only
    if len(df) != 55:
        return None

    with open(metadata_path) as f:
        meta = json.load(f)

    pair = meta.get("surrogate_pair")
    if pair not in {"gp_rf", "gp_tpe"}:
        return None

    metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)

    best_row = df.loc[df["y"].idxmax()]

    row = {
        "benchmark": meta.get("benchmark"),
        "seed": meta.get("seed"),
        "pair": pair,
        "evaluations": len(df),
        "best_y": float(df["y"].max()),
        "best_source": best_row["surrogate_source"],
        "run_dir": str(run_dir),
    }

    # Per-source behavior
    for source in sorted(df["surrogate_source"].dropna().unique()):
        if source == "random":
            continue

        s = df[df["surrogate_source"] == source]

        row[f"{source}_best_y"] = float(s["y"].max()) if len(s) else None

        improved = s["improved_global_best"].astype(str).str.lower().eq("true")

        row[f"{source}_improvements"] = int(improved.sum())

        early = s[s["round_id"].between(1, 12)]
        late = s[s["round_id"] >= 13]

        row[f"{source}_early_improvements"] = int(
            early["improved_global_best"]
            .astype(str)
            .str.lower()
            .eq("true")
            .sum()
        )

        row[f"{source}_late_improvements"] = int(
            late["improved_global_best"]
            .astype(str)
            .str.lower()
            .eq("true")
            .sum()
        )

    # Surrogate optimizer overhead
    rounds = metrics.get("rounds", [])

    if rounds:
        a = meta.get("surrogate_a_name")
        b = meta.get("surrogate_b_name")

        a_fit = sum(r.get("surrogate_a_fit_time", 0.0) for r in rounds)
        a_prop = sum(r.get("surrogate_a_proposal_time", 0.0) for r in rounds)
        b_fit = sum(r.get("surrogate_b_fit_time", 0.0) for r in rounds)
        b_prop = sum(r.get("surrogate_b_proposal_time", 0.0) for r in rounds)

        row[f"{a}_fit_time_s"] = a_fit
        row[f"{a}_proposal_time_s"] = a_prop
        row[f"{a}_overhead_s"] = a_fit + a_prop

        row[f"{b}_fit_time_s"] = b_fit
        row[f"{b}_proposal_time_s"] = b_prop
        row[f"{b}_overhead_s"] = b_fit + b_prop

    return row


rows = []
seen = set()

for root in [Path("results"), Path("tests")]:
    if not root.exists():
        continue

    for p in root.rglob("candidates.csv"):
        run_dir = p.parent.resolve()

        if run_dir in seen:
            continue

        seen.add(run_dir)

        try:
            row = load_run(run_dir)
        except Exception as e:
            print(f"Skipping {run_dir}: {e}")
            continue

        if row:
            rows.append(row)

df = pd.DataFrame(rows)

if df.empty:
    raise SystemExit("No canonical 55-eval GP+RF / GP+TPE runs found.")

df = df.sort_values(["benchmark", "seed", "pair"])

out_path = Path("results/fall_2026_canonical_summary.csv")
df.to_csv(out_path, index=False)

compact = df[
    [
        "benchmark",
        "seed",
        "pair",
        "best_y",
        "best_source",
    ]
]

print("\n===== CANONICAL FALL 2026 SUMMARY =====\n")
print(compact.to_string(index=False))

print("\n===== RUN COUNTS =====\n")
print(df.groupby("pair").size().to_string())

print(f"\nWrote full summary to: {out_path}")
