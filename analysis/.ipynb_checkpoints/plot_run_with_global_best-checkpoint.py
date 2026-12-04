
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_data import load_candidates, load_metadata


def plot_objective_by_round_with_global_best(
    candidates: list[dict],
    metadata: dict,
    out_path: Path,
) -> None:
    """
    Plot each surrogate's actual candidate objective value by optimization round,
    with the running global-best value overlaid.

    This directly shows:
      - what GP proposed,
      - what TPE proposed,
      - the random warm-start values,
      - and whether any candidate actually moved the global best.
    """
    if not candidates:
        raise ValueError("no candidates to plot")

    sources = sorted({c["surrogate_source"] for c in candidates})

    fig, ax = plt.subplots(figsize=(9, 5))

    # ------------------------------------------------------------
    # Plot actual candidate objective values by source.
    # ------------------------------------------------------------
    for source in sources:
        rows = [
            c for c in candidates
            if c["surrogate_source"] == source
        ]

        if not rows:
            continue

        rounds = np.array([c["round_id"] for c in rows])
        values = np.array([c["y"] for c in rows])

        ax.scatter(
            rounds,
            values,
            label=source,
            s=45,
            zorder=3,
        )

        # Connect the optimizer-generated candidates so we can follow
        # each surrogate's trajectory across rounds.
        #
        # Do not connect the random warm-start points because all five
        # belong to round 0.
        if source != "random" and len(rows) > 1:
            order = np.argsort(rounds)

            ax.plot(
                rounds[order],
                values[order],
                alpha=0.6,
                linewidth=1.5,
                zorder=2,
            )

    # ------------------------------------------------------------
    # Compute running global best BY ROUND.
    #
    # For round r:
    #   best = maximum y from every candidate evaluated through r.
    #
    # This includes the five random warm-start evaluations at round 0.
    # ------------------------------------------------------------
    unique_rounds = sorted({
        int(c["round_id"])
        for c in candidates
    })

    best_by_round = []

    current_best = -np.inf

    for round_id in unique_rounds:
        round_candidates = [
            c for c in candidates
            if int(c["round_id"]) == round_id
        ]

        for candidate in round_candidates:
            current_best = max(
                current_best,
                float(candidate["y"]),
            )

        best_by_round.append(current_best)

    # Overlay global-best line.
    ax.step(
        unique_rounds,
        best_by_round,
        where="post",
        linewidth=2.5,
        linestyle="--",
        label="global best so far",
        zorder=4,
    )

    ax.scatter(
        unique_rounds,
        best_by_round,
        s=25,
        zorder=5,
    )

    ax.set_xlabel("Optimization round")
    ax.set_ylabel("Objective value (higher is better)")
    ax.set_title(
        f"{metadata['run_name']}\n"
        "Candidate objective values + global best by round"
    )

    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_objective_vs_evaluations_with_global_best(
    candidates: list[dict],
    metadata: dict,
    out_path: Path,
) -> None:
    """
    Plot every individual candidate in evaluation order and overlay the
    running global best.

    This version makes it easy to see exactly which evaluation established
    each new best.
    """
    if not candidates:
        raise ValueError("no candidates to plot")

    evaluations = np.arange(1, len(candidates) + 1)

    all_y = np.array(
        [float(c["y"]) for c in candidates]
    )

    best_so_far = np.maximum.accumulate(all_y)

    sources = sorted({
        c["surrogate_source"]
        for c in candidates
    })

    fig, ax = plt.subplots(figsize=(9, 5))

    # Plot individual candidate values.
    for source in sources:
        xs = []
        ys = []

        for i, candidate in enumerate(
            candidates,
            start=1,
        ):
            if candidate["surrogate_source"] == source:
                xs.append(i)
                ys.append(float(candidate["y"]))

        ax.scatter(
            xs,
            ys,
            label=source,
            s=40,
            zorder=3,
        )

        if source != "random" and len(xs) > 1:
            ax.plot(
                xs,
                ys,
                alpha=0.5,
                linewidth=1.2,
                zorder=2,
            )

    # Overlay running global best.
    ax.step(
        evaluations,
        best_so_far,
        where="post",
        linewidth=2.5,
        linestyle="--",
        label="global best so far",
        zorder=4,
    )

    ax.set_xlabel("Cumulative objective evaluation")
    ax.set_ylabel("Objective value (higher is better)")
    ax.set_title(
        f"{metadata['run_name']}\n"
        "Candidate objective values + global best"
    )

    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_overlay_plots(run_dir: Path) -> list[Path]:
    run_dir = Path(run_dir)

    candidates = load_candidates(run_dir)
    metadata = load_metadata(run_dir)

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = []

    round_path = (
        plots_dir
        / "actual_objective_by_round_with_global_best.png"
    )

    plot_objective_by_round_with_global_best(
        candidates,
        metadata,
        round_path,
    )

    outputs.append(round_path)

    eval_path = (
        plots_dir
        / "actual_objective_vs_evaluations_with_global_best.png"
    )

    plot_objective_vs_evaluations_with_global_best(
        candidates,
        metadata,
        eval_path,
    )

    outputs.append(eval_path)

    return outputs


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate candidate-objective plots with "
            "running global-best overlays."
        )
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    outputs = generate_overlay_plots(
        args.run_dir
    )

    print(
        f"wrote {len(outputs)} overlay plots "
        f"to {outputs[0].parent}"
    )

    for path in outputs:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
    