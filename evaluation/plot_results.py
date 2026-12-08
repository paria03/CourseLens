"""Plot saved retrieval metrics from evaluation runner output directories."""

import argparse
import csv
import json
import math
from pathlib import Path


METHODS = {
    "keyword": "Keyword",
    "tfidf": "TF-IDF",
    "word_embeddings": "GloVe",
    "sentence_transformer": "MiniLM",
}
SPLITS = {"development": "Development", "heldout": "Held-out"}
WORDING = {"type:direct": "Direct", "type:paraphrased": "Paraphrased"}
BREAKDOWN_TITLES = {
    "overall": "Overall retrieval accuracy",
    "wording": "Retrieval accuracy by question wording",
    "lecture": "Retrieval accuracy by lecture",
}
LECTURES = {
    "03 - Language Models": "Lecture 3 · Language Models",
    "04 - Statistical Task Classification": "Lecture 4 · Statistical Task Classification",
}


def read_metrics(run_dir, split):
    """Read the runner's flat group dictionaries and check comparable counts."""
    metrics = {}
    group_counts = None
    for method in METHODS:
        path = run_dir / split / method / "metrics.json"
        try:
            with path.open(encoding="utf-8") as file:
                groups = json.load(file)
        except FileNotFoundError:
            continue
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}: {error}") from error

        if not isinstance(groups, dict) or "all" not in groups:
            raise ValueError(f"Expected the runner's 'all' group in {path}.")
        counts = {}
        for group, scores in groups.items():
            try:
                n = scores["n_questions"]
                top1 = scores["top1_hits"]
                top3 = scores["top3_hits"]
                valid = (
                    all(type(value) is int for value in (n, top1, top3))
                    and n > 0
                    and 0 <= top1 <= top3 <= n
                    and math.isclose(scores["top1_accuracy"], top1 / n)
                    and math.isclose(scores["top3_accuracy"], top3 / n)
                )
            except (KeyError, TypeError):
                valid = False
            if not valid:
                raise ValueError(f"Invalid counts or accuracy in {path} ({group}).")
            counts[group] = n

        if group_counts is not None and counts != group_counts:
            raise ValueError(f"Question groups or counts differ between methods in {path}.")
        group_counts = counts
        metrics[method] = groups

    if group_counts is None:
        raise ValueError(f"No method metrics found in {run_dir / split}.")
    return metrics, group_counts


def write_table(path, split, run_id, breakdowns, metrics):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "split", "run_id", "breakdown", "group", "method", "status",
            "n_questions", "top1_hits", "top3_hits", "top1_percent", "top3_percent",
        ])
        for breakdown, groups in breakdowns.items():
            for group, label in groups.items():
                for method in METHODS:
                    row = [split, run_id, breakdown, label, method]
                    if method not in metrics:
                        writer.writerow([*row, "no saved metrics", "", "", "", "", ""])
                        continue
                    scores = metrics[method][group]
                    writer.writerow([
                        *row, "available", scores["n_questions"], scores["top1_hits"],
                        scores["top3_hits"], f"{100 * scores['top1_accuracy']:.1f}",
                        f"{100 * scores['top3_accuracy']:.1f}",
                    ])


def plot_breakdown(plt, path, breakdown, groups, panels):
    colors = {1: "#125581", 3: "#BD632B"}
    ink = "#193247"
    background = "#F6F8FB"
    fig, axes = plt.subplots(
        len(groups), len(panels), figsize=(16, 9), squeeze=False, facecolor=background,
    )
    positions = list(range(len(METHODS)))
    for col, (split, run_id, metrics, counts) in enumerate(panels):
        for row, (group, label) in enumerate(groups.items()):
            ax = axes[row, col]
            ax.set_facecolor("white")
            if group not in counts:
                ax.set_axis_off()
                ax.text(0.5, 0.5, f"{SPLITS[split]} · No saved metrics for {label}",
                        ha="center", va="center", transform=ax.transAxes, color=ink)
                continue

            group_label = LECTURES.get(label, label)
            title = SPLITS[split] if breakdown == "overall" else f"{SPLITS[split]} · {group_label}"
            ax.set_title(f"{title}   (n={counts[group]})", loc="left", pad=12,
                         color=ink, fontsize=14, fontweight="bold")
            available = [(index, metrics[method][group]) for index, method in enumerate(METHODS)
                         if method in metrics]
            width = 0.34
            for k, offset in ((1, -width / 2), (3, width / 2)):
                values = [100 * scores[f"top{k}_accuracy"] for _, scores in available]
                bars = ax.bar([index + offset for index, _ in available], values,
                              width=width, color=colors[k], label=f"Top-{k}")
                ax.bar_label(bars, labels=[f"{value:.1f}".removesuffix(".0") for value in values],
                             padding=3, fontsize=12, color=ink)
            labels = [label if method in metrics else f"{label}\n(no saved metrics)"
                      for method, label in METHODS.items()]
            ax.set_xticks(positions, labels)
            ax.set_xlim(-0.5, len(METHODS) - 0.5)
            ax.set_ylim(0, 110)
            ax.set_yticks(range(0, 101, 25), [f"{value}%" for value in range(0, 101, 25)])
            ax.tick_params(axis="both", length=0, pad=7, labelsize=12, labelcolor=ink)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DDE5ED")
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.text(0.065, 0.943, BREAKDOWN_TITLES[breakdown], color=ink, fontsize=28, weight="bold")
    fig.text(0.065, 0.898, "Share of questions with the gold slide in the first 1 or 3 results",
             color=ink, fontsize=14)
    handles, labels = next(ax.get_legend_handles_labels() for ax in axes.flat if ax.containers)
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.965, 0.92),
               ncol=2, frameon=False, fontsize=14)
    run_labels = "   |   ".join(f"{SPLITS[split]} run {run_id}" for split, run_id, _, _ in panels)
    fig.text(0.065, 0.035, run_labels, color=ink, fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.81, bottom=0.13, hspace=0.6, wspace=0.19)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def get_breakdowns(counts):
    return {
        "overall": {"all": "All questions"},
        "wording": {key: label for key, label in WORDING.items() if key in counts},
        "lecture": {key: Path(key.removeprefix("document:")).stem
                    for key in sorted(counts) if key.startswith("document:")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split, label in SPLITS.items():
        option = "--held-out-run" if split == "heldout" else "--development-run"
        parser.add_argument(option, type=Path, help=f"{label} results/<run_id> directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Write PNGs and CSVs here.")
    args = parser.parse_args()
    runs = {"development": args.development_run, "heldout": args.held_out_run}
    if not any(runs.values()):
        parser.error("Provide --development-run, --held-out-run, or both.")

    try:
        saved = {split: read_metrics(run_dir, split) for split, run_dir in runs.items()
                 if run_dir is not None}
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        args.output_dir.mkdir(parents=True, exist_ok=True)
        panels = [(split, runs[split].resolve().name, metrics, counts)
                  for split, (metrics, counts) in saved.items()]
        combined_groups = {breakdown: {} for breakdown in BREAKDOWN_TITLES}
        for split, run_id, metrics, counts in panels:
            breakdowns = get_breakdowns(counts)
            write_table(args.output_dir / f"{split}_comparison.csv", split, run_id,
                        breakdowns, metrics)
            for breakdown, groups in breakdowns.items():
                combined_groups[breakdown].update(groups)
        prefix = "retrieval" if len(panels) > 1 else panels[0][0]
        for breakdown, groups in combined_groups.items():
            if groups:
                plot_breakdown(plt, args.output_dir / f"{prefix}_{breakdown}.png",
                               breakdown, groups, panels)
    except ImportError as error:
        parser.error(
            f"{error}. From the repository root, run "
            "'python -m pip install -r requirements-evaluation.txt'."
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
