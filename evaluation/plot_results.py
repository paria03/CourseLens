"""Plot saved retrieval metrics from evaluation runner output directories."""

import argparse
import csv
import json
import math
from pathlib import Path
from textwrap import fill


METHODS = {
    "keyword": ("Keyword", "#0072B2"),
    "tfidf": ("TF-IDF", "#E69F00"),
    "word_embeddings": ("Static word embeddings", "#009E73"),
    "sentence_transformer": ("Sentence transformer", "#CC79A7"),
}
SPLITS = {"development": "Development", "heldout": "Held-out"}
WORDING = {"type:direct": "Direct", "type:paraphrased": "Paraphrased"}
BREAKDOWN_TITLES = {
    "overall": "overall",
    "wording": "by question wording",
    "lecture": "by lecture",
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


def plot_breakdown(plt, path, title, run_id, groups, counts, metrics):
    available_methods = [method for method in METHODS if method in metrics]
    width = 0.8 / len(available_methods)
    labels = [f"{fill(label, width=25)}\n(n={counts[group]})"
              for group, label in groups.items()]
    positions = range(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, k in zip(axes, (1, 3)):
        for index, method in enumerate(available_methods):
            label, color = METHODS[method]
            offset = width * (index - (len(available_methods) - 1) / 2)
            bars = ax.bar(
                [position + offset for position in positions],
                [100 * metrics[method][group][f"top{k}_accuracy"] for group in groups],
                width=width * 0.92, label=label, color=color,
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.set_title(f"Top-{k}")
        ax.set_xticks(list(positions), labels)
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=15)
    fig.text(0.5, 0.895, f"Run {run_id}", ha="center", fontsize=9)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.075),
               ncol=min(4, len(handles)), frameon=False)
    missing = [label for method, (label, _) in METHODS.items() if method not in metrics]
    if missing:
        fig.text(0.5, 0.038, "No saved metrics for " + ", ".join(missing),
                 ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.14, 1, 0.88))
    fig.savefig(path, dpi=160)
    plt.close(fig)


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
        for split, (metrics, counts) in saved.items():
            run_id = runs[split].resolve().name
            breakdowns = {
                "overall": {"all": "All questions"},
                "wording": {key: label for key, label in WORDING.items() if key in counts},
                "lecture": {key: Path(key.removeprefix("document:")).stem
                            for key in sorted(counts) if key.startswith("document:")},
            }
            write_table(args.output_dir / f"{split}_comparison.csv", split, run_id,
                        breakdowns, metrics)
            for breakdown, groups in breakdowns.items():
                if groups:
                    plot_breakdown(
                        plt, args.output_dir / f"{split}_{breakdown}.png",
                        f"{SPLITS[split]} retrieval {BREAKDOWN_TITLES[breakdown]}",
                        run_id, groups, counts, metrics,
                    )
    except ImportError as error:
        parser.error(
            f"{error}. From the repository root, run "
            "'python -m pip install -r requirements-evaluation.txt'."
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
