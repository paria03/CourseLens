"""Command-line entry point for the CourseLens retrieval evaluator."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .runner import METHOD_IDS, SPLIT_FILES, run_evaluation


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval with exact chunk-ID scoring.",
        epilog=("Example: python -m evaluation --methods tfidf "
                "--split development --run-id dev-check"),
    )
    parser.add_argument(
        "--methods", "--method", nargs="+", choices=METHOD_IDS, default=["tfidf"],
        help="One or more implemented retrieval methods (default: tfidf).",
    )
    parser.add_argument(
        "--split", choices=SPLIT_FILES, default="development",
        help="Question split to evaluate (default: development).",
    )
    parser.add_argument(
        "--chunks-path", type=Path,
        help="Corpus CSV (default: the repository's data/chunks.csv).",
    )
    parser.add_argument(
        "--run-id",
        help="New results directory name (default: a unique UTC timestamp).",
    )
    args = parser.parse_args()
    run_id = args.run_id
    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    try:
        run_folder, metrics = run_evaluation(
            args.methods, args.split, args.chunks_path, run_id
        )
    except (ValueError, OSError, NotImplementedError) as error:
        parser.error(str(error))
    except ImportError as error:
        parser.error(f"{error}. Install the selected method's retrieval dependencies.")

    for method, groups in metrics.items():
        print(f"{method} ({args.split})")
        for group, scores in groups.items():
            total = scores["n_questions"]
            print(
                f"  {group}  Top-1 {scores['top1_hits']}/{total} "
                f"({scores['top1_accuracy']:.1%}), "
                f"Top-3 {scores['top3_hits']}/{total} ({scores['top3_accuracy']:.1%})"
            )
    print(f"Saved evaluation in {run_folder / args.split}")


if __name__ == "__main__":
    main()
