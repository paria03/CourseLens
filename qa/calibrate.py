"""Calibrate per-method evidence floors from development predictions (issue #11).

    python -m qa.calibrate [--dev-dir results/issue-15-dev/development] [--out qa/evidence_floors.json]

Reads each method's official development predictions.csv (Krishna's frozen
#15 run), never the held-out split. For every question whose correct chunk
appears in the retrieved list, it records that chunk's score; the method's
floor is the minimum of those scores. Methods with fewer than MIN_HITS such
hits get no floor. Input file hashes are recorded so the floors can be traced
back to the exact run.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEV_DIR = ROOT / "results" / "issue-15-dev" / "development"
DEFAULT_OUT = Path(__file__).with_name("evidence_floors.json")
MIN_HITS = 5


def correct_hit_scores(predictions_path):
    scores = []
    with open(predictions_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ids = json.loads(row["retrieved_chunk_ids"])
            values = json.loads(row["similarity_scores"])
            if len(ids) != len(values):
                raise ValueError(f"{predictions_path}: {row['question_id']} ids/scores length mismatch")
            if row["correct_chunk_id"] in ids:
                scores.append(float(values[ids.index(row["correct_chunk_id"])]))
    return scores


def calibrate(dev_dir=DEFAULT_DEV_DIR):
    dev_dir = Path(dev_dir)
    if "heldout" in str(dev_dir).lower():
        raise ValueError("calibrate on the development split only, never held-out")
    methods = {}
    for predictions in sorted(dev_dir.glob("*/predictions.csv")):
        method = predictions.parent.name
        scores = correct_hit_scores(predictions)
        entry = {
            "dev_correct_hits": len(scores),
            "source": str(predictions.relative_to(ROOT)) if predictions.is_relative_to(ROOT) else str(predictions),
            "source_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        }
        if len(scores) >= MIN_HITS:
            entry["floor"] = min(scores)
            entry["max_correct_hit_score"] = max(scores)
        else:
            entry["floor"] = None
            entry["note"] = f"fewer than {MIN_HITS} correct dev hits; not gated"
        methods[method] = entry
    if not methods:
        raise FileNotFoundError(f"no */predictions.csv under {dev_dir}")
    return {
        "rule": "floor = minimum score of the correct chunk among development questions "
                "where it was retrieved in top-k; per method, never global",
        "split": "development",
        "min_hits": MIN_HITS,
        "methods": methods,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev-dir", default=DEFAULT_DEV_DIR)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    result = calibrate(args.dev_dir)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for method, entry in result["methods"].items():
        print(f"{method}: floor={entry['floor']} hits={entry['dev_correct_hits']}")


if __name__ == "__main__":
    main()
