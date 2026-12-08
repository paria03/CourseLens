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
DEV_QUESTIONS = ROOT / "data" / "questions.csv"
HELDOUT_QUESTIONS = ROOT / "data" / "questions_heldout.csv"
DEFAULT_DEV_DIR = ROOT / "results" / "issue-15-dev" / "development"
DEFAULT_OUT = Path(__file__).with_name("evidence_floors.json")
MIN_HITS = 5


def _question_ids(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["question_id"] for row in csv.DictReader(handle)}


def check_development_run(predictions_path):
    """Refuse anything but a development run, whatever its folder is called.

    The run's metadata.json must say split "development" and record the hash
    of data/questions.csv, and every predicted question_id must be a
    development ID and none a held-out ID.
    """
    predictions_path = Path(predictions_path)
    metadata_path = predictions_path.with_name("metadata.json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{metadata_path}: missing run metadata; cannot confirm split") from None
    if metadata.get("split") != "development":
        raise ValueError(f"{metadata_path}: split is {metadata.get('split')!r}, not 'development'")
    questions = metadata.get("questions")
    dev_hash = hashlib.sha256(DEV_QUESTIONS.read_bytes()).hexdigest()
    if not isinstance(questions, dict) or questions.get("sha256") != dev_hash:
        raise ValueError(f"{metadata_path}: questions hash does not match data/questions.csv")
    dev_ids, heldout_ids = _question_ids(DEV_QUESTIONS), _question_ids(HELDOUT_QUESTIONS)
    run_ids = _question_ids(predictions_path)
    if run_ids & heldout_ids or not run_ids <= dev_ids:
        raise ValueError(f"{predictions_path}: contains non-development question IDs")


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
    methods = {}
    for predictions in sorted(dev_dir.glob("*/predictions.csv")):
        check_development_run(predictions)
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
