"""Compare available retrievers on one corpus and one retrieval question split.

Each method gets predictions.csv, metrics.json and metadata.json under
results/<run_id>/<split>/<method>/. The predictions CSV stores IDs and scores
as parallel JSON arrays in rank order. Hit flags are 0 or 1. The metrics
JSON uses the historical all, type:<wording> and document:<source> groups
and reports accuracy as a fraction. The CLI displays percentages. Each run
uses a private snapshot of the corpus. Results appear at the final path
after all files are written and closed. Hidden .staging-* directories left
by an interrupted process are incomplete and do not reserve the run ID.

Retriever configuration metadata is marked incomplete. The public contract
does not expose effective parameters, model identifiers or revisions, so
those fields are null. Installed versions of known TF-IDF dependencies
are recorded. Effective configuration and dependency reporting for all
methods await the public contract coordinated with Paria in Issue #13.

Use a development verification run on the current corpus to check the runner.
The official comparison in Issue #15 requires approved held-out data, the
completed and announced Issue #27 corpus freeze, revalidated evaluation
evidence and Issue #13 compatibility checks. QA has its own evaluation.
"""

import csv
import errno
import json
import platform
import re
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path

from retrieval import available_methods, build_retriever

from .datasets import QUESTION_FIELDS, load_chunks, load_questions
from .metrics import TOP_K, predict, summarize


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
METHOD_IDS = ("keyword", "tfidf", "word_embeddings", "sentence_transformer")
SPLIT_FILES = {
    "development": "questions.csv",
    "heldout": "questions_heldout.csv",
}
RANKING_FIELDS = ("retrieved_chunk_ids", "similarity_scores")
PREDICTION_FIELDS = (*QUESTION_FIELDS, *RANKING_FIELDS, "top1_hit", "top3_hit")
TFIDF_DEPENDENCIES = ("scikit-learn", "numpy", "scipy", "joblib", "narwhals", "threadpoolctl")


def check_methods(methods):
    if not methods:
        raise ValueError("Choose at least one retrieval method.")
    if len(set(methods)) != len(methods):
        raise ValueError("List each retrieval method only once.")
    implemented = available_methods()
    for method in methods:
        if method not in METHOD_IDS:
            raise ValueError(f"Unknown retrieval method {method!r}.")
        if method not in implemented:
            names = ", ".join(implemented) or "none"
            raise ValueError(f"Retrieval method {method!r} is unavailable. Available methods: {names}.")


def check_run_path(run_folder):
    if run_folder.parent.is_symlink():
        raise ValueError(f"The results directory cannot be a symlink: {run_folder.parent}")
    if run_folder.exists() or run_folder.is_symlink():
        raise FileExistsError(f"Run {run_folder.name!r} already exists at {run_folder}.")


def git_metadata():
    git = ["git", "--no-optional-locks", "-C", str(PROJECT_FOLDER)]
    try:
        commit = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=normal"],
            text=True, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status)}


def dependency_versions(method):
    versions = {}
    if method == "tfidf":
        for package in TFIDF_DEPENDENCIES:
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                # Dependency sets can vary across installed scikit-learn versions.
                continue
    return versions


def write_run(run_folder, split, outputs):
    check_run_path(run_folder)
    run_folder.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=run_folder.parent) as staging:
        staging_folder = Path(staging)
        for method, (predictions, metrics, run_metadata) in outputs.items():
            method_folder = staging_folder / split / method
            method_folder.mkdir(parents=True)
            with (method_folder / "predictions.csv").open(
                "x", encoding="utf-8", newline="",
            ) as file:
                writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
                writer.writeheader()
                for prediction in predictions:
                    row = prediction.copy()
                    for field in RANKING_FIELDS:
                        row[field] = json.dumps(row[field], ensure_ascii=False, allow_nan=False)
                    writer.writerow(row)
            for name, contents in [("metrics", metrics), ("metadata", run_metadata)]:
                with (method_folder / f"{name}.json").open("x", encoding="utf-8") as file:
                    json.dump(contents, file, indent=2, allow_nan=False)
                    file.write("\n")
        check_run_path(run_folder)
        try:
            # A directory rename publishes all files at once. A competing
            # publisher can only create a nonempty destination, which rename rejects.
            staging_folder.rename(run_folder)
        except OSError as error:
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(f"Run {run_folder.name!r} already exists at {run_folder}.") from error
            raise


def run_evaluation(methods, split, chunks_path, run_id, *, project_folder=PROJECT_FOLDER):
    """Evaluate one split and return the run directory and per-method metrics."""
    check_methods(methods)
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown question split {split!r}.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("Run ID must start with a letter or digit and use only "
                         "ASCII letters, digits, hyphens and underscores.")

    project_folder = Path(project_folder).resolve()
    run_folder = project_folder / "results" / run_id
    check_run_path(run_folder)

    if chunks_path is None:
        chunks_path = project_folder / "data" / "chunks.csv"
    chunks_path = Path(chunks_path).resolve()
    questions_path = project_folder / "data" / SPLIT_FILES[split]
    corpus_bytes = chunks_path.read_bytes()
    chunks, chunks_hash = load_chunks(chunks_path, corpus_bytes)
    try:
        questions, questions_hash = load_questions(questions_path, chunks)
    except FileNotFoundError:
        if split == "heldout":
            raise ValueError(
                f"Held-out questions are missing at {questions_path}. "
                "Use --split development until the held-out file is available."
            ) from None
        raise

    common_metadata = {
        "run_id": run_id,
        "split": split,
        "corpus": {"path": str(chunks_path), "sha256": chunks_hash, "n_chunks": len(chunks)},
        "questions": {
            "path": str(questions_path), "sha256": questions_hash,
            "n_questions": len(questions),
        },
        "git": git_metadata(),
        "python_version": platform.python_version(),
        "top_k": TOP_K,
    }

    outputs = {}
    with tempfile.TemporaryDirectory(prefix="courselens-corpus-") as directory:
        snapshot = Path(directory) / "chunks.csv"
        snapshot.write_bytes(corpus_bytes)
        for method in methods:
            retriever = build_retriever(method=method, chunks_path=snapshot)
            predictions = predict(retriever, questions)
            run_metadata = {
                **common_metadata,
                "method": method,
                "dependency_versions": dependency_versions(method),
                "retriever_configuration_status": "incomplete",
                "retrieval_parameters": None,
                "model_id": None,
                "model_revision": None,
            }
            outputs[method] = (predictions, summarize(predictions), run_metadata)

        write_run(run_folder, split, outputs)
    return run_folder, {method: result[1] for method, result in outputs.items()}
