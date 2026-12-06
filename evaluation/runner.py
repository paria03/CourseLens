"""Compare available retrievers on one corpus and one retrieval question split.

Each method gets predictions.csv, metrics.json and metadata.json under
results/<run_id>/<split>/<method>/. The predictions CSV stores IDs and scores
as parallel JSON arrays in rank order. Hit flags are 0 or 1. The metrics
JSON uses the historical all, type:<wording> and document:<source> groups
and reports accuracy as a fraction. The CLI displays percentages. Each run
uses a private snapshot of the corpus. Results appear at the final path
after all files are written and closed. Hidden .staging-* directories left
by an interrupted process are incomplete and do not reserve the run ID.

Retriever configuration is complete when the public get_metadata() result
passes validation. Older retrievers without the getter record incomplete
configuration and any known installed dependency versions. An invalid
result or a failing getter prevents publication.

Use synthetic inputs for isolated runner checks. Issue #15 owns the
official comparison on the announced issue-27-v1 corpus and approved
question splits. Issue #16 owns QA evaluation.
"""

import csv
import errno
import json
import platform
import re
import subprocess
import tempfile
from importlib import metadata
from inspect import getattr_static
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
RETRIEVER_METADATA_FIELDS = {
    "method", "retrieval_parameters", "model_id", "model_revision", "dependency_versions",
}
# Required by the public retriever metadata contract in docs/interfaces.md.
REQUIRED_DEPENDENCIES = {
    "keyword": (),
    "tfidf": ("scikit-learn", "numpy", "scipy"),
    "word_embeddings": ("gensim", "numpy", "scipy", "smart-open"),
    "sentence_transformer": (
        "sentence-transformers", "torch", "transformers", "tokenizers", "huggingface-hub", "numpy",
    ),
}
GLOVE_RESOURCE_CHECKSUM = "md5:c289bc5d7f2f02c6dc9f2f9b67641813"
TFIDF_DEPENDENCIES = (*REQUIRED_DEPENDENCIES["tfidf"], "joblib", "narwhals", "threadpoolctl")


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


def fallback_dependency_versions(method):
    versions = {}
    if method == "tfidf":
        for package in TFIDF_DEPENDENCIES:
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                # Dependency sets can vary across installed scikit-learn versions.
                continue
    return versions


def uses_json_types(value):
    """Reject Python values that json.dumps would silently coerce."""
    if type(value) is dict:
        return all(type(key) is str and uses_json_types(item) for key, item in value.items())
    if type(value) is list:
        return all(uses_json_types(item) for item in value)
    return type(value) in (type(None), str, bool, int, float)


def validate_retriever_metadata(info, method):
    context = f"{method!r} get_metadata()"
    if type(info) is not dict:
        raise ValueError(f"{context} must return a dictionary.")
    missing = RETRIEVER_METADATA_FIELDS - info.keys()
    if missing:
        raise ValueError(f"{context} is missing fields: {', '.join(sorted(missing))}.")
    if info.keys() != RETRIEVER_METADATA_FIELDS:
        raise ValueError(f"{context} must return only the five agreed fields.")
    if info["method"] != method:
        raise ValueError(f"{context} reported method {info['method']!r}, expected {method!r}.")
    parameters = info["retrieval_parameters"]
    if type(parameters) is not dict or not parameters:
        raise ValueError(f"{context} retrieval_parameters must be a nonempty dictionary.")

    lexical = method in ("keyword", "tfidf")
    for field in ("model_id", "model_revision"):
        value = info[field]
        if lexical and value is not None:
            raise ValueError(f"{context} {field} must be null for lexical retrieval.")
        if not lexical and (type(value) is not str or not value.strip()):
            raise ValueError(f"{context} {field} must be a nonempty string for pretrained retrieval.")

    revision = info["model_revision"]
    if method == "word_embeddings" and revision != GLOVE_RESOURCE_CHECKSUM:
        raise ValueError(f"{context} model_revision must be the verified GloVe resource checksum.")
    if method == "sentence_transformer" and not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError(f"{context} model_revision must be a full 40-character hexadecimal commit.")

    versions = info["dependency_versions"]
    if type(versions) is not dict:
        raise ValueError(f"{context} dependency_versions must be a dictionary.")
    missing_dependencies = sorted(set(REQUIRED_DEPENDENCIES[method]) - versions.keys())
    if missing_dependencies:
        raise ValueError(f"{context} is missing required dependencies: {', '.join(missing_dependencies)}.")
    for package, reported in versions.items():
        if (type(package) is not str or not package.strip()
                or type(reported) is not str or not reported.strip()):
            raise ValueError(f"{context} dependency_versions must map package names to version strings.")
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError as error:
            raise ValueError(f"{context} reported {package!r}, which has no installed package metadata.") from error
        if reported != installed:
            raise ValueError(f"{context} reported {package} {reported!r}, but {installed!r} is installed.")

    # The encoder also detects non-finite numbers and circular containers.
    try:
        json.dumps(info, allow_nan=False)
        valid_types = uses_json_types(info)
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError(f"{context} must return finite JSON data: {error}") from error
    if not valid_types:
        raise ValueError(f"{context} must use ordinary JSON types and string dictionary keys.")


def retriever_metadata(retriever, method):
    """Read the public getter or report incomplete metadata for older retrievers."""
    missing = object()
    try:
        getter = getattr(retriever, "get_metadata", missing)
        if getter is missing:
            # A broken descriptor can raise AttributeError during lookup.
            if getattr_static(retriever, "get_metadata", missing) is not missing:
                raise AttributeError("get_metadata() could not be accessed")
        else:
            info = getter()
    except Exception as error:
        raise ValueError(
            f"{method!r} get_metadata() failed: {error}. Check the retriever and its dependencies."
        ) from error

    if getter is missing:
        return {
            "method": method,
            "retrieval_parameters": None,
            "model_id": None,
            "model_revision": None,
            "dependency_versions": fallback_dependency_versions(method),
            "retriever_configuration_status": "incomplete",
        }
    validate_retriever_metadata(info, method)
    return {**info, "retriever_configuration_status": "complete"}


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
            run_metadata = {**common_metadata, **retriever_metadata(retriever, method)}
            predictions = predict(retriever, questions)
            outputs[method] = (predictions, summarize(predictions), run_metadata)

        write_run(run_folder, split, outputs)
    return run_folder, {method: result[1] for method, result in outputs.items()}
