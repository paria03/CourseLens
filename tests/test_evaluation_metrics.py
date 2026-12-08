"""Check exact-ID retrieval scoring, validation and result recording."""

import csv
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import textwrap
import unittest
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock, call, patch

from evaluation.metrics import predict, summarize
from evaluation.runner import git_metadata, run_evaluation


CHUNK_HEADER = ("chunk_id", "text", "document", "page", "slide_title")
QUESTION_HEADER = (
    "question_id", "question", "question_type", "document", "page", "correct_chunk_id",
)
CHUNKS = [
    ("A", "smoothing adjusts unseen probabilities", "lecture-a.pdf", 1, "metadatatoken"),
    ("B", "classify a message as spam", "lecture-b.pdf", 2, ""),
    ("C;extra", "language model estimates the next word", "lecture-a.pdf", 3, ""),
]
DEV = [
    ("D1", "smoothing", "direct", "lecture-a.pdf", 1, "A"),
    ("D2", "metadatatoken", "paraphrased", "lecture-b.pdf", 2, "B"),
]
HELDOUT = [("H1", "classify spam", "paraphrased", "lecture-b.pdf", 2, "B")]


def metadata_fixture(method, **parameters):
    packages = {
        "keyword": (),
        "tfidf": ("scikit-learn", "numpy", "scipy"),
        "word_embeddings": ("gensim", "numpy", "scipy", "smart-open"),
        "sentence_transformer": (
            "sentence-transformers", "torch", "transformers", "tokenizers", "huggingface-hub", "numpy",
        ),
    }
    model_id, revision = {
        "word_embeddings": ("glove-wiki-gigaword-50", "md5:c289bc5d7f2f02c6dc9f2f9b67641813"),
        "sentence_transformer": (
            "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        ),
    }.get(method, (None, None))
    return {
        "method": method, "retrieval_parameters": parameters,
        "model_id": model_id, "model_revision": revision,
        "dependency_versions": {package: version(package) for package in packages[method]},
    }


class FakeRetriever:
    def __init__(self, rankings):
        self.rankings = rankings
        self.calls = []

    def search(self, question, top_k):
        self.calls.append((question, top_k))
        # Keep this hand-set order, even when the scores disagree with it.
        return [
            {"chunk_id": chunk_id, "score": float(index), "text": "passage",
             "document": "lecture.pdf", "page": 1}
            for index, chunk_id in enumerate(self.rankings[question])
        ]


class MetricsTests(unittest.TestCase):
    def test_hand_checked_rankings_and_breakdowns(self):
        questions = []
        for index, (kind, lecture) in enumerate([
            ("direct", "a"), ("paraphrased", "b"), ("direct", "b"),
            ("paraphrased", "a"), ("direct", "a"), ("paraphrased", "b"),
        ]):
            questions.append({
                "question": str(index), "question_type": kind,
                "document": f"lecture-{lecture}.pdf", "correct_chunk_id": "G",
            })
        retriever = FakeRetriever({
            "0": ["G", "X", "Y"],
            "1": ["X", "G", "Y"],
            "2": ["X", "Y", "G"],
            "3": ["X", "Y", "Z", "G"],
            "4": ["X", "Y"],
            "5": [],
        })

        predictions = predict(retriever, questions)

        self.assertEqual(retriever.calls, [(str(i), 3) for i in range(6)])
        self.assertEqual(
            [(row["top1_hit"], row["top3_hit"]) for row in predictions],
            [(1, 1), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0)],
        )
        self.assertEqual(predictions[0]["retrieved_chunk_ids"], ["G", "X", "Y"])
        self.assertEqual(predictions[0]["similarity_scores"], [0.0, 1.0, 2.0])
        self.assertEqual(predictions[3]["retrieved_chunk_ids"], ["X", "Y", "Z"])
        self.assertEqual(predictions[5]["retrieved_chunk_ids"], [])

        metrics = summarize(predictions)
        expected = {
            "all": (6, 1, 3, 1 / 6, 0.5),
            "type:direct": (3, 1, 2, 1 / 3, 2 / 3),
            "type:paraphrased": (3, 0, 1, 0.0, 1 / 3),
            "document:lecture-a.pdf": (3, 1, 1, 1 / 3, 1 / 3),
            "document:lecture-b.pdf": (3, 0, 2, 0.0, 2 / 3),
        }
        self.assertEqual(set(metrics), set(expected))
        for group, (total, top1, top3, accuracy1, accuracy3) in expected.items():
            with self.subTest(group=group):
                self.assertEqual(metrics[group], {
                    "n_questions": total, "top1_hits": top1, "top3_hits": top3,
                    "top1_accuracy": accuracy1, "top3_accuracy": accuracy3,
                })


class RunnerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        data = self.root / "data"
        data.mkdir()
        self.chunks_path = data / "chunks.csv"
        self.dev_path = data / "questions.csv"
        self.heldout_path = data / "questions_heldout.csv"
        self.results = self.root / "results"
        self.write_csv(self.chunks_path, CHUNK_HEADER, CHUNKS)
        self.write_csv(self.dev_path, QUESTION_HEADER, DEV)

    def write_csv(self, path, header, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)

    def evaluate(self, methods=("tfidf",), split="development", run_id="dev-test",
                 chunks_path=None):
        return run_evaluation(methods, split, chunks_path, run_id, project_folder=self.root)

    def read_predictions(self, path):
        with path.open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_each_requested_method_builds_once_with_the_same_corpus_and_questions(self):
        methods = ("keyword", "tfidf", "word_embeddings", "sentence_transformer")
        retrievers = [FakeRetriever({"smoothing": ["C;extra", "A"], "metadatatoken": []})
                      for method in methods]
        custom_corpus = self.root / "custom.csv"
        self.write_csv(custom_corpus, CHUNK_HEADER, CHUNKS)
        with patch("evaluation.runner.available_methods", return_value=list(methods)), patch(
            "evaluation.runner.build_retriever", side_effect=retrievers,
        ) as build:
            folder, metrics = self.evaluate(methods, chunks_path=custom_corpus)

        snapshot = build.call_args.kwargs["chunks_path"]
        self.assertNotEqual(snapshot, custom_corpus)
        self.assertEqual(build.call_args_list, [
            call(method=method, chunks_path=snapshot) for method in methods
        ])
        self.assertFalse(snapshot.exists())
        self.assertEqual(set(metrics), set(methods))
        for method, retriever in zip(methods, retrievers):
            with self.subTest(method=method):
                self.assertEqual(retriever.calls, [("smoothing", 3), ("metadatatoken", 3)])
                path = folder / "development" / method / "predictions.csv"
                first, empty = self.read_predictions(path)
                self.assertEqual(json.loads(first["retrieved_chunk_ids"]), ["C;extra", "A"])
                self.assertEqual(json.loads(first["similarity_scores"]), [0.0, 1.0])
                self.assertEqual(first["correct_chunk_id"], "A")
                self.assertEqual((first["top1_hit"], first["top3_hit"]), ("0", "1"))
                self.assertEqual(json.loads(empty["retrieved_chunk_ids"]), [])

    def test_missing_heldout_has_an_actionable_message(self):
        with patch("evaluation.runner.build_retriever") as build:
            with self.assertRaisesRegex(ValueError, "Held-out questions are missing.*--split development"):
                self.evaluate(split="heldout")
        build.assert_not_called()
        self.assertFalse(self.results.exists())

    def test_split_paths_and_real_tfidf_using_synthetic_data(self):
        self.write_csv(self.heldout_path, QUESTION_HEADER, HELDOUT)
        dev_run, dev_metrics = self.evaluate()
        heldout_run, heldout_metrics = self.evaluate(split="heldout", run_id="heldout-test")
        dev = dev_run / "development" / "tfidf"
        held = heldout_run / "heldout" / "tfidf"

        self.assertEqual(dev_metrics["tfidf"]["all"]["top1_hits"], 1)
        self.assertEqual(heldout_metrics["tfidf"]["all"]["top1_hits"], 1)
        self.assertEqual([p["question_id"] for p in self.read_predictions(dev / "predictions.csv")],
                         ["D1", "D2"])
        self.assertEqual([p["question_id"] for p in self.read_predictions(held / "predictions.csv")],
                         ["H1"])
        _, metadata_query = self.read_predictions(dev / "predictions.csv")
        self.assertEqual(json.loads(metadata_query["retrieved_chunk_ids"]), [])
        self.assertEqual(json.loads((dev / "metrics.json").read_text()), dev_metrics["tfidf"])
        self.assertFalse((dev_run / "heldout").exists())
        self.assertFalse((heldout_run / "development").exists())

    def test_run_metadata_uses_actual_files_and_versions(self):
        self.write_csv(self.heldout_path, QUESTION_HEADER, HELDOUT)
        git = {"commit": "a" * 40, "dirty": True}
        legacy_retriever = FakeRetriever({"classify spam": ["B"]})
        with patch("evaluation.runner.git_metadata", return_value=git), patch(
            "evaluation.runner.build_retriever", return_value=legacy_retriever,
        ):
            folder, _ = self.evaluate(split="heldout", run_id="test-hashes")
        info = json.loads((folder / "heldout" / "tfidf" / "metadata.json").read_text())
        self.assertEqual(info["run_id"], "test-hashes")
        self.assertEqual(info["split"], "heldout")
        self.assertEqual(info["method"], "tfidf")
        self.assertEqual(info["top_k"], 3)
        self.assertEqual(info["git"], git)
        self.assertEqual(info["python_version"], platform.python_version())
        for key, path, count_key, count in [
            ("corpus", self.chunks_path, "n_chunks", 3),
            ("questions", self.heldout_path, "n_questions", 1),
        ]:
            self.assertEqual(info[key], {
                "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                count_key: count,
            })
        self.assertEqual(info["dependency_versions"]["scikit-learn"], version("scikit-learn"))
        self.assertEqual(info["retriever_configuration_status"], "incomplete")
        self.assertIsNone(info["retrieval_parameters"])
        self.assertIsNone(info["model_id"])
        self.assertIsNone(info["model_revision"])

    def test_complete_metadata_keeps_each_methods_reported_settings(self):
        configurations = {
            "keyword": metadata_fixture("keyword", score="overlap", lowercase=True),
            "tfidf": metadata_fixture("tfidf", ngram_range=[1, 2], vocabulary_size=7),
            "word_embeddings": metadata_fixture("word_embeddings", pooling="mean", vector_size=50),
            "sentence_transformer": metadata_fixture("sentence_transformer", vector_size=384),
        }
        methods = list(configurations)
        original = json.loads(json.dumps(configurations))
        retrievers = []
        for info in configurations.values():
            retriever = FakeRetriever({"smoothing": ["A"], "metadatatoken": []})
            retriever.get_metadata = Mock(return_value=info)
            retrievers.append(retriever)

        with patch("evaluation.runner.available_methods", return_value=methods), patch(
            "evaluation.runner.build_retriever", side_effect=retrievers,
        ) as build:
            folder, _ = self.evaluate(methods)

        self.assertEqual(build.call_count, len(methods))
        self.assertEqual(configurations, original)
        for method, retriever in zip(methods, retrievers):
            with self.subTest(method=method):
                retriever.get_metadata.assert_called_once_with()
                self.assertEqual(retriever.calls, [("smoothing", 3), ("metadatatoken", 3)])
                info = json.loads((folder / "development" / method / "metadata.json").read_text())
                self.assertEqual(info["retriever_configuration_status"], "complete")
                for field, value in original[method].items():
                    self.assertEqual(info[field], value)
                self.assertEqual(info["top_k"], 3)
                self.assertEqual(info["corpus"]["sha256"],
                                 hashlib.sha256(self.chunks_path.read_bytes()).hexdigest())
                self.assertEqual(info["questions"]["sha256"],
                                 hashlib.sha256(self.dev_path.read_bytes()).hexdigest())

    def test_metadata_requires_exact_fields_and_valid_values(self):
        valid = metadata_fixture("tfidf", norm="l2")
        cases = [
            (None, "return a dictionary"),
            ({**valid, "extra": True}, "only the five agreed fields"),
            ({**valid, "method": "keyword"}, "reported method"),
            ({**valid, "retrieval_parameters": []}, "retrieval_parameters must be a nonempty dictionary"),
            ({**valid, "retrieval_parameters": {}}, "retrieval_parameters must be a nonempty dictionary"),
            ({**valid, "model_id": "unexpected"}, "model_id must be null"),
            ({**valid, "dependency_versions": []}, "dependency_versions must be a dictionary"),
            ({**valid, "dependency_versions": {}}, "missing required dependencies"),
        ]
        for package, value, message in [
            ("numpy", 10, "map package names to version strings"),
            ("", "1.0", "map package names to version strings"),
            ("numpy", "", "map package names to version strings"),
            ("numpy", "wrong-version", "is installed"),
            ("courselens-uninstalled-fixture", "1.0", "no installed package metadata"),
        ]:
            versions = {**valid["dependency_versions"], package: value}
            cases.append(({**valid, "dependency_versions": versions}, message))
        for field in valid:
            missing = {key: value for key, value in valid.items() if key != field}
            cases.append((missing, f"missing fields: {field}"))

        self.assert_invalid_metadata("tfidf", cases)

    def test_metadata_rejects_missing_required_dependencies(self):
        for method in ("tfidf", "word_embeddings", "sentence_transformer"):
            valid = metadata_fixture(method, score="cosine")
            cases = []
            for package in valid["dependency_versions"]:
                versions = valid["dependency_versions"].copy()
                del versions[package]
                cases.append((
                    {**valid, "dependency_versions": versions},
                    f"missing required dependencies: {package}",
                ))
            self.assert_invalid_metadata(method, cases)

    def test_metadata_rejects_mutable_or_unverified_model_revisions(self):
        glove = metadata_fixture("word_embeddings", vector_size=50)
        self.assert_invalid_metadata("word_embeddings", [
            ({**glove, "model_revision": revision}, "verified GloVe resource checksum")
            for revision in ("main", "md5:" + "0" * 32, "md5:1234")
        ])

        minilm = metadata_fixture("sentence_transformer", vector_size=384)
        self.assert_invalid_metadata("sentence_transformer", [
            ({**minilm, "model_revision": revision}, "full 40-character hexadecimal commit")
            for revision in ("main", "refs/tags/v1.0", minilm["model_revision"][:7], "z" * 40)
        ])

    def test_pretrained_methods_require_model_identity_and_revision(self):
        for method in ("word_embeddings", "sentence_transformer"):
            valid = metadata_fixture(method, score="cosine")
            cases = [
                ({**valid, field: value}, f"{field} must be a nonempty string")
                for field in ("model_id", "model_revision")
                for value in (None, " ", 7)
            ]
            with self.subTest(method=method):
                self.assert_invalid_metadata(method, cases)

    def test_metadata_rejects_non_finite_and_non_json_values(self):
        valid = metadata_fixture("tfidf", norm="l2")
        cases = [
            ({**valid, "retrieval_parameters": {"nested": [value]}}, "finite JSON data")
            for value in (float("nan"), float("inf"), float("-inf"), Path("settings"))
        ]
        cases.extend([
            ({**valid, "retrieval_parameters": {"nested": (1, 2)}}, "ordinary JSON types"),
            ({**valid, "retrieval_parameters": {1: "numeric key"}}, "ordinary JSON types"),
        ])
        self.assert_invalid_metadata("tfidf", cases)

    def assert_invalid_metadata(self, method, cases):
        for info, message in cases:
            retriever = FakeRetriever({"smoothing": [], "metadatatoken": []})
            retriever.get_metadata = Mock(return_value=info)
            with self.subTest(info=info), patch(
                "evaluation.runner.available_methods", return_value=[method],
            ), patch("evaluation.runner.build_retriever", return_value=retriever):
                with self.assertRaisesRegex(ValueError, message):
                    self.evaluate((method,))
            self.assertEqual(retriever.calls, [])
            self.assertFalse(self.results.exists())

    def test_metadata_getter_failures_abort_the_whole_comparison(self):
        working = FakeRetriever({"smoothing": ["A"], "metadatatoken": []})
        working.get_metadata = Mock(return_value={
            "method": "keyword", "retrieval_parameters": {"score": "overlap"},
            "model_id": None, "model_revision": None, "dependency_versions": {},
        })
        for error in (RuntimeError("configuration could not be read"), AttributeError("missing state")):
            failing = FakeRetriever({})
            failing.get_metadata = Mock(side_effect=error)
            with self.subTest(error=error), patch(
                "evaluation.runner.available_methods", return_value=["keyword", "tfidf"],
            ), patch("evaluation.runner.build_retriever", side_effect=[working, failing]):
                with self.assertRaisesRegex(ValueError, "'tfidf' get_metadata.*failed") as failure:
                    self.evaluate(("keyword", "tfidf"))
            self.assertIs(failure.exception.__cause__, error)
            self.assertEqual(failing.calls, [])
            self.assertFalse(self.results.exists())

    def test_invalid_metadata_in_later_method_cannot_publish_earlier_results(self):
        working, failing = [FakeRetriever({"smoothing": ["A"], "metadatatoken": []})
                            for _ in range(2)]
        working.get_metadata = Mock(return_value={
            "method": "keyword", "retrieval_parameters": {"score": "overlap"},
            "model_id": None, "model_revision": None, "dependency_versions": {},
        })
        failing.get_metadata = Mock(return_value={"method": "tfidf"})
        with patch("evaluation.runner.available_methods", return_value=["keyword", "tfidf"]), patch(
            "evaluation.runner.build_retriever", side_effect=[working, failing],
        ):
            with self.assertRaisesRegex(ValueError, "'tfidf' get_metadata.*missing fields"):
                self.evaluate(("keyword", "tfidf"))
        self.assertEqual(len(working.calls), len(DEV))
        self.assertEqual(failing.calls, [])
        self.assertFalse(self.results.exists())

    def test_noncallable_metadata_getter_is_an_error(self):
        retriever = FakeRetriever({})
        retriever.get_metadata = None
        with patch("evaluation.runner.build_retriever", return_value=retriever):
            with self.assertRaisesRegex(ValueError, "get_metadata.*failed.*not callable"):
                self.evaluate()
        self.assertFalse(self.results.exists())

    def test_git_metadata_reads_commit_and_dirty_status(self):
        with patch("evaluation.runner.subprocess.check_output",
                   side_effect=["abc123\n", "?? example.py\n"]) as git:
            self.assertEqual(git_metadata(), {"commit": "abc123", "dirty": True})
        self.assertEqual(git.call_args_list[0].args[0][-2:], ["rev-parse", "HEAD"])
        self.assertIn("--porcelain", git.call_args_list[1].args[0])

    def test_invalid_questions_fail_before_build(self):
        bad_rows = [
            ([], "at least one data row"),
            ([("", *DEV[0][1:])], "nonempty question_id"),
            ([DEV[0], DEV[0]], "repeats question_id"),
            ([("D1", " ", *DEV[0][2:])], "nonempty question"),
            ([("D1", "smoothing", "ambiguous", *DEV[0][3:])], "question_type"),
            ([(*DEV[0][:-1], "missing")], "unknown correct_chunk_id"),
            ([("D1", "smoothing", "direct", "lecture-b.pdf", 1, "A")], "must match gold chunk"),
            ([("D1", "smoothing", "direct", "lecture-a.pdf", 2, "A")], "must match gold chunk"),
            ([("D1", "smoothing", "direct", "lecture-a.pdf", "one", "A")], "integer page"),
        ]
        with patch("evaluation.runner.build_retriever") as build:
            for rows, message in bad_rows:
                self.write_csv(self.dev_path, QUESTION_HEADER, rows)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    self.evaluate()
            self.write_csv(self.dev_path, QUESTION_HEADER[:-1], [DEV[0][:-1]])
            with self.assertRaisesRegex(ValueError, "missing required columns: correct_chunk_id"):
                self.evaluate()
        build.assert_not_called()
        self.assertFalse(self.results.exists())

    def test_invalid_corpus_fails_before_build(self):
        bad_rows = [
            ([], "at least one data row"),
            ([(" ", *CHUNKS[0][1:])], "nonempty chunk_id"),
            ([CHUNKS[0], CHUNKS[0]], "repeats chunk_id"),
            ([("A", "", *CHUNKS[0][2:])], "nonempty text"),
            ([("A", "text", "", 1, "")], "nonempty document"),
            ([("A", "text", "lecture-a.pdf", 0, "")], "positive integer page"),
        ]
        with patch("evaluation.runner.build_retriever") as build:
            for rows, message in bad_rows:
                self.write_csv(self.chunks_path, CHUNK_HEADER, rows)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    self.evaluate()
            self.write_csv(self.chunks_path, ("chunk_id", "text"), [("A", "smoothing")])
            with self.assertRaisesRegex(ValueError, "missing required columns: document, page"):
                self.evaluate()
        build.assert_not_called()
        self.assertFalse(self.results.exists())

    def test_blank_column_names_are_rejected_before_build(self):
        fixtures = [
            (self.chunks_path, CHUNK_HEADER[:-1], [row[:-1] for row in CHUNKS]),
            (self.dev_path, QUESTION_HEADER, DEV),
        ]
        with patch("evaluation.runner.build_retriever") as build:
            for path, header, rows in fixtures:
                for name in ("", " ", "\t"):
                    with self.subTest(file=path.name, column=name):
                        self.write_csv(path, (*header, name), [(*row, "value") for row in rows])
                        with self.assertRaisesRegex(ValueError, "nonempty column names") as error:
                            self.evaluate()
                        self.assertIn(str(path), str(error.exception))
                self.write_csv(path, header, rows)
        build.assert_not_called()
        self.assertFalse(self.results.exists())

    def test_rows_missing_declared_optional_cells_are_rejected(self):
        for path, header, rows in [
            (self.chunks_path, CHUNK_HEADER, CHUNKS),
            (self.dev_path, (*QUESTION_HEADER, "notes"), DEV),
        ]:
            with self.subTest(path=path):
                truncated = [row[:len(header) - 1] for row in rows]
                self.write_csv(path, header, truncated)
                with patch("evaluation.runner.build_retriever") as build:
                    with self.assertRaisesRegex(ValueError, "missing cells for"):
                        self.evaluate()
                build.assert_not_called()
                self.assertFalse(self.results.exists())
                if path == self.chunks_path:
                    self.write_csv(path, header, rows)

    def test_omitted_optional_columns_and_explicit_blank_cells_are_valid(self):
        for include_optional in (False, True):
            with self.subTest(include_optional=include_optional):
                if include_optional:
                    self.write_csv(self.chunks_path, CHUNK_HEADER, CHUNKS)
                    self.write_csv(self.dev_path, (*QUESTION_HEADER, "notes"),
                                   [(*row, "") for row in DEV])
                else:
                    self.write_csv(self.chunks_path, CHUNK_HEADER[:-1],
                                   [row[:-1] for row in CHUNKS])
                    self.write_csv(self.dev_path, QUESTION_HEADER, DEV)
                _, metrics = self.evaluate(run_id=f"optional-{include_optional}")
                self.assertEqual(metrics["tfidf"]["all"]["top1_hits"], 1)

    def test_unavailable_method_rejects_whole_comparison(self):
        with patch("evaluation.runner.available_methods", return_value=["tfidf"]), patch(
            "evaluation.runner.build_retriever",
        ) as build:
            for method in ("keyword", "word_embeddings", "sentence_transformer"):
                with self.subTest(method=method), self.assertRaisesRegex(
                    ValueError, f"{method}.*unavailable.*tfidf",
                ):
                    self.evaluate(("tfidf", method))
        build.assert_not_called()
        self.assertFalse(self.results.exists())

    def test_existing_run_is_preserved_even_for_another_split(self):
        run_folder = self.results / "dev-test"
        run_folder.mkdir(parents=True)
        existing = run_folder / "keep.txt"
        existing.write_text("keep", encoding="utf-8")
        with patch("evaluation.runner.build_retriever") as build:
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                self.evaluate()
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                self.evaluate(split="heldout")
        build.assert_not_called()
        self.assertEqual(existing.read_text(encoding="utf-8"), "keep")

    def test_unsafe_run_ids_and_symlink_paths(self):
        for run_id in ("", "../outside", "nested/run", "/tmp/escape", ".", "a\\b"):
            with self.subTest(run_id=run_id), self.assertRaisesRegex(ValueError, "Run ID"):
                self.evaluate(run_id=run_id)
        self.assertFalse(self.results.exists())

        outside = self.root / "outside"
        outside.mkdir()
        self.results.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "cannot be a symlink"):
            self.evaluate()
        self.assertEqual(list(outside.iterdir()), [])
        self.results.unlink()
        self.results.mkdir()
        (self.results / "dev-test").symlink_to(outside / "missing", target_is_directory=True)
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            self.evaluate()

    def test_write_failure_cleans_up_the_new_run(self):
        with patch("evaluation.runner.json.dump", side_effect=OSError("disk write failed")):
            with self.assertRaisesRegex(OSError, "disk write failed"):
                self.evaluate()
        self.assertEqual(list(self.results.iterdir()), [])

    def test_successful_publication_leaves_one_completed_run(self):
        folder, metrics = self.evaluate()
        self.assertEqual(list(self.results.iterdir()), [folder])
        method_folder = folder / "development" / "tfidf"
        self.assertEqual(sorted(path.name for path in method_folder.iterdir()),
                         ["metadata.json", "metrics.json", "predictions.csv"])
        predictions = self.read_predictions(method_folder / "predictions.csv")
        self.assertEqual(json.loads(predictions[0]["retrieved_chunk_ids"]), ["A"])
        self.assertEqual(len(json.loads(predictions[0]["similarity_scores"])), 1)
        self.assertEqual(json.loads((method_folder / "metrics.json").read_text()),
                         metrics["tfidf"])
        self.assertEqual(json.loads((method_folder / "metadata.json").read_text())["run_id"],
                         "dev-test")

    def test_sigterm_leaves_only_staged_files_and_allows_retry(self):
        script = textwrap.dedent("""
            import os
            import signal
            import sys
            from unittest.mock import patch
            from evaluation.runner import run_evaluation

            def interrupt(contents, file, **kwargs):
                file.write("{")
                file.flush()
                os.kill(os.getpid(), signal.SIGTERM)

            with patch("evaluation.runner.json.dump", side_effect=interrupt):
                run_evaluation(["tfidf"], "development", None, "dev-test",
                               project_folder=sys.argv[1])
        """)
        child = subprocess.run(
            [sys.executable, "-B", "-c", script, str(self.root)],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "TMPDIR": str(self.root)},
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(child.returncode, -signal.SIGTERM, child.stderr)
        self.assertFalse((self.results / "dev-test").exists())
        staged, = self.results.glob(".staging-*")
        self.assertEqual((staged / "development/tfidf/metrics.json").read_text(), "{")

        folder, _ = self.evaluate()
        self.assertTrue((folder / "development/tfidf/metadata.json").is_file())
        self.assertEqual(list(self.results.glob(".staging-*")), [staged])

    def test_concurrent_publisher_cannot_replace_completed_run(self):
        rename = Path.rename
        winning_files = {}

        def publish_competing_run(source, destination):
            # Let the competing writer publish after our final existence check.
            with patch.object(Path, "rename", rename):
                winner, _ = self.evaluate()
            for path in winner.rglob("*"):
                if path.is_file():
                    winning_files[path] = path.read_bytes()
            return rename(source, destination)

        with patch.object(Path, "rename", publish_competing_run):
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                self.evaluate()

        self.assertEqual(len(winning_files), 3)
        for path, original_bytes in winning_files.items():
            self.assertEqual(path.read_bytes(), original_bytes)
        self.assertEqual(list(self.results.iterdir()), [self.results / "dev-test"])

    def test_non_finite_similarity_scores_are_rejected(self):
        retriever = FakeRetriever({})
        for score in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(score=score), patch.object(
                retriever, "search", return_value=[{"chunk_id": "A", "score": score}],
            ), patch("evaluation.runner.build_retriever", return_value=retriever):
                with self.assertRaisesRegex(ValueError, "D1.*non-finite similarity score"):
                    self.evaluate()
                self.assertFalse(self.results.exists())

    def test_strict_json_serialization_failure_does_not_publish(self):
        with patch("evaluation.runner.summarize", return_value={"accuracy": float("nan")}):
            with self.assertRaisesRegex(ValueError, "Out of range float values"):
                self.evaluate()
        self.assertEqual(list(self.results.iterdir()), [])

    def test_transient_source_change_does_not_change_corpus_snapshot_or_hashes(self):
        methods = ("tfidf", "keyword")
        corpus_bytes = self.chunks_path.read_bytes()
        question_bytes = self.dev_path.read_bytes()
        snapshots = []
        indexed_bytes = []
        retrievers = []

        def build(method, chunks_path):
            snapshots.append(chunks_path)
            indexed_bytes.append(chunks_path.read_bytes())
            if method == "tfidf":
                self.chunks_path.write_bytes(corpus_bytes + b"\n")
                self.dev_path.write_bytes(question_bytes.replace(b"smoothing", b"edited"))
            else:
                self.assertNotEqual(self.chunks_path.read_bytes(), corpus_bytes)
                self.chunks_path.write_bytes(corpus_bytes)
            retriever = FakeRetriever({"smoothing": ["A"], "metadatatoken": []})
            retrievers.append(retriever)
            return retriever

        with patch("evaluation.runner.available_methods", return_value=list(methods)), patch(
            "evaluation.runner.build_retriever", side_effect=build,
        ):
            folder, _ = self.evaluate(methods)

        self.assertEqual(indexed_bytes, [corpus_bytes, corpus_bytes])
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertNotEqual(snapshots[0], self.chunks_path)
        self.assertFalse(snapshots[0].exists())
        for method, retriever in zip(methods, retrievers):
            with self.subTest(method=method):
                self.assertEqual(retriever.calls, [("smoothing", 3), ("metadatatoken", 3)])
                info = json.loads((folder / "development" / method / "metadata.json").read_text())
                self.assertEqual(info["corpus"]["path"], str(self.chunks_path))
                self.assertEqual(info["corpus"]["sha256"], hashlib.sha256(corpus_bytes).hexdigest())
                self.assertEqual(info["questions"]["path"], str(self.dev_path))
                self.assertEqual(info["questions"]["sha256"], hashlib.sha256(question_bytes).hexdigest())


if __name__ == "__main__":
    unittest.main()
