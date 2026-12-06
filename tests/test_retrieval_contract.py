"""Check shared results, inputs and metadata without downloading models."""

import csv
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from gensim.models import KeyedVectors
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from retrieval import available_methods, build_retriever


PROJECT_FOLDER = Path(__file__).resolve().parents[1]


class RetrievalContractTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.chunks_path = Path(self.folder.name) / "chunks.csv"
        with self.chunks_path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["chunk_id", "text", "document", "page", "topic"])
            writer.writerows([
                ["A", "smoothing probability", "lecture.pdf", 1, "Language models"],
                ["B", "classify spam", "lecture.pdf", 2, ""],
            ])

        vectors = KeyedVectors(vector_size=2)
        vectors.add_vectors(
            ["smoothing", "probability", "classify", "spam"],
            np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32),
        )
        loader = patch("retrievers.word_embeddings.load_word_vectors", return_value=vectors)
        loader.start()
        self.addCleanup(loader.stop)

        sentence_model = Mock()
        self.sentence_model = sentence_model
        sentence_model.get_embedding_dimension.return_value = 2
        sentence_model.encode.side_effect = lambda texts, **kwargs: np.tile(
            np.array([[1, 0]], dtype=np.float32), (len(texts), 1)
        )
        sentence_loader = patch("retrievers.sentence_transformer.load_model", return_value=sentence_model)
        sentence_loader.start()
        self.addCleanup(sentence_loader.stop)
        cache = patch(
            "retrievers.sentence_transformer.EMBEDDING_CACHE_FOLDER",
            Path(self.folder.name) / "embeddings",
        )
        cache.start()
        self.addCleanup(cache.stop)

    def test_all_methods_preserve_source_fields_and_optional_metadata(self):
        rows = [
            {"chunk_id": "A", "text": "smoothing probability", "document": "lecture.pdf",
             "page": "1", "n_words": "2", "slide_title": "Smoothing",
             "section": "Language models", "topic": "Unseen words"},
            {"chunk_id": "B", "text": "classify spam", "document": "lecture.pdf",
             "page": "2", "n_words": "2", "slide_title": "",
             "section": "Classification", "topic": ""},
        ]
        with self.chunks_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        sources = {row["chunk_id"]: row for row in rows}
        for method in available_methods():
            with self.subTest(method=method):
                retriever = build_retriever(method, self.chunks_path)
                matches = retriever.search("smoothing classify", top_k=10)
                self.assertTrue(matches)
                self.assertLessEqual(len(matches), len(rows))
                order = [(-match["score"], match["chunk_id"]) for match in matches]
                self.assertEqual(order, sorted(order))
                for match in matches:
                    source = sources[match["chunk_id"]]
                    self.assertIsInstance(match["chunk_id"], str)
                    self.assertIsInstance(match["score"], float)
                    self.assertTrue(math.isfinite(match["score"]))
                    self.assertGreater(match["score"], 0)
                    self.assertIs(type(match["page"]), int)
                    self.assertEqual(match["page"], int(source["page"]))
                    for field in ["text", "document", "n_words", "slide_title", "section", "topic"]:
                        self.assertEqual(match[field], source[field])

    def test_all_methods_honor_top_k_ties_and_invalid_inputs(self):
        with self.chunks_path.open("a", newline="") as file:
            csv.writer(file).writerow(["AA", "smoothing probability", "lecture.pdf", 3, ""])
        for method in available_methods():
            with self.subTest(method=method):
                retriever = build_retriever(method, self.chunks_path)
                matches = retriever.search("smoothing", top_k=10)
                self.assertEqual([m["chunk_id"] for m in matches[:2]], ["A", "AA"])
                self.assertEqual(retriever.search("smoothing", top_k=1), matches[:1])
                for question in ["", "  \n", "?!", "___"]:
                    self.assertEqual(retriever.search(question), [])
                for top_k in [0, -1, True, 1.5, "3"]:
                    with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                        retriever.search("smoothing", top_k)
                with self.assertRaises(TypeError):
                    retriever.search(None)

    def test_metadata_changes_do_not_enter_any_method_index(self):
        original_bytes = self.chunks_path.read_bytes()
        for method in available_methods():
            with self.subTest(method=method):
                self.chunks_path.write_bytes(original_bytes)
                original = build_retriever(method, self.chunks_path)
                with self.chunks_path.open(newline="") as file:
                    rows = list(csv.DictReader(file))
                rows[0]["topic"] = "classify spam metadata_marker"
                rows[1]["topic"] = "smoothing probability metadata_marker"
                for row in rows:
                    row["slide_title"] = row["topic"]
                    row["section"] = "metadata_marker"
                with self.chunks_path.open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                updated = build_retriever(method, self.chunks_path)
                before = [(m["chunk_id"], m["score"]) for m in original.search("smoothing")]
                after = [(m["chunk_id"], m["score"]) for m in updated.search("smoothing")]
                self.assertEqual(before, after)
                if method in ["keyword", "tfidf"]:
                    self.assertEqual(updated.search("metadata_marker"), [])
                if method == "sentence_transformer":
                    self.assertNotEqual(original.cache_key, updated.cache_key)
                    encoded_batches = [call.args[0] for call in self.sentence_model.encode.call_args_list
                                       if len(call.args[0]) == len(rows)]
                    self.assertEqual(encoded_batches, [["smoothing probability", "classify spam"]] * 2)

    def test_every_available_method_has_json_metadata(self):
        fields = {
            "method", "retrieval_parameters", "model_id",
            "model_revision", "dependency_versions",
        }
        for method in available_methods():
            with self.subTest(method=method):
                retriever = build_retriever(method, self.chunks_path)
                info = retriever.get_metadata()
                self.assertEqual(set(info), fields)
                self.assertEqual(info["method"], method)
                self.assertEqual(json.loads(json.dumps(info, allow_nan=False)), info)
                for package, installed in info["dependency_versions"].items():
                    self.assertEqual(installed, version(package))

    def test_keyword_metadata_describes_the_baseline(self):
        retriever = build_retriever("keyword", self.chunks_path)
        info = retriever.get_metadata()
        self.assertEqual(info["dependency_versions"], {})
        self.assertIsNone(info["model_id"])
        self.assertIsNone(info["model_revision"])
        settings = info["retrieval_parameters"]
        self.assertEqual(settings["token_pattern"], r"\b\w+\b")
        self.assertEqual(settings["word_counts"], "distinct")
        self.assertEqual(settings["score"], "distinct_word_overlap")
        self.assertEqual(settings["tie_break"], "chunk_id_ascending")

    def test_tfidf_reads_effective_settings_and_fitted_vocabulary(self):
        vectorizer = TfidfVectorizer(
            token_pattern=r"\b\w+\b", ngram_range=(1, 2), norm="l1",
            smooth_idf=False, sublinear_tf=True, stop_words=["and"], dtype=np.float32,
        )
        with patch("tfidf_retrieval.TfidfVectorizer", return_value=vectorizer):
            retriever = build_retriever("tfidf", self.chunks_path)
        info = retriever.get_metadata()
        settings = info["retrieval_parameters"]
        self.assertEqual(settings["ngram_range"], [1, 2])
        self.assertEqual(settings["norm"], "l1")
        self.assertFalse(settings["smooth_idf"])
        self.assertTrue(settings["sublinear_tf"])
        self.assertEqual(settings["dtype"], "float32")
        self.assertEqual(settings["vocabulary_size"], retriever.chunk_vectors.shape[1])
        self.assertEqual(settings["stop_words"], ["and"])
        settings["stop_words"].append("smoothing")
        self.assertEqual(retriever.vectorizer.stop_words, ["and"])
        self.assertIsNone(info["model_id"])
        self.assertIsNone(info["model_revision"])
        self.assertIn("scikit-learn", info["dependency_versions"])

    def test_embeddings_report_loaded_dimensions_and_resource_identity(self):
        retriever = build_retriever("word_embeddings", self.chunks_path)
        info = retriever.get_metadata()
        self.assertEqual(info["model_id"], "glove-wiki-gigaword-50")
        self.assertEqual(info["model_revision"], "md5:c289bc5d7f2f02c6dc9f2f9b67641813")
        # The tiny fixture has two dimensions; do not hardcode the real model's 50.
        self.assertEqual(info["retrieval_parameters"]["vector_size"], 2)
        self.assertEqual(info["retrieval_parameters"]["pooling"], "mean_in_vocabulary")
        self.assertEqual(info["retrieval_parameters"]["normalization"], "l2_after_mean")
        self.assertIn("gensim", info["dependency_versions"])
        with patch("retrievers.word_embeddings.MODEL_NAME", "another-resource"):
            self.assertEqual(retriever.get_metadata()["model_id"], info["model_id"])

    def test_returned_metadata_is_a_fresh_copy(self):
        for method in available_methods():
            with self.subTest(method=method):
                retriever = build_retriever(method, self.chunks_path)
                original = retriever.get_metadata()
                edited = retriever.get_metadata()
                edited["retrieval_parameters"]["token_pattern"] = "changed"
                edited["dependency_versions"]["example"] = "changed"
                self.assertEqual(retriever.get_metadata(), original)

    def test_metadata_does_not_search_refit_or_reload(self):
        for method in available_methods():
            with self.subTest(method=method):
                retriever = build_retriever(method, self.chunks_path)
                with patch.object(retriever, "search", side_effect=AssertionError("search")), patch(
                    "tfidf_retrieval.TfidfVectorizer.fit_transform", side_effect=AssertionError("refit")
                ), patch(
                    "retrievers.word_embeddings.load_word_vectors", side_effect=AssertionError("reload")
                ), patch(
                    "retrievers.sentence_transformer.load_model", side_effect=AssertionError("reload")
                ):
                    retriever.get_metadata()

    def test_missing_package_metadata_is_not_silently_guessed(self):
        retriever = build_retriever("tfidf", self.chunks_path)
        with patch("retrievers._metadata.version", side_effect=PackageNotFoundError("numpy")):
            with self.assertRaises(PackageNotFoundError):
                retriever.get_metadata()

    def test_keyword_metadata_does_not_import_model_libraries(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_FOLDER)
        code = (
            "import sys; from retrieval import build_retriever; "
            "retriever = build_retriever('keyword', sys.argv[1]); "
            "assert retriever.get_metadata()['dependency_versions'] == {}; "
            "assert 'sklearn' not in sys.modules; "
            "assert 'numpy' not in sys.modules; "
            "assert 'gensim' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, str(self.chunks_path)], cwd=self.folder.name,
            env=environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
