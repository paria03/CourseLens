"""Check the public configuration metadata without downloading models."""

import csv
from importlib.metadata import PackageNotFoundError, version
import json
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


class MetadataTests(unittest.TestCase):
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
