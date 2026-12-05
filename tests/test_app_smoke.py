"""Smoke tests for app.py. Fixture corpora here are test-only, never shown in the UI."""

import csv
from pathlib import Path
import tempfile
import unittest

import app

PROJECT_FOLDER = Path(__file__).resolve().parents[1]


def write_fixture(path, rows, extra_fields=()):
    fields = ["chunk_id", "text", "document", "page", *extra_fields]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


class AppSmokeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "fixture_chunks.csv"
        write_fixture(self.path, [
            ["F1", "smoothing handles unseen words", "fixture-a.pdf", "1"],
            ["F2", "naive bayes classification of spam", "fixture-b.pdf", "2"],
        ])
        app._RETRIEVER_CACHE.clear()

    def test_real_corpus_search(self):
        response = app.run_search("Why do we use smoothing?", "tfidf", 3)
        self.assertEqual(response["status"], "ok")
        self.assertLessEqual(len(response["results"]), 3)
        first = response["results"][0]
        for field in ("chunk_id", "document", "page", "text", "score"):
            self.assertIn(field, first)
        self.assertIsInstance(first["page"], int)
        self.assertEqual(len(app.lecture_scope()), 2)

    def test_methods_come_from_available_methods(self):
        for method in ("keyword", "word_embeddings", "sentence_transformer"):
            if method not in app.available_methods():
                response = app.run_search("smoothing", method, 3, self.path)
                self.assertEqual(response["status"], "unavailable_method")

    def test_empty_and_no_match(self):
        self.assertEqual(app.run_search("   ", "tfidf", 3, self.path)["status"], "empty_question")
        self.assertEqual(app.run_search("zzzz qqqq", "tfidf", 3, self.path)["status"], "no_matches")

    def test_loading_error(self):
        response = app.run_search("smoothing", "tfidf", 3, Path(self.folder.name) / "missing.csv")
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["results"], [])

    def test_cache_reuses_and_rebuilds_on_change(self):
        first = app.get_retriever("tfidf", self.path)
        self.assertIs(first, app.get_retriever("tfidf", self.path))
        write_fixture(self.path, [["F3", "smoothing again with more words", "fixture-a.pdf", "3"]])
        self.assertIsNot(first, app.get_retriever("tfidf", self.path))

    def test_optional_metadata(self):
        write_fixture(self.path, [
            ["F1", "smoothing handles unseen words", "fixture-a.pdf", "1", "Add-one smoothing", "", "Smoothing"],
        ], extra_fields=("slide_title", "section", "topic"))
        result = app.run_search("smoothing", "tfidf", 3, self.path)["results"][0]
        self.assertEqual(result["metadata"],
                         [("Slide title", "Add-one smoothing"), ("Topic (editorial)", "Smoothing")])
        no_meta = app.format_match(1, {"chunk_id": "X", "document": "d", "page": 1,
                                       "score": 0.5, "text": "t"})
        self.assertEqual(no_meta["metadata"], [])


class StreamlitRenderTest(unittest.TestCase):
    def test_app_renders_and_searches(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed")
        at = AppTest.from_file(str(PROJECT_FOLDER / "app.py"), default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox[0].options, [app.METHOD_LABELS[m] for m in app.available_methods()])
        at.text_input[0].input("Why do we use smoothing?")
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.subheader), 1)


if __name__ == "__main__":
    unittest.main()
