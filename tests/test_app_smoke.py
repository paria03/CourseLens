"""Smoke tests for app.py. Fixture corpora here are test-only, never shown in the UI."""

import csv
import os
from pathlib import Path
import re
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


class ReviewRegressionTests(unittest.TestCase):
    """Regression tests for the PR #37 review findings."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "fixture_chunks.csv"
        app._RETRIEVER_CACHE.clear()

    def test_cache_detects_same_size_same_mtime_change(self):
        # Two corpora with identical byte length; only the content differs.
        write_fixture(self.path, [["F1", "smoothing alpha", "fixture-a.pdf", "1"]])
        stat = self.path.stat()
        first = app.run_search("smoothing", "tfidf", 1, self.path)["results"][0]
        write_fixture(self.path, [["F2", "smoothing betaa", "fixture-b.pdf", "2"]])
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(self.path.stat().st_size, stat.st_size)
        self.assertEqual(self.path.stat().st_mtime_ns, stat.st_mtime_ns)
        second = app.run_search("smoothing", "tfidf", 1, self.path)["results"][0]
        self.assertEqual(first["chunk_id"], "F1")
        self.assertEqual(second["chunk_id"], "F2")
        self.assertEqual(second["document"], "fixture-b.pdf")

    def test_latex_text_is_preserved_exactly(self):
        latex = (r"P(w_i \mid w_{i-1}) = $\frac{c(w_{i-1} w_i)}{c(w_{i-1})}$ "
                 r"and *k* in add-k; \sum_{i=1}^{N} # | ~ < >")
        escaped = app.escape_markdown(latex)
        # Every special character is escaped, and unescaping restores the original.
        self.assertIsNone(re.search(r"(?<!\\)[$*_{}#|~<>]", escaped.replace("\\\\", "")))
        self.assertEqual(re.sub(r"\\(.)", r"\1", escaped), latex)

    def test_non_utf8_corpus_is_handled(self):
        self.path.write_bytes("chunk_id,text,document,page\nX,caf\xe9 smoothing,d.pdf,1\n".encode("latin-1"))
        with self.assertRaises(ValueError):  # UnicodeDecodeError, caught in main()
            app.lecture_scope(self.path)
        self.assertEqual(app.run_search("smoothing", "tfidf", 3, self.path)["status"], "error")

    def test_app_requirements_do_not_include_root(self):
        lines = (PROJECT_FOLDER / "requirements-app.txt").read_text().splitlines()
        includes = [line for line in lines if line.strip().startswith(("-r", "--requirement"))]
        self.assertEqual(includes, [])


class LiteralPassageRenderTest(unittest.TestCase):
    """Regression for the #37 re-review: indented LaTeX must not become a code block."""

    def test_indented_latex_passage_renders_verbatim(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # The script below points app at the fixture; restore the real corpus after.
        self.addCleanup(setattr, app, "DEFAULT_CHUNKS", app.DEFAULT_CHUNKS)
        path = Path(folder.name) / "fixture_chunks.csv"
        passage = ("Add-one smoothing:\n"
                   "    \\(P(w_i \\mid w_{i-1}) = \\frac{c(w_{i-1} w_i) + 1}{c(w_{i-1}) + V}\\)\n"
                   "        *k* in add_k # not a heading")
        write_fixture(path, [["F1", passage, "fixture.pdf", "1"]])

        def script(chunks_path):
            import app as module
            module.DEFAULT_CHUNKS = __import__("pathlib").Path(chunks_path)
            module.main()

        at = AppTest.from_function(script, args=(str(path),), default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        at.text_input[0].input("smoothing")
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual([element.value for element in at.text], [passage])
        self.assertEqual(len(at.code), 0)  # nothing was turned into a code block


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
        # Passage bodies are rendered as literal text, identical to the corpus.
        passages = [r["text"] for r in
                    app.run_search("Why do we use smoothing?", app.available_methods()[0], 3)["results"]]
        self.assertEqual([element.value for element in at.text], passages)


class GroundedAnswerTests(unittest.TestCase):
    """Issue #14: the answer step uses the shown passages and the searched method."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "fixture_chunks.csv"
        write_fixture(self.path, [
            ["F1", "smoothing handles unseen words", "fixture-a.pdf", "1", "Add-one", "", "Smoothing"],
            ["F2", "naive bayes classification of spam", "fixture-b.pdf", "2", "", "", ""],
        ], extra_fields=("slide_title", "section", "topic"))
        app._RETRIEVER_CACHE.clear()

    def test_passages_keep_score_and_metadata(self):
        results = app.run_search("smoothing", "tfidf", 3, self.path)["results"]
        passages = app.passages_for_answer(results)
        self.assertEqual(passages[0]["chunk_id"], "F1")
        self.assertEqual(passages[0]["slide_title"], "Add-one")
        self.assertEqual(passages[0]["topic"], "Smoothing")
        self.assertNotIn("section", passages[0])
        self.assertIsInstance(passages[0]["score"], float)

    def test_answer_uses_searched_method_and_shown_passages(self):
        results = app.run_search("smoothing", "tfidf", 3, self.path)["results"]
        calls = []

        def fake(question, passages, method=None, env=None):
            calls.append((question, [p["chunk_id"] for p in passages], method))
            return {"status": "answered", "answer": "x", "sources": [], "error_type": None}

        app.run_answer("  smoothing  ", "tfidf", results, answerer=fake, env={})
        self.assertEqual(calls, [("smoothing", [r["chunk_id"] for r in results], "tfidf")])

    def test_real_qa_states_without_provider(self):
        # No passages -> insufficient; unconfigured provider -> error, never a fallback.
        empty = app.run_answer("smoothing", "tfidf", [], env={})
        self.assertEqual((empty["status"], empty["error_type"]), ("insufficient_evidence", None))
        results = app.run_search("smoothing", "tfidf", 3, self.path)["results"]
        unconfigured = app.run_answer("smoothing", "tfidf", results, env={})
        self.assertEqual((unconfigured["status"], unconfigured["error_type"]), ("error", "configuration"))
        no_key = app.run_answer("smoothing", "tfidf", results, env={
            "COURSELENS_LLM_PROVIDER": "anthropic", "COURSELENS_LLM_MODEL": "m"})
        self.assertEqual(no_key["error_type"], "missing_credentials")


class AnswerRenderTest(unittest.TestCase):
    """Every answer status renders, and the evidence stays visible under it."""

    RESULTS = {
        "answered": {"status": "answered", "answer": "Smoothing $moves$ mass.",
                     "sources": [{"chunk_id": "F1", "document": "fixture.pdf", "page": 1}],
                     "error_type": None},
        "insufficient_evidence": {"status": "insufficient_evidence", "answer": "Not covered.",
                                  "sources": [], "error_type": None},
        "error": {"status": "error", "answer": "No API key.", "sources": [],
                  "error_type": "missing_credentials"},
    }

    def test_each_status_renders_with_evidence(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(setattr, app, "DEFAULT_CHUNKS", app.DEFAULT_CHUNKS)
        self.addCleanup(setattr, app, "answer_question", app.answer_question)
        path = Path(folder.name) / "fixture_chunks.csv"
        write_fixture(path, [["F1", "smoothing handles unseen words", "fixture.pdf", "1"]])

        def script(chunks_path, result):
            import app as module
            module.DEFAULT_CHUNKS = __import__("pathlib").Path(chunks_path)
            module.answer_question = lambda *args, **kwargs: result
            module.main()

        for status, result in self.RESULTS.items():
            with self.subTest(status):
                at = AppTest.from_function(script, args=(str(path), result), default_timeout=60)
                at.run()
                at.text_input[0].input("smoothing")
                at.button[0].click().run()  # search
                self.assertFalse(at.exception)
                answer_button = [b for b in at.button if b.label == "Get grounded answer"][0]
                answer_button.click().run()
                self.assertFalse(at.exception)
                shown = {"answered": at.success, "insufficient_evidence": at.warning,
                         "error": at.error}[status]
                self.assertEqual(len(shown), 1)
                self.assertIn(app.ANSWER_STATUS_LABELS[status], shown[0].value)
                self.assertEqual([t.value for t in at.text], ["smoothing handles unseen words"])
                if status == "answered":
                    self.assertTrue(any("fixture.pdf, page 1" in m.value.replace("\\", "")
                                        for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
