"""Check the public interface and compatibility with our existing baseline."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from retrieval import available_methods, build_retriever


PROJECT_FOLDER = Path(__file__).resolve().parents[1]


class RetrievalInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.chunks_path = Path(self.folder.name) / "chunks.csv"
        # Identical texts make the tie rule observable regardless of CSV order.
        self.write_chunks([
            ["B", "smoothing unseen words", "lecture.pdf", "2"],
            ["A", "smoothing unseen words", "lecture.pdf", "1"],
            ["C", "classification spam", "other.pdf", "3"],
        ])

    def write_chunks(self, rows):
        with self.chunks_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["chunk_id", "text", "document", "page"])
            writer.writerows(rows)

    def test_only_implemented_methods_are_available(self):
        methods = available_methods()
        self.assertEqual(methods, ["keyword", "tfidf", "word_embeddings", "sentence_transformer"])
        methods.append("not_a_real_method")
        self.assertEqual(available_methods(), ["keyword", "tfidf", "word_embeddings", "sentence_transformer"])
        with self.assertRaises(ValueError):
            build_retriever("unknown")

    def test_custom_corpus_sources_and_ties(self):
        retriever = build_retriever("tfidf", self.chunks_path)
        matches = retriever.search("smoothing", top_k=10)
        self.assertEqual([match["chunk_id"] for match in matches], ["A", "B"])
        self.assertEqual(matches[0]["page"], 1)
        self.assertEqual(matches[0]["document"], "lecture.pdf")
        self.assertEqual(matches[0]["text"], "smoothing unseen words")
        self.assertIsInstance(matches[0]["score"], float)
        self.assertEqual(len(retriever.search("smoothing", top_k=1)), 1)

    def test_empty_oov_and_invalid_inputs(self):
        retriever = build_retriever("tfidf", str(self.chunks_path))
        for question in ["", "  ", "zxqvnonexistenttoken", "?!"]:
            with self.subTest(question=question):
                self.assertEqual(retriever.search(question), [])
        for top_k in [0, -1, 1.5, True, "3"]:
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                retriever.search("smoothing", top_k)
        with self.assertRaises(TypeError):
            retriever.search(None)

    def test_invalid_corpus_fails_before_search(self):
        for rows in [
            [],
            [["A", "text", "lecture.pdf", "1"], ["A", "text", "lecture.pdf", "2"]],
            [["A", "", "lecture.pdf", "1"]],
            [["A", "text", "", "1"]],
            [["A", "text", "lecture.pdf", "page one"]],
            [["A", "text", "lecture.pdf", "0"]],
        ]:
            self.write_chunks(rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                build_retriever("tfidf", self.chunks_path)
        self.chunks_path.write_text("chunk_id,text\nA,smoothing\n")
        with self.assertRaises(ValueError):
            build_retriever("tfidf", self.chunks_path)

    def test_default_corpus_is_independent_of_working_directory(self):
        previous_folder = Path.cwd()
        try:
            os.chdir(self.folder.name)
            retriever = build_retriever()
            self.assertTrue(retriever.search("smoothing"))
        finally:
            os.chdir(previous_folder)

    def test_import_does_not_load_the_model_or_legacy_script(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_FOLDER)
        code = (
            "import sys; import retrieval; import retrievers; "
            "assert 'sklearn' not in sys.modules; "
            "assert 'gensim' not in sys.modules; "
            "assert 'sentence_transformers' not in sys.modules; "
            "assert 'torch' not in sys.modules; "
            "assert 'tfidf_retrieval' not in sys.modules; "
            "assert retrieval.available_methods() == ['keyword', 'tfidf', 'word_embeddings', 'sentence_transformer']"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=self.folder.name,
            env=environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_all_existing_questions_keep_the_original_scores_and_ranking(self):
        from tfidf_retrieval import build_index, load_chunks, search

        chunks = load_chunks()
        vectorizer, vectors = build_index(chunks)
        retriever = build_retriever()
        vocabulary_before = retriever.vectorizer.vocabulary_.copy()
        with (PROJECT_FOLDER / "data/questions.csv").open(newline="") as file:
            questions = list(csv.DictReader(file))
        for question in questions:
            with self.subTest(question_id=question["question_id"]):
                old_matches = search(question["question"], chunks, vectorizer, vectors)
                new_matches = retriever.search(question["question"])
                expected = []
                for match in old_matches:
                    match = match.copy()
                    match["page"] = int(match["page"])
                    expected.append(match)
                self.assertEqual(new_matches, expected)
        self.assertEqual(retriever.vectorizer.vocabulary_, vocabulary_before)


if __name__ == "__main__":
    unittest.main()
