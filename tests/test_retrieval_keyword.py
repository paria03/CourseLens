"""Check keyword scores, sources and the shared search rules."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from retrieval import build_retriever


PROJECT_FOLDER = Path(__file__).resolve().parents[1]


class KeywordTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.chunks_path = Path(self.folder.name) / "chunks.csv"
        self.write_chunks([
            ["B", "Smoothing, unseen WORDS.", "lecture.pdf", "2", "Smoothing"],
            ["A", "smoothing unseen", "lecture.pdf", "1", ""],
            ["C", "classification words", "other.pdf", "3", "Classification"],
        ])

    def write_chunks(self, rows):
        with self.chunks_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["chunk_id", "text", "document", "page", "topic"])
            writer.writerows(rows)

    def test_overlap_ignores_case_punctuation_and_repeated_words(self):
        retriever = build_retriever("keyword", self.chunks_path)
        matches = retriever.search("UNSEEN, words words!", top_k=10)
        self.assertEqual([match["chunk_id"] for match in matches], ["B", "A", "C"])
        self.assertEqual([match["score"] for match in matches], [2.0, 1.0, 1.0])
        self.assertIsInstance(matches[0]["score"], float)

    def test_sources_metadata_and_result_copies(self):
        retriever = build_retriever("keyword", self.chunks_path)
        match = retriever.search("words")[0]
        self.assertEqual(match["chunk_id"], "B")
        self.assertEqual(match["text"], "Smoothing, unseen WORDS.")
        self.assertEqual(match["document"], "lecture.pdf")
        self.assertEqual(match["page"], 2)
        self.assertEqual(match["topic"], "Smoothing")
        match["text"] = "changed by the caller"
        self.assertEqual(retriever.search("words")[0]["text"], "Smoothing, unseen WORDS.")

    def test_ties_and_top_k(self):
        retriever = build_retriever("keyword", str(self.chunks_path))
        matches = retriever.search("smoothing", top_k=10)
        self.assertEqual([match["chunk_id"] for match in matches], ["A", "B"])
        self.assertEqual(len(retriever.search("smoothing", top_k=1)), 1)

    def test_blank_punctuation_and_no_overlap(self):
        retriever = build_retriever("keyword", self.chunks_path)
        for question in ["", "  ", "?!", "zxqvnonexistenttoken"]:
            with self.subTest(question=question):
                self.assertEqual(retriever.search(question), [])

    def test_invalid_inputs(self):
        retriever = build_retriever("keyword", self.chunks_path)
        for top_k in [0, -1, 1.5, True, "3"]:
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                retriever.search("smoothing", top_k)
        with self.assertRaises(TypeError):
            retriever.search(None)

    def test_invalid_corpus(self):
        for rows in [
            [],
            [["A", "text", "lecture.pdf", "1", ""], ["A", "text", "lecture.pdf", "2", ""]],
            [["A", "", "lecture.pdf", "1", ""]],
            [["A", "text", "", "1", ""]],
            [["A", "text", "lecture.pdf", "zero", ""]],
            [["A", "text", "lecture.pdf", "0", ""]],
        ]:
            self.write_chunks(rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                build_retriever("keyword", self.chunks_path)
        self.chunks_path.write_text("chunk_id,text\nA,smoothing\n")
        with self.assertRaises(ValueError):
            build_retriever("keyword", self.chunks_path)

    def test_malformed_csv_is_rejected(self):
        bad_csvs = [
            "chunk_id,text,document,page,text\nA,first,lecture.pdf,1,second\n",
            "chunk_id,text,document,page,topic,topic\nA,text,lecture.pdf,1,one,two\n",
            "chunk_id,text,document,page\nA,cat,lecture.pdf,1,extra\n",
            "chunk_id,text,document,page,topic\nA,cat,lecture.pdf,1\n",
            'chunk_id,text,document,page\nA,"cat,lecture.pdf,1\n',
            'chunk_id,text,document,page\nA,"cat"oops,lecture.pdf,1\n',
        ]
        for bad_csv in bad_csvs:
            self.chunks_path.write_text(bad_csv)
            with self.subTest(csv=bad_csv), self.assertRaises(ValueError):
                build_retriever("keyword", self.chunks_path)

    def test_blank_column_names_are_rejected(self):
        for name in ["", "   ", "\t"]:
            self.chunks_path.write_text(
                f"chunk_id,text,document,page,{name}\nA,cat,lecture.pdf,1,value\n"
            )
            with self.subTest(header=name), self.assertRaisesRegex(ValueError, "nonempty column names"):
                build_retriever("keyword", self.chunks_path)

    def test_blank_metadata_and_quoted_multiline_text_are_valid(self):
        text = 'cat, "dog"\nsmoothing'
        self.write_chunks([["A", text, "lecture.pdf", "1", ""]])
        retriever = build_retriever("keyword", self.chunks_path)
        match = retriever.search("cat")[0]
        self.assertEqual(match["topic"], "")
        self.assertEqual(match["text"], text)

    def test_default_path_and_old_csv_without_metadata(self):
        self.chunks_path.write_text(
            "chunk_id,text,document,page\nA,smoothing,lecture.pdf,1\n"
        )
        retriever = build_retriever("keyword", self.chunks_path)
        self.assertEqual(retriever.search("smoothing")[0]["chunk_id"], "A")
        previous_folder = Path.cwd()
        try:
            os.chdir(self.folder.name)
            retriever = build_retriever("keyword")
            self.assertTrue(retriever.search("smoothing"))
        finally:
            os.chdir(previous_folder)

    def test_keyword_does_not_load_tfidf_libraries(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_FOLDER)
        code = (
            "import sys; from retrieval import build_retriever; "
            "retriever = build_retriever('keyword', sys.argv[1]); "
            "assert retriever.search('smoothing'); "
            "assert 'sklearn' not in sys.modules; "
            "assert 'tfidf_retrieval' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, str(self.chunks_path)],
            cwd=self.folder.name, env=environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
