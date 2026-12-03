"""Validate the audited development CSVs against their freeze manifest."""

import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path


PROJECT_FOLDER = Path(__file__).resolve().parents[1]


class CorpusAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest_path = PROJECT_FOLDER / "docs/data_manifest.json"
        cls.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def read_csv(self, relative_path, columns):
        with (PROJECT_FOLDER / relative_path).open(
            encoding="utf-8", newline=""
        ) as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames, columns)
            rows = list(reader)
        for row in rows:
            self.assertNotIn(None, row)
            self.assertTrue(all(value and value.strip() for value in row.values()))
        return rows

    def read_chunks(self):
        return self.read_csv(
            "data/chunks.csv", ["chunk_id", "text", "document", "page", "n_words"]
        )

    def test_manifest_counts_and_hashes(self):
        for relative_path, info in self.manifest["files"].items():
            with self.subTest(path=relative_path):
                path = PROJECT_FOLDER / relative_path
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(actual_hash, info["sha256"])
                with path.open(encoding="utf-8", newline="") as file:
                    self.assertEqual(sum(1 for _ in csv.DictReader(file)), info["rows"])

    def test_chunks_cover_source_pages_and_have_accurate_word_counts(self):
        chunks = self.read_chunks()
        sources = {pdf["document"]: pdf for pdf in self.manifest["source_pdfs"]}
        self.assertEqual(
            Counter(chunk["document"] for chunk in chunks),
            {document: pdf["chunks"] for document, pdf in sources.items()},
        )

        expected_ids = set()
        for pdf in sources.values():
            for page in range(1, pdf["pages"] + 1):
                if page not in pdf["excluded_pages"]:
                    expected_ids.add(f"L{pdf['lecture']}_p{page:02d}")

        ids = [chunk["chunk_id"] for chunk in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), expected_ids)
        normalized_text = {" ".join(chunk["text"].casefold().split()) for chunk in chunks}
        self.assertEqual(len(normalized_text), len(chunks))
        for chunk in chunks:
            with self.subTest(chunk=chunk["chunk_id"]):
                lecture = sources[chunk["document"]]["lecture"]
                self.assertEqual(chunk["chunk_id"], f"L{lecture}_p{int(chunk['page']):02d}")
                self.assertEqual(int(chunk["n_words"]), len(chunk["text"].split()))

    def test_question_ids_types_and_gold_links(self):
        chunks = {chunk["chunk_id"]: chunk for chunk in self.read_chunks()}
        questions = self.read_csv(
            "data/questions.csv",
            ["question_id", "question", "question_type", "document", "page", "correct_chunk_id"],
        )
        info = self.manifest["files"]["data/questions.csv"]
        ids = [question["question_id"] for question in questions]
        self.assertEqual(ids, [f"Q{number:02d}" for number in range(1, info["rows"] + 1)])
        self.assertEqual(Counter(q["question_type"] for q in questions), info["by_question_type"])
        self.assertEqual(
            Counter(q["correct_chunk_id"][1:3] for q in questions), info["by_lecture"]
        )
        for question in questions:
            with self.subTest(question=question["question_id"]):
                self.assertIn(question["correct_chunk_id"], chunks)
                gold = chunks[question["correct_chunk_id"]]
                self.assertEqual(question["document"], gold["document"])
                self.assertEqual(question["page"], gold["page"])


if __name__ == "__main__":
    unittest.main()
