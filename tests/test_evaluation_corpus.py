"""Validate the audited corpus and evaluation datasets against their freeze manifest."""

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

    def read_csv(self, relative_path, columns, optional=()):
        with (PROJECT_FOLDER / relative_path).open(
            encoding="utf-8", newline=""
        ) as file:
            reader = csv.DictReader(file, strict=True)
            self.assertEqual(reader.fieldnames, columns)
            rows = list(reader)
        for row in rows:
            self.assertNotIn(None, row)
            self.assertNotIn(None, row.values())
            self.assertTrue(all(value.strip() for key, value in row.items()
                                if key not in optional))
        return rows

    def read_chunks(self):
        required = ["chunk_id", "text", "document", "page", "n_words"]
        columns = self.manifest["files"]["data/chunks.csv"].get("columns", required)
        optional = ["slide_title", "section", "topic"]
        self.assertEqual(columns[:len(required)], required)
        self.assertEqual(len(columns), len(set(columns)))
        self.assertTrue(set(columns[len(required):]).issubset(optional))
        return self.read_csv("data/chunks.csv", columns, optional)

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

    def check_question_split(self, relative_path, prefix):
        chunks = {chunk["chunk_id"]: chunk for chunk in self.read_chunks()}
        questions = self.read_csv(
            relative_path,
            ["question_id", "question", "question_type", "document", "page", "correct_chunk_id"],
        )
        info = self.manifest["files"][relative_path]
        ids = [question["question_id"] for question in questions]
        self.assertEqual(ids, [f"{prefix}{number:02d}" for number in range(1, info["rows"] + 1)])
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

        return questions

    def test_question_ids_types_and_gold_links(self):
        self.check_question_split("data/questions.csv", "Q")

    def test_heldout_ids_types_and_gold_links(self):
        development = self.check_question_split("data/questions.csv", "Q")
        heldout = self.check_question_split("data/questions_heldout.csv", "H")
        self.assertEqual(len(heldout), 20)
        self.assertEqual(Counter((q["correct_chunk_id"][1:3], q["question_type"])
                                 for q in heldout), {
            ("03", "direct"): 5, ("03", "paraphrased"): 5,
            ("04", "direct"): 5, ("04", "paraphrased"): 5,
        })
        dev_prompts = {" ".join(q["question"].casefold().split()) for q in development}
        held_prompts = {" ".join(q["question"].casefold().split()) for q in heldout}
        self.assertEqual(len(held_prompts), len(heldout))
        self.assertFalse(dev_prompts & held_prompts)

    def test_passage_metadata_matches_manifest(self):
        chunks = self.read_chunks()
        metadata = self.manifest["metadata"]
        fields = metadata["optional_columns"]
        self.assertEqual(set(fields), {"slide_title", "section", "topic"})
        self.assertEqual(metadata["indexed_field"], "text")
        for field in fields:
            self.assertTrue(all(field in row for row in chunks))
            self.assertEqual(sum(bool(row[field].strip()) for row in chunks),
                             metadata["filled_counts"][field])
        # Blank slide titles are allowed; sections/topics in this version are reviewed.
        topic_sections = {}
        for row in chunks:
            with self.subTest(chunk=row["chunk_id"]):
                self.assertTrue(row["section"].strip())
                self.assertTrue(row["topic"].strip())
                topic = (row["document"], row["topic"])
                section = topic_sections.setdefault(topic, row["section"])
                self.assertEqual(section, row["section"])

    def test_qa_case_ids_and_evidence_links(self):
        chunk_ids = {chunk["chunk_id"] for chunk in self.read_chunks()}
        cases = self.read_csv("data/qa_cases.csv", [
            "case_id", "question", "category", "expected_status", "passage_ids",
            "evidence_chunk_ids", "expected_behavior", "rationale",
        ], optional=("passage_ids", "evidence_chunk_ids"))
        info = self.manifest["files"]["data/qa_cases.csv"]
        self.assertEqual([c["case_id"] for c in cases],
                         [f"QA{i:02d}" for i in range(1, info["rows"] + 1)])
        self.assertEqual(Counter(c["category"] for c in cases), info["by_category"])
        self.assertEqual(Counter(c["expected_status"] for c in cases),
                         info["by_expected_status"])
        for case in cases:
            with self.subTest(case=case["case_id"]):
                passages = case["passage_ids"].split()
                evidence = case["evidence_chunk_ids"].split()
                self.assertEqual(len(passages), len(set(passages)))
                self.assertEqual(len(evidence), len(set(evidence)))
                self.assertTrue(set(passages + evidence).issubset(chunk_ids))
                if case["expected_status"] == "answered":
                    self.assertTrue(evidence)
                    self.assertTrue(set(evidence).issubset(passages))
                elif case["category"] == "insufficient_context":
                    self.assertTrue(evidence)
                    self.assertFalse(set(evidence) & set(passages))
                else:
                    self.assertEqual(case["expected_status"], "insufficient_evidence")
                    self.assertFalse(evidence)


if __name__ == "__main__":
    unittest.main()
