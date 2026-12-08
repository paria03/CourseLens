"""Check answer-review bookkeeping with synthetic passages and responses."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from evaluation.review_answers import summarize_run


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
TRAIL = {"chunk_id": "trail", "document": "Toy Map.pdf", "page": 1}
PARK = {"chunk_id": "park", "document": "Toy Map.pdf", "page": 2}
PASSAGES = [
    {**TRAIL, "text": "The blue trail crosses the creek.", "score": 0.0},
    {**PARK, "text": "The park has a picnic area.", "score": 0.0},
]


def answer_case(case_id="SYN01"):
    return {
        "case_id": case_id,
        "question": "Which trail crosses the creek?",
        "category": "supported",
        "expected_status": "answered",
        "passages": PASSAGES,
        "evidence_chunk_ids": ["trail"],
        "response": {"status": "answered", "answer": "The blue trail crosses it.", "sources": [TRAIL]},
        "review": {
            "factual_support": True,
            "unsupported_claims": [],
            "claim_citation_support": [
                {"claim": "The blue trail crosses the creek.", "chunk_ids": ["trail"],
                 "supported": True, "contributing_chunk_ids": ["trail"]},
            ],
        },
    }


def run_record(*cases):
    return {
        "mode": "mocked",
        "provider": "fixture",
        "model": "fixture-v1",
        "prompt_version": "synthetic-v1",
        "retriever": "fixture",
        "cases": list(cases),
    }


class QAReviewTests(unittest.TestCase):
    def test_cli_summarizes_one_record_without_modifying_it(self):
        record = json.dumps(run_record(answer_case()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic-mock.json"
            path.write_text(record, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(PROJECT_FOLDER / "evaluation/review_answers.py"), str(path)],
                cwd=folder, check=True, capture_output=True, text=True,
            )
            self.assertEqual(path.read_text(encoding="utf-8"), record)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["mode"], "mocked")
        self.assertEqual(summary["provider"], "fixture")
        self.assertEqual(summary["model"], "fixture-v1")
        self.assertEqual(summary["prompt_version"], "synthetic-v1")
        self.assertEqual(summary["retriever"], "fixture")
        self.assertEqual(summary["exact_source_matches"], {"count": 1, "denominator": 1})
        self.assertEqual(summary["supported_answers"], {"count": 1, "denominator": 1, "pending": 0})
        self.assertEqual(summary["citation_passes"], {"count": 1, "denominator": 1, "pending": 0})

    def test_citation_requires_exact_chunk_document_and_integer_page(self):
        for changes in ({"chunk_id": "withheld"}, {"document": "Other Map.pdf"},
                        {"page": 2}, {"page": "1"}, {"page": 1.0}, {"page": True}):
            with self.subTest(changes=changes):
                case = answer_case()
                case["response"]["sources"] = [{**TRAIL, **changes}]
                summary = summarize_run(run_record(case))
                self.assertEqual(summary["exact_source_matches"], {"count": 0, "denominator": 1})
                self.assertEqual(len(summary["cases"][0]["source_errors"]), 1)
                self.assertEqual(summary["cases"][0]["missing_evidence_chunk_ids"], ["trail"])
                self.assertFalse(summary["cases"][0]["citation_pass"])

    def test_exact_metadata_does_not_prove_claim_citation_support(self):
        case = answer_case()
        case["response"]["sources"] = [TRAIL, PARK]
        # The picnic-area passage has correct metadata and supports no answer claim.
        summary = summarize_run(run_record(case))
        self.assertEqual(summary["exact_source_matches"], {"count": 2, "denominator": 2})
        self.assertTrue(summary["cases"][0]["supported_answer"])
        self.assertFalse(summary["cases"][0]["citation_pass"])

        case["response"]["sources"] = [TRAIL]
        case["response"]["answer"] += " It takes thirty minutes."
        case["review"]["factual_support"] = False
        case["review"]["unsupported_claims"] = ["It takes thirty minutes."]
        case["review"]["claim_citation_support"].append(
            {"claim": "It takes thirty minutes.", "chunk_ids": ["trail"], "supported": False}
        )
        summary = summarize_run(run_record(case))
        self.assertFalse(summary["cases"][0]["supported_answer"])
        self.assertFalse(summary["cases"][0]["citation_pass"])
        self.assertEqual(summary["answers_with_unsupported_claims"], {"count": 1, "denominator": 1, "pending": 0})

    def test_fixed_passages_requires_frozen_evidence_and_expected_status(self):
        case = answer_case()
        record = {**run_record(case), "retriever": "fixed_passages"}
        with tempfile.TemporaryDirectory() as folder:
            definitions = Path(folder) / "qa_cases.csv"
            definitions.write_text(
                "case_id,expected_status,evidence_chunk_ids\nSYN01,answered,trail\n", encoding="utf-8"
            )
            with patch("evaluation.review_answers.FROZEN_QA_CASES", definitions):
                self.assertTrue(summarize_run(record)["cases"][0]["citation_pass"])
                del case["evidence_chunk_ids"]
                for retriever in ("fixed_passage", "fixed-passages", "unknown"):
                    with self.subTest(retriever=retriever), self.assertRaisesRegex(ValueError, "retriever must be"):
                        summarize_run({**record, "retriever": retriever})
                with self.assertRaisesRegex(ValueError, "frozen QA case and requires fixed_passages"):
                    summarize_run({**record, "retriever": "fixture"})
                with self.assertRaisesRegex(ValueError, "evidence_chunk_ids must match"):
                    summarize_run(record)
                for ids in ([], ["park"], ["trail", "park"], ["trail", "trail"]):
                    with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "evidence_chunk_ids must match"):
                        case["evidence_chunk_ids"] = ids
                        summarize_run(record)
                case["expected_status"] = "insufficient_evidence"
                with self.assertRaisesRegex(ValueError, "expected_status differs"):
                    summarize_run(record)
                case["case_id"] = "UNKNOWN"
                with self.assertRaisesRegex(ValueError, "is not a frozen QA case"):
                    summarize_run(record)

    def test_grouped_irrelevant_citation_requires_its_own_contribution(self):
        case = answer_case()
        case["response"]["sources"] = [TRAIL, PARK]
        claim = case["review"]["claim_citation_support"][0]
        claim["chunk_ids"] = ["trail", "park"]
        report = summarize_run(run_record(case))
        self.assertEqual(report["exact_source_matches"], {"count": 2, "denominator": 2})
        self.assertIs(report["cases"][0]["citation_pass"], False)
        del claim["contributing_chunk_ids"]
        self.assertIsNone(summarize_run(run_record(case))["cases"][0]["citation_pass"])

    def test_citation_fails_when_pending_claim_cannot_confirm_its_contribution(self):
        case = answer_case()
        case["response"]["sources"] = [TRAIL, PARK]
        claims = case["review"]["claim_citation_support"]
        claims[0]["chunk_ids"] = ["trail", "park"]
        unfinished = {"claim": "There is a creek on the map.", "chunk_ids": ["trail"], "supported": True}
        claims.append(unfinished)
        self.assertIs(summarize_run(run_record(case))["cases"][0]["citation_pass"], False)
        unfinished["chunk_ids"].append("park")
        self.assertIsNone(summarize_run(run_record(case))["cases"][0]["citation_pass"])

    def test_duplicate_citations_are_reported_and_raw_response_is_preserved(self):
        case = answer_case()
        case["response"]["sources"] = [TRAIL, dict(TRAIL)]
        record = run_record(case)
        raw = json.dumps(record)
        report = summarize_run(record)
        self.assertEqual(json.dumps(record), raw)
        self.assertEqual(report["exact_source_matches"], {"count": 2, "denominator": 2})
        self.assertEqual(report["cases"][0]["duplicate_sources"], [
            {"source_number": 2, "first_source_number": 1, "chunk_id": "trail"},
        ])
        self.assertIs(report["cases"][0]["citation_pass"], False)

    def test_passages_require_retrieval_fields_and_finite_scores(self):
        for field in ("chunk_id", "text", "document", "page", "score"):
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, field):
                case = answer_case()
                case["passages"] = [{key: value for key, value in PASSAGES[0].items() if key != field}]
                summarize_run(run_record(case))
        for score in (True, None, "0.5", float("nan"), float("inf"), float("-inf")):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "finite numeric score"):
                case = answer_case()
                case["passages"] = [{**PASSAGES[0], "score": score}]
                summarize_run(run_record(case))
        case = answer_case()
        case["passages"] = [{**PASSAGES[0], "score": -0.5, "slide_title": "Trails"}]
        self.assertIs(summarize_run(run_record(case))["cases"][0]["citation_pass"], True)

    def test_malformed_errors_remain_in_the_error_tally(self):
        for response in ({"answer": " ", "sources": [TRAIL]}, {"answer": None, "sources": "bad"}, {}):
            with self.subTest(response=response):
                case = answer_case()
                case["response"] = {"status": "error", **response}
                report = summarize_run(run_record(case))
                self.assertEqual(report["errors"], {"count": 1, "denominator": 1, "pending": 0})
                self.assertEqual(report["cases"][0]["response_errors"], [
                    "error response must include a nonblank message",
                    "error response must have an empty sources list",
                ])

    def test_documented_interaction_example_captures_qa_inputs_and_raw_output(self):
        docs = (PROJECT_FOLDER / "docs/evaluation.md").read_text(encoding="utf-8")
        example = docs.split("### Synthetic turn log example", 1)[1].split("```", 2)[1]
        turn = json.loads(example.removeprefix("json\n"))
        self.assertEqual(turn["input"], "Which one crosses it?")
        self.assertEqual(turn["qa_question"], "Which trail crosses the creek?")
        self.assertIsNone(turn["history"])
        passage, = turn["passages"]
        self.assertEqual(set(passage), {"chunk_id", "text", "document", "page", "score"})
        self.assertEqual(turn["response"], {
            "status": "answered", "answer": "The blue trail crosses the creek.",
            "sources": [{key: passage[key] for key in ("chunk_id", "document", "page")}],
        })

    def test_denominators_keep_errors_missing_citations_and_pending_reviews(self):
        pending = answer_case()
        del pending["review"]
        missing = answer_case("SYN02")
        missing["response"]["sources"] = []
        error = answer_case("SYN03")
        error["response"] = {"status": "error", "answer": "Provider timed out.", "sources": []}
        refusal = {
            "case_id": "SYN04",
            "question": "Which trail is closed today?",
            "category": "corpus_unsupported",
            "expected_status": "insufficient_evidence",
            "passages": PASSAGES,
            "response": {"status": "insufficient_evidence", "answer": "The map gives no closures.", "sources": []},
            "review": {"appropriate_refusal": True},
        }
        cited_refusal = {**refusal, "case_id": "SYN05", "response": {**refusal["response"], "sources": [TRAIL]}}
        ambiguous = {
            **refusal, "case_id": "SYN06", "category": "ambiguous", "question": "Is it nearby?",
            "passages": [], "response": {**refusal["response"], "answer": "The question's referent is unclear."},
            "review": {},
        }
        summary = summarize_run(run_record(pending, missing, error, refusal, cited_refusal, ambiguous))
        self.assertEqual(summary["status_matches"], {"count": 5, "denominator": 6, "pending": 0})
        self.assertEqual(summary["errors"], {"count": 1, "denominator": 6, "pending": 0})
        self.assertEqual(summary["supported_answers"], {"count": 1, "denominator": 3, "pending": 1})
        self.assertEqual(summary["citation_passes"], {"count": 0, "denominator": 3, "pending": 1})
        self.assertEqual(summary["appropriate_refusals"], {"count": 1, "denominator": 3, "pending": 1})
        self.assertEqual(summary["refusals_by_category"], {
            "ambiguous": {"count": 0, "denominator": 1, "pending": 1},
            "corpus_unsupported": {"count": 1, "denominator": 2, "pending": 0},
        })
        self.assertEqual(summary["answers_with_unsupported_claims"], {"count": 0, "denominator": 2, "pending": 1})

    def test_run_requires_one_mode_and_unique_case_ids(self):
        with self.assertRaisesRegex(ValueError, "mode must be mocked or real_provider"):
            summarize_run({**run_record(), "mode": "mixed"})
        with self.assertRaisesRegex(ValueError, "duplicate case_id SYN01"):
            summarize_run(run_record(answer_case(), answer_case()))


if __name__ == "__main__":
    unittest.main()
