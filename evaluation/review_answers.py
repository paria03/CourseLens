"""Summarize recorded QA responses and manual reviews without running QA."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


ANSWERED = "answered"
REFUSED = "insufficient_evidence"
OUTCOMES = (ANSWERED, REFUSED)
STATUSES = (*OUTCOMES, "error")
RUN_FIELDS = ("mode", "provider", "model", "prompt_version", "retriever")
FROZEN_QA_CASES = Path(__file__).resolve().parents[1] / "data/qa_cases.csv"


def read_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def read_list(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return value


def read_strings(value, field):
    return [read_text(item, field) for item in read_list(value, field)]


def check_sources(passages, sources):
    """Validate passage records and compare each returned citation."""
    supplied = {}
    for passage in passages:
        chunk_id = read_text(passage["chunk_id"], "passage chunk_id")
        read_text(passage["text"], "passage text")
        document = read_text(passage["document"], "passage document")
        page = passage["page"]
        if type(page) is not int or page < 1:
            raise ValueError(f"passage {chunk_id} must have a positive integer page")
        score = passage.get("score")
        if type(score) not in (int, float) or (type(score) is float and not math.isfinite(score)):
            raise ValueError(f"passage {chunk_id} must have a finite numeric score")
        if chunk_id in supplied:
            raise ValueError(f"duplicate supplied chunk_id {chunk_id}")
        supplied[chunk_id] = (document, page)

    errors = []
    duplicates = []
    first_citation = {}
    matched_ids = set()
    for index, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            errors.append({"source_number": index, "problems": ["source must be an object"]})
            continue
        chunk_id = source.get("chunk_id")
        if isinstance(chunk_id, str) and chunk_id.strip():
            first = first_citation.setdefault(chunk_id, index)
            if first != index:
                duplicates.append({"source_number": index, "first_source_number": first, "chunk_id": chunk_id})
        problems = []
        if not isinstance(chunk_id, str) or chunk_id not in supplied:
            problems.append("chunk_id was not supplied")
        else:
            document, page = supplied[chunk_id]
            if source.get("document") != document:
                problems.append("document does not match")
            cited_page = source.get("page")
            if type(cited_page) is not int or cited_page != page:
                problems.append("page must match the supplied integer page")
        if problems:
            errors.append({"source_number": index, "chunk_id": chunk_id, "problems": problems})
        else:
            matched_ids.add(chunk_id)
    return errors, duplicates, matched_ids


def manual_flag(review, field):
    value = review.get(field)
    if value is not None and type(value) is not bool:
        raise ValueError(f"{field} must be true, false, or null")
    return value


def check_claim_review(claims, cited_ids):
    if claims is None:
        return None
    linked_ids = set()
    contributing_ids = set()
    pending_ids = set()
    all_supported = bool(read_list(claims, "claim_citation_support"))
    for claim in claims:
        read_text(claim["claim"], "claim")
        chunk_ids = read_strings(claim["chunk_ids"], "claim chunk_ids")
        supported = claim["supported"]
        if type(supported) is not bool:
            raise ValueError("claim supported must be true or false")
        all_supported &= supported and bool(chunk_ids)
        linked_ids.update(chunk_ids)
        contributions = claim.get("contributing_chunk_ids")
        if contributions is None:
            pending_ids.update(chunk_ids)
        else:
            confirmed = set(read_strings(contributions, "contributing_chunk_ids"))
            all_supported &= bool(confirmed) and confirmed.issubset(chunk_ids)
            contributing_ids.update(confirmed)
    if not all_supported or linked_ids != cited_ids:
        return False
    if cited_ids - (contributing_ids | pending_ids):
        return False
    if pending_ids:
        return None
    return True


def decision(*checks):
    if False in checks:
        return False
    if None in checks:
        return None
    return True


def required_evidence(case, frozen_cases):
    ids = read_strings(case.get("evidence_chunk_ids", []), "evidence_chunk_ids")
    if frozen_cases is not None:
        case_id = case["case_id"]
        if case_id not in frozen_cases:
            raise ValueError(f"{case_id} is not a frozen QA case")
        definition = frozen_cases[case_id]
        if case["expected_status"] != definition["expected_status"]:
            raise ValueError(f"{case_id} expected_status differs from the frozen QA definition")
        if case["expected_status"] == ANSWERED and not ids:
            raise ValueError(f"{case_id} evidence_chunk_ids must match the frozen QA definition")
        if case["expected_status"] == ANSWERED or "evidence_chunk_ids" in case:
            if Counter(ids) != Counter(definition["evidence_chunk_ids"].split()):
                raise ValueError(f"{case_id} evidence_chunk_ids must match the frozen QA definition")
    return set(ids)


def review_case(case, frozen_cases):
    case_id = read_text(case["case_id"], "case_id")
    read_text(case["question"], "question")
    category = read_text(case["category"], "category")
    expected = case["expected_status"]
    if expected not in OUTCOMES:
        raise ValueError("expected_status must be answered or insufficient_evidence")
    required_ids = required_evidence(case, frozen_cases)

    response = case["response"]
    actual = response["status"]
    if actual not in STATUSES:
        raise ValueError("response.status must be answered, insufficient_evidence, or error")
    answer = response.get("answer")
    raw_sources = response.get("sources")
    response_errors = []
    sources = raw_sources
    if actual == "error":
        if not isinstance(answer, str) or not answer.strip():
            response_errors.append("error response must include a nonblank message")
        if not isinstance(raw_sources, list) or raw_sources:
            response_errors.append("error response must have an empty sources list")
        if not isinstance(raw_sources, list):
            sources = []
    else:
        if not isinstance(answer, str):
            raise ValueError("response.answer must be a string")
        sources = read_list(raw_sources, "response.sources")
    passages = read_list(case["passages"], "passages")
    source_errors, duplicate_sources, matched_ids = check_sources(passages, sources)

    review = case.get("review", {})
    factual = manual_flag(review, "factual_support")
    refusal = manual_flag(review, "appropriate_refusal")
    unsupported = review.get("unsupported_claims")
    has_unsupported = None if unsupported is None else bool(read_strings(unsupported, "unsupported_claims"))
    claim_support = check_claim_review(review.get("claim_citation_support"), matched_ids)

    result = {
        "case_id": case_id,
        "category": category,
        "expected_status": expected,
        "actual_status": actual,
        "source_count": len(sources),
        "source_errors": source_errors,
        "duplicate_sources": duplicate_sources,
        "response_errors": response_errors,
    }
    if expected == ANSWERED:
        missing_evidence = sorted(required_ids - matched_ids)
        answered = actual == ANSWERED and bool(answer.strip())
        result.update(
            missing_evidence_chunk_ids=missing_evidence,
            supported_answer=decision(answered, factual, None if has_unsupported is None else not has_unsupported),
            citation_pass=decision(
                answered and bool(sources) and not source_errors and not duplicate_sources and not missing_evidence,
                claim_support,
            ),
        )
    else:
        result["appropriate_refusal"] = decision(actual == REFUSED and bool(answer.strip()) and not sources,
                                                 refusal)
    if actual == ANSWERED:
        result["has_unsupported_claims"] = has_unsupported
    return result


def tally(outcomes):
    outcomes = list(outcomes)
    return {"count": outcomes.count(True), "denominator": len(outcomes), "pending": outcomes.count(None)}


def summarize_run(run):
    metadata = {field: read_text(run[field], field) for field in RUN_FIELDS}
    if metadata["mode"] not in ("mocked", "real_provider"):
        raise ValueError("mode must be mocked or real_provider")
    if metadata["retriever"] not in ("fixed_passages", "fixture"):
        raise ValueError("retriever must be fixed_passages or fixture")
    fixed_passages = metadata["retriever"] == "fixed_passages"
    with FROZEN_QA_CASES.open(encoding="utf-8", newline="") as file:
        frozen_cases = {row["case_id"]: row for row in csv.DictReader(file)}

    cases = []
    case_ids = set()
    for index, case in enumerate(read_list(run["cases"], "cases"), start=1):
        try:
            if not fixed_passages and case["case_id"] in frozen_cases:
                raise ValueError(f"{case['case_id']} is a frozen QA case and requires fixed_passages")
            result = review_case(case, frozen_cases if fixed_passages else None)
            case_id = result["case_id"]
            if case_id in case_ids:
                raise ValueError(f"duplicate case_id {case_id}")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"case {index}: {exc}") from exc
        case_ids.add(case_id)
        cases.append(result)

    refusal_categories = sorted({case["category"] for case in cases if "appropriate_refusal" in case})
    total_sources = sum(case["source_count"] for case in cases)
    invalid_sources = sum(len(case["source_errors"]) for case in cases)
    return {
        **metadata,
        "case_count": len(cases),
        "expected_status_counts": dict(Counter(case["expected_status"] for case in cases)),
        "actual_status_counts": dict(Counter(case["actual_status"] for case in cases)),
        "status_matches": tally(case["actual_status"] == case["expected_status"] for case in cases),
        "errors": tally(case["actual_status"] == "error" for case in cases),
        "unexpected_answers": tally(case["actual_status"] == ANSWERED for case in cases
                                     if case["expected_status"] == REFUSED),
        "refusals_on_answerable_cases": tally(case["actual_status"] == REFUSED for case in cases
                                              if case["expected_status"] == ANSWERED),
        "exact_source_matches": {"count": total_sources - invalid_sources, "denominator": total_sources},
        "supported_answers": tally(case["supported_answer"] for case in cases if "supported_answer" in case),
        "appropriate_refusals": tally(case["appropriate_refusal"] for case in cases if "appropriate_refusal" in case),
        "citation_passes": tally(case["citation_pass"] for case in cases if "citation_pass" in case),
        "answers_with_unsupported_claims": tally(case["has_unsupported_claims"] for case in cases
                                                 if "has_unsupported_claims" in case),
        "refusals_by_category": {
            category: tally(case["appropriate_refusal"] for case in cases
                            if case["category"] == category and "appropriate_refusal" in case)
            for category in refusal_categories
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="JSON record for one QA run")
    args = parser.parse_args()
    try:
        run = json.loads(args.record.read_text(encoding="utf-8"))
        summary = summarize_run(run)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"{args.record}: {exc}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
