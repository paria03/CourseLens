"""Smoke-check the app's full journey on the real corpus (issue #14).

    python -m qa.smoke_app [--top-k 3] [--supported QA03] [--unsupported QA04]
                           [--no-answers] [--out qa/runs/smoke_app_<timestamp>.json]

1. Runs one real query through every implemented retrieval method via
   app.run_search and checks each returns ranked passages with sources.
2. For one supported and one corpus-unsupported case from data/qa_cases.csv,
   searches with every method and asks for a grounded answer through
   app.run_answer (same method, so its evidence floor applies), using the
   provider in .env.

The default supported case is QA03, whose evidence slide (L03_p43) keyword and
TF-IDF both rank first. QA01 is a known intermittent case: only the sentence
transformer retrieves its slide (L03_p35), and the model sometimes declines
because that slide's table text is garbled (see docs/app.md).

Results are printed and saved as JSON (never the API key). Fails when a search
errors (in either step), the method is unavailable, the provider errors, the
supported case is answered by no method, or the unsupported case is answered
by any method. A retrieval error is never counted as a refusal. Exit code 1 on
any failure.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import app
from qa.answering import describe_configuration
from qa.record_grounding import git_revision

ROOT = Path(__file__).resolve().parent.parent
SEARCH_QUERY = "Why do we use smoothing in language models?"
SUPPORTED_CASE = "QA03"
UNSUPPORTED_CASE = "QA04"


def load_case(case_id):
    with open(ROOT / "data" / "qa_cases.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["case_id"] == case_id:
                return row
    raise KeyError(case_id)


# Search statuses that mean retrieval itself failed. "no_matches" is a genuine
# retrieval result (no evidence), so it may lead to an insufficient-evidence answer.
SEARCH_FAILURES = ("error", "unavailable_method")


def check_case(case_id, outcomes, expect_answer):
    """Return failure messages for one QA case's per-method outcomes.

    outcomes maps method -> {"search_status", "result"}. A method whose search
    failed is reported as a retrieval failure and never counted as a refusal or
    an answer.
    """
    failures = []
    search_failed = [m for m, o in outcomes.items() if o["search_status"] in SEARCH_FAILURES]
    if search_failed:
        failures.append(f"{case_id}: retrieval failed for {search_failed}")
    valid = {m: o for m, o in outcomes.items() if m not in search_failed}
    errors = [m for m, o in valid.items() if o["result"]["status"] == "error"]
    if errors:
        failures.append(f"{case_id}: provider/answer errors for {errors}")
    statuses = [o["result"]["status"] for o in valid.values()]
    if expect_answer and "answered" not in statuses:
        failures.append(f"{case_id}: no method produced a grounded answer")
    if not expect_answer and "answered" in statuses:
        failures.append(f"{case_id}: unsupported question was answered")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--top-k", type=int, default=app.DEFAULT_TOP_K)
    parser.add_argument("--supported", default=SUPPORTED_CASE, help="supported case_id")
    parser.add_argument("--unsupported", default=UNSUPPORTED_CASE, help="unsupported case_id")
    parser.add_argument("--no-answers", action="store_true", help="search checks only")
    parser.add_argument("--out", default=ROOT / "qa" / "runs" / f"smoke_app_{stamp}.json")
    args = parser.parse_args(argv)

    env, env_problem = app.load_env()
    methods = app.available_methods()
    failures = []
    record = {"recorded_at": stamp, "git_revision": git_revision(), "top_k": args.top_k,
              "methods": methods, "search": {}, "answers": {}}

    print(f"Search: {SEARCH_QUERY!r} (top_k={args.top_k})")
    for method in methods:
        response = app.run_search(SEARCH_QUERY, method, args.top_k)
        top = [(r["chunk_id"], r["document"], r["page"], round(r["score"], 4))
               for r in response["results"]]
        record["search"][method] = {"status": response["status"], "message": response["message"],
                                    "results": top}
        ok = response["status"] == "ok" and all(r["document"] and r["page"] >= 1
                                                for r in response["results"])
        if not ok:
            failures.append(f"search/{method}: {response['status']} {response['message']}")
        print(f"  {method:22s} {response['status']:12s} "
              + ", ".join(f"{c} p{p} ({s})" for c, _, p, s in top))

    if not args.no_answers:
        config = {"configured": False, "reason": f".env unreadable ({env_problem})"} \
            if env_problem else describe_configuration(env)
        record["config"] = config
        if not config["configured"]:
            failures.append(f"answers: provider not configured ({config['reason']})")
        else:
            for case_id, expect_answer in ((args.supported, True), (args.unsupported, False)):
                case = load_case(case_id)
                print(f"\n{case_id} ({case['category']}): {case['question']}")
                outcomes = {}
                for method in methods:
                    search = app.run_search(case["question"], method, args.top_k)
                    if search["status"] in SEARCH_FAILURES:
                        result = None  # never ask for an answer from a failed search
                    else:
                        result = app.run_answer(case["question"], method, search["results"],
                                                env=env)
                    outcomes[method] = {
                        "search_status": search["status"],
                        "search_message": search["message"],
                        "retrieved": [r["chunk_id"] for r in search["results"]],
                        "result": result,
                    }
                    shown = (f"SEARCH {search['status']}" if result is None else
                             f"{result['status']:22s}{result['error_type'] or ''} "
                             f"cited={[s['chunk_id'] for s in result['sources']]}")
                    print(f"  {method:22s} {shown}")
                record["answers"][case_id] = {"question": case["question"],
                                              "expected_status": case["expected_status"],
                                              "by_method": outcomes}
                failures += check_case(case_id, outcomes, expect_answer)

    record["failures"] = failures
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{'PASS' if not failures else 'FAIL'}: {len(failures)} failure(s). Wrote "
          f"{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    for failure in failures:
        print(f"  - {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
