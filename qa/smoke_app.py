"""Smoke-check the app's full journey on the real corpus (issue #14).

    python -m qa.smoke_app [--top-k 3] [--no-answers] [--out qa/runs/smoke_app_<timestamp>.json]

1. Runs one real query through every implemented retrieval method via
   app.run_search and checks each returns ranked passages with sources.
2. For one supported and one corpus-unsupported case from data/qa_cases.csv,
   searches with every method and asks for a grounded answer through
   app.run_answer (same method, so its evidence floor applies), using the
   provider in .env.

Results are printed and saved as JSON (never the API key). The supported case
is expected to be answered by at least one method, and the unsupported case is
expected never to be answered. Provider errors are reported as errors, not
counted as either. Exit code 1 if any check fails.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import app
from qa.answering import describe_configuration
from qa.record_grounding import git_revision, load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SEARCH_QUERY = "Why do we use smoothing in language models?"
SUPPORTED_CASE = "QA01"
UNSUPPORTED_CASE = "QA04"


def load_case(case_id):
    with open(ROOT / "data" / "qa_cases.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["case_id"] == case_id:
                return row
    raise KeyError(case_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--top-k", type=int, default=app.DEFAULT_TOP_K)
    parser.add_argument("--no-answers", action="store_true", help="search checks only")
    parser.add_argument("--out", default=ROOT / "qa" / "runs" / f"smoke_app_{stamp}.json")
    args = parser.parse_args(argv)

    env = load_dotenv(ROOT / ".env")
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
        config = describe_configuration(env)
        record["config"] = config
        if not config["configured"]:
            failures.append(f"answers: provider not configured ({config['reason']})")
        else:
            for case_id, expect_answer in ((SUPPORTED_CASE, True), (UNSUPPORTED_CASE, False)):
                case = load_case(case_id)
                print(f"\n{case_id} ({case['category']}): {case['question']}")
                outcomes = {}
                for method in methods:
                    search = app.run_search(case["question"], method, args.top_k)
                    result = app.run_answer(case["question"], method, search["results"], env=env)
                    outcomes[method] = {
                        "retrieved": [r["chunk_id"] for r in search["results"]],
                        "result": result,
                    }
                    cited = [s["chunk_id"] for s in result["sources"]]
                    print(f"  {method:22s} {result['status']:22s}"
                          f"{result['error_type'] or ''} cited={cited}")
                statuses = [o["result"]["status"] for o in outcomes.values()]
                record["answers"][case_id] = {"question": case["question"],
                                              "expected_status": case["expected_status"],
                                              "by_method": outcomes}
                errors = [m for m, o in outcomes.items() if o["result"]["status"] == "error"]
                if errors:
                    failures.append(f"{case_id}: provider/answer errors for {errors}")
                if expect_answer and "answered" not in statuses:
                    failures.append(f"{case_id}: no method produced a grounded answer")
                if not expect_answer and "answered" in statuses:
                    failures.append(f"{case_id}: unsupported question was answered")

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
