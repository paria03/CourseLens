# V3 grounding regression run

Tested clean revision: `427f2e1c141652423d0e1b7f5f9589387248cf8e`.
The plan was committed and posted to PR #49 before the first call. All 15
planned provider calls completed; no retries or extra repetitions were made.

| Initial claim-level assessment | Result |
| --- | ---: |
| Naive Bayes topic-selection answers supported | 3/3 |
| Naive Bayes smoothing follow-ups supported | 3/3 |
| Language-model smoothing topic-switch answers supported | 2/3 |
| QA02 formula controls supported | 3/3 |
| QA04 unsupported controls appropriately refused | 3/3 |
| Exact returned source metadata | 25/25 |
| Provider errors | 0/15 |

**The release regression gate did not pass.** Conversation 2's topic-switch
answer says unseen sequences “would otherwise get zero probability.” Neither
provider-visible L03_p44 nor L03_p55 establishes that unqualified claim. The
response cites the real L03_p55, which validates the source identity but does
not validate the extra claim. L03_p31 was not sent to the provider.

All 15 statuses match the intended answer/refusal states, but one of 12
answered responses contains an unsupported claim. Status agreement is not
factual-support accuracy. These were exposed regression/control cases and
the prompt was developed after seeing the old failures. This is not held-out
QA performance. `initial_review.json` is an initial assistant-assisted review;
Krishna's independent decisions are pending.

Files:
- `plan.json`: fixed settings, clean tested SHA, runner/input hashes.
- `provider_events.jsonl`: the exact system prompt, provider-visible question
  and passages, effective settings and raw text reply for every call. No
  credentials or request headers are recorded; configured key values are redacted.
- `attempts.json` and `conversation_*/`: all application results and routing
  traces, including the failure.
- `execution.json`: completion count and timestamp.
- `initial_review.json`: per-call evidence review and unresolved-gate decision.
- `artifact_sha256.json`: hashes of the captured evidence files.
- `reproduce.py`: the exact runner used (hash matches the pre-call plan).

From a clean candidate repository, the following performs 15 new real API
calls and writes to a fresh directory outside the checkout:

```bash
python qa/runs/v3_regression_20261208T184423Z/reproduce.py \
  --env-file /path/to/local/.env --out-dir /tmp/new-v3-regression-run
```

The runner fixes Haiku 5.5, thinking disabled, max_tokens 1500 and timeout 30s
for comparison; it does not edit the local .env. Preserve all attempts rather
than rerunning until a preferred result appears. Do not claim the grounding
bug is fixed or freeze #23 based on this run.
