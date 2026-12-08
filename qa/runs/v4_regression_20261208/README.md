# V4 grounding regression run

Clean tested revision: `21f3e57`. The fixed plan was committed and posted
before the first call. All 15 calls completed, with no provider errors,
application retries or extra repetitions. All earlier V3 artifacts remain intact.

**The grounding gate still fails. Do not merge as a confirmed fix.**

Initial assistant-assisted claim review (Krishna independent review pending):

| Check | Result |
| --- | ---: |
| Topic-selection answers supported | 3/3 |
| Naive Bayes follow-ups supported | 3/3 |
| Smoothing topic-switch answers supported | 2/3 |
| Formula controls supported | 3/3 |
| Unsupported controls appropriately refused | 3/3 |
| Source metadata matches eligible evidence | 24/24 |
| Provider errors | 0/15 |

Call 3 adds that unseen sequences would otherwise receive zero probability;
L03_p44/p55 do not establish the unqualified consequence, and L03_p31 was
not provided. One of 12 answered replies therefore has an unsupported claim.
Call 10 correctly refuses to invent a perplexity value, but implies a lecture
slide with that value exists; the evidence does not establish that either.
The refusal decision is appropriate but its wording is not fully grounded.
Call 13's expansion of "unseen events" is flagged for independent interpretation.

These are exposed regression checks, not held-out accuracy. Prompt tightening
alone has not resolved the issue. All 15 expected statuses matched, but that
does not establish support. Keep #48/#23 open pending further correction and
Angelina's QA-owner and Krishna's independent support reviews.

`plan.json` records effective settings, input hashes and clean revision.
`provider_events.jsonl` preserves exact prompts, eligible evidence and raw
replies. `attempts.json` and conversation folders preserve application output.
`initial_review.json` contains per-call judgments. `execution.json` records
completion. `reproduce.py` is the exact precommitted runner. The artifact
manifest hashes all files except itself. Credentials/headers are not recorded.

Reproduction makes 15 new paid provider calls, with outputs outside checkout:

```bash
python qa/runs/v4_regression_20261208/reproduce.py \
  --env-file /path/to/local/.env --out-dir /tmp/new-v4-regression-run
```
