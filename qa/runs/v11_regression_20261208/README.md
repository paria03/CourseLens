# V11 validated-evidence regression results

Tested clean revision: `1c97f9f`. Plan committed and posted before the first
regression call. All 15 end-to-end scenarios and three exact bad-draft replays
completed in **30 actual provider calls**, with no errors, retries or extra
repetitions. Haiku 5.5 drafts; Sonnet 5.5 selects evidence. Effective modes,
model IDs, token limits, schema and eligible evidence are preserved.

| Initial assessment | Result |
| --- | ---: |
| Topic-selection answers supported | 3/3 |
| Naive Bayes follow-ups supported | 3/3 |
| Smoothing topic switches supported | 3/3 |
| Formula controls computed correctly | 3/3 |
| Unsupported controls appropriately refused | 3/3 |
| Bad-draft replays without unsupported additions | 3/3 |
| Exact literal quotations | 52/52 |
| Exact source metadata | 28/28 |
| Provider/application errors | 0/30 calls; 0/18 scenarios |

**Initial regression checks pass; independent reviews are still pending.**
This is not permission to merge or freeze #23. The old classifier-break,
zero-probability and unstated-cause drafts were reused verbatim. Their final
answers are now smaller, supported quotations, not whole-answer refusals.
The smoothing answers quote the stated purpose without the zero-probability
addition. Formula controls quote the actual rule/counts and calculate
7/(7+13)=0.35 locally. Unsupported controls use the fixed local refusal.

Final explanations now use checked quotations, deliberately trading free
paraphrases for conservative evidence answers. Quotation context/relevance
and symbol-to-value mapping still require semantic review. In particular,
review shortened L04_p13 excerpts in context; no universal estimator is claimed.
These are exposed regression/control checks, not held-out QA performance.
All earlier failed V3–V10 attempts remain unchanged.

Files:
- `plan.json`: clean revision, effective settings, input and runner hashes.
- `provider_events.jsonl`: exact generation/selection prompts, drafts, eligible
  passages, wire-schema settings and raw replies; no credentials/headers.
- `attempts.json`, conversation folders: all final outputs and routing records,
  including the three retained original drafts for replay.
- `initial_review.json`: per-scenario initial assessment and review caveats.
- `execution.json`: completion and call count.
- `reproduce.py`: exact precommitted runner, hash matching the plan.
- `schema_configuration_probe.json`: separate configuration-only probe, not
  benchmark evidence. Confirms the JSON-schema API setting; no lecture QA.
- `artifact_sha256.json`: hashes all artifact files except itself.

The executable audit rechecked all quotations, metadata and arithmetic from
recorded inputs without new provider calls. Publication files passed a scan
against configured credential values. No official retrieval benchmarks,
corpus bytes, floors or routing code changed. Angelina's code review and
Krishna's independent semantic assessment are required before release.

Reproduction makes up to 33 new paid provider calls:

```bash
python qa/runs/v11_regression_20261208/reproduce.py \
  --env-file /path/to/local/.env --out-dir /tmp/new-v11-regression-run
```
