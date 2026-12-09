# V5 support-check regression evidence

Clean tested revision `88c5d3c`. The predeclared 15 end-to-end scenarios and
two fixed bad-draft replays completed in 29 actual calls, with no provider
errors, retries or extra repetitions. All attempts are preserved.

**Failed acceptance due to over-refusal.** Both known bad drafts were withheld,
but all six Naive Bayes selection/follow-up drafts were also withheld, as were
two of three supported formula controls. Only two of three smoothing topic
switches were shown. All three unsupported controls refused appropriately.
Do not treat rejection of everything as a fix or use status counts as semantic
accuracy. The checker was too restrictive and gave only a boolean decision,
so these records cannot establish why each draft was rejected.

The initial assistant-assisted assessment is in `initial_review.json`;
independent review is pending. Exact prompts, evidence, drafts and checker
replies are in `provider_events.jsonl`, final application outputs in
`attempts.json` and conversation folders. Settings/clean SHA/input hashes are
in `plan.json`, completion in `execution.json`, runner in `reproduce.py`.
`artifact_sha256.json` hashes all files except itself. Secret-value scan passed.
These are exposed regression checks, not held-out QA accuracy. Keep all prior
V3/V4 failures intact. Do not merge or freeze based on this V5 run.
