# V7 support-check regression evidence

Clean tested revision `26699bd`. All 15 end-to-end scenarios and two exact
bad-draft replays completed in 29 calls, with no provider errors, retries or
extra repetitions. All prior V5 failures remain preserved.

**Acceptance failed: one exact known bad draft was accepted.** End-to-end
selection and follow-up answers were shown 3/3 each; all three formula controls
were answered with 35%; unsupported controls refused 3/3. All three topic-switch drafts were shown; their expansions of unseen events
need independent review. One selection also adds a causal connection between
independence and miscalibration, which needs scrutiny. However, the checker accepted the recorded classifier-break
claim as a reasonable paraphrase of the zero-probability problem. This conflicts
with the accepted human judgment. The exact zero-probability replay was withheld.

The checker improved useful coverage but still fails a known regression.
Keep #48/#23 open. This is an initial assistant-assisted assessment, not the
required independent review or held-out QA accuracy. All exact requests,
checker reasons and drafts are in `provider_events.jsonl`; final responses,
including the failed replay, are in `attempts.json`. `plan.json` records
settings/hashes/clean revision; `execution.json` records completion.
`initial_review.json` contains the initial assessment. `reproduce.py` is the
precommitted runner. The artifact manifest hashes all files except itself.
Credentials/headers are not recorded and configured-secret scan passed.
