# V8 support-check regression evidence

Clean tested revision `2012403`. All 15 end-to-end scenarios and three exact
bad-draft replays completed in 30 calls, with no provider errors, retries or
extra repetitions. All prior V5 failures remain preserved.

**Acceptance failed: one exact known bad draft was accepted.** End-to-end
selection and follow-up answers were shown 3/3 each; all three formula controls
were answered with 35%; unsupported controls refused 3/3. Two topic-switch answers were shown; a third draft adding a zero-probability
claim was withheld. Expansions of unseen events need independent review.
The additional causal replay was incorrectly accepted, as was classifier-break. However, the checker accepted the recorded classifier-break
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


Plan note: the committed runner's `plan` prose mistakenly retained "2 replays"
and "normally 29". Its executed code, pre-call report section and PR comment
specify three replays and maximum 33 calls. All three replays ran (30 actual
calls total). The raw plan and runner are preserved unchanged; this note
clarifies that reporting error rather than rewriting evidence.
