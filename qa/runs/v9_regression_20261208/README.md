# V9 checker configuration failure

Clean tested revision `da4e1f4`. All 15 scenarios and three fixed bad-draft
replays completed in 30 provider attempts. There were 15 HTTP 400 errors:
Sonnet 5.5 requires `thinking: {"type": "between_tools"}` to disable thinking,
rather than Haiku's `disabled` setting. No retries or additional benchmark
repetitions were made. All drafts were withheld on checker errors; this is
safe failure handling, **not a semantic regression pass**. Formula controls
were errors, so the gate failed. All prior failed runs remain unchanged.

The raw requests and provider-error categories are preserved in
`provider_events.jsonl`, final outputs in `attempts.json` and conversation
folders, clean SHA/settings/hashes in `plan.json`, completion in
`execution.json`, and exact precommitted runner in `reproduce.py`.
The separate configuration-only probes are not benchmark attempts and will
be retained with the next configuration correction. Independent support
assessment is still required. Credential-value scan passed.
