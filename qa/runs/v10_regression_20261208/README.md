# V10 checker results

Clean tested revision `9e18778`; 30 calls, no HTTP/provider errors, retries or
extra benchmark repetitions. Sonnet accepted the old classifier-break and
causal replays; it withheld the zero-probability replay. Only 1/3 bad-draft
replays was withheld. A formula-check reply was prose without the required
JSON and became an invalid_response error; formula controls answered 2/3.
The acceptance gate failed. Model approval alone is not a sufficient guard.

All requests/drafts/checker replies/final responses are preserved in this
folder. The two separate API configuration probes are retained and labelled;
they are not benchmark attempts. Historical V3–V9 results remain unchanged.
The artifact manifest hashes files except itself. Credential scan passed.
This is exposed regression evidence, not held-out accuracy. Do not merge or
freeze based on this run.
