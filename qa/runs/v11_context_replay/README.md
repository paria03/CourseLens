# V11 quotation-context correction: offline replay

Krishna's independent assessment of the original V11 outputs was **12/15
supported answers and citation support**, not the initial 15/15 assessment.
Scenarios 1, 7 and 18 omitted the L04_p13 example qualification. Her original
review is preserved in `independent_v11_review.json` with author/date/URL.
All original V11 artifacts and judgments remain unchanged.

The correction validates selected snippets as before, then renders the full
supplied passage for each selected source, once. This preserves earlier
conditions and later caveats without question- or source-specific rules.
A visible label identifies the material as including team transcriptions and
notes. Longer answers are the tradeoff. Arithmetic validation still uses the
original selected rule and values, not additional text exposed by expansion.

Replay tested clean code revision `be933ae6240256f9f7e6ce289b0264d9836c6695`.
This is an **offline replay of saved model selections**, not a new live run:

- All 18 saved scenarios replayed; 15 answers and 3 refusals retained.
- All 28 selected source passages appear in full, once each; sources unchanged.
- All three flagged scenarios now retain both the example qualification and
  the caveat about the general estimator.
- All three formula calculations remain 0.35.
- The historical classifier-break and smoothing zero-probability additions
  remain absent from their replay answers.
- All 11 original artifact hashes verified; frozen inputs remain unchanged.
- **Zero provider calls**; the replay installs a network tripwire.
- 262 offline tests passed, including qualification/caveat retention,
  deduplication and a selected fragment hiding negation.

`results.json` contains the corrected responses for re-review. `summary.json`
records tested SHA and hashes of the renderer and runner. `artifact_sha256.json`
hashes this folder's files except itself. Publication credential-value scan
passed. Exact copying and numeric presence still do not establish relevance
or variable-to-value mapping; Krishna's re-review and Angelina's updated
QA-owner review are required before merge/freeze. No new independent support
score is claimed.

Reproduce from a clean checkout; no credentials or provider calls needed:

```bash
python qa/runs/v11_context_replay/reproduce.py --out-dir /tmp/course-context-replay
```
