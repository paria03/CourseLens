# Setup and release checklist

## Issue #19: reproducible integrated setup

The setup implementation is complete in [PR #44](https://github.com/paria03/CourseLens/pull/44).
Its clean-checkout runtime/dependency verification used commit
`eff34ee0ce5acaae64d3976cb6f2fce8656a3af5`, based on merged main
`80ff68f7e9376fe2b4617240348fa3ce38360e9a` (through #47). Subsequent changes
on this branch record the verification evidence only. This is installation
sign-off, not the final submission freeze or acceptance of QA grounding failures.

- [x] Aggregate retrieval, app and evaluation component requirements in root
  `requirements.txt`; no circular includes or empty dependency stubs.
- [x] Document installation, all four methods, model downloads/caches, provider
  configuration, the integrated UI, clarification/follow-ups and current limits.
- [x] Preserve the original baseline and point new comparisons at unique run IDs.
- [x] Install root requirements in a new supported Python environment and run
  the full suite from a separate clean checkout.
- [x] Verify actual-model search, synthetic evaluation, plotting and integrated
  answered/insufficient/error UI states with evidence kept visible.
- [x] Check tracked paths, credential patterns, ignore rules and local links;
  retain intentional historical project artifacts and leave personal files alone.
- [x] Record the verified code/data/model identities and distinguish mock checks
  from provider results and official benchmarks.
- [x] Teammate approval obtained, #44 merged and #19 closed. The collaboration
  review rule still applies to later release changes.

## Verification evidence

Verified December 8, 2026 (America/Los_Angeles). A newly created CPython
**3.12.16** environment was installed from the exact root requirements at the
verified commit using `uv pip install --python <venv>/bin/python -r requirements.txt`.
Tests and smoke commands ran from a separate clean Git worktree. Model caches
and generated smoke/figure outputs were ignored or temporary.

| Check | Evidence |
| --- | --- |
| Dependency compatibility | `uv pip check --python <venv>/bin/python`: **81 compatible packages** |
| Routine tests | `python -B -m unittest discover -s tests -q`: **241 passed**, including Streamlit rendering, grounding, follow-up/reset and evaluator tests; none skipped |
| Real model search | Actual Streamlit AppTest search with keyword, TF-IDF, pinned GloVe and pinned MiniLM, top-k 1, exact original passage text and empty-query state: passed |
| Integrated answer UI | Real search → QA parser/floors/source validation → UI, with mocked provider replies: answered QA03, insufficient-evidence QA04, timeout and missing-credential states passed; passages stayed visible and network calls were blocked |
| Evaluator | All four actual retrievers on a synthetic two-question dataset: predictions, hit flags, group counts, complete metadata and input hashes checked; no official results overwritten |
| Figures | The documented plotting command recreated all three PNGs and both CSVs byte-for-byte in a temporary output folder |
| Local server | Latest merged app available on loopback; `/_stcore/health` returned `ok`. Search needs no provider key; live answer generation needs local provider configuration. |
| File hygiene | Tracked-path scan found no real env files, venvs, model caches/weights or key files. Text scan found no private-key/API-token patterns; `.env.example` contains placeholders. Env/cache/model ignore rules and README local links passed. This pattern audit does not guarantee discovery of every possible secret. |
| Frozen artifacts | All four dataset hashes and both original TF-IDF artifact hashes match the official manifest. No corpus, official results or owner-controlled evaluation outputs were changed. |

Installed key versions: Streamlit **1.65.0**, Matplotlib **3.11.2**,
scikit-learn **1.9.1**, Gensim **4.4.0**, Sentence Transformers **6.3.0**,
torch **2.15.0**, NumPy **2.5.5**, SciPy **1.18.1**, transformers **5.27.0**,
huggingface-hub **2.6.0** and tokenizers **0.23.3**. Direct component pins are
fixed; transitive versions can change. These actual install versions do not
replace the official benchmark environment in `results/issue-15-manifest.json`.

Real-model smoke checks reused the verified `glove-wiki-gigaword-50` file
(MD5 `c289bc5d7f2f02c6dc9f2f9b67641813`) and MiniLM revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` with `HF_HUB_OFFLINE=1`.
MiniLM used CPU float32 and the declared 256-token window; the new dependency
versions receive their own cache fingerprint. First-time downloads are a
separate documented setup step. Routine tests do not fetch model weights.

The corpus is frozen `issue-27-v1`, SHA-256
`c7d80bd7864e190c85c0261ac03bd38f32c47fbfe9b03f8c1101f15027e19b69`.
Question and official artifact hashes are in the
[run manifest](../results/issue-15-manifest.json).
The [independent QA assessment](evaluation.md) covers recorded real-provider
replies and the confirmed grounding failures; the current mocked software
checks do not establish model accuracy. No new paid provider call, actual
held-out evaluation or official QA/benchmark run was performed for #19.

## Repeating the checks

From a new checkout and Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest discover -s tests -q
python -m evaluation --help
python -m streamlit run app.py --server.address 127.0.0.1
```

After explicitly downloading both pinned resources, use
`python -m qa.smoke_app --no-answers --out /tmp/courselens-search-smoke.json`
with `HF_HUB_OFFLINE=1` for a real four-method search check. This command
makes no provider calls. The complete real-provider demo requires credentials;
see [app setup/demo](app.md#demo) and record effective model/prompt/settings.
For plotting, use the README's temporary output directory rather than replacing
the committed official figures during setup checks.

## Issue #23: current release audit

**Not frozen.** The audited code baseline is merged main
`740bd386214a5ea1e34cdec57fa1be7f6d8f73aa` (PR #49). This is a tested
candidate, not the final submission SHA. PR #50 records this audit only;
merging an audit cannot waive the remaining material/rehearsal gates.

| Gate | Status and evidence |
| --- | --- |
| Required code/data work | #15, #16, #18, #19 and #27 are closed. Frozen issue-27-v1, four dataset hashes and historical baseline hashes match the official manifest. No corpus/scoring changes or new official benchmark runs. |
| Grounding fix #48 | **Complete and merged in #49.** Both Krishna and Angelina approved exact head `37d1802`; merge `740bd38` includes it. |
| Independent semantic acceptance | Krishna accepted corrected offline outputs: 18/18 acceptable outcomes, 15/15 supported/cited answers, 3/3 scope fixes, 3/3 formula calculations, 3/3 refusals and 28/28 source references. This is offline renderer replay, not a new live or held-out evaluation. Original V11 independent result remains 12/15; all failures and original judgments are preserved. |
| QA provenance and software replay | All QA artifact manifests verified; 33 historical fixed-case responses still match original records/frozen evidence and all three summaries regenerate. Original four-turn routing/questions/floors/sources replay correctly. Current renderer replay at the merged code retains all 18 scenarios, 28 full passages, three restored qualifications and three 0.35 calculations, with zero provider calls. |
| Clean setup/runtime | New Python 3.12.16 environment installed from root requirements at the exact main SHA; 81 packages compatible. 262/262 tests passed; all four actual retrievers and updated answer UI smoke checks passed as detailed below. |
| Model identity | Same pinned GloVe checksum and MiniLM revision as #19/official manifest; real-model search uses cached weights offline. Current runtime does not replace the official benchmark environment. |
| Broad probability example | Required route remains in scope: Keyword → Probability and unigrams has three eligible passages; TF-IDF's equivalent selection must honestly report insufficient evidence. Final demo-machine/provider demonstration belongs to #21–22 and is not claimed from software fixtures. |
| Final report #20 | **Pending.** Exists in unmerged #51, latest checked head `8c6927e391ff54dc3d9383f8c75d1155bc9bdb8e`, not in main. Its editable source now includes the approved full-passage behavior, stored session fields, initial versus independent 12/15 and corrected offline 15/15 findings, with pending markers removed. Final export inspection, required reviews and merge remain pending. Angelina owns these files. |
| Final slides/script #21 | **Pending.** No final slide/script artifact or link is recorded in this issue or merged repository. Historical Update 2 decks do not satisfy this gate. |
| Full-team rehearsal #22 | **Pending.** No full-team timing, all-speaker audio/handoffs, intended-machine/provider check or labelled backup evidence is recorded. Automated checks cannot establish these facts. |
| Access and hygiene | Public repository; anonymous pinned README returned HTTP 200. Tracked-path/pattern/ignore/link checks and actual configured-credential-value scan passed without exposing values. Instructor/TA access to final deliverable links still needs verification when supplied. |

### Accepted grounding evidence and behavior

- [Merged fix and both approvals](https://github.com/paria03/CourseLens/pull/49).
- [Original V11 live evidence](../qa/runs/v11_regression_20261208/README.md):
  30 calls/18 scenarios. Preserve the initial assessment separately from
  Krishna's original independent 12/15 support judgment.
- [Context correction and saved outputs](../qa/runs/v11_context_replay/README.md):
  no new provider calls; the corrected renderer shows each selected supplied
  passage in full once, retaining example conditions and estimator caveats.
- [Krishna's corrected independent approval](https://github.com/paria03/CourseLens/pull/49)
  and Angelina's approval are recorded on exact head `37d1802` in the PR.

The rendered material is the reviewed corpus, including team transcriptions
and notes, not exclusively verbatim slide wording. The model contributes
selection, not explanatory prose in the final answer. Basic arithmetic is
computed locally from selected rules/values; numeric presence does not prove
correct symbol-to-value binding. Two model calls add cost/latency and full
passages produce longer answers. No general semantic guarantee or held-out
QA accuracy is claimed. These limitations must appear in the final materials.

### Checks on the merged candidate

Checks run from a separate clean checkout, with generated outputs outside it.
Fresh environment: `/private/tmp/courselens-release-740bd38-venv`, CPython
3.12.16, installed from root `requirements.txt`. `uv pip check` reports all
81 packages compatible. Key versions match the #19 runtime table above;
this is a new environment at the merged candidate SHA, not reuse of the old
installation or replacement of the official benchmark environment.

| Current check | Result |
| --- | --- |
| Full suite | `python -B -m unittest discover -s tests -q`: **262 passed**, no skips. |
| Real Streamlit search | Keyword, TF-IDF, checksum-checked GloVe and pinned MiniLM all return exact frozen passage text at top-k 1; empty-query state passes. Model downloads blocked with `HF_HUB_OFFLINE=1`; temporary embedding caches only. |
| Integrated updated answer UI | Real retrieval → source/floor validation → evidence selection → full-passage rendering passes answered, insufficient-evidence, timeout and missing-credential states. Provider replies are fixtures, with network blocked; original draft is not displayed and passages remain visible. This is software verification, not semantic accuracy. |
| Synthetic evaluator | All four actual methods pass two-question predictions/hits, grouped metrics, complete metadata and input hashes in a temporary dataset. No official held-out/result files overwritten. |
| Server startup | Temporary merged-code Streamlit server on loopback passed HTTP 200 / `ok` health check and was stopped afterward. This does not update the user's separately running app or prove the intended demo-machine rehearsal. |
| Recorded QA replay | All historical fixed-case summaries/provenance and four-turn routing/evidence/source replay pass. Full-context replay from merged main passes all 18 saved scenarios, 28 full passages and three 0.35 calculations; no new model outputs. |
| Artifact/access/hygiene | All QA artifact manifests, official frozen/historical hashes, tracked paths, ignore rules and README local links pass; configured credential values absent from tracked bytes; anonymous pinned README HTTP 200. |

Machine-local verification logs (not final submission deliverables):
`/private/tmp/release-740bd38-tests.log`,
`/private/tmp/release-740bd38-models.log`,
`/private/tmp/release-740bd38-ui.log`,
`/private/tmp/release-740bd38-evaluator.log`, and
`/private/tmp/courselens-release-context-740bd38/summary.json`.
The committed context replay runner and the root test command reproduce the
core checks. For all-method model search use the documented
`python -m qa.smoke_app --no-answers --out /tmp/search-smoke.json` after
installing/caching the pinned resources as described in the app/retrieval docs.
Provider-generated evidence comes from #49; this release audit makes no new
paid provider calls.

### Final-material cross-check

Use [the verified requirements](final_requirements.md), not assumed Update 2
rules. Before freeze, inspect actual final source files, exports and links for:

- All six sections: team, description, background, data/features, algorithms,
  results; methods and numbers must match saved artifacts.
- All teammates speaking: approximately 12 minutes plus 3 minutes live Q&A;
  the team's recording plan is about 10 minutes.
- Probability → subtopic/slide-title selection → sourced answer, bounded
  follow-up/topic reset, and a verified formula/visual example.
- Historical TF-IDF separated from final frozen-corpus comparisons; initial
  versus independent QA assessment and live versus offline replay distinguished.
- Full-passage selection/local arithmetic behavior, authorship note, scope and
  variable-binding limits; deferred P2 features explicitly identified.
- Editable source and required exports, accessible instructor/TA links, plus
  confirmation whether the group contract changed. #24 records submission.

## Issue #23: final submission checklist

- [x] Required code/data fixes and their owner reviews complete (#15–19, #27, #48).
- [x] #48 disposition: both owners approved corrected behavior and #49 merged.
- [x] Frozen datasets, historical artifacts, QA provenance and source identities verified.
- [x] Public code access and tracked-file/credential checks passed.
- [x] Clean-checkout installation, tests and integrated smoke checks complete.
- [ ] Final report #20: updated candidate exists in #51; final export inspection, approval and merge pending.
- [ ] Final slides/script #21 verified against rubric, implementation and saved results.
- [ ] Team rehearsal #22 verifies audio/timing/handoffs, intended demo machine,
  cached models/provider access and labelled backup demo.
- [ ] Final deliverable links/exports accessible to instructor and TAs, no secrets.
- [ ] Record the exact approved final commit SHA and artifact locations after
  all gates pass; no unreviewed edits after freeze. Actual submission is #24.

#18 and #27 remain required commitments. No scope reduction or waiver is
inferred from the completed technical checks. Keep #23 open until all final
materials and rehearsal evidence are available and checked.
