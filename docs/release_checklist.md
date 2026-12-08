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

## Issue #23: release audit — December 8, 2026

**Not frozen.** The checked baseline is main commit
`50c0aef7ba25292f4ac34d1eaa2af5c683e6ea72`. This is an audited starting
revision, not an approved final submission SHA. Do not tag or record it as the
final release while the gates below remain open.

| Gate | Status and evidence |
| --- | --- |
| Retrieval/dependency integration | Pass for this baseline: #19 merged; root install includes all three components. Clean-checkout evidence above reports 241 tests and 81 compatible packages. |
| Corpus and official comparisons | Pass for baseline identity: frozen issue-27-v1 and all four dataset hashes match; historical baseline artifacts unchanged. Official run metadata identifies its own code/environment. Current installed transitive versions differ as recorded in #19; do not present a new runtime as a rerun of those official results. |
| Model identities | GloVe checksum and MiniLM full revision remain the pinned resources in the official metadata. Passage-cache identity includes actual settings and dependency versions. |
| QA review/provenance | Pass for assessment integrity: all 33 fixed-case responses still match source JSONL rows and frozen evidence; all three summaries regenerate exactly. The four-turn replay matches questions, rankings, evidence-floor exclusions and exact sources. These are exposed-case assessments, not held-out QA accuracy. |
| Grounding release decision | **Blocked on #48.** Paria explicitly chose “fix and retest before freezing.” A candidate v3 prompt is drafted separately; 241 offline tests pass, but live testing still reproduced the topic-switch grounding failure in 1/3 runs. Original v1/v2 recordings and failures remain intact. |
| Clarification/follow-up routing | Implemented under #18; existing automated tests and replay pass. For the required “Can you explain probability?” example, Keyword → “Probability and unigrams” retains L03_p08/p10/p12 at the unchanged floor (3.0 each). TF-IDF's same selection retains no passages; use an honest insufficient-evidence state there. A live supported probability answer is not yet reverified for the release. |
| Final report (#20) | **Pending.** No docs/final/ artifact or final-report link is present in main or the issue discussion. Component sections exist: docs/retrieval.md, docs/report_app.md and docs/report_evaluation.md. Angelina owns assembly/exports. |
| Final slides/script (#21) | **Pending.** No slides/ or final presentation-script artifact/link is available to check against implemented behavior and saved figures. Historical Update 2 material is not final-release evidence. |
| Rehearsal (#22) | **Pending.** No recorded full-team timing/audio/demo-machine confirmation or backup-demo evidence is available in the issue. Software checks cannot replace the three-person rehearsal. |
| Public code/access and file hygiene | Repository reports public visibility; anonymous access to the main README returned HTTP 200. Tracked-file/credential-pattern/ignore-rule audit passed without exposing values. Actual Canvas/deliverable links and exports must still be checked at submission. |

### Grounding fix and live regression gate

The focused follow-up is [#48](https://github.com/paria03/CourseLens/issues/48),
assigned to the QA owner. Paria is preparing a candidate change for Angelina's
review. The candidate is deliberately separate from this audit, so an audit
merge cannot silently change model behavior or close the grounding gate.

At the initial audit, credentials were missing. They were subsequently
configured locally and all 15 predeclared v3 live regression/control calls
completed on December 8, 2026, at clean revision `427f2e1`. Initial review
found the old follow-up claim absent in 3/3 runs, but the topic-switch
zero-probability overclaim persisted in 1/3. Formula controls passed 3/3,
unsupported controls refused 3/3, and there were no provider errors.
[Full test evidence on draft #49](https://github.com/paria03/CourseLens/pull/49)
is pending Krishna's independent claim review. The release gate remains
failed; credentials are no longer the blocker. No extra repetitions were
made after seeing the failure. Keys were neither printed nor committed.

Before any live call, fix the model/settings and repetition plan. Retest the
same TF-IDF top-3 conversation; retain every attempt and the exact QA question,
ordered eligible text, floor exclusions, prompt/model/configuration, code SHA
and sources. Judge every factual claim, not merely answered/refused status.
Also check the supported recall/formula control (QA02) and an unsupported
control (QA04), so a refusal-everywhere change is not accepted. Repetitions
and controls remain exposed regression checks, not a clean held-out benchmark.
Krishna should assess claim support independently. Live results are linked above; no successful correction is claimed in this audit.

### Final-material cross-check still required

Use [the verified requirements](final_requirements.md) as the source, not an
assumed Update 2 rubric. Before #23 sign-off, check the actual final files for:

- All six sections: team, description, background, data/features, algorithms
  and results; methods and numbers must match saved artifacts.
- Every teammate speaking; approximately 12 minutes plus 3 minutes of live
  questions, and the team's approximately 10-minute recording plan.
- The broad-query selection path, bounded follow-up/topic reset and restored
  formula/visual example, with exact source pages and honest failure disclosure.
- Historical TF-IDF figures distinguished from final frozen-corpus comparisons;
  QA exposed-case status agreement distinguished from support assessment.
- Correct editable files/exports, working instructor-accessible links, and
  confirmation of whether the group contract changed. #24 records submission.

Once #48, #20, #21 and #22 are complete, synchronize to merged main, rerun the
checks affected by any fixes, inspect final exports, and record the exact
approved final code SHA and artifact locations. Only then freeze and close
#23. This audit does not waive any requirement or reduce project scope.

## Issue #23: final submission checklist

These checks remain separate from environment setup. Complete them with the
final report/slides and the team before freezing a revision.

- [ ] Required PRs, teammate reviews and the final rubric checklist are complete.
- [ ] Verify clarification and limited follow-ups on the intended demo machine,
  including stale-context handling on topic/corpus/method changes.
- [ ] Record release disposition for the two confirmed unsupported claims in
  the follow-up/topic-switch conversation; installation verification does not
  resolve them. See the #16 assessment and related #11/#18 behavior.
- [ ] Frozen corpus/version/hash and model settings match final reported runs;
  coordinated data changes trigger affected evaluation reruns.
- [ ] Independent QA support/refusal/citation findings and exposed-case limits
  are accurately represented in the final materials.
- [ ] Final figures/report/slides/script match saved results and actual behavior.
- [ ] Rehearsal checks cached models, provider access, audio, timing, all speakers
  and a clearly labeled backup demo (#22).
- [ ] Clean-checkout install and integrated smoke checks pass on release code.
- [ ] Repository/deliverable links are accessible and exports contain no secrets.
- [ ] Record final full commit SHA and artifact locations; no unreviewed edits
  after freeze. Record actual submission confirmation under #24.

Clarification/follow-ups (#18), reviewed corpus work (#27) and final QA/results
are required release gates. Any scope reduction requires an explicit project
owner decision and matching changes to final claims.
