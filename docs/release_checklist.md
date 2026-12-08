# Setup and release checklist

## Issue #19: reproducible setup

This record covers the setup work from main revision
`49d5df742998c8782ef2f8d0b6d31207e77b69d1` (merged #42). It is a preparation checkpoint, not a final release
sign-off. PR #43/#14 is still open; final integrated checks remain pending.

- [x] Aggregate the existing retrieval and app component requirements in the
  root `requirements.txt`. No evaluation dependency file is needed currently.
- [x] Replace the scaffold-only README with install, local launch, retrieval,
  model/cache, provider configuration, tests, evaluation and limitation notes.
- [x] Preserve the original baseline and point new comparisons at unique run IDs.
- [x] Verify the updated root install in a fresh Python 3.12 environment and
  record its actual interpreter, dependency and test results below.
- [x] Verify current main's search UI and retrieval/evaluator smoke commands.
- [x] Audit tracked files for credentials, environments, model weights/caches
  and unrelated personal files; preserve intentional historical project artifacts.
- [ ] After #43 merges, synchronize this branch and update the README to the
  integrated answer UI, then verify search plus supported/unsupported/error states.
- [ ] Record the final setup-check revision and focused PR; close #19 only after
  the accepted setup change merges and its remaining checks pass.

### Verification evidence

Verified December 7, 2026 (America/Los_Angeles), against the code revision above
plus this branch's root-install/documentation changes:

| Check | Evidence |
| --- | --- |
| Fresh environment | CPython **3.12.16**, Apple Silicon/macOS; newly created venv, installed solely from updated `requirements.txt` with `uv pip install --python <venv>/bin/python -r requirements.txt` |
| Dependency compatibility | `uv pip check --python <venv>/bin/python`: all **75 packages** compatible |
| Routine tests | `python -B -m unittest discover -s tests -q`: **192 passed**, including Streamlit rendering tests, none skipped |
| Retrieval CLI | `python -B tfidf_retrieval.py "What is the Markov assumption?" --top-k 1`: sourced result from the 91-passage corpus |
| App search | Actual Streamlit AppTest search with each of the four real retrievers, top-k 1, original passage text and empty-query state: passed |
| Evaluator | CLI help and all-four-method synthetic two-question run: predictions, hit flags, subgroup counts, complete metadata and input hashes checked; temporary outputs only |
| Local web server | Streamlit bound to 127.0.0.1; root page HTTP 200 and `/_stcore/health` returned `ok` |
| File hygiene | Tracked-path scan found no env files except placeholder `.env.example`, venvs, model caches/weights or key files; text scan found no private-key/API-token patterns. Ignore rules cover envs and model/cache paths while retaining `.env.example`. This is a pattern audit, not a guarantee of finding every possible secret. |
| Input preservation | All four frozen dataset hashes and both original TF-IDF artifact hashes match the official manifest. The intentional historical presentation PDF remains; the user's untracked presentation was untouched. |

The app/evaluator real-model smoke checks used existing verified local GloVe
and pinned MiniLM weights, with `HF_HUB_OFFLINE=1`; passage caches and synthetic
results were temporary. They checked function, not benchmark accuracy. The
full install included the transitive versions below; the tests did not fetch
weights. First-time resource downloads remain a documented setup step.

Installed versions: Streamlit 1.65.0; scikit-learn 1.9.1; Gensim 4.4.0;
Sentence Transformers 6.3.0; torch 2.15.0; NumPy 2.5.5; SciPy 1.18.1;
transformers **5.27.0**; huggingface-hub 2.6.0; tokenizers 0.23.3. The three
direct retrieval pins and app pin are fixed; transitive versions can change.
This fresh setup differs from the official comparison environment, whose
actual versions remain recorded in `results/issue-15-manifest.json`. Setup
verification does not replace those benchmark results.

No paid provider calls, actual held-out evaluation or QA evaluation were run.
Use the existing saved final outputs for reporting. Pending after #43 merges:
update the main-branch feature wording, rerun affected integration checks, and
record the supported/unsupported/configuration-error paths with evidence kept
visible. Any new real-provider smoke must record actual configuration and
remain separate from mocked verification.

## Issue #23: final submission revision

These checks are deliberately separate from environment setup. Complete them
with the final report/slides and the team before freezing a revision.

- [ ] Required PRs, teammate reviews and the final rubric checklist are complete.
- [ ] Broad-query clarification and limited follow-ups (#18) work, including
  clearing stale context on a topic/corpus/method change.
- [ ] Frozen corpus/version/hash and model settings match final reported runs;
  coordinated data changes trigger affected evaluation reruns.
- [ ] Independent QA review (#16) checks support, refusals and exact citations;
  distinguish real outputs from mocked tests and exposed development cases.
- [ ] Final figures/report/slides/script match saved results and actual behavior.
- [ ] Rehearsal on the intended machine checks cached models, provider access,
  audio, timing, all speakers and a clearly labeled backup demo (#22).
- [ ] Clean-checkout install and integrated smoke checks pass on the release code.
- [ ] Repository/deliverable links are accessible and exports contain no secrets.
- [ ] Record final full commit SHA and artifact locations; no unreviewed edits
  after freeze. Record actual submission confirmation under #24.

Clarification/follow-ups (#18), reviewed corpus work (#27) and final QA/results
are required release gates. Any scope reduction requires an explicit project
owner decision and matching changes to final claims.
