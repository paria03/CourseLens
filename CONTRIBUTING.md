# Working together on CourseLens

We use issue #1 for coordination and `docs/interfaces.md` for the shared API.
One owner maintains each file area so independent changes are easier to merge.
These rules reduce merge conflicts; they are not enforced branch protections.

## File ownership

| Owner | Files and folders |
|---|---|
| Paria | `retrieval.py`, `retrievers/**`, `tfidf_retrieval.py`, `tests/test_retrieval*.py`, `requirements.txt`, `requirements-retrieval.txt`, `.gitignore`, `README.md`, `CONTRIBUTING.md`, `docs/interfaces.md`, `docs/retrieval.md`, `docs/release_checklist.md`, `.github/**` |
| Krishna | `data/**`, `evaluate_tfidf.py`, `evaluation/**`, `tests/test_evaluation*.py`, `requirements-evaluation.txt`, `results/**`, `docs/evaluation_plan.md`, `docs/data_review.md`, `docs/data_manifest.json`, `docs/question_review.md`, `docs/evaluation.md`, `docs/report_evaluation.md`, `docs/demo_cases.md` |
| Angelina | `app.py`, `qa/**`, `tests/test_qa*.py`, `tests/test_app*.py`, `requirements-app.txt`, `.env.example`, `docs/app.md`, `docs/report_app.md`, `docs/final_requirements.md`, `docs/final/**`, `slides/**` |

Ask the owner and agree on a handoff in issue #1 before changing an unowned
file. New paths need an agreed owner. Do not rename or reformat someone else's
code as part of an unrelated task.

## Branches and pull requests

1. Start an issue branch from the latest `origin/main`. For example:

   ```bash
   git switch main
   git pull --ff-only
   git switch -c paria/issue-6-keyword
   ```

2. Keep one active branch and focused PR per coding issue. Documentation may
   use the same process; rehearsal and submission tasks do not need branches.
   Codex-created branches use `codex/` followed by the issue and purpose.
3. Stage only intended files. Include `Closes #<number>`, the owned files,
   implementation summary, exact verification commands/results and dependencies
   in the PR. Keep personal files and presentation binaries out of code PRs.
4. Coordinate changes to `docs/interfaces.md` before implementing them. App and
   evaluator code should consume the contract, not another person's internals.
5. Each author may merge their own PR after at least one other teammate approves
   it and the relevant checks pass. Include affected owners in interface/data
   reviews. Paria's separate permission is not required. Follow dependency order
   and coordinate merges that touch the same files. No direct project-work
   pushes or force-pushes to `main`.
6. Before final review, update your branch from `main` and rerun affected checks.
   If a conflict appears, contact the file owner and resolve it deliberately.
   Do not replace an entire shared file just to clear conflict markers.
7. Close coding issues after the PR merges and acceptance criteria pass. Record
   blockers early in the issue.

Merge the interface scaffold first. Corpus review and component work can then
proceed independently. Freeze the corpus before final comparisons. Complete
integration and evaluation before assembling final materials.

## Dependencies and local files

`requirements.txt` is the shared entry point and includes
`requirements-retrieval.txt`, `requirements-app.txt` and
`requirements-evaluation.txt`. Component owners keep
their package lists separate; the root file aggregates them.

- Paria adds retrieval dependencies to `requirements-retrieval.txt`.
- Krishna creates `requirements-evaluation.txt` when evaluation needs additional
  packages.
- Angelina creates `requirements-app.txt` for the app and QA packages.
- After a component file exists and is tested, Paria adds its `-r` include to
  `requirements.txt`. Other owners should not edit that root file in parallel.
- Do not create empty implementation stubs or dependency files just to claim
  that a component exists. Until the root include is merged, the owner can
  install an existing component file directly with `pip install -r <file>`.
- Use a virtual environment. Keep real keys in local environment variables or
  ignored `.env` files. `.env.example` may contain placeholders only.
- Put downloaded weights and generated model caches in ignored `models/`,
  `model_cache/` or `.cache/` folders. Do not commit weights, venvs or secrets.

## Data, results and final documents

Krishna owns corpus corrections, labels, version/checksums and official result
generation. Do not change passages or labels to improve a score. After the
freeze, a correction requires coordination and rerunning affected methods.
Preserve the historical TF-IDF outputs and save new comparisons under separate
run folders.

Each owner writes their own report section. Angelina alone assembles the combined
report, slide deck, script and exports. Review those through comments instead
of editing the same binary files simultaneously.

After the agreed Saturday code/data freeze, limit changes to reviewed release
blockers. Rerun affected checks and evaluation before updating final claims.
