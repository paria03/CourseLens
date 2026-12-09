# CourseLens

CourseLens helps students find relevant passages in two NLP lecture PDFs and
inspect the original document/page references. Built by Krishna, Angelina and
Paria (KAP).

## Install

Use **Python 3.12** in a virtual environment. The release setup check uses a
fresh environment; see [the verification record](docs/release_checklist.md).
From the repository folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows, activate with `.venv\Scripts\activate`. If an existing environment
uses another Python version, create a separate environment rather than
replacing it. Do not commit virtual environments.

`requirements.txt` includes all three component files:

- `requirements-retrieval.txt`: scikit-learn, Gensim and Sentence Transformers.
- `requirements-app.txt`: Streamlit. QA uses the standard library HTTP client.
- `requirements-evaluation.txt`: Matplotlib for figures; the metric runner and
  answer-review tool otherwise use the standard library.

Install from the root file. Component owners maintain their own files, and
Paria aggregates them into the root requirements.

## Try the local app

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit, normally <http://localhost:8501>.
Choose **Keyword** or **TF-IDF**, enter a question such as
`Why do we use smoothing?`, and press **Search**. Inspect the passage text,
chunk ID, source document and page. These two methods need no downloaded model
weights or API key. Scores are retrieval similarities, not answer confidence,
and their scales differ across methods.

All four retrievers are implemented: `keyword`, `tfidf`, `word_embeddings` and
`sentence_transformer`. The app reads its method list from the shared API.
This is a local prototype; it is not a deployed service.

After searching, **Get grounded answer** builds an answer from the retrieved
passages that pass the selected method's evidence floor:

1. Haiku drafts an answer and cites passages. The draft is never displayed.
2. Sonnet selects evidence from those cited passages. Code checks that each
   selected quotation is actually present in its source.
3. The app displays each selected source passage in full, once, keeping
   example conditions and caveats attached. It labels the reviewed material
   as including team transcriptions and notes.
4. When a calculation is supported, code checks the quoted rule and numeric
   values and computes the result using basic arithmetic.

Answers therefore contain reviewed course passages and computed results,
rather than model-written explanations. Configure the provider below to use
this feature. Missing credentials or provider errors leave search results
visible; an unverified draft is never shown.

Broad questions can offer corpus-backed topic choices before answering.
Limited follow-ups use a bounded session-local anchor and fresh retrieval;
new topics, method/corpus changes and **Start over** clear stale context.
For a recorded example, use TF-IDF, ask `Can you explain naive Bayes?`, select
`Naive Bayes classification`, then ask `How is it smoothed?`.
Earlier free-text versions added unsupported claims in this conversation.
The merged fix in [PR #49](https://github.com/paria03/CourseLens/pull/49)
uses checked full passages instead. The corrected saved cases passed
independent review; see the evaluation limits below. See [app behavior](docs/app.md),
[demo cases](docs/demo_cases.md) and [independent QA review](docs/evaluation.md).

## Pretrained models and caches

The first explicit build of either embedding method downloads its resource.
Allow network access and time for this setup before a demo:

```bash
python -c "from retrieval import build_retriever; build_retriever('word_embeddings')"
python -c "from retrieval import build_retriever; build_retriever('sentence_transformer')"
```

- GloVe: `glove-wiki-gigaword-50`, 400,000 words, 50 dimensions. The compressed
  download is about 66 MiB and its MD5 is checked.
- MiniLM: `sentence-transformers/all-MiniLM-L6-v2`, revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384 dimensions, CPU float32,
  256-token input limit. The loader resolves the pinned Hub snapshot explicitly.

Weights live in ignored `model_cache/`; MiniLM also caches passage embeddings
there. Preserve those local caches for an offline demo. After successfully
building both resources, set `HF_HUB_OFFLINE=1` to run MiniLM without Hub access.
Imports and ordinary unit tests do not download weights. A missing model or
invalid cache is reported as an error; the app never silently changes methods.
See [exact settings, licenses and cache behavior](docs/retrieval.md).

## Grounded-answer configuration

Generating answers requires a provider account, credentials and available API
credit. Search and clarification need none of these.

`.env.example` documents the variables. Create a local `.env` only if one does
not already exist, replace the placeholder for the chosen provider, and keep it
ignored. Never paste a real key into source code or committed outputs.

```text
COURSELENS_LLM_PROVIDER=anthropic
COURSELENS_LLM_MODEL=claude-haiku-5-5
COURSELENS_LLM_THINKING=disabled
COURSELENS_LLM_CHECK_MODEL=claude-sonnet-5-5
COURSELENS_LLM_CHECK_THINKING=between_tools
ANTHROPIC_API_KEY=<your local key>
COURSELENS_LLM_TIMEOUT=30
COURSELENS_LLM_MAX_TOKENS=1500
```

The current prompt is `qa-v11-2026-12-08`. The example uses the 1,500-token
budget from the recorded regression run; the code default remains 500.
The timeout and token budget apply to each call. Answered questions normally
use two calls, adding provider cost and latency.

For Anthropic, the draft defaults to thinking `disabled`; the exact selector
ID `claude-sonnet-5-5` defaults to `between_tools`. Other selector model IDs
need an explicit compatible thinking setting. For OpenAI, configure an
OpenAI model and key; the selector defaults to that answer model unless
overridden. Set checker options for the selected provider rather than
retaining Anthropic model names. The recorded release checks use Anthropic.
Record both models and their effective settings for any new run.
Environment variables take precedence over `.env` in the integrated app. The
standalone QA API reads the supplied environment or shell variables; it does
not load `.env` itself. For configuration, error types and recorded development
outputs, see [the QA report](docs/report_app.md).

The API returns `answered`, `insufficient_evidence` or `error`, with validated
source IDs/document/pages. Invalid evidence or calculations produce an error;
insufficient-evidence replies use a fixed local message. Exact copying does
not establish relevance or correct variable-to-value mapping. No general-knowledge or web fallback is used. Real calls consume
provider usage; the routine tests below use mocked replies.

## Retrieval from Python or the command line

```python
from retrieval import available_methods, build_retriever

print(available_methods())
retriever = build_retriever("tfidf")
for match in retriever.search("What is the Markov assumption?", top_k=3):
    print(match["document"], match["page"], match["score"])
    print(match["text"])
```

```bash
python tfidf_retrieval.py "What is the Markov assumption?" --top-k 3
```

Build a retriever once and reuse it. Only passage `text` enters the index;
optional slide metadata is retained for display. See the
[interface contract](docs/interfaces.md) and [retrieval explanation](docs/retrieval.md).

## Tests and evaluation

```bash
python -B -m unittest discover -s tests -q
python -m evaluation --help
```

Tests use synthetic vectors and mocked provider replies; no API key is needed.
Install the root requirements so Streamlit rendering checks run rather than
being skipped. Real-model smoke checks are separate from routine tests.

The shared evaluator writes new run directories and rejects an existing run
ID. To run a local development comparison, choose a fresh ID each time:

```bash
python -m evaluation --methods keyword tfidf --split development --run-id local-dev-001
```

Add `word_embeddings sentence_transformer` after downloading their weights.
For a search-only integration smoke (all four models must be cached):

```bash
HF_HUB_OFFLINE=1 python -m qa.smoke_app --no-answers --out /tmp/courselens-search-smoke.json
```

This checks the app's retrieval path and makes no provider calls. Running
`python -m qa.smoke_app` without `--no-answers` performs real provider calls;
see [the app demo instructions](docs/app.md#demo) and record its effective
configuration. QA03 is the supported integrated demo; QA04 is unsupported.
Keep mocked software checks separate from real-provider answer assessments.

To regenerate presentation figures without changing the saved official files:

```bash
python evaluation/plot_results.py \
  --development-run results/issue-15-dev \
  --held-out-run results/issue-15-heldout \
  --output-dir /tmp/courselens-figures
```

See [the evaluation report](docs/report_evaluation.md) for the final figures,
error analysis, and exact method/split denominators.
Coordinate held-out runs with Krishna and do not tune on held-out results.
Do not run `python evaluate_tfidf.py` for a new comparison: that historical
command overwrites `results/tfidf_*`. Its original outputs are preserved.

Official comparisons use frozen corpus **issue-27-v1**, 91 passages, 30
retrieval development questions and 20 held-out questions. The 11 fixed-passage
QA cases are scored separately from retrieval. Every comparison uses exact
gold chunk IDs and records input hashes, code revision and model settings.

- [Dataset manifest](docs/data_manifest.json)
- [Evaluation plan and commands](docs/evaluation_plan.md)
- [Final retrieval comparison](results/issue-15-comparison.md)
- [Run manifest and artifact checksums](results/issue-15-manifest.json)

Historical Update 2 TF-IDF results (8/30 Top-1, 16/30 Top-3) used older input
bytes. They are not the final frozen-corpus comparison.

## Scope and release status

The corpus covers `03 - Language Models.pdf` and
`04 - Statistical Task Classification.pdf`. All four retrieval methods and
the app are implemented. A clean checkout of merged code `740bd38` passed
262 tests, all-four-method actual-model search/evaluator smoke checks, and
updated answer/refusal/error UI checks. The latter use mocked providers;
software checks do not establish model accuracy.

Small samples and one exact gold chunk per question limit the measured
retrieval scores. Semantic methods do not win every metric. Nine passages
exceed MiniLM's 256-token window; full text remains available for display.

Grounding issue #48 is resolved by merged #49. Keep these QA results distinct:

- The historical v2 conversation had correct routing (4/4) but only 1/3
  fully supported answers.
- The v11 live experiment retained 30 provider calls across 18 exposed
  scenarios. Independent review initially found 12/15 answers fully supported
  because three excerpts lost their example qualifications.
- The corrected renderer displays full source passages. Independent review
  accepted 15/15 supported answers and 3/3 appropriate refusals in an offline
  replay of the saved scenarios. No new provider calls were made for that
  replay; it is not a new live or held-out QA evaluation.

See [the retained live evidence](qa/runs/v11_regression_20261208/README.md),
[context correction and replay](qa/runs/v11_context_replay/README.md), and
[the QA report](docs/report_app.md). The final design was not rerun on all
11 fixed-passage QA cases; earlier QA results remain historical evidence.

Answers are conservative source passages rather than explanatory prose.
Reviewed text includes team annotations; source transcription and passage
selection can still be imperfect. Code checks numeric presence, not the
meaning of each variable binding. Calculations support only basic arithmetic.
These limits remain even when quotations and source references validate.

The final submission is **not frozen**. Final report review, slides/script,
team rehearsal, demo-machine checks and submission remain separate work.
See [the release checklist](docs/release_checklist.md),
[verified final requirements](docs/final_requirements.md) and
[collaboration/file ownership](CONTRIBUTING.md).
