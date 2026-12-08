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

`requirements.txt` includes both component files:

- `requirements-retrieval.txt`: scikit-learn, Gensim and Sentence Transformers.
- `requirements-app.txt`: Streamlit. QA and the evaluator also use the standard
  library; no separate evaluation dependency file is currently needed.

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

The main-branch UI currently searches passages. The **Get grounded answer**
control is implemented in [PR #43](https://github.com/paria03/CourseLens/pull/43)
and awaits merge under #14. Clarification and limited follow-ups remain #18.
The final integrated setup check for #19 waits for #43; do not describe these
pending UI features as available in a main-branch checkout yet.
See [app behavior and demo notes](docs/app.md).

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

The QA API is implemented on main and requires a provider account, credentials
and available API credit. Search needs none of these. The integrated answer
button still depends on #43 as noted above.

`.env.example` documents the variables. Create a local `.env` only if one does
not already exist, replace the placeholder for the chosen provider, and keep it
ignored. Never paste a real key into source code or committed outputs.

```text
COURSELENS_LLM_PROVIDER=anthropic
COURSELENS_LLM_MODEL=claude-haiku-5-5
ANTHROPIC_API_KEY=<your local key>
COURSELENS_LLM_TIMEOUT=30
COURSELENS_LLM_MAX_TOKENS=500
```

The current prompt is `qa-v2-2026-12-06`. Anthropic thinking defaults to
`disabled`; the recorded QA development run used a 1,500-token budget, while
the code default is 500. Record effective settings for any new run.
Environment variables take precedence over `.env` in the integrated app. The
standalone QA API reads the supplied environment or shell variables; it does
not load `.env` itself. For configuration, error types and recorded development
outputs, see [the QA report](docs/report_app.md).

The API returns `answered`, `insufficient_evidence` or `error`, with validated
source IDs/document/pages. Citation validity alone does not establish factual
support. No general-knowledge or web fallback is used. Real calls consume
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
`04 - Statistical Task Classification.pdf`. Small samples and one exact gold
chunk per question limit what the measured scores establish. Semantic methods
do not win every metric. Nine passages exceed MiniLM's 256-token window; full
original text remains in returned matches. Formula/table transcription can
still make an answer hard to support; QA01 is an intermittent demo case in #43.

Final QA support review, clarification/follow-ups, final materials, rehearsal
and submission have their own issues. The setup work in #19 is not the final
release freeze (#23). See [the release checklist](docs/release_checklist.md),
[verified final requirements](docs/final_requirements.md) and
[collaboration/file ownership](CONTRIBUTING.md).
