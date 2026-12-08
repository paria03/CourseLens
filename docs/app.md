# CourseLens app

A local Streamlit UI for searching the two lecture PDFs in `data/chunks.csv`.
It offers exactly the methods `retrieval.available_methods()` reports as
implemented (currently Keyword, TF-IDF, word embeddings and sentence
transformer); the selector reads that list, so it never needs a hard-coded update.

## Install and launch

From the repository folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-app.txt
streamlit run app.py
```

Streamlit prints a local URL (normally http://localhost:8501).

## What the UI does

- Question box, method selector built from `available_methods()` (unfinished
  methods are never shown), and a top-k slider (1–10, default 3).
- States the scope explicitly: the source documents listed in the corpus
  (currently `03 - Language Models.pdf` and `04 - Statistical Task Classification.pdf`).
- Each result shows rank, source document, page, chunk ID, method score and the
  passage text. Scores are not answer confidence and are not compared across methods.
- Optional #27 metadata columns are shown next to the source reference when
  present and nonempty, otherwise omitted: `slide_title` (verbatim slide title),
  `section` (lecture section) and `topic`, labelled "Topic (editorial)" because it
  is an editorial grouping, not slide text. Metadata is display-only and is not
  searched.
- Empty questions, questions with no matches, unavailable methods and corpus
  loading errors produce a message instead of a crash. There is no fallback to
  another method and no mock ranking.
- Retrievers are cached per method and corpus content (path plus SHA-256 of the
  file bytes), so the index is built once and rebuilt whenever the CSV content
  changes, even if its size and timestamp do not.
- Passage text is shown exactly as stored, with `st.text` (no Markdown or HTML
  parsing), so LaTeX such as `\(P(w)=\frac{\operatorname{count}(w)}{N}\)`,
  indentation and line breaks are not reformatted or turned into code blocks.
  Single-line metadata in the caption is Markdown-escaped.
- Corpus problems show an error message instead of crashing. At startup the app
  only reads the `document` column to list the lecture scope, so a missing or
  non-UTF-8 file is reported then. Missing required columns (`chunk_id`, `text`,
  `document`, `page`) and other invalid data are detected by the retriever when
  it builds the index, on the first search, and shown as a search error.

### Grounded answers in the UI (#14)

After a search, **Get grounded answer** sends exactly the passages shown to
`qa.answer_question`, with the method that produced them (so that method's
evidence floor applies). It never re-searches, and changing the method selector
afterwards does not change the method used: run a new search for that. A new
search clears the previous answer.

- **Answered** (green): the answer plus each source's document, page and chunk ID.
- **Not enough evidence** (yellow): the explanation; no sources are shown.
- **Answer unavailable** (red): the error message and `error_type` (for example
  `missing_credentials`, `configuration`, `timeout`, `ungrounded_citation`).
- The retrieved passages stay visible below the answer in every state.
- Provider settings come from the environment or `.env` (see `.env.example`).
  When they are missing the UI says so; search keeps working and no other
  method or model is substituted.
- Optional #27 fields (`slide_title`, `section`, `topic`) are passed through to
  the answer step unchanged for #18. Only `chunk_id`, `document`, `page` and
  `text` are sent to the model.

Not in scope here: clarification / follow-up controls, which are owned by issue #18.

## Demo

```bash
source .venv/bin/activate
cp .env.example .env               # then set ANTHROPIC_API_KEY
python -m qa.smoke_app             # real search per method + supported/unsupported QA
streamlit run app.py
```

In the UI, choose **Keyword** or **TF-IDF** and ask *Can I read a Stupid backoff
score as a probability, and what discount does the lecture use in its example?*
Press **Search**, then **Get grounded answer**. Both methods rank the evidence
slide `L03_p43` first; expect an answer that the score is not a probability (the
lecture calls it a "relative frequency") and that the example's discount is 0.4,
citing `L03_p43`. Word embeddings and the sentence transformer do not retrieve
`L03_p43` for this question, so "Not enough evidence" is the correct result for
them (verified in `qa/runs/smoke_app_20261208T062541Z.json`). Then ask *What perplexity did the lecture
report for GPT-2 on WikiText-103?* (expect "Not enough evidence").

`qa.smoke_app` searches one real query with every implemented method, then runs
QA03 (supported) and QA04 (unsupported) through search and answer for every
method. It passes when every search returns sourced passages, QA03 is answered
by at least one method, QA04 is never answered, and there are no retrieval or
provider errors. A QA search that errors, or a method that is unavailable, is
reported as a retrieval failure and never counted as a refusal. It writes
`qa/runs/smoke_app_<UTC timestamp>.json` with each method's search status (no
API key). Use `--supported`/`--unsupported` to pick other cases from
`data/qa_cases.csv`, and `--no-answers` to check search only.

### Known limitation: QA01 is intermittent

QA01 (the Laplace "I rain" example) is not a reliable demo. Only the sentence
transformer (MiniLM) retrieves its evidence slide `L03_p35`; keyword, TF-IDF and
word embeddings rank other smoothing slides higher, so they correctly return
"Not enough evidence". Even with `L03_p35` retrieved, the model answered in 1 of
3 recorded smoke runs (`qa/runs/smoke_app_*.json`): the slide's table text is
garbled in `data/chunks.csv`, so the model sometimes declines because it cannot
confirm which row holds the values. That refusal is the intended conservative
behaviour, not an error. Cleaning up the `L03_p35` text is a corpus change to
coordinate with Paria.

### Unreadable `.env`

The app reads `.env` once per run. If it cannot be read (for example wrong
permissions, a folder named `.env`, or text that is not UTF-8), search loads and
works normally, a note names only the error type, and **Get grounded answer**
returns an `error` with `error_type: "configuration"`. The file's contents are
never shown or logged, and the app does not fall back to other settings.

## Tests

```bash
python -m unittest tests.test_app_smoke -v
```

`GroundedAnswerTests` and `AnswerRenderTest` cover #14: passages and metadata
passed to the answer step, the searched method being used, real
insufficient/configuration/missing-key states, and each answer status rendering
with the evidence still visible (the provider is replaced by fixed results).
`EnvFileTests` covers unreadable and non-UTF-8 `.env` files, and
`SmokeCheckTests` checks that retrieval errors fail the smoke check.

The smoke tests use the search functions directly with small temporary
fixture corpora (clearly separate from the real data) plus one check against the
real corpus; they do not need Streamlit installed except for the optional
headless render test, which is skipped when Streamlit is missing.

## Grounded answers: evidence, citations and errors (#11)

`qa.answering.answer_question(question, passages, history=None, *, method=None)`
returns one of three statuses. The rules below decide which.

**`insufficient_evidence`** (empty `sources`, `error_type` is `None`):

- No passages were supplied. The provider is not called.
- `method` was given and every passage scored below that method's calibrated
  evidence floor. The provider is not called.
- The model said the passages do not answer the question.
- The model answered but cited no passage. Such answers are downgraded and the
  uncited answer text is not shown.

**`error` with `error_type: "ungrounded_citation"`**: the model cited a
`chunk_id` that was not supplied, or wrote one in the answer text without
citing it. The whole answer is rejected rather than having the bad source
removed, because the text may depend on that source.

**`error` for provider problems**: `timeout`, `rate_limit`, `authentication`,
`missing_credentials`, `configuration`, `provider_error`, `refused` and
`invalid_response` (a reply that is not valid JSON). These are never reported as
insufficient evidence, and insufficient evidence never sets `error_type`.

### Per-method evidence floors

Retrieval scores use different scales for each method, so no global threshold is
applied. `qa/evidence_floors.json` holds one floor per method. Each floor is
the lowest score at which that method still retrieved the correct chunk in the
official **development** run (`results/issue-15-dev`). The held-out split is
never used, and calibrating on it raises an error. The current floors are
keyword 3.0 shared words, TF-IDF 0.163, mean GloVe 0.776 and MiniLM 0.412.
Passages below a floor are dropped before the prompt is built. Passages without
a numeric score, or from a method without a floor, are kept. Gating happens only
when the caller passes `method=`. The floor filters out clearly unrelated
retrievals, but a passage above it is not thereby shown to support an answer.

Regenerate after a new official dev run:

```bash
python -m qa.calibrate
```

### Recording real outputs for review

Mocked tests show how the code handles a reply, not what a model does. To
record real outputs on `data/qa_cases.csv` plus two prompt-injection cases:

```bash
python -m qa.record_grounding   # needs a working key in .env
```

The recorder writes `qa/runs/grounding_<UTC timestamp>.jsonl`, with one record
per case containing the expected status, the full result and an empty `review`
field for Krishna, followed by a summary line with the configuration, the git
revision and `git_dirty` (whether tracked files differed from that revision).
Configured API keys are replaced with `[REDACTED]` anywhere in a record,
including the raw reply. A matching status is not proof of grounding: check
that each answer is supported by the cited passages.

### Model thinking

Claude Haiku 5.5 thinks before answering by default, and those tokens count
toward `COURSELENS_LLM_MAX_TOKENS`. In exploratory runs before the saved ones
(not kept in `qa/runs/`), thinking used most of a 500-token limit and cut off
QA07 and QA11 before the JSON reply was complete. `COURSELENS_LLM_THINKING=disabled`, the default,
sends `thinking: {"type": "disabled"}`; `default` omits the field. It is
Anthropic-only and recorded in each run's configuration.

### Tests

```bash
python -m unittest tests.test_qa_grounding tests.test_qa_answering -v
```
