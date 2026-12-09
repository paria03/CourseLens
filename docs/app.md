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

Clarification and follow-ups (#18) are described below.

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

## Broad-query clarification and follow-ups (issue #18)

Logic lives in `qa/query_guidance.py`. `app.guided_turn()` wraps it around
`run_search()`, so the selected method, corpus and error handling are the same
as for ordinary searches. Nothing here calls a language model or edits the
corpus, retrievers or QA module.

**When a question counts as broad.** A generic request ("Can you explain X?",
"Tell me about X", "What is X?", or a bare "X?") whose subject has at most two
content words. The subject alone is searched with the selected method (top 10).
Only results whose passage text, slide title or topic mentions the subject
count (whole word or a shared six-letter stem, so "probabilities" matches
"probability"). If those results span at least three reviewed `topic` values
(#27), the app asks the student to pick one instead of answering.

**Relevance check.** Dense retrievers always return nearest neighbours, so
without this check "Can you explain photosynthesis?" would be offered NLP
topics. A broad subject that no passage mentions gets status `not_covered`:
the app says the lectures do not cover it, offers no topics and keeps no
context. Specific questions
("Why do we use smoothing?") are searched directly. A corpus without a `topic`
column switches clarification off.

**What the student sees.** Up to four topics: topics whose label or slide titles
contain the subject first, then by number of matching passages, then by best
rank. Each shows up to three verbatim `slide_title`s and the exact
document/page of every matching passage. The topic is labelled
"Topic (editorial)". A "Search my question as typed" button skips clarification.

**How narrowing works.** After a choice, the retrieval query is the original
question plus the topic label (shown in the UI as "Retrieval query"). The app
retrieves over the whole corpus, keeps only passages whose `topic` is the chosen
one, and returns the top-k ranked 1..k. Chunk IDs, documents and pages are
passed through unchanged. Metadata is still never indexed.

**Follow-ups.** The session keeps only a `SessionContext`: corpus key (path and
SHA-256), method, the anchor question, its topic, the follow-up count and the
last source IDs. No answer text is kept. A short dependent question
("Can you give an example?", "Why is that?", "How is it computed?",
"And for bigrams?") is searched again as follow-up + anchor content words +
topic, restricted to the topic. If nothing in the topic matches, results are
unrestricted. Every answer therefore comes from newly retrieved passages, and
`answer_question` stays stateless (`history=None`). For the grounded answer, `app.answer_text()` makes a follow-up self-contained, e.g. `Can you give an example? (Follow-up to: "Can you explain probability?"; topic: Probability and unigrams)`; earlier answers are never sent.

**When context is cleared:** a corpus change, a method change, a self-contained
new question (topic switch), more than three follow-ups, or "Start over". A
short question in follow-up form that names a new lecture subject ("And
perplexity?" after a probability topic) is also a topic switch: if any of its
content words is mentioned somewhere in the corpus but not in the current
topic's passages (or, with no topic, the last sources), the topic is not
inherited. Generic words ("example", "difference", "formula") and words the
corpus never mentions do not trigger a switch.

**Question sent for the answer.** After a topic choice the answer question is
`<question> (Topic chosen by the student: <topic>)`, so the model does not
refuse it as ambiguous between topics. The
UI says why. Context lives in `st.session_state`, so browser sessions never
share it. Nothing is written to disk.

### Reproducible example (TF-IDF, top-k 3, current `data/chunks.csv`)

The calibrated evidence floors (#11) are unchanged. This example was chosen
because its passages clear them, so each answer step reaches the model.
TF-IDF's floor is 0.163.

1. "Can you explain naive Bayes?" → clarification. Offered topics:
   - Naive Bayes classification (L04_p08, L04_p12, L04_p13, L04_p09)
   - Classifier comparison (L04_p25, L04_p27, L04_p26)
   - Language classification and Bayes rule (L03_p25)
   - Classifier features (L04_p36)
2. Pick "Naive Bayes classification" → query
   `Can you explain naive Bayes? Naive Bayes classification` →
   L04_p08 (04 - Statistical Task Classification.pdf p.8, 0.276),
   L04_p12 (p.12, 0.267), L04_p13 (p.13, 0.196). All three clear the floor.
3. Follow-up "How is it smoothed?" → query
   `How is it smoothed? naive bayes Naive Bayes classification` →
   L04_p08 (0.303), L04_p13 (0.260), L04_p12 (0.258). L04_p13 is the
   Laplace-smoothing slide that answers it.
4. "Why do we use smoothing?" → topic switch, context cleared →
   L03_p44 (0.170), L03_p55 (0.165), L03_p31 (0.111).

Keyword gives the same first option and also clears its floor at steps 2–3
(checked in `tests/test_qa_followups.py::RealCorpusExampleTests`). Press "Get
grounded answer" at steps 2–4 to get the answer for that turn, built from
those passages.

Not every broad subject clears the floors after narrowing. For example,
"Can you explain probability?" → "Probability and unigrams" scores 0.126 with
TF-IDF, so the answer step correctly reports insufficient evidence. The topic
choice and sources still work, but don't use it as a demo answer.

Passing the floor doesn't guarantee an answer: the model must also find the
answer in the passages. In a real-provider run, "Can you give an example?"
after the naive Bayes topic was correctly refused, because the retrieved slides
explain the method but contain no worked example. The demo therefore uses
"How is it smoothed?", which L04_p13 answers directly.

### Recording the example for evaluation and the demo (#16, #21, #22)

```bash
python -m qa.query_guidance                     # search only, TF-IDF, top-k 3
python -m qa.query_guidance --method keyword
python -m qa.query_guidance --answers           # also grounded answers (needs .env)
```

This runs the four turns above (broad "Can you explain naive Bayes?" →
selection of the first offered topic → "How is it smoothed?" →
"Why do we use smoothing?") and writes
`qa/runs/guidance_<method>_<UTC timestamp>.json`. Each turn records the
question, status, mode, the exact retrieval query, the offered topics with their
sources, the selected topic, any reset reason and the ranked
`chunk_id`/document/page/score of every passage and how many of them clear the
method's evidence floor (`passages_above_floor`). With `--answers` it also stores
the self-contained question sent to `answer_question` and the full result. The
file also has the corpus SHA-256, git revision and `git_dirty`, the #18 limits
and, with answers, the provider configuration (never an API key). Record from a
clean tree for the final evidence.

```bash
python -m unittest tests.test_qa_followups -v
```

**Scope.** Both clarification and follow-ups are implemented as required scope
(#2). The limits are fixed in `qa/query_guidance.py` (`MAX_FOLLOWUPS = 3`,
`MIN_BROAD_TOPICS = 3`, `MAX_OPTIONS = 4`, `BROAD_DEPTH = 10`). Broad and
follow-up detection are rule-based, so an unusual phrasing may be searched as an
ordinary question; the student can always type a fuller question.


### Evidence answers (release candidate #48)

Haiku drafts an answer, then Sonnet selects relevant quotations from only the
cited eligible passages. Code checks every quotation against the actual text
then displays each selected passage in full, once, so earlier qualifications
and later caveats cannot be clipped out by an isolated substring. The original draft
is never displayed, even if a model thinks its added explanation is reasonable.
Answers therefore read as complete passages from the reviewed corpus rather
than free paraphrases. A visible label explains that this material includes
team transcriptions and notes, not exclusively verbatim slide wording.
Answers may be longer to preserve context.

For calculation questions, the selected quotes must contain the rule and
values. Code checks the complete arithmetic expression against the quoted
rule, checks values occur in the quoted evidence, and computes the result
using only addition, subtraction, multiplication and division. It never runs
model-written Python. Choosing relevant quotations and mapping symbols to
values still need semantic review; exact copying is not a guarantee of relevance.

Insufficient-evidence replies use a fixed local message. Invalid quotes,
calculations, malformed output or provider failures withhold the draft and
show an error. The retrieved slides remain visible.

The second call defaults to `claude-sonnet-5-5` for Anthropic, with the required
`between_tools` thinking setting. The answer draft keeps the team's Haiku
model and `disabled` setting. Override the selector with
`COURSELENS_LLM_CHECK_MODEL` and `COURSELENS_LLM_CHECK_THINKING`. OpenAI defaults
to its answer model unless overridden. Both model names/modes are recorded.
Two calls add latency and cost. Anthropic selection uses a strict JSON schema;
local validation remains required. See the
[provider's structured-output documentation](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).

The automatic `between_tools` default applies only to the exact checker ID
`claude-sonnet-5-5`. Set `COURSELENS_LLM_CHECK_THINKING` explicitly for other
model IDs. Invalid quotations/calculations intentionally return
`error` / `invalid_response`, rather than being labelled an evidence refusal.
