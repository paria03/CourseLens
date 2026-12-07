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

Not in scope here: grounded answers (`answer_question`), and clarification /
follow-up controls, which are owned by issue #18.

## Tests

```bash
python -m unittest tests.test_app_smoke -v
```

The smoke tests use the search functions directly with small temporary
fixture corpora (clearly separate from the real data) plus one check against the
real corpus; they do not need Streamlit installed except for the optional
headless render test, which is skipped when Streamlit is missing.
