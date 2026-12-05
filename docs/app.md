# CourseLens app

A local Streamlit UI for searching the two lecture PDFs in `data/chunks.csv`.
It currently uses TF-IDF; other methods appear automatically once
`retrieval.available_methods()` lists them.

## Install and launch

From the repository folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-app.txt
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
- Retrievers are cached per method and corpus file version (path, size,
  modification time), so the index is built once and rebuilt if the CSV changes.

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
