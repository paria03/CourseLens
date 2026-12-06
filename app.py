"""CourseLens local study UI.

Run with:  streamlit run app.py

The search logic below is plain Python so it can be tested without Streamlit.
Only main() imports Streamlit. The app never edits retrieval code or data, and it
only offers methods that retrieval.available_methods() reports as implemented.
"""

import csv
import hashlib
import re
from pathlib import Path

from retrieval import available_methods, build_retriever

PROJECT_FOLDER = Path(__file__).resolve().parent
DEFAULT_CHUNKS = PROJECT_FOLDER / "data" / "chunks.csv"
MAX_TOP_K = 10
DEFAULT_TOP_K = 3

# Optional reviewed metadata, field names agreed in issue #27. Shown only when a
# column is present and nonempty. slide_title is verbatim from the slide;
# section and topic are editorial groupings, labelled so they are not mistaken
# for slide text.
OPTIONAL_METADATA_FIELDS = (
    ("slide_title", "Slide title"),
    ("section", "Section"),
    ("topic", "Topic (editorial)"),
)

METHOD_LABELS = {
    "keyword": "Keyword",
    "tfidf": "TF-IDF",
    "word_embeddings": "Word embeddings",
    "sentence_transformer": "Sentence transformer",
}

# Cache of built retrievers, keyed by method + corpus path + corpus content.
# The SHA-256 of the file bytes changes whenever the content changes, even if
# the size and modification time do not, so a stale index is never reused.
_RETRIEVER_CACHE = {}


def corpus_key(chunks_path=None):
    path = Path(chunks_path or DEFAULT_CHUNKS).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return (str(path), digest)


# Every ASCII punctuation character may be backslash-escaped in Markdown, which
# makes Streamlit show it literally: no math rendering for $...$, no emphasis
# from * or _, and LaTeX backslashes kept as typed.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|$<>~&=:\"'^%@,;?/])")


def escape_markdown(text):
    """Return text that Streamlit Markdown displays exactly as the original."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def get_retriever(method, chunks_path=None):
    """Build a retriever once per (method, corpus file version) and reuse it."""
    key = (method,) + corpus_key(chunks_path)
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = build_retriever(method=method, chunks_path=key[1])
    return _RETRIEVER_CACHE[key]


def lecture_scope(chunks_path=None):
    """Return the sorted source documents the search covers (read-only)."""
    path = Path(chunks_path or DEFAULT_CHUNKS)
    with path.open(encoding="utf-8-sig", newline="") as file:
        return sorted({row["document"] for row in csv.DictReader(file) if row.get("document")})


def format_match(rank, match):
    """Turn one search match into display fields, including optional metadata."""
    metadata = []
    for field, label in OPTIONAL_METADATA_FIELDS:
        value = match.get(field)
        if isinstance(value, str):
            value = value.strip()
        if value:
            metadata.append((label, str(value)))
    return {
        "rank": rank,
        "chunk_id": match["chunk_id"],
        "document": match["document"],
        "page": int(match["page"]),
        "score": float(match["score"]),
        "text": match["text"],
        "metadata": metadata,
    }


def run_search(question, method, top_k=DEFAULT_TOP_K, chunks_path=None, retriever_getter=get_retriever):
    """Return {"status": ..., "message": ..., "results": [...]}.

    status is one of "ok", "empty_question", "no_matches", "unavailable_method"
    or "error". Errors never fall back to another method or to mock data.
    """
    if not isinstance(question, str) or not question.strip():
        return {"status": "empty_question", "message": "Type a question to search the lectures.", "results": []}
    if method not in available_methods():
        return {"status": "unavailable_method",
                "message": f"The {method!r} method is not available yet.", "results": []}
    try:
        retriever = retriever_getter(method, chunks_path)
        matches = retriever.search(question.strip(), top_k=int(top_k))
    except (ImportError, OSError, ValueError, NotImplementedError) as error:
        return {"status": "error", "message": f"Could not load or search the lectures: {error}", "results": []}
    except Exception as error:  # e.g. a future model failing to load; no details leaked
        return {"status": "error", "results": [],
                "message": f"The {method!r} method failed unexpectedly ({type(error).__name__})."}
    if not matches:
        return {"status": "no_matches",
                "message": "No lecture passages matched this question with the selected method. "
                           "Try different wording or another method.",
                "results": []}
    results = [format_match(rank, match) for rank, match in enumerate(matches, start=1)]
    return {"status": "ok", "message": f"{len(results)} passage(s) found.", "results": results}


def main():
    import streamlit as st

    st.set_page_config(page_title="CourseLens", layout="centered")
    st.title("CourseLens")
    st.caption("Search lecture passages. Results are retrieved slides, not generated answers.")

    # Streamlit re-executes this script on every interaction, so the module-level
    # cache would be reset; st.cache_resource keeps one index per corpus/config.
    @st.cache_resource(show_spinner="Building the search index...")
    def cached_retriever(method, path, content_sha256):
        return build_retriever(method=method, chunks_path=path)

    def ui_get_retriever(method, chunks_path=None):
        return cached_retriever(method, *corpus_key(chunks_path))

    methods = available_methods()
    try:
        scope = lecture_scope()
    except (OSError, KeyError, ValueError, csv.Error) as error:
        # ValueError covers UnicodeDecodeError from a non-UTF-8 corpus file.
        st.error(f"Could not read the lecture corpus: {type(error).__name__}: {error}")
        return

    st.markdown("**Scope:** searches cover only these lectures:")
    st.markdown("\n".join(f"- {name}" for name in scope))

    if not methods:
        st.error("No retrieval methods are available yet.")
        return

    with st.form("search"):
        question = st.text_input("Question", placeholder="Why do we use smoothing?")
        method = st.selectbox("Retrieval method", methods,
                              format_func=lambda m: METHOD_LABELS.get(m, m))
        top_k = st.slider("Number of passages (top-k)", 1, MAX_TOP_K, DEFAULT_TOP_K)
        submitted = st.form_submit_button("Search")

    if not submitted:
        return

    with st.spinner("Searching..."):
        response = run_search(question, method, top_k, retriever_getter=ui_get_retriever)

    status = response["status"]
    if status == "error":
        st.error(response["message"])
        return
    if status != "ok":
        st.info(response["message"])
        return

    st.caption(f"{response['message']} Scores are {METHOD_LABELS.get(method, method)} similarity "
               "values, not answer confidence, and are not comparable across methods.")
    for result in response["results"]:
        st.subheader(f"{result['rank']}. {result['document']}, page {result['page']}")
        details = [f"Chunk `{result['chunk_id']}`", f"score {result['score']:.3f}"]
        details += [f"{label}: {escape_markdown(value)}" for label, value in result["metadata"]]
        st.caption(" · ".join(details))
        # st.text does no Markdown or HTML parsing, so passage text (LaTeX,
        # indentation, line breaks) is shown exactly as stored in the corpus.
        st.text(result["text"], width="stretch")


def _running_in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        return False
    return get_script_run_ctx(suppress_warning=True) is not None


if _running_in_streamlit():
    main()
elif __name__ == "__main__":
    print("Launch the UI with: streamlit run app.py")
