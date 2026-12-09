"""CourseLens local study UI.

Run with:  streamlit run app.py

Students pick a retrieval method, search, inspect the ranked passages and can
then ask for a grounded answer built only from those passages (issue #14). The
answer step uses qa.answer_question with the same method, so that method's
evidence floor applies; it never re-searches or switches method.

The search logic below is plain Python so it can be tested without Streamlit.
Only main() imports Streamlit. The app never edits retrieval code or data, and it
only offers methods that retrieval.available_methods() reports as implemented.
"""

import csv
import hashlib
from html import escape
import re
from pathlib import Path

from qa import query_guidance
from qa.answering import answer_question, describe_configuration
from qa.record_grounding import load_dotenv
from retrieval import available_methods, build_retriever

PROJECT_FOLDER = Path(__file__).resolve().parent
DEFAULT_CHUNKS = PROJECT_FOLDER / "data" / "chunks.csv"
ENV_FILE = PROJECT_FOLDER / ".env"
ENV_ERROR_MESSAGE = ("The .env file could not be read, so grounded answers are unavailable. "
                     "Fix or remove .env (see .env.example). Search still works.")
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
    "word_embeddings": "GloVe · Word embeddings",
    "sentence_transformer": "MiniLM · Sentence transformer",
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
    # Raw #27 fields are kept (not only the display labels) so they reach the QA
    # step and later clarification/follow-up work (#18) unchanged.
    source_metadata = {field: str(match[field]).strip() for field, _ in OPTIONAL_METADATA_FIELDS
                       if isinstance(match.get(field), str) and match[field].strip()}
    return {
        "rank": rank,
        "chunk_id": match["chunk_id"],
        "document": match["document"],
        "page": int(match["page"]),
        "score": float(match["score"]),
        "text": match["text"],
        "metadata": metadata,
        "source_metadata": source_metadata,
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


def passages_for_answer(results):
    """Turn displayed search results into answer_question passages.

    Keeps the score (for the per-method evidence floor) and any #27 metadata.
    Only chunk_id, document, page and text are sent to the model.
    """
    return [
        {"chunk_id": r["chunk_id"], "document": r["document"], "page": r["page"],
         "text": r["text"], "score": r["score"], **r.get("source_metadata", {})}
        for r in results
    ]


def load_env(path=None):
    """Read provider settings from .env without letting a bad file stop the app.

    Returns (env, problem). problem is None, or only the exception type name
    (e.g. "PermissionError", "UnicodeDecodeError"): never the file's contents,
    which may hold an API key. A missing .env is not a problem; the process
    environment is used.
    """
    try:
        return load_dotenv(Path(path or ENV_FILE)), None
    except (OSError, ValueError) as error:  # ValueError covers UnicodeDecodeError
        return None, type(error).__name__


def env_error_result():
    """QA error for an unreadable .env; retrieval is unaffected."""
    return {"status": "error", "answer": ENV_ERROR_MESSAGE, "sources": [],
            "error_type": "configuration"}


def run_answer(question, method, results, answerer=None, env=None, env_problem=None):
    """Grounded answer from exactly the passages already shown for this search.

    Returns answer_question's dict ({"status", "answer", "sources", "error_type"}).
    The method is the one that produced the results, never the current
    selector value, so a later selector change cannot silently switch methods.
    """
    if env_problem:
        # Never fall back to the process environment: that could silently use
        # different settings from the ones the student configured.
        return env_error_result()
    answerer = answerer or answer_question  # looked up at call time so tests can patch it
    return answerer(question.strip(), passages_for_answer(results), method=method, env=env)


def guided_turn(question, method, top_k=DEFAULT_TOP_K, chunks_path=None, context=None,
                selected_topic=None, clarify=True, retriever_getter=get_retriever):
    """One clarification/follow-up turn (issue #18) on top of run_search().

    Returns query_guidance.run_turn()'s dict. Corpus read errors are reported
    as status "error" like run_search().
    """
    if not isinstance(question, str) or not question.strip():
        return {"status": "empty_question", "message": "Type a question to search the lectures.",
                "results": [], "context": context, "mode": "new", "reset_reason": None}
    try:
        corpus = corpus_key(chunks_path)
        catalog = query_guidance.load_catalog(corpus[0])
    except (OSError, KeyError, ValueError, csv.Error) as error:
        return {"status": "error", "results": [], "context": None, "mode": "new", "reset_reason": None,
                "message": f"Could not load or search the lectures: {error}"}

    def search(query, depth):
        return run_search(query, method, depth, chunks_path, retriever_getter)

    return query_guidance.run_turn(question, method=method, corpus=corpus, catalog=catalog,
                                   search=search, top_k=int(top_k), context=context,
                                   selected_topic=selected_topic, clarify=clarify)


def answer_text(question, response):
    """Question sent to answer_question for this turn.

    A follow-up ("Can you give an example?") is made self-contained by naming
    the anchor question and topic; a topic selection names the chosen topic. No earlier answer is sent: answers are
    grounded only in this turn's retrieved passages, and history stays None.
    """
    question = question.strip()
    context = response.get("context")
    if response.get("mode") == "followup" and context is not None:
        topic = f"; topic: {context.topic}" if context.topic else ""
        return f'{question} (Follow-up to: "{context.anchor_question}"{topic})'
    if response.get("mode") == "selection" and context is not None and context.topic:
        # The student chose this topic, so the model should not treat the
        # question as ambiguous between topics.
        return f"{question} (Topic chosen by the student: {context.topic})"
    return question


ANSWER_STATUS_LABELS = {
    "answered": "Answered from the lecture passages",
    "insufficient_evidence": "Not enough evidence in the retrieved passages",
    "error": "Answer unavailable",
}


def render_answer(st, result):
    label = ANSWER_STATUS_LABELS.get(result["status"], result["status"])
    text = escape_markdown(result["answer"])
    if result["status"] == "answered":
        st.success(f"**{label}**\n\n{text}")
        st.markdown("**Sources**")
        st.markdown("\n".join(
            f"- {escape_markdown(s['document'])}, page {s['page']} (chunk `{s['chunk_id']}`)"
            for s in result["sources"]))
    elif result["status"] == "insufficient_evidence":
        st.warning(f"**{label}**\n\n{text}")
    else:
        st.error(f"**{label}**\n\n{text}")
        st.caption(f"Error type: `{result['error_type']}`. The passages below are unaffected.")


def main():
    import streamlit as st

    st.set_page_config(page_title="CourseLens — Your lecture companion", page_icon="📖",
                       layout="wide")
    styles = (PROJECT_FOLDER / "ui_styles.css").read_text(encoding="utf-8")
    st.html(f"<style>{styles}</style>")
    env, env_problem = load_env()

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

    with st.sidebar:
        st.html('''<div class="brand"><div class="brand-icon">C<span>l</span></div>
            <div>CourseLens<small>A LITTLE CLARITY FOR YOUR COURSE</small></div></div>''')
        st.html('<div class="sidebar-label">YOUR LIBRARY</div>')
        st.caption("Search is limited to these course lectures.")
        for number, name in enumerate(scope, start=1):
            title = re.sub(r"^\d+\s*[-–]\s*", "", Path(name).stem)
            st.html(f'''<div class="lecture"><span class="lecture-number">0{number}</span>
                <div><strong>{escape(title)}</strong><small>{escape(name)}</small></div></div>''')
        st.html('<div class="sidebar-label sidebar-gap">A SIMPLE WAY TO STUDY</div>')
        st.markdown("**1. Ask a question**  \nChoose a search method and find relevant slides.")
        st.markdown("**2. Follow the evidence**  \nRead the passages and original PDF page references.")
        st.markdown("**3. Go a little deeper**  \nRequest a grounded answer or ask a short follow-up.")
        st.divider()
        st.caption("Grounded answers use the retrieved course material. If it is insufficient, the app will say so.")
        st.html('<div class="team-credit">MADE BY TEAM KAP<br><strong>Angelina · Krishna · Paria</strong></div>')

    st.html(f'''<div class="hero">
        <div class="eyebrow"><span></span> YOUR LECTURE COMPANION</div>
        <h1>Less searching.<br><em>More understanding.</em></h1>
        <p>Find the right slide, explore an idea, and keep the evidence close.</p>
        <div class="library-summary"><span><strong>{len(scope):02d}</strong> course lectures</span>
            <span><strong>{len(methods):02d}</strong> search methods</span>
            <span class="source-note">Original PDF page references</span></div>
        </div>''')

    if not methods:
        st.error("No retrieval methods are available yet.")
        return

    with st.form("search"):
        st.html('<div class="form-heading">What would you like to understand?</div>')
        question = st.text_input("Question", placeholder="For example, why do we use smoothing?",
                                 label_visibility="collapsed")
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            method = st.selectbox("Retrieval method", methods,
                                  format_func=lambda m: METHOD_LABELS.get(m, m),
                                  help="Keyword counts shared words. TF-IDF weights distinctive words. "
                                       "GloVe and MiniLM compare text embeddings.")
        with right:
            top_k = st.slider("Number of passages (top-k)", 1, MAX_TOP_K, DEFAULT_TOP_K)
        submitted = st.form_submit_button("Search", type="primary", width="stretch")
        st.caption("Search first. You can request a grounded answer once you have passages.")

    state = st.session_state
    state.setdefault("guidance_context", None)   # bounded follow-up context (#18), this session only
    state.setdefault("pending", None)            # broad question awaiting a topic choice

    def run(text, **kwargs):
        with st.spinner("Searching..."):
            response = guided_turn(text, method, top_k, context=state.guidance_context,
                                   retriever_getter=ui_get_retriever, **kwargs)
        state.guidance_context = response.get("context")
        state.pending = ({"question": text, "options": response["options"], "method": method}
                         if response["status"] == "clarify" else None)
        # A new search replaces the old one and discards any answer for it.
        state["last_search"] = {"question": text, "method": method, "response": response}
        state.pop("last_answer", None)

    if submitted:
        run(question)

    pending = state.pending
    if pending and pending["method"] != method:
        # The topics were found with another method; never mix them with this one.
        state.pending = None
        state.pop("last_search", None)
        st.warning("The retrieval method changed, so the topic choices were cleared. "
                   "Press Search to ask again with this method.")
        return
    if pending:
        st.subheader("Let's narrow it down")
        st.info(f"\"{escape_markdown(pending['question'])}\" covers several lecture topics. "
                "Pick one so the answer can focus on it:")
        for index, option in enumerate(pending["options"]):
            pages = ", ".join(f"{s['document']} p.{s['page']}" for s in option["sources"])
            with st.container(border=True, key=f"topic-card-{index}"):
                if st.button(option["topic"], key=f"topic-{index}", width="stretch"):
                    run(pending["question"], selected_topic=option["topic"])
                    st.rerun()
                st.caption(f"Topic (editorial). Slides: {escape_markdown('; '.join(option['slide_titles']))}"
                           f" · Sources: {escape_markdown(pages)}")
        if st.button("Search my question as typed", key="topic-none"):
            run(pending["question"], clarify=False)
            st.rerun()
        return

    search = state.get("last_search")
    if search is None:
        st.html('''<div class="empty-state"><div class="empty-mark">↗</div>
            <h3>Start with a question. Find your way in.</h3>
            <p>Your lecture passages and source references will appear here.</p>
            <div class="question-ideas"><span>Why do we use smoothing?</span>
            <span>What is the Markov assumption?</span></div></div>''')
        return
    response, searched_method = search["response"], search["method"]
    if response.get("reset_reason"):
        st.warning(response["reset_reason"])
    status = response["status"]
    if status == "error":
        st.error(response["message"])
        return
    if status != "ok":
        st.info(response["message"])
        return

    mode_note = {"selection": "Narrowed to the topic you picked.",
                 "followup": "Follow-up: searched again using your earlier question and topic."
                 }.get(response.get("mode"), "")
    st.caption(f"{mode_note} Retrieval query: \"{escape_markdown(response['query'])}\"".strip())
    label = METHOD_LABELS.get(searched_method, searched_method)
    st.markdown(f"**Question:** {escape_markdown(search['question'].strip())} · **Method:** {label}")

    with st.container(border=True, key="answer-panel"):
        st.html('<div class="form-heading">Bring the evidence together</div>')
        st.caption("Get an answer built from checked course passages, with sources you can follow.")
        if env_problem:
            st.caption(f"Grounded answers are unavailable: .env could not be read ({env_problem}). "
                       "Search still works.")
        elif not describe_configuration(env)["configured"]:
            st.caption("Grounded answers are not configured (see .env.example); search still works.")
        if st.button("Get grounded answer", help="Answer using only the passages below."):
            with st.spinner("Checking the course evidence..."):
                st.session_state["last_answer"] = run_answer(answer_text(search["question"], response),
                                                        searched_method, response["results"], env=env,
                                                        env_problem=env_problem)
        if "last_answer" in st.session_state:
            render_answer(st, st.session_state["last_answer"])

    # Evidence stays visible whatever the answer status.
    st.subheader("Retrieved passages")
    st.caption(f"{response['message']} Scores are {label} similarity "
               "values, not answer confidence, and are not comparable across methods.")
    for result in response["results"]:
        with st.container(border=True, key=f"passage-{result['rank']}"):
            st.html(f'''<div class="result-source"><span class="rank">{result['rank']:02d}</span>
                <span>{escape(result['document'])}</span><span class="page-tag">Page {result['page']}</span></div>''')
            title = result["source_metadata"].get("slide_title")
            if title:
                st.markdown(f"### {escape_markdown(title)}")
            details = [f"Chunk `{result['chunk_id']}`", f"score {result['score']:.3f}"]
            details += [f"{label_}: {escape_markdown(value)}" for label_, value in result["metadata"]
                        if label_ != "Slide title"]
            st.caption(" · ".join(details))
            # Keep the original passage literal, including LaTeX and line breaks.
            st.text(result["text"], width="stretch")

    if state.guidance_context is not None:
        st.caption(f"You can ask up to {response.get('followups_left', 0)} short follow-up(s) such as "
                   "\"Can you give an example?\". A complete new question starts a new topic.")
        if st.button("Start over", key="reset-context"):
            state.guidance_context = None
            state.pop("last_search", None)
            state.pop("last_answer", None)
            st.rerun()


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
