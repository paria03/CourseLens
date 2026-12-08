"""Broad-query clarification and limited follow-ups (issue #18).

Everything here works on retrieval results and the reviewed passage metadata
from issue #27 (slide_title, section, topic). It never calls a language model
and never changes retrieval code, the corpus or the QA module:

* Clarification: a short, generic question ("Can you explain probability?")
  whose top results spread over several lecture topics is not answered yet.
  The student is offered those topics (with verbatim slide titles and exact
  document/page sources) and picks one. The selection narrows retrieval to
  passages of that topic.
* Follow-ups: a short dependent question ("Why is that?", "Can you give an
  example?") reuses a small, session-local context (the anchor question and
  topic) to build a new retrieval query. The answer is always grounded in
  newly retrieved passages; earlier answers are never passed on as evidence,
  so answer_question() stays stateless (history=None).

The context is cleared when the corpus or method changes, when the follow-up
limit is reached and when the student asks a new, self-contained question.
It lives only in the caller's session (st.session_state in the app); nothing
is stored on disk or shared between sessions.

The search callable passed to the functions below has the signature
search(question, top_k) -> app.run_search() response dict.
"""

import csv
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

# How many results to inspect when deciding whether a question is broad.
BROAD_DEPTH = 10
# A question is broad only if its top results cover at least this many topics.
MIN_BROAD_TOPICS = 3
# At most this many topics are offered to the student.
MAX_OPTIONS = 4
# Slide titles shown per offered topic.
TITLES_PER_OPTION = 3
# A generic question may name at most this many content words to count as broad.
MAX_BROAD_TERMS = 2
# Follow-ups allowed per anchor question before the context is cleared.
MAX_FOLLOWUPS = 3

STOPWORDS = frozenset("""
a an the of to in on for and or is are was were be been do does did can could
would will should me my we our you your i it its this that these those what
whats which how why when where who whom please some about with from by as at
into than then so just more tell explain describe summarise summarize overview
give show teach help understand go over mean means meant there their them they
""".split())

# Generic request forms. The captured group is the subject of the question.
_BROAD_FORMS = re.compile(
    r"^(?:(?:can|could|would|will) you\s+)?(?:please\s+)?"
    r"(?:explain|describe|summari[sz]e|tell me about|teach me(?: about)?|go over|"
    r"help me understand|give (?:me )?an overview of|overview of|what (?:is|are)|what's)"
    r"\s+(?P<subject>.+)$",
    re.IGNORECASE,
)

# Openings that only make sense as a continuation of the previous question.
_FOLLOWUP_OPENINGS = re.compile(
    r"^(?:and|but|also|so|then|how so|"
    r"(?:can|could|would) you (?:give|show|elaborate|explain (?:that|it|this|more))|"
    r"give me an example|for example|example|elaborate|more detail|tell me more|go on|"
    r"what does (?:that|it|this) mean|what do you mean)\b",
    re.IGNORECASE,
)
_ANAPHORA = re.compile(r"\b(?:it|its|that|this|they|them|those|these)\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

METADATA_FIELDS = ("topic", "section", "slide_title")


def content_terms(text):
    """Lower-cased words of text without stopwords, in order, without repeats."""
    seen = []
    for word in _WORD.findall(text.lower()):
        if word not in STOPWORDS and word not in seen:
            seen.append(word)
    return seen


def load_catalog(chunks_path):
    """Map chunk_id -> reviewed metadata from the corpus CSV (read-only).

    Returns {} when the corpus has no topic column, in which case clarification
    is switched off and questions are searched as typed.
    """
    with Path(chunks_path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "topic" not in (reader.fieldnames or []):
            return {}
        catalog = {}
        for row in reader:
            entry = {name: (row.get(name) or "").strip() for name in METADATA_FIELDS}
            entry["document"] = row["document"]
            entry["page"] = int(row["page"])
            # Words of the passage and its labels, for relevance checks only.
            entry["words"] = frozenset(_WORD.findall(" ".join(
                [row.get("text") or "", entry["slide_title"], entry["topic"]]).lower()))
            catalog[row["chunk_id"]] = entry
        return catalog


# Words that ask for more about the current topic rather than naming a new one.
FOLLOWUP_GENERIC = frozenset("""
example examples detail details different difference differ mean work works computed
compute calculated calculate used use step steps again another case cases formula
""".split())
# Prefix length used to match related word forms (probability/probabilities).
STEM_LENGTH = 6


def _mentions(term, words):
    """True if term, or a word sharing its first STEM_LENGTH letters, is in words."""
    if term in words:
        return True
    stem = term[:STEM_LENGTH]
    return len(term) >= STEM_LENGTH and any(word.startswith(stem) for word in words)


def corpus_mentions(term, catalog, chunk_ids=None):
    """True if term appears in the text, slide title or topic of any given chunk."""
    ids = catalog if chunk_ids is None else chunk_ids
    return any(_mentions(term, catalog[i]["words"]) for i in ids if i in catalog)


def broad_subject(question):
    """Return the subject of a short generic question, or None if it is specific."""
    text = question.strip().rstrip("?.! ")
    match = _BROAD_FORMS.match(text)
    subject = match.group("subject") if match else text
    terms = content_terms(subject)
    if not terms or len(terms) > MAX_BROAD_TERMS:
        return None
    # A bare phrase ("probability?") counts; a longer specific sentence does not.
    if not match and len(_WORD.findall(text.lower())) > MAX_BROAD_TERMS:
        return None
    return " ".join(terms)


def clarification_options(question, results, catalog):
    """Offer topics for a broad question, or return None to answer directly.

    results are app.run_search() results (deepest first BROAD_DEPTH are used).
    Each option keeps exact chunk IDs and document/page sources so the UI can
    show where the topic comes from before the student chooses it.
    """
    if not catalog or broad_subject(question) is None:
        return None
    subject_terms = broad_subject(question).split()
    options = {}
    for result in results[:BROAD_DEPTH]:
        entry = catalog.get(result["chunk_id"])
        if not entry or not entry["topic"]:
            continue
        # Relevance check: only passages that mention the subject can suggest a
        # topic. Dense retrievers always return neighbours, even for subjects
        # the lectures never cover ("photosynthesis").
        if not any(_mentions(term, entry.get("words", ())) for term in subject_terms):
            continue
        option = options.setdefault(entry["topic"], {
            "topic": entry["topic"],
            "section": entry["section"],
            "best_rank": result["rank"],
            "slide_titles": [],
            "sources": [],
        })
        option["sources"].append({"chunk_id": result["chunk_id"],
                                  "document": result["document"], "page": result["page"]})
        title = entry["slide_title"]
        if title and title not in option["slide_titles"] and len(option["slide_titles"]) < TITLES_PER_OPTION:
            option["slide_titles"].append(title)
    if len(options) < MIN_BROAD_TOPICS:
        return None
    subject = set(broad_subject(question).split())

    def names_subject(option):
        # Whole-word match of the subject in the topic label or its slide titles.
        words = set(_WORD.findall(" ".join([option["topic"], *option["slide_titles"]]).lower()))
        return bool(subject & words)

    # Topics that name the subject first, then topics with more matching
    # passages, then the best retrieval rank; topic name breaks exact ties.
    ranked = sorted(options.values(), key=lambda option: (
        not names_subject(option), -len(option["sources"]), option["best_rank"], option["topic"]))
    return ranked[:MAX_OPTIONS]


def topic_chunk_ids(catalog, topic):
    return frozenset(chunk_id for chunk_id, entry in catalog.items() if entry["topic"] == topic)


def narrowed_query(question, topic):
    """Retrieval query for a question restricted to one topic.

    The editorial topic label is added to the query text only after the
    student chose it; it is never added to the index.
    """
    return f"{question.strip()} {topic}"


def restrict_to_topic(response, allowed_ids, top_k):
    """Keep only results from allowed_ids, re-ranked 1..top_k, IDs unchanged."""
    if response["status"] != "ok":
        return response
    kept = [dict(result) for result in response["results"] if result["chunk_id"] in allowed_ids][:top_k]
    if not kept:
        return {"status": "no_matches", "results": [],
                "message": "No passages from the selected topic matched. Try rephrasing."}
    for rank, result in enumerate(kept, start=1):
        result["rank"] = rank
    return {"status": "ok", "message": f"{len(kept)} passage(s) found in the selected topic.",
            "results": kept}


@dataclass(frozen=True)
class SessionContext:
    """Bounded, session-local context for follow-ups. Never persisted."""

    corpus: tuple          # app.corpus_key(): path + SHA-256 of the corpus bytes
    method: str
    anchor_question: str   # the last self-contained question
    topic: str = ""        # selected or inferred topic, "" if unknown
    followups_used: int = 0
    last_source_ids: tuple = field(default_factory=tuple)


def is_followup(question):
    """True for short questions that depend on the previous turn."""
    text = question.strip()
    words = _WORD.findall(text.lower())
    if words in (["why"], ["how"], ["how", "so"]):
        return True
    depends = bool(_FOLLOWUP_OPENINGS.match(text)) or (len(words) <= 6 and bool(_ANAPHORA.search(text)))
    # A question naming its own subject ("What about Kneser-Ney smoothing?",
    # "Why do we use smoothing?") is self-contained, so it starts a new context.
    return depends and len(set(content_terms(text)) - {"example", "examples", "detail"}) <= 1


def plan_turn(context, question, corpus, method):
    """Decide how to treat a new question.

    Returns (kind, query, context_or_None, reset_reason):
      kind "new"      -> self-contained question; old context dropped
      kind "followup" -> query combines the question with the anchor and topic
    reset_reason explains why an existing context was cleared, or is None.
    """
    reason = None
    if context is not None:
        if context.corpus != corpus:
            reason = "The lecture corpus changed, so earlier context was cleared."
        elif context.method != method:
            reason = "The retrieval method changed, so earlier context was cleared."
        elif not is_followup(question):
            reason = "New topic: earlier context was cleared."
        elif context.followups_used >= MAX_FOLLOWUPS:
            reason = (f"Follow-up limit ({MAX_FOLLOWUPS}) reached, so earlier context was "
                      "cleared. Please ask a complete question.")
        else:
            anchor = " ".join(content_terms(context.anchor_question))
            query = " ".join(part for part in (question.strip(), anchor, context.topic) if part)
            return "followup", query, replace(context, followups_used=context.followups_used + 1), None
    return "new", question.strip(), None, reason


def introduces_new_subject(question, context, catalog):
    """True if a short follow-up names a lecture subject outside the current context.

    "And perplexity?" after a question about probability looks like a
    follow-up, but it names a subject the lectures cover elsewhere and the
    current topic's passages never mention, so it must not inherit that topic.
    Words the corpus never mentions (typos, filler) do not count.
    """
    if not catalog:
        return False
    if context.topic:
        scope = topic_chunk_ids(catalog, context.topic)
    else:
        scope = set(context.last_source_ids)
    anchor = set(content_terms(context.anchor_question))
    for term in content_terms(question):
        if term in FOLLOWUP_GENERIC or term in anchor:
            continue
        if corpus_mentions(term, catalog) and not corpus_mentions(term, catalog, scope):
            return True
    return False


def dominant_topic(results, catalog):
    """Topic of the best-ranked result, used as the follow-up topic."""
    for result in results:
        topic = catalog.get(result["chunk_id"], {}).get("topic")
        if topic:
            return topic
    return ""


def run_turn(question, *, method, corpus, catalog, search, top_k, context=None,
             selected_topic=None, clarify=True, corpus_size=None):
    """One student turn. Returns a response dict for the UI.

    status values: those of app.run_search(), plus "clarify" (with "options").
    The returned "context" is the SessionContext to keep for the next turn
    (None when there is nothing to follow up on). "mode" is "new",
    "selection" or "followup"; "query" is the exact retrieval query used,
    and "reset_reason" is set when an earlier context was cleared.
    clarify=False searches a broad question as typed (the student declined
    to pick a topic).
    """
    depth = corpus_size or max(len(catalog), top_k)

    if selected_topic is not None:
        allowed = topic_chunk_ids(catalog, selected_topic)
        query = narrowed_query(question, selected_topic)
        response = restrict_to_topic(search(query, depth), allowed, top_k)
        return _finish(response, question, query, "selection", selected_topic,
                       corpus, method, None)

    kind, query, followup_context, reset_reason = plan_turn(context, question, corpus, method)
    if kind == "followup" and introduces_new_subject(question, context, catalog):
        kind, query, followup_context = "new", question.strip(), None
        reset_reason = "New topic: earlier context was cleared."

    if kind == "followup":
        allowed = topic_chunk_ids(catalog, followup_context.topic) if followup_context.topic else None
        response = search(query, depth if allowed else top_k)
        if allowed:
            narrowed = restrict_to_topic(response, allowed, top_k)
            # Fall back to unrestricted results if the topic has no match.
            response = narrowed if narrowed["status"] == "ok" else _truncate(response, top_k)
        out = dict(response, mode="followup", query=query, reset_reason=None,
                   context=followup_context if response["status"] == "ok" else None)
        if out["context"] is not None:
            out["context"] = replace(out["context"],
                                     last_source_ids=tuple(r["chunk_id"] for r in response["results"]))
        out["followups_left"] = MAX_FOLLOWUPS - followup_context.followups_used
        return out

    subject = broad_subject(question) if catalog and clarify else None
    if subject:
        # Probe with the subject alone so filler words ("can you explain")
        # do not decide which topics are offered.
        probe = search(subject, BROAD_DEPTH)
        options = clarification_options(question, probe["results"], catalog) if probe["status"] == "ok" else None
        if not any(corpus_mentions(term, catalog) for term in subject.split()):
            return {"status": "not_covered", "results": [], "mode": "new", "query": subject,
                    "context": None, "reset_reason": reset_reason, "followups_left": 0,
                    "message": f"The lectures do not mention \"{subject}\", so there are no "
                               "lecture topics to choose from. Ask about a subject from the "
                               "listed lectures."}
        if options:
            return {"status": "clarify", "results": [], "options": options, "mode": "new",
                    "query": subject, "context": None, "reset_reason": reset_reason,
                    "message": "This question covers several lecture topics. "
                               "Pick one so the answer can focus on it."}
    probe = search(query, top_k)
    response = _truncate(probe, top_k)
    topic = dominant_topic(response["results"], catalog) if response["status"] == "ok" else ""
    return _finish(response, question, query, "new", topic, corpus, method, reset_reason)


def _truncate(response, top_k):
    if response["status"] != "ok":
        return response
    return dict(response, results=response["results"][:top_k],
                message=f"{min(top_k, len(response['results']))} passage(s) found.")


def _finish(response, question, query, mode, topic, corpus, method, reset_reason):
    context = None
    if response["status"] == "ok":
        context = SessionContext(corpus=corpus, method=method, anchor_question=question,
                                 topic=topic,
                                 last_source_ids=tuple(r["chunk_id"] for r in response["results"]))
    return dict(response, mode=mode, query=query, context=context, reset_reason=reset_reason,
                followups_left=MAX_FOLLOWUPS if context else 0)


# ---------------------------------------------------------------- demo record

DEMO_SCRIPT = (
    # (label, question, how the turn is run)
    # Chosen because, with TF-IDF and keyword, the selected topic's passages
    # clear the calibrated evidence floors (checked in the record and tests).
    ("broad", "Can you explain naive Bayes?", "new"),
    ("selection", "Can you explain naive Bayes?", "select_first"),
    # The Naive Bayes slides explain smoothing (L04_p13) but give no worked
    # example, so "Can you give an example?" is correctly refused here.
    ("followup", "How is it smoothed?", "context"),
    ("topic_switch", "Why do we use smoothing?", "context"),
)


def record_demo(method="tfidf", top_k=3, answers=False, out_dir=None, env=None):
    """Run the documented broad -> selection -> follow-up -> topic-switch flow.

    Writes qa/runs/guidance_<method>_<UTC timestamp>.json for #16/#21/#22 and
    returns the record. With answers=True each answerable turn also gets a
    grounded answer (needs a configured provider); no API key is ever written.
    """
    import datetime
    import json
    import subprocess

    import app  # imported here: app imports this module
    from qa.evidence import apply_floor, load_floors

    floors = load_floors()

    if answers and env is None:
        from qa.record_grounding import load_dotenv
        env = load_dotenv(app.PROJECT_FOLDER / ".env")
    corpus = app.corpus_key()
    turns, context, options = [], None, None
    for label, question, how in DEMO_SCRIPT:
        kwargs = {}
        if how == "select_first":
            kwargs["selected_topic"] = options[0]["topic"]
        elif how == "context":
            kwargs["context"] = context
        response = app.guided_turn(question, method, top_k, **kwargs)
        if response["status"] == "clarify":
            options = response["options"]
        context = response.get("context")
        turn = {
            "label": label, "question": question, "status": response["status"],
            "mode": response.get("mode"), "selected_topic": kwargs.get("selected_topic"),
            "retrieval_query": response.get("query"), "reset_reason": response.get("reset_reason"),
            "options": response.get("options"),
            "results": [{k: r[k] for k in ("rank", "chunk_id", "document", "page", "score")}
                        for r in response.get("results", [])],
            # How many passages the #11 evidence floor would keep (unchanged floors).
            "passages_above_floor": len(apply_floor(
                app.passages_for_answer(response.get("results", [])), method, floors)[0]),
        }
        if answers and response["status"] == "ok":
            answer_question_text = app.answer_text(question, response)
            turn["answer_question_text"] = answer_question_text
            turn["answer"] = app.run_answer(answer_question_text, method, response["results"], env=env)
        turns.append(turn)

    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                  cwd=app.PROJECT_FOLDER).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, cwd=app.PROJECT_FOLDER).stdout.strip())
    except OSError:
        revision, dirty = None, None
    from qa.answering import describe_configuration
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = {
        "issue": 18, "created_utc": stamp, "method": method, "top_k": top_k,
        "corpus": {"path": Path(corpus[0]).name, "sha256": corpus[1]},
        "git_revision": revision, "git_dirty": dirty,
        "limits": {"max_followups": MAX_FOLLOWUPS, "min_broad_topics": MIN_BROAD_TOPICS,
                   "max_options": MAX_OPTIONS, "broad_depth": BROAD_DEPTH},
        "answer_configuration": describe_configuration(env) if answers else None,
        "turns": turns,
    }
    out_dir = Path(out_dir or app.PROJECT_FOLDER / "qa" / "runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"guidance_{method}_{stamp}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    record["path"] = str(path)
    return record


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Record the #18 clarification/follow-up demo.")
    parser.add_argument("--method", default="tfidf")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--answers", action="store_true",
                        help="also generate grounded answers (needs .env provider settings)")
    args = parser.parse_args(argv)
    record = record_demo(args.method, args.top_k, args.answers)
    for turn in record["turns"]:
        ids = ", ".join(r["chunk_id"] for r in turn["results"]) or "-"
        topics = "; ".join(o["topic"] for o in turn["options"] or [])
        line = f"{turn['label']:>12}: {turn['status']:<8} {ids} (above floor: {turn['passages_above_floor']})"
        if topics:
            line += f"  options: {topics}"
        if turn.get("answer"):
            line += f"  answer: {turn['answer']['status']}"
        print(line)
    print(f"Wrote {record['path']}")


if __name__ == "__main__":
    main()
