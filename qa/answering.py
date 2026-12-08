"""Grounded answers from retrieved passages (issue #10).

answer_question() sends the question and the caller's passages to one LLM
provider, selects literal evidence in a separate call, and returns
{"status", "answer", "sources", "error_type"}. It never
searches, changes retrieval method or corpus, or falls back to general
knowledge. Every returned source is checked in code against the supplied
passages. Provider and model come from environment variables (see
.env.example); API keys are read at call time and never logged or returned.

Only the standard library is used, so importing this module does not need any
provider SDK and does not make network calls.
"""

import http.client
import json
import logging
import math
import os
import re
import socket
import urllib.error
import urllib.request

from qa.evidence import apply_floor, load_floors
from qa.evidence_answer import build_evidence_answer
from qa.prompts import (PROMPT_VERSION, SYSTEM_PROMPT, SUPPORT_CHECK_PROMPT,
                        build_user_message, build_support_message, SUPPORT_REPLY_SCHEMA)

logger = logging.getLogger(__name__)

STATUSES = ("answered", "insufficient_evidence", "error")

# Error types reported in the "error_type" field when status is "error".
ERROR_TYPES = (
    "invalid_input",        # caller passed a bad question, passages or history
    "configuration",        # provider/model settings missing or invalid
    "missing_credentials",  # no API key for the configured provider
    "authentication",       # provider rejected the key (401/403)
    "timeout",              # no response within COURSELENS_LLM_TIMEOUT
    "rate_limit",           # provider returned 429
    "provider_error",       # other HTTP or network failure
    "invalid_response",     # reply was not valid JSON or had the wrong shape
    "ungrounded_citation",  # reply cited a chunk_id that was not supplied (#11)
    "refused",              # provider safety system declined (stop_reason "refusal")
)

PROVIDERS = {
    "anthropic": {
        "url": "https://api.anthropic.com/v1/messages",
        "key_env": "ANTHROPIC_API_KEY",
    },
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "key_env": "OPENAI_API_KEY",
    },
}

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_TOKENS = 500
MAX_TIMEOUT_SECONDS = 600.0
TEMPERATURE = 0.0

ERROR_MESSAGES = {
    "invalid_input": "The question or passages were not in the expected format.",
    "configuration": "Answer generation is not configured. Set COURSELENS_LLM_PROVIDER "
                     "and COURSELENS_LLM_MODEL (see .env.example). Search still works.",
    "missing_credentials": "No API key is set for the answer provider. Search results "
                           "are still available.",
    "authentication": "The answer provider rejected the API key. Search results are "
                      "still available.",
    "timeout": "The answer provider did not respond in time. Search results are still "
               "available; try again.",
    "rate_limit": "The answer provider is rate-limiting requests. Wait a moment and try "
                  "again; search results are still available.",
    "provider_error": "The answer provider returned an error. Search results are still "
                      "available.",
    "refused": "The answer provider declined to answer this question. This is a "
               "provider refusal, not a judgement on the lecture evidence. Search "
               "results are still available.",
    "invalid_response": "The model's reply could not be verified against the supplied "
                        "passages, so no answer is shown.",
    "ungrounded_citation": "The model cited a source that was not among the retrieved "
                           "lecture passages, so its answer was rejected. Search results "
                           "are still available.",
}

NO_PASSAGES_MESSAGE = ("No lecture passages were retrieved for this question, so there "
                       "is no evidence to answer it from.")

BELOW_FLOOR_MESSAGE = ("The retrieved passages scored below this retrieval method's "
                       "calibrated evidence floor, so they are too weakly related to answer "
                       "from. Try rephrasing or another method.")

NO_SOURCES_MESSAGE = ("The model gave an answer without citing any lecture passage, so it "
                      "is not shown. The retrieved passages may not cover this question.")

UNSUPPORTED_ANSWER_MESSAGE = ("I could not verify an answer against the supplied lecture "
                              "passages. You can review the retrieved slides below.")

# Chunk-id-shaped tokens (e.g. L03_p15) written inside the answer text.
# Anything shaped like a lecture chunk ID: "L" + digits + "_" + a suffix, so
# real IDs (L03_p15) and invented ones (L00_admin, L99_x1) are both caught.
_INLINE_CHUNK_ID = re.compile(r"\bL\d{1,3}_[A-Za-z0-9]+\b", re.IGNORECASE)

# Anthropic content block types that may be named in truncation diagnostics.
# Anything else is logged as "other" so provider-controlled text never reaches logs.
_KNOWN_BLOCK_TYPES = {"text", "thinking", "redacted_thinking", "tool_use",
                      "server_tool_use", "web_search_tool_result"}


def _inline_ids_outside(text, allowed_ids):
    """Chunk-ID-shaped tokens in text that are not in allowed_ids (case-insensitive)."""
    allowed = {i.lower() for i in allowed_ids}
    return {t for t in _INLINE_CHUNK_ID.findall(text) if t.lower() not in allowed}


class ProviderError(Exception):
    """A provider call failed; kind is one of ERROR_TYPES."""

    def __init__(self, kind, detail=""):
        super().__init__(kind)
        self.kind = kind
        self.detail = detail


# ---------------------------------------------------------------- settings

def load_settings(env=None):
    """Read provider settings from the environment. Raises ProviderError."""
    env = os.environ if env is None else env
    provider = env.get("COURSELENS_LLM_PROVIDER", "").strip().lower()
    model = env.get("COURSELENS_LLM_MODEL", "").strip()
    if provider not in PROVIDERS:
        # The supplied value is not echoed: diagnostics stay free of env content.
        raise ProviderError("configuration",
                            "COURSELENS_LLM_PROVIDER must be anthropic or openai")
    if not model:
        raise ProviderError("configuration", "COURSELENS_LLM_MODEL is not set")
    check_model = env.get("COURSELENS_LLM_CHECK_MODEL",
                          "claude-sonnet-5-5" if provider == "anthropic" else model).strip()
    if not check_model:
        raise ProviderError("configuration", "COURSELENS_LLM_CHECK_MODEL is empty")
    try:
        timeout = float(env.get("COURSELENS_LLM_TIMEOUT", DEFAULT_TIMEOUT_SECONDS))
        max_tokens = int(env.get("COURSELENS_LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS))
    except ValueError:
        raise ProviderError("configuration", "timeout/max tokens must be numbers") from None
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise ProviderError("configuration",
                            f"timeout must be a finite number of seconds in (0, {MAX_TIMEOUT_SECONDS:g}]")
    if max_tokens <= 0:
        raise ProviderError("configuration", "max tokens must be positive")
    thinking = env.get("COURSELENS_LLM_THINKING", "disabled").strip().lower()
    if thinking not in ("disabled", "default"):
        raise ProviderError("configuration", "COURSELENS_LLM_THINKING must be disabled or default")
    check_thinking = env.get("COURSELENS_LLM_CHECK_THINKING",
                             "between_tools" if check_model == "claude-sonnet-5-5" else thinking).strip().lower()
    if check_thinking not in ("disabled", "default", "between_tools"):
        raise ProviderError("configuration", "COURSELENS_LLM_CHECK_THINKING is invalid")
    return {
        "provider": provider,
        "model": model,
        "check_model": check_model,
        "check_thinking": check_thinking if provider == "anthropic" else None,
        "timeout": timeout,
        "max_tokens": max_tokens,
        # Claude Haiku 5.5 rejects the temperature parameter (HTTP 400), so it
        # is only sent to OpenAI; Anthropic uses the model's default sampling.
        "temperature": None if provider == "anthropic" else TEMPERATURE,
        # Claude Haiku 5.5 thinks by default and thinking tokens count toward
        # max_tokens, which cut off short answers (#11). "disabled" sends
        # thinking: {"type": "disabled"}; "default" omits the field. Anthropic only.
        "thinking": thinking if provider == "anthropic" else None,
        "prompt_version": PROMPT_VERSION,
        "key_env": PROVIDERS[provider]["key_env"],
    }


def describe_configuration(env=None):
    """Settings for reports and run records. Never includes the API key."""
    try:
        settings = load_settings(env)
    except ProviderError as error:
        return {"configured": False, "reason": error.detail, "prompt_version": PROMPT_VERSION}
    summary = {k: v for k, v in settings.items() if k != "key_env"}
    summary["configured"] = True
    return summary


# ---------------------------------------------------------------- provider call

class HttpProvider:
    """Calls the Anthropic Messages or OpenAI Chat Completions HTTP API."""

    def __init__(self, env=None, opener=None):
        self.env = os.environ if env is None else env
        self.opener = opener or urllib.request.urlopen

    def complete(self, system, user, settings):
        api_key = self.env.get(settings["key_env"], "").strip()
        if not api_key:
            raise ProviderError("missing_credentials", f"{settings['key_env']} is not set")
        request = self._build_request(system, user, settings, api_key)
        try:
            with self.opener(request, timeout=settings["timeout"]) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            raise _http_error(error.code) from None
        except (socket.timeout, TimeoutError):
            raise ProviderError("timeout") from None
        except urllib.error.URLError as error:
            if isinstance(error.reason, (socket.timeout, TimeoutError)):
                raise ProviderError("timeout") from None
            raise ProviderError("provider_error", "network error") from None
        except OSError:
            raise ProviderError("provider_error", "network error") from None
        except http.client.HTTPException:
            # e.g. IncompleteRead when the connection drops mid-body; the
            # partial body is discarded, never logged or returned.
            raise ProviderError("provider_error", "incomplete or malformed HTTP response") from None
        return _extract_text(settings["provider"], body)

    @staticmethod
    def _build_request(system, user, settings, api_key):
        provider = settings["provider"]
        if provider == "anthropic":
            payload = {
                "model": settings["model"],
                "max_tokens": settings["max_tokens"],
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
            if settings.get("thinking") in ("disabled", "between_tools"):
                payload["thinking"] = {"type": settings["thinking"]}
            if settings.get("response_schema"):
                payload["output_config"] = {"format": {"type": "json_schema", "schema": settings["response_schema"]}}
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        else:
            payload = {
                "model": settings["model"],
                "max_tokens": settings["max_tokens"],
                "temperature": settings["temperature"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            headers = {"Authorization": f"Bearer {api_key}"}
        headers["content-type"] = "application/json"
        return urllib.request.Request(
            PROVIDERS[provider]["url"],
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )


def _http_error(code):
    # The response body is deliberately not included: it is not needed and
    # keeps provider payloads out of messages and logs.
    if code == 429:
        return ProviderError("rate_limit", "HTTP 429")
    if code in (401, 403):
        return ProviderError("authentication", f"HTTP {code}")
    if code in (408, 504):
        return ProviderError("timeout", f"HTTP {code}")
    return ProviderError("provider_error", f"HTTP {code}")


def _shape_error():
    return ProviderError("invalid_response", "unexpected provider response shape")


def _extract_text(provider, body):
    """Return the reply text, checking every level of the provider envelope.

    Any well-formed JSON in an unexpected shape (e.g. [], null, a null content
    block or a non-string text field) becomes invalid_response instead of
    escaping as an exception.
    """
    try:
        data = json.loads(body)
    except ValueError:
        raise _shape_error() from None
    if not isinstance(data, dict):
        raise _shape_error()

    if provider == "anthropic":
        if data.get("stop_reason") == "refusal":
            raise ProviderError("refused", "stop_reason refusal")
        blocks = data.get("content")
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            raise _shape_error()
        texts = [b.get("text") for b in blocks if b.get("type") == "text"]
        if not all(isinstance(t, str) for t in texts):
            raise _shape_error()
        if data.get("stop_reason") == "max_tokens":
            # Only block types and sizes are reported, never model text (#11).
            kinds = ",".join(
                b["type"] if isinstance(b.get("type"), str) and b["type"] in _KNOWN_BLOCK_TYPES
                else "other"
                for b in blocks) or "none"
            usage = data.get("usage")
            tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
            if isinstance(tokens, bool) or not isinstance(tokens, int):
                tokens = None
            raise ProviderError(
                "invalid_response",
                f"reply truncated at max_tokens (blocks={kinds}; "
                f"text_chars={sum(map(len, texts))}; output_tokens={tokens})")
        return "".join(texts)

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise _shape_error()
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise _shape_error()
    if choice.get("finish_reason") == "content_filter" or message.get("refusal"):
        raise ProviderError("refused", "content filter or refusal")
    if choice.get("finish_reason") == "length":
        raise ProviderError("invalid_response", "reply truncated at max_tokens")
    content = message.get("content")
    if not isinstance(content, str):
        raise _shape_error()
    return content


# ---------------------------------------------------------------- validation

def _validate_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ProviderError("invalid_input", "question must be a nonempty string")


def _validate_passages(passages):
    if not isinstance(passages, (list, tuple)):
        raise ProviderError("invalid_input", "passages must be a list")
    seen = set()
    for passage in passages:
        if not isinstance(passage, dict):
            raise ProviderError("invalid_input", "each passage must be a dict")
        for field in ("chunk_id", "document", "text"):
            value = passage.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ProviderError("invalid_input", f"passage {field} must be a nonempty string")
        page = passage.get("page")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ProviderError("invalid_input", "passage page must be a positive int")
        if passage["chunk_id"] in seen:
            raise ProviderError("invalid_input", "duplicate chunk_id in passages")
        seen.add(passage["chunk_id"])


def _parse_model_json(text):
    """Return the single JSON object in the model reply.

    Accepts a bare object, a ```json fence, or one object with prose before
    or after it. Rejects replies that are ambiguous: more than one top-level
    JSON object (e.g. two conflicting answers) or any top-level JSON array
    (e.g. an array-wrapped answer). Text that is not valid JSON is ignored.
    """
    cleaned = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    decoder = json.JSONDecoder()
    objects = []
    position = 0
    while True:
        starts = [i for i in (cleaned.find("{", position), cleaned.find("[", position)) if i != -1]
        if not starts:
            break
        start = min(starts)
        try:
            value, end = decoder.raw_decode(cleaned, start)
        except ValueError:
            position = start + 1
            continue
        if isinstance(value, list):
            raise ProviderError("invalid_response", "reply contains a JSON array")
        objects.append(value)
        position = end  # skip nested braces inside a decoded value
    if not objects:
        raise ProviderError("invalid_response", "reply contains no JSON object")
    if len(objects) > 1:
        raise ProviderError("invalid_response", "reply contains more than one JSON object")
    return objects[0]


def validate_sources(sources, passages):
    """True if every source exactly matches one supplied passage's id, document and page."""
    supplied = {
        (p["chunk_id"], p["document"], p["page"]) for p in passages
    }
    for source in sources:
        if set(source) != {"chunk_id", "document", "page"}:
            return False
        page = source["page"]
        if isinstance(page, bool) or not isinstance(page, int):
            return False
        if (source["chunk_id"], source["document"], page) not in supplied:
            return False
    return True


def _interpret_reply(data, passages):
    status = data.get("status")
    answer = data.get("answer")
    if "source_ids" not in data:
        raise ProviderError("invalid_response", "source_ids missing")
    source_ids = data["source_ids"]
    if status not in ("answered", "insufficient_evidence"):
        raise ProviderError("invalid_response", "unknown status")
    if not isinstance(answer, str) or not answer.strip():
        raise ProviderError("invalid_response", "empty answer")
    if not isinstance(source_ids, list) or not all(isinstance(i, str) for i in source_ids):
        raise ProviderError("invalid_response", "source_ids must be a list of strings")

    if status == "insufficient_evidence":
        # Citations on a refusal are contradictory; reject rather than discard.
        if source_ids:
            raise ProviderError("invalid_response", "insufficient_evidence with source_ids")
        # A refusal may name supplied passages, never invented ones.
        if _inline_ids_outside(answer, [p["chunk_id"] for p in passages]):
            raise ProviderError("ungrounded_citation", "refusal text names an unsupplied chunk_id")
        return _result("insufficient_evidence", answer.strip(), [])

    by_id = {p["chunk_id"]: p for p in passages}
    unknown = [i for i in source_ids if i not in by_id]
    if unknown:
        # Reject the whole answer: dropping the bad id would keep text that may
        # rest on the invented source.
        raise ProviderError("ungrounded_citation", "cited chunk_id not in supplied passages")
    ordered_ids = list(dict.fromkeys(source_ids))
    if not ordered_ids:
        # Downgrade: an uncited answer is unsupported, not a provider failure.
        logger.info("answer_question downgraded: answered reply had no sources")
        return _result("insufficient_evidence", NO_SOURCES_MESSAGE, [])
    if _inline_ids_outside(answer, ordered_ids):
        raise ProviderError("ungrounded_citation", "answer text names an uncited chunk_id")
    sources = [
        {"chunk_id": i, "document": by_id[i]["document"], "page": by_id[i]["page"]}
        for i in ordered_ids
    ]
    if not validate_sources(sources, passages):  # defence in depth
        raise ProviderError("invalid_response", "source failed validation")
    return _result("answered", answer.strip(), sources)


# ---------------------------------------------------------------- public API

def _result(status, answer, sources, error_type=None):
    return {"status": status, "answer": answer, "sources": sources, "error_type": error_type}


def _error(kind):
    return _result("error", ERROR_MESSAGES[kind], [], kind)


def answer_question(question, passages, history=None, *, method=None, floors=None,
                    provider=None, env=None):
    """Answer question from the supplied retrieved passages only.

    Returns a dict with:
      status      "answered", "insufficient_evidence" or "error"
      answer      the answer, or an explanation for the other statuses
      sources     [{"chunk_id", "document", "page"}] — only for "answered",
                  each one validated against the supplied passages
      error_type  one of ERROR_TYPES when status is "error", else None

    history must be None or empty. The app makes follow-up questions self-contained
    without sending previous generated answers. Answered drafts need a second
    provider call for evidence selection; refusals use a fixed local message.
    Displayed explanations are literal checked quotations, with optional locally
    calculated arithmetic. The original generated explanation is never returned.

    method (optional, #11) names the retrieval method that produced passages.
    When given, passages scoring below that method's calibrated evidence floor
    (qa/evidence_floors.json, or floors={method: floor}) are dropped first; if
    none remain the result is insufficient_evidence and no provider is called.
    No global threshold is ever applied. provider and env exist for tests.
    Never raises for provider problems; retrieval results stay usable.
    """
    try:
        _validate_question(question)
        _validate_passages(passages)
        if history:
            raise ProviderError("invalid_input", "history is not supported yet (#18)")
        if not passages:
            return _result("insufficient_evidence", NO_PASSAGES_MESSAGE, [])
        passages, dropped = apply_floor(passages, method,
                                        load_floors() if floors is None else floors)
        if not passages:
            logger.info("answer_question: %d passage(s) below %s floor", len(dropped), method)
            return _result("insufficient_evidence", BELOW_FLOOR_MESSAGE, [])

        settings = load_settings(env)
        client = provider or HttpProvider(env=env)
        reply = client.complete(SYSTEM_PROMPT, build_user_message(question, passages), settings)
        if not isinstance(reply, str):
            raise ProviderError("invalid_response", "reply is not text")
        result = _interpret_reply(_parse_model_json(reply), passages)
        if result["status"] != "answered":
            # Do not display model-written refusals: they can invent missing
            # slides or background facts even when the refusal is appropriate.
            if result["status"] == "insufficient_evidence":
                result["answer"] = UNSUPPORTED_ANSWER_MESSAGE
            return result

        passages_by_id = {p["chunk_id"]: p for p in passages}
        cited_passages = [passages_by_id[s["chunk_id"]] for s in result["sources"]]
        check = client.complete(SUPPORT_CHECK_PROMPT,
                                build_support_message(question, result["answer"], cited_passages),
                                dict(settings, model=settings["check_model"],
                                     thinking=settings["check_thinking"], response_schema=SUPPORT_REPLY_SCHEMA))
        if not isinstance(check, str):
            raise ProviderError("invalid_response", "support check is not text")
        try:
            answer, source_ids = build_evidence_answer(_parse_model_json(check), cited_passages)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
            raise ProviderError("invalid_response", "invalid evidence excerpts or calculation") from None
        if answer is None:
            return _result("insufficient_evidence", UNSUPPORTED_ANSWER_MESSAGE, [])
        by_id = {s["chunk_id"]: s for s in result["sources"]}
        return _result("answered", answer, [by_id[i] for i in source_ids])
    except ProviderError as error:
        # Log the category only: never the key, prompt, passages or provider body.
        # detail is fixed text written in this module (e.g. "HTTP 400", "empty
        # answer"), never provider bodies, model output or keys.
        logger.warning("answer_question failed: %s (%s)", error.kind, error.detail)
        return _error(error.kind)
