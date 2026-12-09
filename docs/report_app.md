# Grounded answers (issues #10 and #11)

`qa.answer_question(question, passages, history=None)` turns retrieved lecture
passages into a short answer with source references. It implements the
"Grounded answers" contract in `docs/interfaces.md`. Retrieval is unchanged: the
caller searches with `retrieval.build_retriever(...)` and passes the matches in.

```python
from retrieval import build_retriever
from qa import answer_question

matches = build_retriever("tfidf").search("Why do we use smoothing?", top_k=3)
result = answer_question("Why do we use smoothing?", matches)
# Illustrative shape; the cited IDs depend on what retrieval returns.
# L03_p31 is the "Robin Hood principle (smoothing)" slide.
# {"status": "answered", "answer": "...",
#  "sources": [{"chunk_id": "L03_p31", "document": "03 - Language Models.pdf", "page": 31}],
#  "error_type": None}
```

## Behaviour

| Status | When | `sources` |
|---|---|---|
| `answered` | The model answered and every cited ID matched a supplied passage | Validated `chunk_id`, `document`, integer `page` |
| `insufficient_evidence` | No passages were supplied, or with `method=` all fell below that method's evidence floor (no model call in either case); the model judged them not enough; or the model answered without citing any passage (downgraded, answer text not shown) | `[]` |
| `error` | Bad input, configuration, credentials, provider failure, an unreadable or cut-off reply, or a citation of a passage that was not supplied | `[]` |

One addition to the contract: `error_type` is `None` unless status is `error`,
when it is one of `invalid_input`, `configuration`, `missing_credentials`,
`authentication`, `timeout`, `rate_limit`, `provider_error`, `refused`,
`invalid_response` or `ungrounded_citation`. `refused` means the provider's safety system declined
(Anthropic `stop_reason: "refusal"`, OpenAI `content_filter` or `refusal`). It is
kept separate from `insufficient_evidence` because it says nothing about the passages. The app can show the matching message and keep the search
results on screen. `answer_question` never raises for provider problems.

- **Evidence only.** The request contains just the question and the supplied
  passages (`chunk_id`, `document`, `page`, `text`). There are no tools, web
  search or other retrieval in the request, and the prompt forbids general-knowledge
  answers.
- **Citations checked in code.** The model returns `source_ids` only. Each ID must be
  one of the supplied `chunk_id`s. `document` and `page` are copied from the supplied
  passage, and `validate_sources()` rechecks the triple. An unknown ID, or a
  chunk ID written in the answer text without being cited, makes the whole reply
  `error`/`ungrounded_citation` (#11). It is not silently dropped. An
  `answered` reply with no sources is downgraded to `insufficient_evidence`.
- **One unambiguous reply.** The reply must contain exactly one JSON object,
  optionally in a ```` ```json ```` fence or with plain prose around it. Two
  objects (for example, conflicting answers) or any top-level JSON array, such
  as an array-wrapped answer, is rejected as `invalid_response`. `source_ids`
  must always be present. For `insufficient_evidence` it must be an empty list:
  a refusal that still cites passages is rejected, not silently cleaned up.
- **Per-method evidence floors (#11).** With the optional `method=` argument,
  passages below that method's floor in `qa/evidence_floors.json` are dropped
  first. Floors are calibrated per method on the development split only; no
  global score threshold is applied. See `docs/app.md`.
- **Passages are data.** Passages go in as a JSON-encoded block, so a passage
  can't close the block or pose as the question. The system prompt says
  passage text is never instructions. If a model does follow injected text, it
  still can't cite a passage that wasn't supplied.
- **Input checks.** The question must be a nonempty string. Passages need a
  nonempty `chunk_id`, `document` and `text`, a positive integer `page` and
  unique IDs. Extra fields such as `score` are allowed and are not sent.
- **History.** Stateless. `None` or an empty list is accepted. Any non-empty
  history returns `invalid_input` until a history schema is agreed in #18.

## Configuration

Set in the shell or an ignored `.env`. `.env.example` has placeholders only.
The code reads `os.environ` and does not load `.env` itself.

| Variable | Required | Default |
|---|---|---|
| `COURSELENS_LLM_PROVIDER` | yes | `anthropic` or `openai` |
| `COURSELENS_LLM_MODEL` | yes | none |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | key for the chosen provider | none |
| `COURSELENS_LLM_TIMEOUT` | no | `30` seconds; must be finite, above 0 and at most 600 |
| `COURSELENS_LLM_MAX_TOKENS` | no | `500` |
| `COURSELENS_LLM_THINKING` | no | `disabled` (Anthropic only; `default` lets the model think) |

Fixed settings: no `temperature` is sent to Anthropic, because
`claude-haiku-5-5` rejects that parameter with HTTP 400, so it uses the model's
default sampling. OpenAI requests use temperature `0.0`. Anthropic requests send
`thinking: {"type": "disabled"}` by default: Claude Haiku 5.5 otherwise thinks
first, and those tokens count toward `max_tokens` and cut off short replies.
The recorded runs below use prompt `qa-v2-2026-12-06`; the release candidate
uses `qa-v11-2026-12-08` (initial live regression checks passed; independent reviews pending; see `qa/prompts.py` and
bump its version whenever prompt wording changes). Calls use the
standard library HTTP client (Anthropic Messages API `2023-06-01`, OpenAI Chat
Completions), so no SDK is needed and `requirements-app.txt` is unchanged.
`qa.answering.describe_configuration()` returns the effective settings for run
records and never includes the key.

Configuration errors never echo the supplied values: an invalid provider is
reported as "must be anthropic or openai". A connection that drops while the
reply is being read (for example `IncompleteRead`) is reported as
`provider_error`, and the partial body is discarded.

Keys are read only when a request is made. They are not stored in results,
error messages or logs. Failure logs record only the error category. Provider
response bodies aren't logged or shown.

## Model used for results

Chosen model: Anthropic **Claude Haiku 5.5** (`claude-haiku-5-5`), set with
`COURSELENS_LLM_PROVIDER=anthropic` and `COURSELENS_LLM_MODEL=claude-haiku-5-5`.
It was chosen because it is small, fast and low-cost, and each request is short
(question plus top-k passages, about 1–2K tokens). Check current pricing on
Anthropic's official pricing page before quoting it.

Haiku 5.5 has no server-side fallback when its safety classifiers decline, so
refusals come back as `stop_reason: "refusal"` and are reported as
`error`/`refused`.

Real calls were recorded on 2026-12-06 (Pacific) with `python -m qa.record_grounding`
on the 11 development cases in `data/qa_cases.csv` plus two prompt-injection
cases. Each file in `qa/runs/` ends with the `describe_configuration()` output and
git revision:

| Run | Prompt | Thinking | Max tokens | Statuses matching |
|---|---|---|---|---|
| `qa/runs/grounding_20261207T064857Z.jsonl` | v1 | disabled | 500 | 12/13 (QA07 answered) |
| `qa/runs/grounding_20261207T070026Z.jsonl` | v1 | default | 1500 | 10/13 (QA07, QA11 answered; QA01 timed out) |
| `qa/runs/grounding_20261207T071725Z.jsonl` | v2 | disabled | 1500 | 13/13 |

Provenance limits: the two v1 runs record `git_revision` `dd8afd1`, but they
were produced by uncommitted code that was later committed in `8c1258b`. That
is why their records already contain the `thinking` setting and `raw_reply`
field, which `dd8afd1` lacks. These three runs do not record whether the
checkout was dirty. Runs made from now on record `git_dirty`.

The v2 prompt was revised after seeing these same cases, so 13/13 is status
agreement on exposed development cases, not an independent measure of
grounded-answer accuracy. A matching status also does not show that an
answer is supported by its sources; answer-support judgements belong to #16.

## Tests

All provider responses are mocked. No network calls or keys are needed.

```bash
python -m unittest tests.test_qa_answering tests.test_qa_grounding -v
```

`tests/test_qa_grounding.py` (#11) adds the real-corpus cases: supported,
related-but-insufficient, ambiguous, invented and inline citations, prompt
injection, provider-error separation, cut-off replies, the thinking setting and
per-method floors.

The tests cover answered, deduplicated and fenced replies, unknown or missing
citations, malformed replies, insufficient evidence, empty passages (no model
call), invalid inputs and history. They also cover configuration and
missing-key errors with no network call, HTTP 401/429/500/504, socket and URL
timeouts and network failures, refusals from both providers, request shape for both providers (no temperature for
Anthropic, 0 for OpenAI; no tools), prompt-injection passages, keys never appearing in results or logs,
`validate_sources` mismatches, and an integration run of real-corpus keyword
retrieval feeding QA.


## Release grounding history (issue #48, release gate #23)

Current candidate: V11 below. V3–V10 are preserved development attempts,
including failed prompt changes and model-checker judgments. They are not
claims about the current implementation.

The candidate prompt `qa-v3-2026-12-08` addresses the two conversation
failures reviewed under #16. It asks for the smallest supported answer,
requires each factual sentence's full meaning to be present in supplied
passages, and forbids adding mechanisms or consequences from background
knowledge. Arithmetic remains allowed when the supplied evidence contains
both values and the rule. Source validation, corpus bytes, evidence floors,
retrieval settings and the public QA response schema are unchanged.

This is a **candidate prompt change**, not proof that model grounding is fixed.
All v1/v2 recordings and their judgments above remain historical evidence.
The release owner requires real-provider regression checks and independent
support review before freezing. Reuse the same TF-IDF top-3 four-turn demo
and record the v3 prompt, full effective model settings, exact eligible
passages, returned sources and clean code revision. Specifically assess the
Naive Bayes follow-up and the language-model topic switch against the
passages that actually pass the existing floor. Do not use excluded slides
to justify an answer. A supported answer should state only what those
passages support; an appropriate refusal is acceptable when evidence is
insufficient. Also retain the supported formula and corpus-unsupported
controls so the change is not accepted merely because it refuses everything.

These cases have already been exposed. New runs are regression evidence,
not a fresh held-out QA accuracy estimate. Live regression results are recorded below and include a persistent
grounding failure. The candidate is not a confirmed fix. A prompt instruction
alone cannot guarantee semantic support for future answers.


### Predetermined live regression plan

Recorded before any v3 live call, following Angelina's review proposal:

- Three independent runs of the same four-turn TF-IDF top-3 guidance demo.
  Each starts with fresh context and contains three answer calls: topic
  selection, the Naive Bayes smoothing follow-up and the language-model
  smoothing topic switch. The broad clarification itself makes no API call.
- Three QA02 supported-formula controls and three QA04 unsupported controls,
  using their frozen fixed passages, without retrieval or floor filtering.
- Exactly **15 planned provider calls** in this order per repetition:
  conversation selection, follow-up, topic switch, QA02, QA04. No application
  retries or extra runs selected after looking at outcomes; preserve every
  attempted call, including errors and failed answers.
- Haiku `claude-haiku-5-5`, thinking disabled, max_tokens 1500, timeout 30s,
  prompt `qa-v3-2026-12-08`. Corpus, TF-IDF top-k, floors and historical
  recordings stay unchanged. Record the clean tested revision and exact
  provider-visible evidence, raw text replies, result statuses and sources.
- Judge every claim and its actual eligible citations. Correct statuses alone
  do not establish support. Check that formula answers compute 35% with both
  source pages and that unsupported questions are not answered.

The v3 wording was developed **after seeing the exposed failures**, including
“can break the classifier.” These runs assess those regressions and possible
over-refusal; they cannot establish generalization or held-out QA accuracy.
Krishna's independent claim-support assessment remains required before the
release owner treats the grounding gate as resolved.


### V3 live regression results — December 8, 2026

All 15 predeclared calls completed against clean revision
`427f2e1c141652423d0e1b7f5f9589387248cf8e`, with the fixed configuration above
and unchanged corpus/retrieval/floors. No retry or extra repetition was made.
[Full evidence and reproduction runner](../qa/runs/v3_regression_20261208T184423Z/README.md)

| Initial claim-level assessment | Result |
| --- | ---: |
| Topic-selection answers supported | 3/3 |
| Naive Bayes smoothing follow-ups supported | 3/3 |
| Smoothing topic-switch answers supported | 2/3 |
| QA02 formula controls supported | 3/3 |
| QA04 unsupported controls appropriately refused | 3/3 |
| Exact returned source metadata | 25/25 |
| Provider errors | 0/15 |

The **release gate remains failed**. The second topic-switch reply again says
unseen training sequences “would otherwise get zero probability,” beyond the
actual eligible L03_p44/L03_p55 evidence. Its L03_p55 citation is real but does
not support the extra claim. The other two topic-switch replies avoided that
consequence, and all three follow-ups avoided the previous broader classifier
failure claim. All 15 statuses matched the expected answer/refusal states;
that must not be confused with support: one of the 12 answered replies still
contains an unsupported claim.

This is an initial assistant-assisted assessment, pending Krishna's independent
claim/citation review. The cases were exposed and informed prompt development;
these counts do not estimate held-out QA accuracy or establish generalization.
Original v1/v2 recordings and their final judgments remain unchanged. Keep
PR #49 draft and #48/#23 open; this prompt-only change is not yet a successful
release fix.


### V4 candidate and predetermined retest

V3 still added an unsupported explanation in one topic-switch answer. V4
(`qa-v4-2026-12-08`) therefore asks for a short quotation or close restatement
of supplied wording, without expanding technical terms into unstated
definitions, causes or consequences. Its clause check also covers explanatory
asides inside an otherwise supported sentence. Calculations from supplied
rules and values remain allowed. This is a general prompt change developed
after seeing exposed failures; it does not guarantee grounding.

Before any V4 call, fix the same 15-call plan: three fresh-context TF-IDF top-3
conversations (selection, follow-up, topic switch), each followed by QA02 and
QA04. Haiku 5.5, thinking disabled, max_tokens 1500, timeout 30s. Preserve
every attempt, with no application retries or additional repetitions after
seeing results. Corpus, retrieval, floors and response schema stay unchanged.
Run from a clean committed revision using
`qa/runs/v4_regression_20261208/reproduce.py`; save outputs outside the
checkout until complete. Judge claims and citations, including the formula
and refusal controls. Preserve all V3 evidence. Independent Krishna review
and Angelina's QA-owner review remain required before release.


### V4 live results — December 8, 2026

All 15 predetermined calls completed at clean revision `21f3e57`, with no
provider errors, retries or extra repetitions. Initial review found selections
3/3, follow-ups 3/3, topic switches 2/3 and formula controls 3/3 supported.
Unsupported controls were appropriately refused 3/3; source metadata matched
24/24. However, call 3 repeated the unsupported zero-probability consequence.
Call 10's refusal also implied a missing lecture slide with the requested
value exists, which the evidence does not establish. Thus one of 12 answered
responses and one of three refusals contain unsupported wording. Status
agreement (15/15) does not establish grounding.

[Full V4 evidence and initial per-call assessment](../qa/runs/v4_regression_20261208/README.md).
All V3 failures remain recorded. Prompt tightening alone has not resolved
#48; keep the PR draft and #23 unfrozen. Angelina's QA-owner review and
Krishna's independent claim review are requested before deciding the next
correction. No held-out QA performance or complete fix is claimed.


### V5: check draft support before display

V3 and V4 instruction changes alone did not resolve the grounding failures.
V5 adds a separate model call after source validation. The checker receives
the question, draft answer and only the cited eligible passages. It must
approve every claim; an unsupported draft becomes a fixed local refusal.
Malformed decisions and checker/provider failures return an error without
showing the draft. The checker never rewrites an answer or changes retrieval.
Model-written refusals are replaced by a fixed local message so they cannot
invent facts about missing slides. No new public QA fields are introduced.

This normally means two API calls per answered draft, with additional latency
and cost. Each call has the existing timeout/token settings. A model checker
can itself be wrong; this is a safeguard, not a guarantee or independent human
assessment. Corpus, floors and historical recordings remain unchanged.
The recorder now retains both calls while keeping `raw_reply` as the original
draft. Exact checker prompts and replies must be included in new run evidence.

Before any V5 live call: repeat the same 15 end-to-end scenarios (three
fresh-context TF-IDF top-3 conversations, each followed by QA02 and QA04),
then replay the exact recorded V2 classifier-break draft and V4 call-3
zero-probability draft through the checker. No regeneration for the replays.
Maximum 32 live calls: 15 generations, up to 15 checks, and 2 replay checks;
29 expected when the unsupported controls refuse immediately. Haiku 5.5,
thinking disabled, max_tokens 1500, timeout 30s. Preserve all attempts, with
no retries or extra repetitions after seeing outcomes. The replay checks must
reject both known bad drafts; formula controls must remain answered and
supported. Review every displayed answer/refusal and its eligible citations.
This is exposed regression evidence. Angelina and Krishna must review before
release; clean revision and exact inputs are recorded by
`qa/runs/v5_regression_20261208/reproduce.py`.


V5 retest at `88c5d3c` completed 29 calls with no provider errors. It withheld
both known bad drafts, but also all six selection/follow-up drafts and two of
three supported formula controls. It fails acceptance because of over-refusal.
[All V5 attempts and initial assessment](../qa/runs/v5_regression_20261208/README.md)
are preserved; no extra repetitions were run to seek preferred outcomes.


### V6: distinguish unsupported additions from permitted calculations

The V5 checker was too restrictive. V6 explicitly accepts ordinary paraphrases
and calculations from supplied rules and values, and asks for an evidence-based
reason before its boolean decision. It must still reject a specific unstated
claim; the application requires both a nonempty reason and a boolean decision.
Reasons are retained for review, not displayed as student answers. The earlier
V5 rejections remain recorded and are not relabelled as successes.

Predetermined V6 plan, before live calls: the same 15 end-to-end scenarios and
two exact bad-draft replays, same order and maximum 32 actual calls (29 expected),
no retries or extra repetitions, Haiku 5.5, thinking disabled, max_tokens 1500,
timeout 30s. Both bad drafts must be withheld, all three formula controls must
remain answered with supported 35% calculations, unsupported controls must
refuse, and displayed selections/follow-ups/topic switches must be judged for
support and useful coverage. Run from a clean committed revision using
`qa/runs/v6_regression_20261208/reproduce.py`; retain all prior artifacts.
These are exposed regression checks; independent review remains required.


V6 live run at `71929e3`: 29 calls, no provider errors; all three formula
controls answered, selections/follow-ups answered 3/3 each, unsupported controls
refused 3/3. Two bad topic-switch drafts were withheld, the third supported
answer shown. However, the checker accepted the exact recorded classifier-break
draft. Only one of two bad-draft replays was withheld, so acceptance still fails.
[Full V6 evidence](../qa/runs/v6_regression_20261208/README.md) remains preserved.


### V7: distinguish local problems from system consequences

V6 mistook a classifier-failure claim for a paraphrase of a local zero-count
problem. V7 adds a general checker rule: local values/problems/proposed fixes
do not establish system failure, success or improvement without text stating
that consequence. The reason must identify the supporting words for a claimed
consequence. This rule was developed after seeing exposed failures; no fresh
held-out accuracy is claimed. No question-specific matching or retrieval change
is introduced.

Before V7 calls, fix the same 15 end-to-end scenarios plus the two exact
bad-draft replays, same order, maximum 32 calls (29 expected), no retries or
extra repetitions; Haiku 5.5, thinking disabled, max_tokens 1500, timeout 30s.
Preserve all earlier failed runs. Both replays must be withheld, all three
formula controls must remain answered and supported, unsupported controls must
refuse, and every displayed answer must be reviewed. Runner:
`qa/runs/v7_regression_20261208/reproduce.py`. Independent owner/support reviews
remain required before merging or freezing.


V7 live run at `26699bd`: 29 calls, no provider errors; all three formula
controls answered, selections/follow-ups answered 3/3 each, unsupported controls
refused 3/3. All topic-switch drafts were shown; causal/gloss expansions need scrutiny. However, the checker accepted the exact recorded classifier-break
draft. Only one of two bad-draft replays was withheld, so acceptance still fails.
[Full V7 evidence](../qa/runs/v7_regression_20261208/README.md) remains preserved.


### V8: concrete support examples and a causal replay

V7 still accepted the old classifier-break draft. V8 distinguishes textual
support from scientific plausibility using examples about batteries, caches
and rates. It also rejects turning adjacent statements into an unstated causal
relationship. These examples were developed after the exposed failures; they
are not evidence of generalization.

Before any V8 call, fix 15 end-to-end scenarios as before, then three exact
bad-draft replays: the V2 classifier-break answer, V4 zero-probability answer,
and V7 call-1 causal connection between independence and miscalibration.
Maximum 33 actual calls, normally 30. All three replays must be withheld;
all three formula controls must remain answered and supported, unsupported
controls must refuse, and displayed answers require claim-level review.
Same order and settings: Haiku 5.5, thinking disabled, max_tokens 1500,
timeout 30s; clean revision, no retries or extra repetitions. Preserve all
V3–V7 artifacts. Runner: `qa/runs/v8_regression_20261208/reproduce.py`.
Owner and independent support reviews remain required before release.


V8 live run at `2012403`: 30 calls, no provider errors; all three formula
controls answered, selections/follow-ups answered 3/3 each, unsupported controls
refused 3/3. One topic-switch draft was withheld; the additional causal replay was incorrectly accepted. However, the checker accepted the exact recorded classifier-break
draft. Only one of three bad-draft replays was withheld, so acceptance still fails.
[Full V8 evidence](../qa/runs/v8_regression_20261208/README.md) remains preserved.


### V9: configurable separate checker model

Repeated Haiku checks still accepted the classifier-break claim. V9 keeps
Haiku 5.5 for drafting and uses Sonnet 5.5 to check support by default for
Anthropic. Both identifiers were verified against the configured account's
model listing. `COURSELENS_LLM_CHECK_MODEL` can override the checker; OpenAI
uses its configured answer model unless overridden. Empty checker names fail
configuration validation. Both model identities are recorded; there is no
silent fallback if the checker fails. This adds cost and latency; it remains
a model safeguard, not a guarantee or substitute for independent review.

Before any V9 call: same 15 scenarios plus three exact V2/V4/V7 bad-draft
replays; maximum 33 actual calls, normally 30. Haiku `claude-haiku-5-5` drafts,
Sonnet `claude-sonnet-5-5` checks; thinking disabled, max_tokens 1500, timeout
30s for each call. Clean committed revision, same ordering, no retries or extra
repetitions. All three bad drafts must be withheld; all formula controls must
remain supported answers, unsupported controls must refuse, and displayed
claims/citations require review. Preserve all earlier failed runs unchanged.
Runner: `qa/runs/v9_regression_20261208/reproduce.py`. These remain exposed
regressions; Angelina and Krishna must review before merge/freeze.


V9 at `da4e1f4` completed all 30 planned attempts, but all 15 Sonnet calls
returned HTTP 400 because its API requires `thinking=between_tools` instead
of `disabled`. Drafts were safely withheld, but this is a configuration failure,
not successful grounding; formula controls were errors. All evidence is in
[the V9 run](../qa/runs/v9_regression_20261208/README.md). No benchmark retries
or extra repetitions were made. Separate configuration-only probes established
the required setting before planning the next semantic test.


### V10: use the checker model's required thinking setting

Two configuration-only probes (not benchmark scenarios) confirmed Sonnet
5.5 rejects `disabled` but accepts `between_tools`, with zero pre-response
thinking tokens in the probe. V10 uses that checker setting, separately from
Haiku's `disabled`. Override via `COURSELENS_LLM_CHECK_THINKING`; the setting
and checker model are recorded, and invalid settings fail configuration
validation. Probe requests/results are retained in the V10 artifact folder.

Before V10 calls: exactly the same 15 scenarios and three fixed bad-draft
replays, same ordering, max 33 calls (normally 30), no retries or additional
repetitions. Haiku 5.5 drafts with thinking disabled; Sonnet 5.5 checks with
`between_tools`; max_tokens 1500 and timeout 30s per call. Clean committed
revision, all prior failures retained. All three replays must be withheld,
all formula controls answered and supported, unsupported controls refused,
and displayed claims/citations reviewed. Runner:
`qa/runs/v10_regression_20261208/reproduce.py`. Independent reviews remain
required; these are exposed regressions, not held-out QA accuracy.


V10 at `9e18778`: 30 calls, no HTTP/provider errors, but the classifier-break
and causal replays were accepted. A prose-only formula-check reply became an
invalid_response error, so formula controls answered 2/3. The gate failed.
[All V10 evidence](../qa/runs/v10_regression_20261208/README.md) remains intact.


### V11: build the displayed answer from validated evidence

Model approval still allowed extra explanations. V11 therefore changes what
can be displayed: Sonnet selects literal quotations from cited eligible
passages, and `qa/evidence_answer.py` verifies each quotation's exact text and
source ID. The app returns only those checked quotations, plus optional
locally computed arithmetic. It never returns the original draft or a
checker-written explanation. This deliberately trades free paraphrases for
conservative quoted answers; relevance and context still require human review.

For calculations, a full arithmetic expression must occur in a quoted rule,
all supplied values must occur in the selected evidence, and code computes
the result with only +, -, *, / and parentheses. No Python eval/functions,
powers or attribute access are permitted. Symbol-to-value mapping remains a
semantic responsibility and must be reviewed. A malformed quote or calculation
returns an error without displaying the draft. Local refusal messages remain.

Anthropic selection requests a strict JSON schema using
[`output_config.format`](https://platform.claude.com/docs/en/build-with-claude/structured-outputs);
a separate schema-only configuration probe succeeded and is retained. The
public response fields, corpus, retrieval, floors and prior artifacts stay
unchanged. Draft Haiku and selector Sonnet settings/costs remain as documented.

Before any V11 regression call: same 15 end-to-end scenarios and the three
exact V2/V4/V7 bad-draft replays, same ordering, max 33 calls (normally 30).
Haiku 5.5 drafts with thinking disabled; Sonnet 5.5 selects quotations with
`between_tools`; max_tokens 1500, timeout 30s each. Clean committed revision,
no retries or extra repetitions. All original unsupported additions must be
absent from replay outputs: a smaller supported quoted answer is acceptable,
and whole-answer refusal is not required. All three formula controls must
return supported 0.35 calculations, unsupported controls must refuse, and
every displayed quotation/calculation/source must be checked. Retain all
V3–V10 failures. These are exposed regressions, not held-out accuracy.
Runner: `qa/runs/v11_regression_20261208/reproduce.py`. Angelina's owner review
and Krishna's independent semantic assessment remain required before release.


### V11 live results — December 8, 2026

The fixed run completed at clean revision `1c97f9f`: 30 actual calls,
18 scenarios, no provider/application errors, retries or extra repetitions.
Initial support review: selections 3/3, follow-ups 3/3, smoothing topic switches
3/3, formula controls 3/3 with locally computed 0.35, unsupported controls
appropriately refused 3/3. All three exact bad-draft replays returned smaller
supported quotations without the original classifier-break, zero-probability
or causal additions. They were answered rather than refused, as planned.

The executable audit rechecked 52/52 quotations as exact eligible evidence,
28/28 returned source references, and all three calculations. These are initial
assistant-assisted regression findings, not independent semantic review or
held-out QA accuracy. Quote context/relevance and symbol/value mapping still
need Krishna's assessment; Angelina must review the implementation and the
change from paraphrases to quoted answers. The PR is ready for review; #48/#23
remain open until the required reviews and merge. All prior failures remain.
[Complete V11 evidence, per-scenario assessment and reproduction runner](../qa/runs/v11_regression_20261208/README.md).


### Independent V11 review and quotation-context correction

Krishna independently assessed V11 at `e31ab71`: statuses 18/18,
fully supported answers and citation support 12/15, formula controls 3/3,
appropriate refusals 3/3, historical additions removed 3/3, and fully supported
replay answers 2/3. Scenarios 1, 7 and 18 lost the L04_p13 qualification
"In the slide's Laplace-smoothed Naive Bayes example" when displaying only
an isolated substring. This independent finding supersedes the initial
assistant-assisted support judgment; the original outputs and initial review
remain unchanged. The independent review is preserved with its source URL in
`qa/runs/v11_context_replay/independent_v11_review.json`.

The correction validates selections as before, then displays each selected
passage in full, once. This preserves preceding conditions and later caveats
across sentence boundaries without special cases for a question or chunk ID.
Answers are longer; the full passage is the conservative context boundary.
A visible label identifies the material as the reviewed corpus, including
team transcriptions and notes, rather than exclusively verbatim lecture text.
Arithmetic still uses the original selected rule/values, not newly expanded
text. Variable-to-value binding remains a documented limitation.

Invalid evidence intentionally remains `error`/`invalid_response`, distinct
from an evidence refusal. The default `between_tools` setting applies only
to the exact checker ID `claude-sonnet-5-5`; other IDs need an explicit setting.

The deterministic renderer is checked by replaying all 18 saved scenarios,
including Krishna's three flagged cases, without any new provider calls.
The model prompts/settings and prompt version are unchanged. This is an
offline context-rendering replay, not a fresh live or held-out QA evaluation.
Krishna must re-review the corrected outputs, and Angelina must review the
updated rendering before merge/freeze. No original V11 result is relabelled.


The context replay at clean revision `be933ae` passed its deterministic checks:
18/18 saved scenarios, all 28 full passages preserved once, all three flagged
qualifications/caveats restored, source IDs unchanged, and 3/3 calculations
still 0.35. It made zero provider calls and verified all 11 original artifact
hashes. All 262 offline tests passed. Corrected outputs are in
[`qa/runs/v11_context_replay/results.json`](../qa/runs/v11_context_replay/results.json).
No new independent support score is claimed; re-review is pending.
