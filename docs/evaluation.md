# QA answer review

Issue [#16](https://github.com/paria03/CourseLens/issues/16) evaluates answers
against the passages supplied to QA. This procedure and the summary script are
ready for synthetic checks. The official QA review awaits app integration in
[#14](https://github.com/paria03/CourseLens/issues/14) and clarification and
follow-ups in [#18](https://github.com/paria03/CourseLens/issues/18).

## Record one run

Keep one JSON record per provider, model, prompt version and retriever
configuration. For future runs, use separate folders under
`results/qa_review/mocked/` and `results/qa_review/real_provider/`. Keep keys,
private responses and private conversation history out of the records.

For the official fixed-passage review, use `data/qa_cases.csv` and the frozen
corpus identified in [the manifest](data_manifest.json). Follow the
[evaluation plan](evaluation_plan.md#7-qa-evaluation-with-fixed-passages) and
[case evidence notes](question_review.md#qa-case-candidates-issue-5). Record
the corpus version and hashes, application revision and run date alongside the
record. Use `retriever: "fixed_passages"`, copy each case's expected status and
resolve `passage_ids` in order. Save the exact passage list supplied to QA,
including text, `chunk_id`, document, integer page and score (use `0.0` for
fixed passages). Use `history=None` under the
[shared QA contract](interfaces.md#grounded-answers). At generation time give
QA the question and passages. Keep expected outcomes, expected behavior,
evidence IDs and rationale in the review material.

For each attempt save the returned `status`, `answer` and `sources` under
`response`. Record runtime or provider failures under `error` with a sanitized
message and empty sources. Before reporting the fixed-passage run, confirm
that all 11 case IDs appear once, including any failed attempts. Preserve the
record for each run if you retry. Store any interaction checks in a companion
turn log for the same mode and run configuration.

This synthetic record shows the format. Save it as `/tmp/courselens-qa-mock.json`
to try the summary command.

```json
{
  "mode": "mocked",
  "provider": "fixture",
  "model": "fixture-v1",
  "prompt_version": "synthetic-v1",
  "retriever": "fixture",
  "cases": [
    {
      "case_id": "SYN01",
      "question": "Which trail crosses the creek?",
      "category": "supported",
      "expected_status": "answered",
      "evidence_chunk_ids": ["map-1"],
      "passages": [
        {"chunk_id": "map-1", "text": "The blue trail crosses the creek.",
         "document": "Toy Map.pdf", "page": 1, "score": 0.0}
      ],
      "response": {
        "status": "answered",
        "answer": "The blue trail crosses the creek.",
        "sources": [{"chunk_id": "map-1", "document": "Toy Map.pdf", "page": 1}]
      },
      "review": {
        "factual_support": true,
        "unsupported_claims": [],
        "appropriate_refusal": null,
        "claim_citation_support": [
          {"claim": "The blue trail crosses the creek.", "chunk_ids": ["map-1"],
           "supported": true, "contributing_chunk_ids": ["map-1"]}
        ]
      }
    }
  ]
}
```

Use `fixed_passages` for frozen QA cases and `fixture` for synthetic cases.
These are the two retriever labels accepted by the summary script. With
`fixed_passages`, case IDs and expected statuses must match the frozen QA
definitions. Copy `evidence_chunk_ids` for every expected answer. Omitted,
empty, or altered required evidence prevents the run from being summarized.
For an insufficient-context refusal, the CSV may list withheld evidence.
Preserve those IDs in the record and keep the withheld passages out of the QA
input.

## Complete the manual review

- `factual_support` is true when the answer covers all required points and
  each factual claim follows from the supplied text. Set false for an omitted
  required point, a contradiction or an unsupported assertion.
- `unsupported_claims` lists the specific unsupported assertions in a returned
  answer. Use `[]` after checking the whole answer and finding none.
- `appropriate_refusal` is true when the message explains the missing or
  ambiguous evidence and avoids guessing. The script also requires
  `insufficient_evidence`, a nonblank message and empty sources. Apply the case
  rationale to distinguish missing corpus evidence from withheld passages and
  ambiguity. QA11's stateless refusal is judged under the shared QA contract.
- `claim_citation_support` has one entry per factual claim. List the cited
  chunk IDs associated with each claim and set `supported` based on whether
  those passages jointly establish it. In `contributing_chunk_ids`, list only
  the citations whose passages supply evidence for that claim. For example,
  a formula slide and a table of inputs can both contribute to a calculation.
  A slide that supplies no evidence for any claim fails even when listed
  with a relevant slide. Use an empty ID list and `false` for an uncited claim.
  Leave `contributing_chunk_ids` pending until you check each cited passage.
  If a citation has no confirmed contribution and every claim linked to that
  citation has been reviewed, the citation check fails.

Leave pending or inapplicable fields `null` or omit them. Add reviewer notes
for disputed judgments and ask a teammate to independently review the same
response against the same passages and criteria. Record both judgments and
their resolution. Leave the disputed field pending until resolved. Report the
review as a small set of cases and identify the failure patterns by case ID.

## Summarize and report

```bash
python3 evaluation/review_answers.py /tmp/courselens-qa-mock.json
```

The script validates passage records against the retrieval schema, including
finite numeric scores. It checks whether cited `chunk_id`, document and integer
page match a supplied passage exactly. It reports mismatches, repeated chunk
IDs and missing required evidence IDs for each case. Keep the raw response in
the run record, including duplicate citations. The summary flags malformed
`error` responses and includes them in the error tally. Factual support and
citation contributions come from the manual review. Summaries cover one run
and can be saved beside its record.

| Measure | Denominator | Count |
|---|---|---|
| Status matches, errors | All recorded cases (11 in a complete fixed run) | Exact status matches and `error` responses, respectively |
| Supported answers | Expected answers (4) | Answered cases with factual support and no unsupported claims after review |
| Appropriate refusals | Expected refusals (7) | Appropriate explanations with refusal status and empty sources |
| Refusals by category | Expected refusals in that category (3 corpus-unsupported, 3 insufficient-context, 1 ambiguous) | The same refusal check within each group |
| Unexpected answers, refusals on answerable cases | Expected refusals (7), expected answers (4) | `answered` on an expected refusal and `insufficient_evidence` on an expected answer, respectively |
| Exact source matches | All returned source entries | Entries with exact chunk ID, document and integer page |
| Citation passes | Expected answers (4) | Answered cases with valid citation metadata, unique citations, required evidence IDs and manually verified support for each claim and contribution from each citation |
| Answers with unsupported claims | Actual `answered` responses | Answers with at least one manually recorded unsupported claim |

Report each count with its denominator, and include any `pending` count. A
known failure stays in the denominator. An outstanding manual judgment is
pending if the outcome can still change. For `0/0`, report that no items were
eligible. Review every answered response before drawing conclusions about
unsupported claims. Keep interaction checks and Top-1/Top-3 retrieval
metrics outside these fixed-passage totals.

## Review conversation behavior after #14 and #18

Use the documented app entry point once available. Record the retriever,
corpus version, app revision, provider/model and prompt version. In a fresh
session, record each input, displayed choices, the chosen refinement, displayed
sources, and a pass/fail decision with notes. For each QA call, record the exact
`qa_question` passed after clarification, refinement or follow-up, separately
from the original `input`. Also record the exact ordered `passages` supplied
to QA, the bounded `history` actually passed
(`null` for `history=None`), and the returned `response` with full `status`,
`answer` and raw `sources`. Copy the runtime values using the app's documented
interface when available. Record a clarification turn without a QA call as a
UI observation outside QA statuses.

### Synthetic turn log example

```json
{
  "input": "Which one crosses it?",
  "qa_question": "Which trail crosses the creek?",
  "history": null,
  "passages": [
    {"chunk_id": "map-1", "text": "The blue trail crosses the creek.",
     "document": "Toy Map.pdf", "page": 1, "score": 0.7}
  ],
  "response": {
    "status": "answered",
    "answer": "The blue trail crosses the creek.",
    "sources": [{"chunk_id": "map-1", "document": "Toy Map.pdf", "page": 1}]
  },
  "displayed_sources": ["Toy Map.pdf, page 1"],
  "decision": "pass",
  "notes": "The supplied map passage supports the answer."
}
```

| Step | Action | Check |
|---|---|---|
| Clarify | Ask “Can you explain probability?” | The app offers relevant corpus-backed topics or slide titles, asks for a choice or refinement, and waits for it before answering. |
| Select and check a restored formula | Select the perplexity topic if offered, or refine to “How does the lecture compute perplexity from a sequence probability?” | The app retrieves evidence on the selected topic. Check that the response gives \(P(W)^{-1/N}\) or the equivalent \(N\)th root of the inverse sequence probability and cites `L03_p29`, `03 - Language Models.pdf`, page 29. Compare with the restored equation and the source page. Record which path was available and used. |
| Bounded follow-up | Ask “What does N stand for there?” in the same session. | The app resolves the reference from the recent exchange, retrieves evidence for this turn, and supports “the number of words in the test sequence” with a source supplied for this turn. |
| Switch topics | Ask “In the lecture's spam example, how does flagging legitimate mail affect precision?” | The evidence switches to the classification lecture. Check `L04_p40`, `04 - Statistical Task Classification.pdf`, page 40 for the false-positive explanation and verify the answer and citations use current evidence. |
| Check for stale context | After the switch, ask “What does N stand for there?” again without mentioning perplexity. Repeat the bare question in a fresh session. | Check that neither session silently returns to the earlier perplexity answer. A clarification or an evidence-limited response is appropriate when the current turn leaves the reference unresolved. |

Record pass counts out of the attempted checks and report any blocked steps.
For a blocking failure, prepare a minimal reproduction with the turn sequence,
configuration, expected behavior, actual behavior and source IDs. Before
release sign-off, link the reproduction to #14 for core integration or #18
for clarification and conversation context.
