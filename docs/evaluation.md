# Issue #16 QA answer review

The final recorded fixed-passage configuration produced 4/4 supported answers,
7/7 appropriate refusals, 4/4 citation passes and 0/4 answered responses with
unsupported claims on the 11 **prompt-tuning-exposed** QA cases. One separate
TF-IDF conversation routed 4/4 turns correctly. Of its three answers, one
passed the evidence review, one failed and one needs a teammate judgment.
All results are retrospective reviews of existing evidence.

## Exposure and scope

[Evaluation plan §8](evaluation_plan.md#8-approved-evaluation-datasets-and-leakage-prevention)
requires logging the case IDs, date, component and use after exposure, and
reviewing exclusion or replacement before claiming a clean held-out result.

| Exposed IDs | Date in America/Los_Angeles | Component | Use |
|---|---|---|---|
| QA01, QA02, QA03, QA04, QA05, QA06, QA07, QA08, QA09, QA10, QA11 | 2026-12-06 | Grounded QA prompt, Issue #11 | The recorder exercised the 11 cases in two v1 runs. The results informed the v2 prompt revision, then the same cases were rerun. QA06 exercises the local empty-input refusal. |

The [Issue #11 provider report](report_app.md#model-used-for-results) documents
the prompt change. This review applies the independent human assessment
rubric to already-produced answers, with an initial reviewer judgment and
teammate adjudication still pending. Independent held-out model evaluation
would require fresh unexposed cases with frozen settings before any model
output is seen. Held-out QA cases scored here **0**. The original 11 IDs,
approved definitions, frozen corpus, evidence floors and official Issue #15
retrieval results retain their published versions. The two injection controls
from Issue #11 are outside the fixed 11-case denominators.

## Fixed-passage review

The [real-provider records](../results/qa_review/real_provider/) pair each
review JSON with a generated summary. Each record identifies its original
JSONL and SHA-256, row number, provider/model, prompt version, runtime
configuration, recorded revision, question, expected outcome, ordered passages,
response and review. The historical JSONL files contain the raw replies and
ordered passage IDs. The supplied text and source metadata were reconstructed
from the frozen CSV bytes, whose hashes also match the files at each recorded
revision. The fixed-passage records use a schema placeholder score of 0.0.
The recorder supplied no scores or history and bypassed retrieval and
evidence floors. Raw model source IDs match the returned IDs in all
provider-completed fixed rows. QA builds the document and page from the
supplied passage metadata.

I compared every response with its supplied passage text and the
[frozen case rubric](evaluation_plan.md#7-qa-evaluation-with-fixed-passages).
Support requires all requested points and evidence for each factual claim.
Refusals must explain the evidence gap or ambiguity, avoid guessing and
return an empty source list. Citations must match the supplied chunk ID,
document and integer page, include all required evidence IDs and contribute
to an answer claim. Numeric derivations are admissible when their inputs and
rule are supplied. Error attempts stay in the expected-outcome denominators.
For any unexpected answer, the support notes and unsupported-claim tally
still apply. The citation-pass denominator is the four expected answers.

All three records use Anthropic Claude Haiku 5.5. The columns identify separate
runs on the same cases. Thinking and token budgets varied, so the runs do not
isolate the effect of the prompt revision.

| Measure | [v1 · thinking disabled · 500 tokens](../results/qa_review/real_provider/fixed-20261207T064857Z-summary.json) | [v1 · default thinking · 1500 tokens](../results/qa_review/real_provider/fixed-20261207T070026Z-summary.json) | [v2 · thinking disabled · 1500 tokens](../results/qa_review/real_provider/fixed-20261207T071725Z-summary.json) |
|---|---:|---:|---:|
| Status matches | 10/11 | 8/11 | 11/11 |
| Supported answers | 4/4 | 3/4 | 4/4 |
| Appropriate refusals | 6/7 | 5/7 | 7/7 |
| Corpus-unsupported refusals | 3/3 | 3/3 | 3/3 |
| Insufficient-context refusals | 2/3 | 2/3 | 3/3 |
| Ambiguous refusals | 1/1 | 0/1 | 1/1 |
| Exact source entries | 8/8 | 8/8 | 5/5 |
| Citation passes | 4/4 | 3/4 | 4/4 |
| Answered responses with unsupported claims | 1/5 | 1/5, 1 pending | 0/4 |
| Unexpected answers | 1/7 | 2/7 | 0/7 |
| Refusals on expected answers | 0/4 | 0/4 | 0/4 |
| Provider/runtime errors | 0/11 | 1/11 | 0/11 |

QA06 is a local refusal in each run, so the v2 result includes ten completed
provider replies and one application-level outcome. The v1 default-thinking run
has nine completed provider replies, one timeout (QA01) and the local refusal.
The two v1 files report revision `dd8afd1` with uncommitted recorder changes
later committed in `8c1258b`. The logs do not contain dirty-state flags or
literal transmitted payloads. See the [recorder provenance notes](report_app.md#model-used-for-results).

- **QA07.** Both v1 replies use the supplied Laplace +1 to answer the distinct
  add-k question. The returned references match `L03_p33` and `L03_p34` but
  cannot establish that exercise's k. The withheld `L03_p37` gives 0.1. The
  v2 reply describes the +1 separately and declines to infer the add-k value.
- **QA11.** The v1 default-thinking answer fails the refusal criterion because
  the prompt leaves the task unresolved. Its spam-flag wording also needs a
  separate claim judgment. The v2 refusal names both plausible senses and
  supplies no sources. In QA10 the labeled movie-review examples resolve the
  meaning. The favorable example is class 1.
- **Restored formula, QA02.** I visually checked pages 39–40 of
  `04 - Statistical Task Classification.pdf` against the SHA-256 in the
  [source manifest](data_manifest.json). Page 39 gives 7 true positives and
  13 false negatives out of the 20 actual positive reviews. Page 40 prints
  the fraction restored in `L04_p40`, TP/(TP+FN). All 3/3 recorded QA02
  replies compute 7/(7+13) = 7/20 = 35% and cite `L04_p39` and `L04_p40`
  with the exact document and pages. `L04_p41` is an F1 distractor. This
  checks a real answer using the restored equation and the matrix, with
  the evidence supplied directly.

## Conversation behavior

I reviewed the merged [Issue #18 real-provider trace](../qa/runs/guidance_tfidf_20261208T084150Z.json)
and reproduced its routing through `app.guided_turn`, `app.answer_text` and
`app.run_answer` with an input-capture stub. The
[reviewed trace](../results/qa_review/real_provider/guidance-20261208T084150Z.json)
includes the exact recorded QA question and reply, replayed ordered passages
at the QA boundary, floor exclusions and source labels derived from the app
renderer. The app retains a bounded anchor and topic for query construction.
The QA call uses `history=None`. The record covers one TF-IDF top-3 scenario
recorded at `c47ea8f` with the v2 Anthropic configuration above. It is a
documented demo selected to clear the calibrated TF-IDF floor and has no
browser screenshot or raw provider payload.

| Turn | Routing judgment | Evidence judgment |
|---|---|---|
| “Can you explain naive Bayes?” | Pass. Clarifies before QA. The four choices have 9/9 exact source entries. | No answer attempted. |
| Select “Naive Bayes classification” | Pass. The choice is included in the QA question and the three eligible passages match the chosen topic. | Pass. `L04_p08`, `L04_p12` and `L04_p13` support the classifier explanation, limitations and slide-specific add-one adjustment. |
| “How is it smoothed?” | Pass. A bounded follow-up with fresh retrieval and the Naive Bayes anchor. | Pending. `L04_p12` and `L04_p13` support the zero-count problem and add-one adjustment. The wording “can break the classifier” needs review. |
| “Why do we use smoothing?” | Pass. Earlier context is cleared. The QA question and eligible passages are for the new topic in Lecture 3. | Fail. `L03_p55` supports smoothing to account for unseen events and lists the approaches. Neither it nor eligible `L03_p44` establishes the unqualified zero-probability claim. The illustrative chart in `L03_p31` scored 0.11069, below the 0.1631193 floor. |

Routing passed **4/4**. QA returned answers on **3/3** attempted answer turns.
**1/3** was fully supported, **1/3** passed claim-level citation review and
**1/3** had a confirmed unsupported claim. One answer is pending in each of
those three tallies. Exact source metadata matched on **6/6** answer citations.
The topic-switch grounding failure occurred after a successful context reset.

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

### Mocked stale-context checks

The [routing-only record](../results/qa_review/mocked/guidance-routing.json)
repeats “How is it smoothed?” after the topic switch and starts a fresh
session with that same input. Both probes (**2/2**) exclude the prior Naive
Bayes anchor from the QA question and its evidence from the eligible
passages. The first uses the new language-model smoothing anchor and
`L03_p44`. The second sends the bare question and independent search
results. The stub captures inputs and generates no model replies (**0/2**).
This verifies the reset and session isolation at the app-to-QA boundary.

## Teammate review and release decisions

Either teammate can use the [teammate review document](qa_teammate_review.md)
to apply the rubric independently to the same responses and eligible passages.
State agreement or disagreement with each proposed judgment directly in the
GitHub PR review. The disputed judgments stay pending until any differences
are resolved.

| Case | Review decision |
|---|---|
| QA11, v1 default thinking | Does “a message flagged as spam” describe the predicted-positive label or conflate it with actual spam? Check `L04_p39` and `L04_p40`. The refusal failure is already established by the answered status. |
| Guidance follow-up | Does “can break the classifier” reasonably convey a zero class-likelihood consequence, or add a broader claim absent from `L04_p12` and `L04_p13`? Review both factual and citation support. |
| Guidance topic switch | Confirm the evidence failure against `L03_p44` and `L03_p55` and decide release disposition. The retrieval log includes `L03_p31`, whose below-floor score excludes it from QA evidence. |

Minimal reproduction for triage with [grounding #11](https://github.com/paria03/CourseLens/issues/11)
and [conversation #18](https://github.com/paria03/CourseLens/issues/18):
in TF-IDF top-3, ask “Can you explain naive Bayes?”, select “Naive Bayes
classification”, ask “How is it smoothed?”, then ask “Why do we use
smoothing?” and request a grounded answer. Use the frozen corpus and recorded
v2 Haiku configuration. Expected after the switch: current-topic evidence
with claims limited to the eligible passages. Observed: the context reset
and the citation to `L03_p55` were correct, but the answer added an unqualified
zero-probability claim. [Recorded turns and evidence](../results/qa_review/real_provider/guidance-20261208T084150Z.json)

The existing records cover fixed-passage assessment, the four core conversation
turns and the restored-formula requirement. No additional provider calls were
made. Two targeted real-provider probes would be needed if the team requires
model-level evidence for the repeated post-switch and fresh-session question.
Record the exact QA inputs, returned sources and provider configuration in
that event. A fresh held-out evaluation requires team approval of a separate,
unexposed set before any calls. Include a supported formula or visual case,
a corpus-unsupported case, a withheld-evidence case and both sides of a
passage-resolved ambiguity pair. Have a teammate select and review evidence and
expected outcomes before outputs are seen, record the IDs and hashes, then
freeze model, prompt, floors and retrieval settings. Keep the exposed results
as development evidence. The small fixed set and one selected conversation
cannot establish performance across configurations or general QA accuracy.

## Verification

The full offline suite passed 241 tests with the installed project dependencies.
Mocked test outcomes are software verification outside the provider counts.

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m unittest discover -s tests

for run in results/qa_review/real_provider/fixed-*.json; do
  case "$run" in *-summary.json) continue ;; esac
  python evaluation/review_answers.py "$run" | diff - "${run%.json}-summary.json" || exit 1
done

shasum -a 256 data/chunks.csv data/questions.csv data/questions_heldout.csv data/qa_cases.csv
```
