"""Literal evidence and arithmetic checks; mocked selection is not QA accuracy."""
import json
import unittest
from unittest.mock import patch

from qa.answering import ProviderError, answer_question, UNSUPPORTED_ANSWER_MESSAGE
from qa.prompts import SUPPORT_CHECK_PROMPT, SUPPORT_REPLY_SCHEMA

ENV = {"COURSELENS_LLM_PROVIDER": "anthropic", "COURSELENS_LLM_MODEL": "test"}
PASSAGES = [
    {"chunk_id": "L03_p55", "document": "Language Models.pdf", "page": 55,
     "text": "A language model needs to be smoothed to account for unseen events.", "score": 1.0},
    {"chunk_id": "L03_p31", "document": "Language Models.pdf", "page": 31,
     "text": "An uncited passage must not justify the draft.", "score": 1.0},
]


class ScriptedProvider:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user, settings):
        self.calls.append((system, json.loads(user[user.index('{'):]), settings))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def draft(answer="Unseen events would otherwise get zero probability.", ids=("L03_p55",)):
    return json.dumps({"status": "answered", "answer": answer, "source_ids": list(ids)})


def quotation(passage):
    return {"chunk_id": passage["chunk_id"], "text": passage["text"]}


def selected(quotes=None, calculation=None):
    return json.dumps({"status": "answered", "quotes": quotes or [quotation(PASSAGES[0])],
                       "calculation": calculation})


class EvidenceAnswerTests(unittest.TestCase):
    def ask(self, provider, passages=PASSAGES, env=ENV):
        return answer_question("Why smoothing?", passages, provider=provider, env=env, floors={})

    def test_only_checked_evidence_is_shown_even_when_draft_has_an_overclaim(self):
        provider = ScriptedProvider(draft(), selected())
        result = self.ask(provider)
        self.assertEqual(result["status"], "answered")
        self.assertIn('“' + PASSAGES[0]["text"] + '”', result["answer"])
        self.assertNotIn("zero probability", json.dumps(result))
        self.assertEqual(result["sources"][0]["chunk_id"], "L03_p55")
        self.assertEqual(len(provider.calls), 2)

    def test_shortened_example_keeps_its_qualification_and_caveat(self):
        text = ("In this slide's example, add 1 to the numerator. "
                "This is not a validated general estimator.")
        passage = dict(PASSAGES[0], text=text)
        quote = {"chunk_id": passage["chunk_id"], "text": "add 1 to the numerator"}
        result = self.ask(ScriptedProvider(draft(), selected([quote, quote])), [passage])
        self.assertEqual(result["status"], "answered")
        self.assertIn('“' + text + '”', result["answer"])
        self.assertEqual(result["answer"].count(text), 1)
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("team transcriptions and notes", result["answer"])

    def test_a_selected_substring_cannot_hide_negation_in_its_passage(self):
        passage = dict(PASSAGES[0], text="Do not use this method outside the example.")
        quote = {"chunk_id": passage["chunk_id"], "text": "use this method"}
        result = self.ask(ScriptedProvider(draft(), selected([quote])), [passage])
        self.assertIn('“Do not use this method outside the example.”', result["answer"])

    def test_extractor_sees_only_cited_eligible_evidence(self):
        provider = ScriptedProvider(draft(), selected())
        self.ask(provider)
        system, payload, settings = provider.calls[1]
        self.assertEqual(system, SUPPORT_CHECK_PROMPT)
        self.assertEqual(settings["model"], "claude-sonnet-5-5")
        self.assertEqual(settings["thinking"], "between_tools")
        self.assertEqual(settings["response_schema"], SUPPORT_REPLY_SCHEMA)
        self.assertEqual([p["chunk_id"] for p in payload["passages"]], ["L03_p55"])

    def test_invented_quote_cannot_be_displayed(self):
        provider = ScriptedProvider(draft(), selected([{"chunk_id": "L03_p55", "text": "This breaks the classifier."}]))
        result = self.ask(provider)
        self.assertEqual(result["error_type"], "invalid_response")
        self.assertNotIn("breaks", result["answer"])

    def test_uncited_real_passage_cannot_be_used(self):
        result = self.ask(ScriptedProvider(draft(), selected([quotation(PASSAGES[1])])))
        self.assertEqual(result["error_type"], "invalid_response")

    def test_no_supported_excerpt_gives_local_refusal(self):
        refusal = '{"status": "insufficient_evidence", "quotes": [], "calculation": null}'
        result = self.ask(ScriptedProvider(draft(), refusal))
        self.assertEqual(result["answer"], UNSUPPORTED_ANSWER_MESSAGE)
        self.assertEqual(result["sources"], [])

    def test_invalid_selection_never_exposes_draft(self):
        for bad in ('{"supported": true}', '{}', 'not JSON', None,
                    '{"status":"insufficient_evidence","quotes":[],"calculation":{}}'):
            with self.subTest(bad=bad):
                result = self.ask(ScriptedProvider(draft(), bad))
                self.assertEqual(result["error_type"], "invalid_response")
                self.assertNotIn("zero probability", json.dumps(result))

    def test_extractor_failure_keeps_provider_error_distinct(self):
        result = self.ask(ScriptedProvider(draft(), ProviderError("timeout")))
        self.assertEqual((result["status"], result["error_type"]), ("error", "timeout"))
        self.assertNotIn("zero probability", json.dumps(result))

    def test_model_refusal_uses_local_message_without_a_second_call(self):
        reply = json.dumps({"status": "insufficient_evidence", "answer": "The missing slide contains the value.", "source_ids": []})
        provider = ScriptedProvider(reply)
        self.assertEqual(self.ask(provider)["answer"], UNSUPPORTED_ANSWER_MESSAGE)
        self.assertEqual(len(provider.calls), 1)

    def test_configured_extractor_model_is_used_and_recorded(self):
        from qa.answering import describe_configuration
        env = dict(ENV, COURSELENS_LLM_CHECK_MODEL="another-checker")
        provider = ScriptedProvider(draft(), selected())
        self.ask(provider, env=env)
        self.assertEqual(provider.calls[0][2]["model"], "test")
        self.assertEqual(provider.calls[1][2]["model"], "another-checker")
        self.assertEqual(describe_configuration(env)["check_model"], "another-checker")

    def test_invalid_checker_settings_do_not_make_calls(self):
        for fields in ({"COURSELENS_LLM_CHECK_MODEL": " "}, {"COURSELENS_LLM_CHECK_THINKING": "bad"}):
            provider = ScriptedProvider()
            result = self.ask(provider, env=dict(ENV, **fields))
            self.assertEqual(result["error_type"], "configuration")
            self.assertEqual(provider.calls, [])

    def test_anthropic_request_has_schema_and_required_thinking_mode(self):
        from qa.answering import HttpProvider, load_settings
        settings = dict(load_settings(ENV), model="claude-sonnet-5-5", thinking="between_tools",
                        response_schema=SUPPORT_REPLY_SCHEMA)
        request = HttpProvider._build_request("system", "user", settings, "fake-key")
        body = json.loads(request.data)
        self.assertEqual(body["thinking"], {"type": "between_tools"})
        self.assertEqual(body["output_config"]["format"]["schema"], SUPPORT_REPLY_SCHEMA)


class CalculationTests(unittest.TestCase):
    PASSAGES = [
        dict(PASSAGES[0], text="The matrix has 7 true positives and 13 false negatives."),
        dict(PASSAGES[1], text="Recall = TP / (TP + FN)."),
    ]

    def result(self, calculation, quotes=None):
        quotes = quotes or [quotation(p) for p in self.PASSAGES]
        provider = ScriptedProvider(draft(ids=[p["chunk_id"] for p in self.PASSAGES]), selected(quotes, calculation))
        return answer_question("What is recall?", self.PASSAGES, provider=provider, env=ENV, floors={})

    def calculation(self):
        return {"formula": "TP / (TP + FN)", "values": [{"name": "TP", "value": 7}, {"name": "FN", "value": 13}],
                "rule_quote": quotation(self.PASSAGES[1])}

    def test_recall_is_computed_from_quoted_rule_and_values(self):
        result = self.result(self.calculation())
        self.assertEqual(result["status"], "answered")
        self.assertIn("Calculation: 7 / (7 + 13) = 0.35", result["answer"])
        self.assertEqual(len(result["sources"]), 2)

    def test_values_at_sentence_ends_are_usable(self):
        passages = [dict(self.PASSAGES[0], text="TP = 7. FN = 13."), self.PASSAGES[1]]
        provider = ScriptedProvider(draft(ids=[p["chunk_id"] for p in passages]),
                                    selected([quotation(p) for p in passages], self.calculation()))
        result = answer_question("What is recall?", passages, provider=provider, env=ENV, floors={})
        self.assertEqual(result["status"], "answered")
        self.assertIn("= 0.35", result["answer"])

    def test_invented_value_is_rejected(self):
        calculation = self.calculation()
        calculation["values"][0]["value"] = 99
        self.assertEqual(self.result(calculation)["error_type"], "invalid_response")

    def test_formula_must_be_in_the_rule_quote(self):
        calculation = self.calculation()
        calculation["formula"] = "TP / FN"
        self.assertEqual(self.result(calculation)["error_type"], "invalid_response")

    def test_part_of_a_formula_cannot_replace_the_whole_rule(self):
        calculation = self.calculation()
        calculation["formula"] = "TP"
        calculation["values"] = [{"name": "TP", "value": 7}]
        self.assertEqual(self.result(calculation)["error_type"], "invalid_response")

    def test_unquoted_rule_is_rejected(self):
        calculation = self.calculation()
        calculation["rule_quote"]["text"] = "Different rule."
        self.assertEqual(self.result(calculation)["error_type"], "invalid_response")

    def test_python_calls_are_never_executed(self):
        passage = dict(PASSAGES[0], text="Rule: print(7).")
        provider = ScriptedProvider(draft(), selected([quotation(passage)], {
            "formula": "print(7)", "values": [], "rule_quote": quotation(passage)}))
        result = answer_question("Calculate?", [passage], provider=provider, env=ENV, floors={})
        self.assertEqual(result["error_type"], "invalid_response")


class RecordingTests(unittest.TestCase):
    def test_both_calls_are_kept_without_overwriting_original_draft(self):
        from qa.answering import HttpProvider
        from qa.record_grounding import RecordingProvider
        provider = RecordingProvider(ENV)
        original, evidence = draft(), selected()
        with patch.object(HttpProvider, "complete", side_effect=[original, evidence]):
            result = answer_question("Why smoothing?", PASSAGES, provider=provider, env=ENV, floors={})
        self.assertEqual(result["status"], "answered")
        self.assertEqual(provider.last_reply, original)
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[1]["raw_reply"], evidence)
        self.assertNotIn("key_env", provider.calls[1]["settings"])


if __name__ == "__main__":
    unittest.main()
