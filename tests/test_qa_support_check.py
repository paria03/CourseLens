"""Support-check plumbing. Mock decisions do not measure semantic accuracy."""
import json
import unittest
from unittest.mock import patch

from qa.answering import ProviderError, answer_question, UNSUPPORTED_ANSWER_MESSAGE
from qa.prompts import SUPPORT_CHECK_PROMPT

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


def draft(answer="Unseen events would otherwise get zero probability."):
    return json.dumps({"status": "answered", "answer": answer, "source_ids": ["L03_p55"]})


class SupportCheckTests(unittest.TestCase):
    def ask(self, provider, passages=PASSAGES):
        return answer_question("Why smoothing?", passages, provider=provider, env=ENV, floors={})

    def test_rejected_draft_is_never_returned(self):
        provider = ScriptedProvider(draft(), '{"reason": "The draft adds a consequence absent from the passages.", "supported": false}')
        result = self.ask(provider)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["answer"], UNSUPPORTED_ANSWER_MESSAGE)
        self.assertEqual(result["sources"], [])
        self.assertNotIn("zero probability", json.dumps(result))
        self.assertEqual(len(provider.calls), 2)

    def test_check_sees_only_cited_eligible_evidence(self):
        provider = ScriptedProvider(draft(), '{"reason": "The draft adds a consequence absent from the passages.", "supported": false}')
        self.ask(provider)
        system, payload, settings = provider.calls[1]
        self.assertEqual(system, SUPPORT_CHECK_PROMPT)
        self.assertEqual(settings["model"], "claude-sonnet-5-5")
        self.assertEqual(settings["thinking"], "between_tools")
        self.assertEqual(payload["question"], "Why smoothing?")
        self.assertIn("zero probability", payload["draft_answer"])
        self.assertEqual([p["chunk_id"] for p in payload["passages"]], ["L03_p55"])
        self.assertNotIn("uncited", json.dumps(payload))

    def test_configured_checker_is_used_and_recorded(self):
        from qa.answering import describe_configuration
        env = dict(ENV, COURSELENS_LLM_CHECK_MODEL="another-checker")
        provider = ScriptedProvider(draft(), '{"reason": "Unsupported consequence.", "supported": false}')
        answer_question("Why smoothing?", PASSAGES, provider=provider, env=env, floors={})
        self.assertEqual(provider.calls[0][2]["model"], "test")
        self.assertEqual(provider.calls[1][2]["model"], "another-checker")
        self.assertEqual(describe_configuration(env)["check_model"], "another-checker")

    def test_sonnet_request_uses_required_thinking_mode(self):
        from qa.answering import HttpProvider, load_settings
        settings = dict(load_settings(ENV), model="claude-sonnet-5-5", thinking="between_tools")
        request = HttpProvider._build_request("system", "user", settings, "fake-key")
        self.assertEqual(json.loads(request.data)["thinking"], {"type": "between_tools"})

    def test_invalid_checker_thinking_is_a_configuration_error(self):
        provider = ScriptedProvider()
        result = answer_question("Why smoothing?", PASSAGES, provider=provider,
                                 env=dict(ENV, COURSELENS_LLM_CHECK_THINKING="bad"), floors={})
        self.assertEqual(result["error_type"], "configuration")
        self.assertEqual(provider.calls, [])

    def test_empty_checker_setting_is_a_configuration_error(self):
        provider = ScriptedProvider()
        result = answer_question("Why smoothing?", PASSAGES, provider=provider,
                                 env=dict(ENV, COURSELENS_LLM_CHECK_MODEL=" "), floors={})
        self.assertEqual(result["error_type"], "configuration")
        self.assertEqual(provider.calls, [])

    def test_supported_answer_and_sources_are_preserved(self):
        text = PASSAGES[0]["text"]
        result = self.ask(ScriptedProvider(draft(text), '{"reason": "The supplied passages support the claims.", "supported": true}'))
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["answer"], text)
        self.assertEqual(result["sources"][0]["chunk_id"], "L03_p55")

    def test_invalid_check_never_exposes_the_draft(self):
        for bad in ('{"supported": "false"}', '{"supported": 1}', '{"supported": true}', '{"reason": "", "supported": true}', '{}',
                    '{"supported": true, "extra": "x"}', 'not JSON', None):
            with self.subTest(bad=bad):
                result = self.ask(ScriptedProvider(draft(), bad))
                self.assertEqual(result["error_type"], "invalid_response")
                self.assertNotIn("zero probability", json.dumps(result))

    def test_check_failure_keeps_provider_error_distinct(self):
        result = self.ask(ScriptedProvider(draft(), ProviderError("timeout")))
        self.assertEqual((result["status"], result["error_type"]), ("error", "timeout"))
        self.assertNotIn("zero probability", json.dumps(result))

    def test_refusal_uses_local_message_without_a_second_call(self):
        reply = json.dumps({"status": "insufficient_evidence", "answer":
                            "The missing slide contains the value.", "source_ids": []})
        provider = ScriptedProvider(reply)
        result = self.ask(provider)
        self.assertEqual(result["answer"], UNSUPPORTED_ANSWER_MESSAGE)
        self.assertEqual(len(provider.calls), 1)

    def test_bad_citation_is_rejected_before_support_check(self):
        reply = json.dumps({"status": "answered", "answer": "Invented.", "source_ids": ["L99_p01"]})
        provider = ScriptedProvider(reply)
        self.assertEqual(self.ask(provider)["error_type"], "ungrounded_citation")
        self.assertEqual(len(provider.calls), 1)


class RecordingTests(unittest.TestCase):
    def test_both_calls_are_kept_without_overwriting_original_draft(self):
        from qa.answering import HttpProvider
        from qa.record_grounding import RecordingProvider
        provider = RecordingProvider(ENV)
        original = draft(PASSAGES[0]["text"])
        with patch.object(HttpProvider, "complete", side_effect=[original, '{"reason": "The supplied passages support the claims.", "supported": true}']):
            result = answer_question("Why smoothing?", PASSAGES, provider=provider, env=ENV, floors={})
        self.assertEqual(result["status"], "answered")
        self.assertEqual(provider.last_reply, original)
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[1]["raw_reply"], '{"reason": "The supplied passages support the claims.", "supported": true}')
        self.assertNotIn("key_env", provider.calls[1]["settings"])


if __name__ == "__main__":
    unittest.main()
