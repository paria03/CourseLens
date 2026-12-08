"""Tests for broad-query clarification and limited follow-ups (issue #18).

Fixture corpora are test-only. The real-corpus tests use keyword and TF-IDF,
which need no model downloads.
"""

import csv
from pathlib import Path
import tempfile
import unittest

import app
from qa import query_guidance as qg
from qa.evidence import apply_floor, load_floors

FIELDS = ["chunk_id", "text", "document", "page", "slide_title", "section", "topic"]
FIXTURE = [
    ["P1", "probability of a word counts divided by total", "lec-a.pdf", "1", "Basic probability", "LM", "Probability basics"],
    ["P2", "conditional probability of a word given context", "lec-a.pdf", "2", "Conditional probability", "LM", "Probability basics"],
    ["S1", "smoothing moves probability mass to unseen words", "lec-a.pdf", "3", "Add-one smoothing", "LM", "Smoothing"],
    ["S2", "add-k smoothing example with counts", "lec-a.pdf", "4", "Add-k", "LM", "Smoothing"],
    ["B1", "naive bayes uses class probability and word likelihood", "lec-b.pdf", "1", "Naive Bayes", "Clf", "Naive Bayes"],
    ["E1", "perplexity measures how surprised a model is", "lec-a.pdf", "5", "Perplexity", "LM", "Evaluation"],
]


def write_corpus(path, rows, fields=FIELDS):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


class HeuristicTests(unittest.TestCase):
    def test_broad_subject(self):
        self.assertEqual(qg.broad_subject("Can you explain probability?"), "probability")
        self.assertEqual(qg.broad_subject("probability?"), "probability")
        self.assertEqual(qg.broad_subject("Tell me about naive Bayes"), "naive bayes")
        self.assertIsNone(qg.broad_subject("Why do we use smoothing?"))
        self.assertIsNone(qg.broad_subject("What is Kneser-Ney smoothing with interpolation?"))
        self.assertIsNone(qg.broad_subject("   "))

    def test_followup_detection(self):
        for question in ("Why is that?", "why?", "Can you give an example?", "How is it computed?",
                         "And for bigrams?"):
            self.assertTrue(qg.is_followup(question), question)
        for question in ("What about Kneser-Ney smoothing?", "Why do we use smoothing?",
                         "What is perplexity?", "Explain naive Bayes classification"):
            self.assertFalse(qg.is_followup(question), question)


class FixtureFlowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "fixture_chunks.csv"
        write_corpus(self.path, FIXTURE)
        app._RETRIEVER_CACHE.clear()

    def turn(self, question, **kwargs):
        kwargs.setdefault("method", "keyword")
        method = kwargs.pop("method")
        return app.guided_turn(question, method, 2, self.path, **kwargs)

    def test_broad_question_asks_for_clarification(self):
        response = self.turn("Can you explain probability?")
        self.assertEqual(response["status"], "clarify")
        self.assertEqual(response["results"], [])
        self.assertIsNone(response["context"])
        topics = [option["topic"] for option in response["options"]]
        self.assertGreaterEqual(len(topics), qg.MIN_BROAD_TOPICS)
        self.assertLessEqual(len(topics), qg.MAX_OPTIONS)
        self.assertEqual(len(set(topics)), len(topics))
        catalog = qg.load_catalog(self.path)
        for option in response["options"]:
            for source in option["sources"]:
                entry = catalog[source["chunk_id"]]
                self.assertEqual(entry["topic"], option["topic"])
                self.assertEqual((source["document"], source["page"]), (entry["document"], entry["page"]))
            for title in option["slide_titles"]:
                self.assertIn(title, {row[4] for row in FIXTURE})

    def test_selection_narrows_and_keeps_source_ids(self):
        response = self.turn("Can you explain probability?", selected_topic="Smoothing")
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["mode"], "selection")
        self.assertEqual({r["chunk_id"] for r in response["results"]}, {"S1", "S2"})
        self.assertEqual([r["rank"] for r in response["results"]], [1, 2])
        by_id = {row[0]: row for row in FIXTURE}
        for result in response["results"]:
            self.assertEqual(result["document"], by_id[result["chunk_id"]][2])
            self.assertEqual(result["page"], int(by_id[result["chunk_id"]][3]))
        self.assertEqual(response["context"].topic, "Smoothing")

    def test_search_as_typed_skips_clarification(self):
        response = self.turn("Can you explain probability?", clarify=False)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["mode"], "new")

    def test_specific_question_is_answered_directly(self):
        response = self.turn("How does add-k smoothing change counts?")
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["mode"], "new")

    def test_followup_stays_on_topic_then_topic_switch_clears(self):
        first = self.turn("Can you explain probability?", selected_topic="Smoothing")
        follow = self.turn("Can you give an example?", context=first["context"])
        self.assertEqual(follow["status"], "ok")
        self.assertEqual(follow["mode"], "followup")
        self.assertIn("Smoothing", follow["query"])
        self.assertTrue({r["chunk_id"] for r in follow["results"]} <= {"S1", "S2"})
        self.assertEqual(follow["context"].followups_used, 1)

        switch = self.turn("What does perplexity measure for a model?", context=follow["context"])
        self.assertEqual(switch["mode"], "new")
        self.assertIn("New topic", switch["reset_reason"])
        self.assertEqual(switch["results"][0]["chunk_id"], "E1")
        self.assertEqual(switch["context"].followups_used, 0)
        self.assertEqual(switch["context"].topic, "Evaluation")

    def test_followup_limit(self):
        context = self.turn("Can you explain probability?", selected_topic="Smoothing")["context"]
        for _ in range(qg.MAX_FOLLOWUPS):
            response = self.turn("Can you give an example?", context=context)
            self.assertEqual(response["mode"], "followup")
            context = response["context"]
        self.assertEqual(response["followups_left"], 0)
        response = self.turn("Can you give an example?", context=context)
        self.assertEqual(response["mode"], "new")
        self.assertIn("limit", response["reset_reason"])

    def test_method_change_clears_context(self):
        context = self.turn("Can you explain probability?", selected_topic="Smoothing")["context"]
        response = self.turn("Can you give an example?", method="tfidf", context=context)
        self.assertEqual(response["mode"], "new")
        self.assertIn("method changed", response["reset_reason"])

    def test_corpus_change_clears_context(self):
        context = self.turn("Can you explain probability?", selected_topic="Smoothing")["context"]
        write_corpus(self.path, FIXTURE + [["S3", "more smoothing text", "lec-a.pdf", "6", "", "LM", "Smoothing"]])
        response = self.turn("Can you give an example?", context=context)
        self.assertEqual(response["mode"], "new")
        self.assertIn("corpus changed", response["reset_reason"])

    def test_sessions_do_not_share_context(self):
        session_a = self.turn("Can you explain probability?", selected_topic="Smoothing")["context"]
        session_b = self.turn("Can you give an example?", context=None)
        self.assertEqual(session_b["mode"], "new")
        self.assertIsNone(session_b["reset_reason"])
        self.assertEqual(session_a.followups_used, 0)  # frozen: B never changed A

    def test_no_topic_metadata_disables_clarification(self):
        write_corpus(self.path, [row[:4] for row in FIXTURE], FIELDS[:4])
        response = self.turn("Can you explain probability?")
        self.assertEqual(response["status"], "ok")

    def test_errors_and_empty(self):
        self.assertEqual(self.turn("  ")["status"], "empty_question")
        missing = app.guided_turn("probability", "keyword", 2, self.path.with_name("missing.csv"))
        self.assertEqual(missing["status"], "error")
        self.assertIsNone(missing["context"])


class RelevanceAndStaleContextTests(unittest.TestCase):
    """Review findings on #18: relevance before clarifying, and stale topics."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "fixture_chunks.csv"
        write_corpus(self.path, FIXTURE)
        self.catalog = qg.load_catalog(self.path)

    def dense_search(self, query, depth):
        # Like a dense retriever: always returns every passage with a score,
        # whether or not it shares any word with the query.
        results = [{"rank": rank, "chunk_id": row[0], "document": row[2], "page": int(row[3]),
                    "score": 0.9 - rank / 100, "text": row[1]}
                   for rank, row in enumerate(FIXTURE, start=1)][:depth]
        return {"status": "ok", "message": "", "results": results}

    def turn(self, question, **kwargs):
        return qg.run_turn(question, method="dense", corpus=("c", "h"), catalog=self.catalog,
                           search=self.dense_search, top_k=2, **kwargs)

    def test_unrelated_subject_is_not_clarified_with_dense_neighbours(self):
        response = self.turn("Can you explain photosynthesis?")
        self.assertEqual(response["status"], "not_covered")
        self.assertNotIn("options", response)

    def test_options_only_come_from_passages_naming_the_subject(self):
        response = self.turn("Can you explain probability?")
        self.assertEqual(response["status"], "clarify")
        for option in response["options"]:
            for source in option["sources"]:
                self.assertTrue(qg.corpus_mentions("probability", self.catalog, [source["chunk_id"]]))
        offered = {source["chunk_id"] for option in response["options"] for source in option["sources"]}
        self.assertNotIn("S2", offered)  # add-k passage never mentions probability
        self.assertNotIn("E1", offered)

    def test_stem_matching(self):
        words = frozenset({"probabilities", "smoothed"})
        self.assertTrue(qg._mentions("probability", words))
        self.assertTrue(qg._mentions("smoothing", words))
        self.assertFalse(qg._mentions("photosynthesis", words))

    def test_new_subject_resets_but_generic_followup_keeps_topic(self):
        context = self.turn("Can you explain probability?", selected_topic="Smoothing")["context"]
        switch = self.turn("And perplexity?", context=context)
        self.assertEqual(switch["mode"], "new")
        self.assertIn("New topic", switch["reset_reason"])
        self.assertEqual(switch["query"], "And perplexity?")  # no inherited topic
        keep = self.turn("Can you give another example?", context=context)
        self.assertEqual(keep["mode"], "followup")
        typo = self.turn("And zzqx?", context=context)  # unknown word: not a new lecture subject
        self.assertEqual(typo["mode"], "followup")


class AnswerTextTests(unittest.TestCase):
    def test_followup_question_is_self_contained(self):
        context = qg.SessionContext(corpus=("c", "h"), method="tfidf",
                                    anchor_question="Can you explain probability?",
                                    topic="Probability and unigrams", followups_used=1)
        followup = {"mode": "followup", "context": context}
        self.assertEqual(app.answer_text(" Can you give an example? ", followup),
                         'Can you give an example? (Follow-up to: "Can you explain probability?"; '
                         'topic: Probability and unigrams)')
        self.assertEqual(app.answer_text("Why do we use smoothing?", {"mode": "new", "context": context}),
                         "Why do we use smoothing?")
        self.assertEqual(app.answer_text("Can you explain probability?", {"mode": "selection", "context": context}),
                         "Can you explain probability? (Topic chosen by the student: Probability and unigrams)")


class RealCorpusExampleTests(unittest.TestCase):
    """The reproducible demo example recorded in docs/app.md."""

    def test_naive_bayes_example_clears_evidence_floors(self):
        floors = load_floors()
        question = "Can you explain naive Bayes?"
        for method in ("keyword", "tfidf"):
            with self.subTest(method=method):
                broad = app.guided_turn(question, method, 3)
                self.assertEqual(broad["status"], "clarify")
                self.assertEqual(broad["options"][0]["topic"], "Naive Bayes classification")
                chosen = app.guided_turn(question, method, 3, selected_topic="Naive Bayes classification")
                self.assertEqual(chosen["status"], "ok")
                self.assertTrue(all(r["chunk_id"].startswith("L04_p") for r in chosen["results"]))
                # Calibrated floors are unchanged; the demo passages must clear them.
                kept, _ = apply_floor(app.passages_for_answer(chosen["results"]), method, floors)
                self.assertGreaterEqual(len(kept), 2)
                self.assertIn("Topic chosen by the student: Naive Bayes classification",
                              app.answer_text(question, chosen))
                follow = app.guided_turn("How is it smoothed?", method, 3, context=chosen["context"])
                self.assertEqual(follow["mode"], "followup")
                self.assertIn("L04_p13", [r["chunk_id"] for r in follow["results"]])  # Laplace slide
                kept, _ = apply_floor(app.passages_for_answer(follow["results"]), method, floors)
                self.assertGreaterEqual(len(kept), 2)
                switch = app.guided_turn("Why do we use smoothing?", method, 3, context=follow["context"])
                self.assertEqual(switch["mode"], "new")
                self.assertIsNotNone(switch["reset_reason"])

    def test_new_subject_in_followup_form_resets_context(self):
        for method in ("keyword", "tfidf"):
            with self.subTest(method=method):
                chosen = app.guided_turn("Can you explain probability?", method, 3,
                                         selected_topic="Probability and unigrams")
                switch = app.guided_turn("And perplexity?", method, 3, context=chosen["context"])
                self.assertEqual(switch["mode"], "new")
                self.assertIn("New topic", switch["reset_reason"])
                self.assertNotIn("Probability and unigrams", switch["query"])

    def test_unrelated_broad_question_gets_no_topics(self):
        for method in ("keyword", "tfidf"):
            with self.subTest(method=method):
                response = app.guided_turn("Can you explain photosynthesis?", method, 3)
                self.assertEqual(response["status"], "not_covered")
                self.assertEqual(response["results"], [])
                self.assertIsNone(response["context"])


class HeadlessUiTests(unittest.TestCase):
    def test_clarify_select_followup(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("Streamlit is not installed")
        at = AppTest.from_file(str(Path(app.__file__)), default_timeout=120).run()
        at.text_input[0].input("Can you explain probability?")
        at.selectbox[0].select("tfidf")
        at.button[0].click().run()
        topic_buttons = [b for b in at.button if b.key and b.key.startswith("topic-")]
        self.assertGreaterEqual(len(topic_buttons), qg.MIN_BROAD_TOPICS + 1)  # + "as typed"
        topic_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Narrowed" in c.value for c in at.caption))
        at.text_input[0].input("Can you give an example?")
        at.button[0].click().run()
        self.assertTrue(any("Follow-up" in c.value for c in at.caption))
        self.assertFalse(at.exception)


class DemoRecordTests(unittest.TestCase):
    """The recorder used for #16/#21/#22 evidence (search only, no provider)."""

    def test_record_demo_without_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            record = qg.record_demo("tfidf", 3, answers=False, out_dir=folder)
            self.assertTrue(Path(record["path"]).is_file())
        labels = [turn["label"] for turn in record["turns"]]
        self.assertEqual(labels, ["broad", "selection", "followup", "topic_switch"])
        broad, selection, followup, switch = record["turns"]
        self.assertEqual(broad["status"], "clarify")
        self.assertEqual(selection["selected_topic"], broad["options"][0]["topic"])
        self.assertTrue(selection["results"])
        catalog = qg.load_catalog(app.DEFAULT_CHUNKS)
        for turn in (selection, followup, switch):
            for result in turn["results"]:
                entry = catalog[result["chunk_id"]]
                self.assertEqual((result["document"], result["page"]), (entry["document"], entry["page"]))
        for result in selection["results"]:
            self.assertEqual(catalog[result["chunk_id"]]["topic"], selection["selected_topic"])
        self.assertEqual(followup["mode"], "followup")
        self.assertEqual(switch["mode"], "new")
        self.assertIn("New topic", switch["reset_reason"])
        self.assertIsNone(record["answer_configuration"])


if __name__ == "__main__":
    unittest.main()
