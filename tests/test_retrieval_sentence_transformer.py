"""Check sentence retrieval and caching with a tiny offline encoder."""

from concurrent.futures import ThreadPoolExecutor
import builtins
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Barrier
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np

from retrieval import build_retriever
from retrievers.sentence_transformer import MODEL_ID, MODEL_REVISION, load_model


PROJECT_FOLDER = Path(__file__).resolve().parents[1]


class TinyEncoder:
    def __init__(self):
        self.calls = []
        self.max_seq_length = 256

    def get_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        self.calls.append((texts.copy(), kwargs))
        vectors = []
        for text in texts:
            if text in ["cat notes", "cat duplicate", "feline"]:
                vectors.append([1, 0])
            elif text == "negative note":
                vectors.append([-1, 0])
            elif text == "zero":
                vectors.append([0, 0])
            else:
                vectors.append([0, 1])
        return np.array(vectors, dtype=np.float32)


class SentenceTransformerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.chunks_path = self.root / "chunks.csv"
        self.rows = [
            ["B", "cat notes", "lecture.pdf", 2, "Cats"],
            ["A", "cat duplicate", "lecture.pdf", 1, ""],
            ["C", "dog notes", "other.pdf", 3, "Dogs"],
            ["D", "negative note", "other.pdf", 4, ""],
        ]
        self.write_chunks(self.rows)
        self.model = TinyEncoder()
        loader = patch("retrievers.sentence_transformer.load_model", return_value=self.model)
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        cache = patch("retrievers.sentence_transformer.EMBEDDING_CACHE_FOLDER", self.root / "cache")
        cache.start()
        self.addCleanup(cache.stop)

    def write_chunks(self, rows):
        with self.chunks_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["chunk_id", "text", "document", "page", "topic"])
            writer.writerows(rows)

    def build(self):
        return build_retriever("sentence_transformer", self.chunks_path)

    def test_semantic_matches_ties_and_sources(self):
        retriever = self.build()
        matches = retriever.search("feline", top_k=10)
        self.assertEqual([match["chunk_id"] for match in matches], ["A", "B"])
        self.assertEqual(matches[0]["score"], 1.0)
        self.assertIsInstance(matches[0]["score"], float)
        self.assertEqual(matches[1]["text"], "cat notes")
        self.assertEqual(matches[1]["document"], "lecture.pdf")
        self.assertEqual(matches[1]["page"], 2)
        self.assertEqual(matches[1]["topic"], "Cats")
        self.assertEqual(len(retriever.search("feline", top_k=1)), 1)
        matches[1]["text"] = "changed by caller"
        self.assertEqual(retriever.search("feline")[1]["text"], "cat notes")

    def test_consistent_encoding_and_index_reuse(self):
        retriever = self.build()
        retriever.search("feline")
        retriever.search("dog")
        self.loader.assert_called_once_with()
        self.assertEqual(len(self.model.calls), 3)
        passages, settings = self.model.calls[0]
        self.assertEqual(passages, [row[1] for row in self.rows])
        self.assertEqual(settings, self.model.calls[1][1])
        self.assertEqual(settings, self.model.calls[2][1])
        self.assertTrue(settings["normalize_embeddings"])
        self.assertEqual(settings["prompt"], "")
        self.assertEqual(settings["precision"], "float32")

    def test_blank_punctuation_zero_and_invalid_inputs(self):
        retriever = self.build()
        for question in ["", "  ", "?!", "___", "__ __", "_!_", "zero"]:
            with self.subTest(question=question):
                self.assertEqual(retriever.search(question), [])
        for top_k in [0, -1, True, 1.5, "3"]:
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                retriever.search("feline", top_k)
        with self.assertRaises(TypeError):
            retriever.search(None)
        # Unknown strings still reach the model; no keyword-overlap rejection.
        self.assertTrue(retriever.search("never-seen-token"))

    def test_disk_cache_reuses_vectors_without_reencoding_passages(self):
        first = self.build()
        second = self.build()
        self.assertEqual(first.cache_key, second.cache_key)
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(first.search("feline"), second.search("feline"))

    def test_local_model_collision_is_rejected_before_cache_access(self):
        self.build()  # An existing cache must not bypass the model-source check.
        (self.root / MODEL_ID).mkdir(parents=True)
        fake_module = ModuleType("sentence_transformers")
        fake_module.SentenceTransformer = Mock(return_value=self.model)
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with patch.dict(sys.modules, {"sentence_transformers": fake_module}), patch(
                "retrievers.sentence_transformer.load_model", side_effect=load_model
            ), patch("retrievers.sentence_transformer.np.load") as cache:
                with self.assertRaisesRegex(ValueError, "Local model path"):
                    self.build()
                cache.assert_not_called()
            fake_module.SentenceTransformer.assert_not_called()
        finally:
            os.chdir(previous)

    def test_local_directory_created_during_import_cannot_override_snapshot(self):
        snapshot = self.root / "snapshots" / MODEL_REVISION
        snapshot.mkdir(parents=True)
        fake_hub = ModuleType("huggingface_hub")
        fake_hub.snapshot_download = Mock(return_value=str(snapshot))
        fake_encoder = ModuleType("sentence_transformers")
        fake_encoder.SentenceTransformer = Mock(return_value=self.model)
        original_import = builtins.__import__

        def import_with_local_directory(name, *args, **kwargs):
            if name == "sentence_transformers":
                (self.root / MODEL_ID).mkdir(parents=True, exist_ok=True)
            return original_import(name, *args, **kwargs)

        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with patch.dict(sys.modules, {
                "huggingface_hub": fake_hub, "sentence_transformers": fake_encoder,
            }), patch("builtins.__import__", side_effect=import_with_local_directory):
                self.assertIs(load_model(), self.model)
            self.assertTrue((self.root / MODEL_ID).is_dir())
            download_settings = fake_hub.snapshot_download.call_args.kwargs
            self.assertEqual(download_settings["repo_id"], MODEL_ID)
            self.assertEqual(download_settings["revision"], MODEL_REVISION)
            self.assertIs(download_settings["token"], False)
            args, settings = fake_encoder.SentenceTransformer.call_args
            self.assertEqual(args, (str(snapshot.resolve()),))
            self.assertTrue(settings["local_files_only"])
            self.assertFalse(settings["trust_remote_code"])
            self.assertEqual(settings["device"], "cpu")
            self.assertEqual(settings["model_kwargs"], {"dtype": "float32"})
        finally:
            os.chdir(previous)

    def test_cache_from_the_previous_path_guard_is_not_reused(self):
        first = self.build()
        legacy_settings = first.encoding_settings.copy()
        legacy_settings["model_source"] = "pinned_huggingface_revision"
        legacy_key = hashlib.sha256(json.dumps(legacy_settings, sort_keys=True).encode()).hexdigest()
        first.cache_path.unlink()
        wrong_vectors = np.tile(np.array([[0, 1]], dtype=np.float32), (len(self.rows), 1))
        np.save(first.cache_path.parent / f"{legacy_key}.npy", wrong_vectors, allow_pickle=False)
        self.model.calls.clear()

        rebuilt = self.build()
        self.assertNotEqual(rebuilt.cache_key, legacy_key)
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual([m["chunk_id"] for m in rebuilt.search("feline")], ["A", "B"])

    def test_cache_from_the_old_loader_is_not_reused(self):
        first = self.build()
        legacy_settings = first.encoding_settings.copy()
        legacy_settings.pop("model_source", None)
        legacy_key = hashlib.sha256(json.dumps(legacy_settings, sort_keys=True).encode()).hexdigest()
        legacy_path = first.cache_path.parent / f"{legacy_key}.npy"
        if first.cache_path != legacy_path:
            first.cache_path.unlink()
        wrong_vectors = np.tile(np.array([[0, 1]], dtype=np.float32), (len(self.rows), 1))
        np.save(legacy_path, wrong_vectors, allow_pickle=False)
        self.model.calls.clear()

        rebuilt = self.build()
        self.assertEqual(len(self.model.calls), 1)
        self.assertNotEqual(rebuilt.cache_path, legacy_path)
        self.assertEqual([m["chunk_id"] for m in rebuilt.search("feline")], ["A", "B"])

    def test_corpus_changes_and_row_order_invalidate_cache(self):
        first = self.build()
        self.write_chunks(list(reversed(self.rows)))
        second = self.build()
        self.assertNotEqual(first.cache_key, second.cache_key)
        self.assertEqual(first.search("feline"), second.search("feline"))
        self.rows[0][1] = "dog notes"
        self.write_chunks(self.rows)
        third = self.build()
        self.assertNotEqual(first.cache_key, third.cache_key)
        self.assertEqual(len(list((self.root / "cache").glob("*.npy"))), 3)

    def test_revision_settings_and_versions_invalidate_cache(self):
        original = self.build().cache_key
        for target, value in [
            ("MODEL_REVISION", "a" * 40),
            ("MAX_SEQ_LENGTH", 128),
            ("BATCH_SIZE", 16),
        ]:
            with self.subTest(setting=target), patch(f"retrievers.sentence_transformer.{target}", value):
                self.assertNotEqual(original, self.build().cache_key)
        with patch("retrievers.sentence_transformer.dependency_versions", return_value={"torch": "another"}):
            self.assertNotEqual(original, self.build().cache_key)

    def test_invalid_cache_is_reported(self):
        retriever = self.build()
        for invalid in [
            np.ones((1, 2), dtype=np.float32),
            np.full((4, 2), np.nan, dtype=np.float32),
            np.ones((4, 2), dtype=np.float64),
            np.full((4, 2), 10.0, dtype=np.float32),
        ]:
            np.save(retriever.cache_path, invalid, allow_pickle=False)
            with self.subTest(shape=invalid.shape), self.assertRaisesRegex(ValueError, "Invalid passage embedding cache"):
                self.build()
        for contents in [b"", b"broken cache", b"PK\x03\x04not-a-zip"]:
            retriever.cache_path.write_bytes(contents)
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.build()

    def test_invalid_encoder_output_is_not_cached(self):
        with patch.object(self.model, "encode", return_value=np.ones((1, 2), dtype=np.float32)):
            with self.assertRaises(ValueError):
                self.build()
        self.assertFalse((self.root / "cache").exists())

    def test_failed_cache_write_cleans_temporary_file(self):
        with patch("retrievers.sentence_transformer.np.save", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                self.build()
        self.assertEqual(list((self.root / "cache").iterdir()), [])

    def test_concurrent_cache_writers_publish_complete_files(self):
        barrier = Barrier(2)
        encode = self.model.encode

        def encode_together(texts, **kwargs):
            vectors = encode(texts, **kwargs)
            barrier.wait(timeout=5)
            return vectors

        with patch.object(self.model, "encode", side_effect=encode_together):
            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(self.build)
                second = executor.submit(self.build)
                paths = [first.result().cache_path, second.result().cache_path]
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(np.load(paths[0], allow_pickle=False).shape, (4, 2))
        self.assertEqual(list((self.root / "cache").iterdir()), [paths[0]])

    def test_metadata_is_json_and_reports_pinned_model(self):
        retriever = self.build()
        info = retriever.get_metadata()
        self.assertEqual(info["model_id"], "sentence-transformers/all-MiniLM-L6-v2")
        self.assertEqual(info["model_revision"], "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
        self.assertEqual(info["retrieval_parameters"]["vector_size"], 2)
        self.assertEqual(info["retrieval_parameters"]["device"], "cpu")
        self.assertEqual(json.loads(json.dumps(info, allow_nan=False)), info)
        info["dependency_versions"]["torch"] = "edited"
        self.assertNotEqual(retriever.get_metadata()["dependency_versions"]["torch"], "edited")

    def test_invalid_csv_fails_before_model_loading(self):
        for contents in [
            "chunk_id,text,document,page\n",
            "chunk_id,text,document,page,\nA,cat,lecture.pdf,1,value\n",
            "chunk_id,text,document,page,   \nA,cat,lecture.pdf,1,value\n",
            "chunk_id,text,document,page,text\nA,cat,lecture.pdf,1,dog\n",
            "chunk_id,text,document,page\nA,cat,lecture.pdf,1,extra\n",
            "chunk_id,text,document,page,topic\nA,cat,lecture.pdf,1\n",
            'chunk_id,text,document,page\nA,"cat"oops,lecture.pdf,1\n',
            "chunk_id,text,document,page\nA,cat,lecture.pdf,0\n",
            "chunk_id,text,document,page\nA,,lecture.pdf,1\n",
            "chunk_id,text,document,page\nA,cat,,1\n",
            "chunk_id,text,document,page\nA,cat,lecture.pdf,1\nA,dog,lecture.pdf,2\n",
        ]:
            self.chunks_path.write_text(contents)
            with self.subTest(csv=contents), self.assertRaises(ValueError):
                self.build()
        self.loader.assert_not_called()

    def test_model_errors_are_not_hidden(self):
        self.loader.side_effect = OSError("model unavailable")
        with self.assertRaisesRegex(OSError, "model unavailable"):
            self.build()

    def test_old_csv_and_default_path_from_another_directory(self):
        self.chunks_path.write_text("chunk_id,text,document,page\nA,cat notes,lecture.pdf,1\n")
        self.assertEqual(self.build().search("feline")[0]["chunk_id"], "A")
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            retriever = build_retriever("sentence_transformer")
            self.assertEqual(len(retriever.chunks), 91)
        finally:
            os.chdir(previous)

    def test_import_does_not_load_torch_or_download_models(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_FOLDER)
        code = (
            "import sys; from retrievers import sentence_transformer; "
            "assert 'sentence_transformers' not in sys.modules; "
            "assert 'torch' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=self.root,
            env=environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
