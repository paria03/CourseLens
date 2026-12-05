"""Use tiny word vectors to check the method without downloading a model."""

import csv
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from gensim.models import KeyedVectors
import numpy as np

from retrieval import build_retriever
from retrievers.word_embeddings import load_word_vectors


PROJECT_FOLDER = Path(__file__).resolve().parents[1]


class WordEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.chunks_path = Path(self.folder.name) / "chunks.csv"
        self.write_chunks([
            ["B", "Cat cat", "lecture.pdf", "2", "Pets"],
            ["A", "cat", "lecture.pdf", "1", ""],
            ["C", "dog", "other.pdf", "3", "Pets"],
            ["D", "neverknown", "other.pdf", "4", "cat"],
            ["E", "opposite", "other.pdf", "5", ""],
            ["F", "zero", "other.pdf", "6", ""],
        ])
        vectors = KeyedVectors(vector_size=2)
        vectors.add_vectors(
            ["cat", "kitten", "dog", "opposite", "zero"],
            np.array([[1, 0], [0.8, 0.2], [0, 1], [-1, 0], [0, 0]], dtype=np.float32),
        )
        self.loader = patch(
            "retrievers.word_embeddings.load_word_vectors", return_value=vectors
        ).start()
        self.addCleanup(patch.stopall)

    def write_chunks(self, rows):
        with self.chunks_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["chunk_id", "text", "document", "page", "topic"])
            writer.writerows(rows)

    def test_mean_pooling_and_normalization(self):
        retriever = build_retriever("word_embeddings", self.chunks_path)
        vector = retriever.get_vector("CAT, cat dog unknown!")
        np.testing.assert_allclose(vector, np.array([2, 1]) / np.sqrt(5))
        self.assertAlmostEqual(np.linalg.norm(vector), 1.0)

    def test_semantic_match_without_shared_words_and_ties(self):
        retriever = build_retriever("word_embeddings", self.chunks_path)
        matches = retriever.search("kitten", top_k=10)
        self.assertEqual([match["chunk_id"] for match in matches], ["A", "B", "C"])
        self.assertAlmostEqual(matches[0]["score"], 0.8 / np.sqrt(0.68), places=6)
        self.assertIsInstance(matches[0]["score"], float)
        self.assertEqual(len(retriever.search("kitten", top_k=1)), 1)

    def test_sources_optional_metadata_and_result_copies(self):
        retriever = build_retriever("word_embeddings", self.chunks_path)
        match = retriever.search("cat")[1]
        self.assertEqual(match["chunk_id"], "B")
        self.assertEqual(match["text"], "Cat cat")
        self.assertEqual(match["document"], "lecture.pdf")
        self.assertEqual(match["page"], 2)
        self.assertEqual(match["topic"], "Pets")
        match["text"] = "changed by caller"
        self.assertEqual(retriever.search("cat")[1]["text"], "Cat cat")

    def test_blank_unknown_zero_and_cancelling_queries(self):
        retriever = build_retriever("word_embeddings", self.chunks_path)
        for question in ["", "  ", "?!", "neverknown", "zero", "cat opposite"]:
            with self.subTest(question=question):
                self.assertEqual(retriever.search(question), [])

    def test_model_and_passage_vectors_are_reused(self):
        retriever = build_retriever("word_embeddings", self.chunks_path)
        self.loader.assert_called_once_with()
        with patch.object(retriever, "get_vector", wraps=retriever.get_vector) as get_vector:
            retriever.search("cat")
            retriever.search("dog")
            self.assertEqual(get_vector.call_count, 2)
        self.loader.assert_called_once_with()

    def test_invalid_inputs(self):
        retriever = build_retriever("word_embeddings", self.chunks_path)
        for top_k in [0, -1, 1.5, True, "3"]:
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                retriever.search("cat", top_k)
        with self.assertRaises(TypeError):
            retriever.search(None)

    def test_invalid_corpus_is_rejected_before_loading_model(self):
        for rows in [
            [],
            [["A", "cat", "lecture.pdf", "1", ""], ["A", "cat", "lecture.pdf", "2", ""]],
            [["A", "", "lecture.pdf", "1", ""]],
            [["A", "cat", "", "1", ""]],
            [["A", "cat", "lecture.pdf", "zero", ""]],
            [["A", "cat", "lecture.pdf", "0", ""]],
        ]:
            self.write_chunks(rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                build_retriever("word_embeddings", self.chunks_path)
        self.chunks_path.write_text("chunk_id,text\nA,cat\n")
        with self.assertRaises(ValueError):
            build_retriever("word_embeddings", self.chunks_path)
        self.loader.assert_not_called()

    def test_malformed_csv_is_rejected_before_loading_model(self):
        bad_csvs = [
            "chunk_id,text,document,page,text\nA,first,lecture.pdf,1,second\n",
            "chunk_id,text,document,page,topic,topic\nA,text,lecture.pdf,1,one,two\n",
            "chunk_id,text,document,page\nA,cat,lecture.pdf,1,extra\n",
            "chunk_id,text,document,page,topic\nA,cat,lecture.pdf,1\n",
            'chunk_id,text,document,page\nA,"cat,lecture.pdf,1\n',
            'chunk_id,text,document,page\nA,"cat"oops,lecture.pdf,1\n',
        ]
        for bad_csv in bad_csvs:
            self.chunks_path.write_text(bad_csv)
            with self.subTest(csv=bad_csv), self.assertRaises(ValueError):
                build_retriever("word_embeddings", self.chunks_path)
        self.loader.assert_not_called()

    def test_blank_column_names_fail_before_loading_model(self):
        for name in ["", "   ", "\t"]:
            self.chunks_path.write_text(
                f"chunk_id,text,document,page,{name}\nA,cat,lecture.pdf,1,value\n"
            )
            with self.subTest(header=name), self.assertRaisesRegex(ValueError, "nonempty column names"):
                build_retriever("word_embeddings", self.chunks_path)
        self.loader.assert_not_called()

    def test_blank_metadata_and_quoted_multiline_text_are_valid(self):
        text = 'cat, "dog"\nkitten'
        self.write_chunks([["A", text, "lecture.pdf", "1", ""]])
        retriever = build_retriever("word_embeddings", self.chunks_path)
        match = retriever.search("cat")[0]
        self.assertEqual(match["topic"], "")
        self.assertEqual(match["text"], text)

    def test_old_csv_and_default_path_from_another_directory(self):
        self.chunks_path.write_text("chunk_id,text,document,page\nA,cat,lecture.pdf,1\n")
        retriever = build_retriever("word_embeddings", str(self.chunks_path))
        self.assertEqual(retriever.search("kitten")[0]["chunk_id"], "A")
        previous_folder = Path.cwd()
        try:
            os.chdir(self.folder.name)
            retriever = build_retriever("word_embeddings")
            self.assertEqual(len(retriever.chunks), 91)
        finally:
            os.chdir(previous_folder)

    def test_import_does_not_load_or_download_the_model(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_FOLDER)
        code = (
            "import sys; from retrievers import word_embeddings; "
            "assert 'gensim' not in sys.modules; "
            "assert word_embeddings.MODEL_NAME == 'glove-wiki-gigaword-50'"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=self.folder.name,
            env=environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.model_path = Path(self.folder.name) / "models" / "tiny.gz"
        self.payload = gzip.compress(b"2 2\ncat 1 0\ndog 0 1\n")
        patch("retrievers.word_embeddings.MODEL_PATH", self.model_path).start()
        patch(
            "retrievers.word_embeddings.MODEL_MD5",
            hashlib.md5(self.payload).hexdigest(),
        ).start()
        self.addCleanup(patch.stopall)

    def download_fixture(self, url, path):
        path.write_bytes(self.payload)

    def test_download_then_reuse_verified_cache(self):
        with patch("retrievers.word_embeddings.urlretrieve", side_effect=self.download_fixture) as download:
            vectors = load_word_vectors()
            self.assertEqual(vectors.vector_size, 2)
            np.testing.assert_array_equal(vectors["cat"], [1, 0])
            load_word_vectors()
            self.assertEqual(download.call_count, 1)

    def test_corrupt_download_is_not_kept_as_cache(self):
        with patch("retrievers.word_embeddings.MODEL_MD5", "wrong"):
            with patch("retrievers.word_embeddings.urlretrieve", side_effect=self.download_fixture):
                with self.assertRaises(ValueError):
                    load_word_vectors()
        self.assertFalse(self.model_path.exists())
        self.assertEqual(list(self.model_path.parent.glob("*.download")), [])

    def test_concurrent_downloads_use_separate_temporary_files(self):
        barrier = Barrier(2)
        download_paths = []

        def download_fixture(url, path):
            download_paths.append(path)
            path.write_bytes(self.payload)
            # Both workers finish writing before either publishes its file.
            barrier.wait(timeout=5)

        with patch("retrievers.word_embeddings.urlretrieve", side_effect=download_fixture):
            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(load_word_vectors)
                second = executor.submit(load_word_vectors)
                self.assertEqual(first.result().vector_size, 2)
                self.assertEqual(second.result().vector_size, 2)

        self.assertEqual(len(set(download_paths)), 2)
        self.assertEqual(self.model_path.read_bytes(), self.payload)
        self.assertEqual(list(self.model_path.parent.glob("*.download")), [])

    def test_corrupt_cache_fails_without_silent_replacement(self):
        self.model_path.parent.mkdir()
        self.model_path.write_bytes(b"damaged file")
        with patch("retrievers.word_embeddings.urlretrieve") as download:
            with self.assertRaises(ValueError):
                load_word_vectors()
            download.assert_not_called()

    def test_download_error_is_not_hidden(self):
        with patch("retrievers.word_embeddings.urlretrieve", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                load_word_vectors()
        self.assertFalse(self.model_path.exists())
        self.assertEqual(list(self.model_path.parent.glob("*.download")), [])


if __name__ == "__main__":
    unittest.main()
