"""Search lecture passages using the average of pretrained word vectors."""

import csv
import hashlib
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np

from ._metadata import dependency_versions


MODEL_NAME = "glove-wiki-gigaword-50"
TOKEN_PATTERN = r"\b\w+\b"
MODEL_URL = (
    "https://github.com/piskvorky/gensim-data/releases/download/"
    "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
)
MODEL_MD5 = "c289bc5d7f2f02c6dc9f2f9b67641813"
PROJECT_FOLDER = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_FOLDER / "model_cache" / "glove-wiki-gigaword-50.gz"


def load_word_vectors():
    """Download the fixed GloVe file once and load it from the ignored cache."""
    from gensim.models import KeyedVectors

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        with NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".download", delete=False) as file:
            download_path = Path(file.name)
        try:
            urlretrieve(MODEL_URL, download_path)
            if hashlib.md5(download_path.read_bytes()).hexdigest() != MODEL_MD5:
                raise ValueError("The downloaded GloVe file failed its checksum check.")
            download_path.replace(MODEL_PATH)
        finally:
            download_path.unlink(missing_ok=True)

    if hashlib.md5(MODEL_PATH.read_bytes()).hexdigest() != MODEL_MD5:
        raise ValueError("The cached GloVe file is damaged. Delete it and build again.")
    return KeyedVectors.load_word2vec_format(str(MODEL_PATH), binary=False)


class WordEmbeddingRetriever:
    def __init__(self, chunks_path=None):
        if chunks_path is None:
            chunks_path = PROJECT_FOLDER / "data" / "chunks.csv"

        with Path(chunks_path).open(encoding="utf-8-sig", newline="") as file:
            try:
                reader = csv.DictReader(file, strict=True)
                fields = reader.fieldnames or []
                required_fields = {"chunk_id", "text", "document", "page"}
                if not required_fields.issubset(fields):
                    raise ValueError("Chunks CSV needs chunk_id, text, document and page columns.")
                if len(fields) != len(set(fields)):
                    raise ValueError("Chunks CSV must not have duplicate column names.")
                if any(not field.strip() for field in fields):
                    raise ValueError("Chunks CSV needs nonempty column names.")

                self.chunks = []
                for chunk in reader:
                    # Missing cells become None; explicitly blank cells stay "".
                    if None in chunk or None in chunk.values():
                        raise ValueError("Each chunks CSV row must match the header's cell count.")
                    self.chunks.append(chunk)
            except csv.Error as error:
                raise ValueError(f"Invalid chunks CSV: {error}") from error

        if not self.chunks:
            raise ValueError("The chunks CSV has no passages.")

        seen_ids = set()
        for chunk in self.chunks:
            chunk_id = chunk["chunk_id"]
            if not chunk_id or not chunk_id.strip() or chunk_id in seen_ids:
                raise ValueError("Each passage needs a nonempty, unique chunk_id.")
            seen_ids.add(chunk_id)
            if not chunk["text"] or not chunk["text"].strip():
                raise ValueError(f"Passage {chunk_id} has no text.")
            if not chunk["document"] or not chunk["document"].strip():
                raise ValueError(f"Passage {chunk_id} has no source document.")
            try:
                chunk["page"] = int(chunk["page"])
            except (ValueError, TypeError):
                raise ValueError(f"Passage {chunk_id} needs an integer page number.") from None
            if chunk["page"] < 1:
                raise ValueError(f"Passage {chunk_id} needs a positive page number.")

        self.word_vectors = load_word_vectors()
        self.model_id = MODEL_NAME
        self.model_revision = f"md5:{MODEL_MD5}"
        self.prepared_passages = []
        for chunk in self.chunks:
            vector = self.get_vector(chunk["text"])
            self.prepared_passages.append((chunk, vector))

    def get_vector(self, text):
        """Average known word vectors, then normalize the result for cosine."""
        words = re.findall(TOKEN_PATTERN, text.lower())
        vector = np.zeros(self.word_vectors.vector_size)
        count = 0
        for word in words:
            if word in self.word_vectors:
                vector += self.word_vectors[word]
                count += 1

        if count > 0:
            vector = vector / count

        # Unknown words and cancelling vectors can leave an all-zero vector.
        length = np.linalg.norm(vector)
        if length > 0:
            vector = vector / length
        return vector

    def get_metadata(self):
        """Describe the loaded resource and the mean-vector search settings."""
        return {
            "method": "word_embeddings",
            "retrieval_parameters": {
                "token_pattern": TOKEN_PATTERN,
                "lowercase": True,
                "stop_words": None,
                "stemming": False,
                "word_counts": "token_occurrences",
                "pooling": "mean_in_vocabulary",
                "normalization": "l2_after_mean",
                "word_vector_normalization": None,
                "oov_policy": "skip_unknown_words",
                "zero_information_policy": "no_matches",
                "vector_size": int(self.word_vectors.vector_size),
                "score": "cosine",
                "score_min_exclusive": 0.0,
                "tie_break": "chunk_id_ascending",
            },
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "dependency_versions": dependency_versions(("gensim", "numpy", "scipy", "smart-open")),
        }

    def search(self, question, top_k=3):
        if not isinstance(question, str):
            raise TypeError("question must be a string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        question_vector = self.get_vector(question)
        if not np.any(question_vector):
            return []

        matches = []
        for chunk, vector in self.prepared_passages:
            # The dot product of two unit vectors is their cosine similarity.
            score = float(np.dot(question_vector, vector))
            if score > 0:
                match = chunk.copy()
                match["score"] = score
                matches.append(match)

        matches.sort(key=lambda match: match["chunk_id"])
        matches.sort(key=lambda match: match["score"], reverse=True)
        return matches[:top_k]
