"""Adapt the existing TF-IDF code to the shared retrieval interface."""

import csv
from copy import deepcopy
from pathlib import Path

from tfidf_retrieval import build_index, search as search_chunks
from ._metadata import dependency_versions


class TfidfRetriever:
    def __init__(self, chunks_path=None):
        if chunks_path is None:
            chunks_path = Path(__file__).resolve().parents[1] / "data" / "chunks.csv"

        with Path(chunks_path).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required_fields = {"chunk_id", "text", "document", "page"}
            if not required_fields.issubset(reader.fieldnames or []):
                raise ValueError("Chunks CSV needs chunk_id, text, document and page columns.")
            self.chunks = list(reader)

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

        # Reuse the original settings and ranking instead of changing the baseline.
        self.vectorizer, self.chunk_vectors = build_index(self.chunks)

    def get_metadata(self):
        """Read settings from the fitted vectorizer, not a separate default list."""
        settings = deepcopy(self.vectorizer.get_params())
        parameters = {}
        for name in (
            "analyzer", "encoding", "decode_error", "strip_accents", "lowercase",
            "stop_words", "token_pattern", "max_df", "min_df", "max_features",
            "binary", "norm", "use_idf", "smooth_idf", "sublinear_tf",
        ):
            parameters[name] = settings[name]
        parameters["ngram_range"] = list(settings["ngram_range"])
        parameters["dtype"] = settings["dtype"].__name__
        parameters["vocabulary_size"] = len(self.vectorizer.vocabulary_)
        parameters["score"] = "cosine"
        parameters["score_min_exclusive"] = 0.0
        parameters["tie_break"] = "chunk_id_ascending"
        parameters["zero_information_policy"] = "no_matches"
        return {
            "method": "tfidf",
            "retrieval_parameters": parameters,
            "model_id": None,
            "model_revision": None,
            "dependency_versions": dependency_versions(("scikit-learn", "numpy", "scipy")),
        }

    def search(self, question, top_k=3):
        """Return matching passages and their sources, sorted by similarity."""
        if not isinstance(question, str):
            raise TypeError("question must be a string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        return search_chunks(
            question, self.chunks, self.vectorizer, self.chunk_vectors, top_k
        )
