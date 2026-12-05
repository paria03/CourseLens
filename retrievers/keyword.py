"""Find lecture passages by counting shared words."""

import csv
from pathlib import Path
import re


def get_words(text):
    """Lowercase words and keep each word only once."""
    return set(re.findall(r"\b\w+\b", text.lower()))


class KeywordRetriever:
    def __init__(self, chunks_path=None):
        if chunks_path is None:
            chunks_path = Path(__file__).resolve().parents[1] / "data" / "chunks.csv"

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
        self.prepared_passages = []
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

            # Keep each passage with its words so they cannot get out of order.
            words = get_words(chunk["text"])
            self.prepared_passages.append((chunk, words))

    def search(self, question, top_k=3):
        if not isinstance(question, str):
            raise TypeError("question must be a string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        question_words = get_words(question)
        matches = []
        for chunk, words in self.prepared_passages:
            shared_words = question_words.intersection(words)
            score = len(shared_words)
            if score > 0:
                match = chunk.copy()
                match["score"] = float(score)
                matches.append(match)

        # Sort by ID first so equal scores always have the same order.
        matches.sort(key=lambda match: match["chunk_id"])
        matches.sort(key=lambda match: match["score"], reverse=True)
        return matches[:top_k]
