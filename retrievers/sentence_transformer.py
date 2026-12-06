"""Search lecture passages using whole-text transformer embeddings."""

import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from ._metadata import dependency_versions


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_SEQ_LENGTH = 256
BATCH_SIZE = 32
PROJECT_FOLDER = Path(__file__).resolve().parents[1]
MODEL_CACHE_FOLDER = PROJECT_FOLDER / "model_cache" / "sentence_transformer"
EMBEDDING_CACHE_FOLDER = PROJECT_FOLDER / "model_cache" / "sentence_embeddings"
DEPENDENCIES = (
    "sentence-transformers", "torch", "transformers", "tokenizers",
    "huggingface-hub", "numpy",
)


def load_model():
    """Load the pinned model on CPU only when a retriever is built."""
    if Path(MODEL_ID).exists():
        raise ValueError(
            f"Local model path {MODEL_ID!r} would override the pinned Hugging Face model. "
            "Rename that local path before building the retriever."
        )
    from huggingface_hub import snapshot_download

    # Resolve the Hub identity first; never let the model loader interpret it
    # as a relative directory in the current working directory.
    snapshot = snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION,
        cache_dir=str(MODEL_CACHE_FOLDER), token=False,
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
    )
    snapshot_path = str(Path(snapshot).resolve())
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        snapshot_path, device="cpu", local_files_only=True,
        cache_folder=str(MODEL_CACHE_FOLDER), trust_remote_code=False,
        token=False, model_kwargs={"dtype": "float32"},
    )


class SentenceTransformerRetriever:
    def __init__(self, chunks_path=None):
        if chunks_path is None:
            chunks_path = PROJECT_FOLDER / "data" / "chunks.csv"

        # Hash and parse the same bytes, even if the source file changes later.
        corpus_bytes = Path(chunks_path).read_bytes()
        self.corpus_sha256 = hashlib.sha256(corpus_bytes).hexdigest()
        try:
            stream = io.StringIO(corpus_bytes.decode("utf-8-sig"), newline="")
        except UnicodeDecodeError as error:
            raise ValueError("Chunks CSV must use UTF-8 encoding.") from error
        try:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames or []
            if not {"chunk_id", "text", "document", "page"}.issubset(fields):
                raise ValueError("Chunks CSV needs chunk_id, text, document and page columns.")
            if len(fields) != len(set(fields)):
                raise ValueError("Chunks CSV must not have duplicate column names.")
            if any(not field.strip() for field in fields):
                raise ValueError("Chunks CSV needs nonempty column names.")
            self.chunks = []
            for chunk in reader:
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

        self.model = load_model()
        self.model.max_seq_length = MAX_SEQ_LENGTH
        self.model_id = MODEL_ID
        self.model_revision = MODEL_REVISION
        self.vector_size = int(self.model.get_embedding_dimension())
        self.batch_size = BATCH_SIZE
        self.versions = dependency_versions(DEPENDENCIES)
        self.encoding_settings = {
            "model_source": "absolute_huggingface_snapshot_v2",
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "max_seq_length": self.model.max_seq_length,
            "batch_size": self.batch_size,
            "vector_size": self.vector_size,
            "device": "cpu",
            "model_dtype": "float32",
            "precision": "float32",
            "normalize_embeddings": True,
            "prompt": "",
            "dependency_versions": self.versions,
            "corpus_sha256": self.corpus_sha256,
        }
        cache_text = json.dumps(self.encoding_settings, sort_keys=True)
        self.cache_key = hashlib.sha256(cache_text.encode("utf-8")).hexdigest()
        self.cache_path = EMBEDDING_CACHE_FOLDER / f"{self.cache_key}.npy"

        if self.cache_path.exists():
            try:
                with self.cache_path.open("rb") as file:
                    vectors = np.load(file, allow_pickle=False)
                    self.check_vectors(vectors, len(self.chunks))
            except (ValueError, OSError, EOFError, BadZipFile) as error:
                raise ValueError(
                    f"Invalid passage embedding cache at {self.cache_path}. Delete it and build again."
                ) from error
        else:
            texts = []
            for chunk in self.chunks:
                texts.append(chunk["text"])
            vectors = self.encode_texts(texts)
            self.save_vectors(vectors)

        self.prepared_passages = []
        for chunk, vector in zip(self.chunks, vectors):
            self.prepared_passages.append((chunk, vector))

    def check_vectors(self, vectors, n_rows):
        if not isinstance(vectors, np.ndarray) or vectors.shape != (n_rows, self.vector_size):
            raise ValueError("Sentence embeddings have the wrong shape.")
        if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError("Sentence embeddings must contain finite float32 values.")
        lengths = np.linalg.norm(vectors, axis=1)
        if not np.all(np.isclose(lengths, 1.0, atol=0.0001) | (lengths == 0)):
            raise ValueError("Sentence embeddings must be normalized or zero.")

    def encode_texts(self, texts):
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, precision="float32", prompt="",
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        self.check_vectors(vectors, len(texts))
        return vectors

    def save_vectors(self, vectors):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache_path.parent, suffix=".npy", delete=False) as file:
            temporary_path = Path(file.name)
        try:
            with temporary_path.open("wb") as file:
                np.save(file, vectors, allow_pickle=False)
            temporary_path.replace(self.cache_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def search(self, question, top_k=3):
        if not isinstance(question, str):
            raise TypeError("question must be a string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not any(character.isalnum() for character in question):
            return []
        question_vector = self.encode_texts([question])[0]
        if not np.any(question_vector):
            return []

        matches = []
        for chunk, vector in self.prepared_passages:
            score = float(np.dot(question_vector, vector))
            if score > 0:
                match = chunk.copy()
                match["score"] = score
                matches.append(match)
        matches.sort(key=lambda match: match["chunk_id"])
        matches.sort(key=lambda match: match["score"], reverse=True)
        return matches[:top_k]

    def get_metadata(self):
        return {
            "method": "sentence_transformer",
            "retrieval_parameters": {
                "model_source": "absolute_huggingface_snapshot_v2",
                "text_preprocessing": "pinned_model_tokenizer",
                "max_seq_length": self.encoding_settings["max_seq_length"],
                "batch_size": self.batch_size,
                "vector_size": self.vector_size,
                "device": "cpu",
                "model_dtype": "float32",
                "precision": "float32",
                "prompt": "",
                "normalize_embeddings": True,
                "score": "cosine",
                "score_min_exclusive": 0.0,
                "tie_break": "chunk_id_ascending",
                "zero_information_policy": "no_letters_or_numbers_or_zero_vector_returns_no_matches",
                "passage_cache_key": self.cache_key,
            },
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "dependency_versions": self.versions.copy(),
        }
