"""The retrieval interface used by the app and evaluation scripts."""


METHOD_NAMES = ("keyword", "tfidf", "word_embeddings", "sentence_transformer")


def available_methods():
    """List working methods only, so the UI does not offer unfinished ones."""
    return ["tfidf"]


def build_retriever(method="tfidf", chunks_path=None):
    """Build an index once, then reuse its search method for questions."""
    if method not in METHOD_NAMES:
        raise ValueError(f"Unknown retrieval method: {method!r}.")
    if method not in available_methods():
        raise NotImplementedError(f"The {method!r} retriever is not implemented yet.")

    # Import here so importing this interface does not load model libraries.
    from retrievers.tfidf import TfidfRetriever

    return TfidfRetriever(chunks_path)
