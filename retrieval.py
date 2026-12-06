"""The retrieval interface used by the app and evaluation scripts."""


METHOD_NAMES = ("keyword", "tfidf", "word_embeddings", "sentence_transformer")


def available_methods():
    """List working methods only, so the UI does not offer unfinished ones."""
    return ["keyword", "tfidf", "word_embeddings", "sentence_transformer"]


def build_retriever(method="tfidf", chunks_path=None):
    """Build an index once, then reuse its search method for questions."""
    if method not in METHOD_NAMES:
        raise ValueError(f"Unknown retrieval method: {method!r}.")
    if method not in available_methods():
        raise NotImplementedError(f"The {method!r} retriever is not implemented yet.")

    if method == "keyword":
        from retrievers.keyword import KeywordRetriever

        return KeywordRetriever(chunks_path)

    if method == "word_embeddings":
        from retrievers.word_embeddings import WordEmbeddingRetriever

        return WordEmbeddingRetriever(chunks_path)

    if method == "sentence_transformer":
        from retrievers.sentence_transformer import SentenceTransformerRetriever

        return SentenceTransformerRetriever(chunks_path)

    # Import here so keyword search does not need the TF-IDF libraries.
    from retrievers.tfidf import TfidfRetriever

    return TfidfRetriever(chunks_path)
