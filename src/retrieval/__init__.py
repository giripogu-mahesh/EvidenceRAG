"""Keep keyword search independent of the optional vector database."""
__all__ = ["HybridRetriever", "RetrievalConfig", "load_retriever"]


def __getattr__(name):
    if name in __all__:
        from src.retrieval import retriever
        return getattr(retriever, name)
    raise AttributeError(name)
