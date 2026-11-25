"""TripGenie RAG (Retrieval-Augmented Generation) package.

Exposes core modules for document ingestion, text splitting, embedding generation,
persistent vector storage, and semantic retrieval with metadata filtering.
"""

from .document_loader import load_all_destinations, load_destination_file
from .embeddings import DEFAULT_MODEL_NAME, get_embedding_model
from .retriever import RetrievalResult, TripGenieRetriever, build_chroma_filter
from .text_splitter import get_text_splitter, split_documents
from .vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    create_vector_store,
    load_vector_store,
)

__all__ = [
    "load_destination_file",
    "load_all_destinations",
    "get_text_splitter",
    "split_documents",
    "get_embedding_model",
    "DEFAULT_MODEL_NAME",
    "create_vector_store",
    "load_vector_store",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_PERSIST_DIRECTORY",
    "TripGenieRetriever",
    "RetrievalResult",
    "build_chroma_filter",
]
