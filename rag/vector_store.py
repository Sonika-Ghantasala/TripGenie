"""Persistent vector store module for TripGenie RAG using ChromaDB.

Manages collection creation, persistence to disk, and loading of pre-built
vector indexes.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

DEFAULT_COLLECTION_NAME = "tripgenie_travel_kb"
DEFAULT_PERSIST_DIRECTORY = "chroma_db"


def create_vector_store(
    documents: List[Document],
    embeddings: Embeddings,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    rebuild: bool = True,
) -> Chroma:
    """Build and persist a Chroma vector store from a list of documents.

    Args:
        documents: List of chunked Document objects.
        embeddings: Embeddings model instance.
        persist_directory: Directory where ChromaDB files will be stored.
        collection_name: Name of the Chroma collection.
        rebuild: If True, purges any existing collection in persist_directory.

    Returns:
        Chroma vector store instance.
    """
    persist_path = Path(persist_directory)

    if rebuild and persist_path.exists():
        shutil.rmtree(persist_path, ignore_errors=True)

    persist_path.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_path.resolve()),
        collection_metadata={"hnsw:space": "cosine"},
    )
    return vector_store


def load_vector_store(
    embeddings: Embeddings,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Load an existing persistent Chroma vector store from disk.

    Args:
        embeddings: Embeddings model instance.
        persist_directory: Path to existing Chroma database directory.
        collection_name: Name of the Chroma collection.

    Returns:
        Chroma vector store instance.

    Raises:
        FileNotFoundError: If persist_directory does not exist.
    """
    persist_path = Path(persist_directory)
    if not persist_path.exists():
        raise FileNotFoundError(
            f"Vector store directory '{persist_directory}' does not exist. "
            "Please run 'python build_vector_store.py' first to build the index."
        )

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_path.resolve()),
    )
    return vector_store
