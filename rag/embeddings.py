"""Local embeddings module for TripGenie RAG.

Utilizes Hugging Face sentence-transformers/all-MiniLM-L6-v2 for fast,
high-quality 384-dimensional dense vector embeddings generated entirely locally.
"""

from __future__ import annotations

import os
from typing import Optional
from langchain_huggingface import HuggingFaceEmbeddings

# Suppress symlink warning on Windows if not in developer mode
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Use local cached model weights without querying HuggingFace Hub network on each run
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Global singleton cache for embedding model
_EMBEDDING_INSTANCE: Optional[HuggingFaceEmbeddings] = None

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "cpu",
    normalize_embeddings: bool = True,
) -> HuggingFaceEmbeddings:
    """Return a cached instance of the local HuggingFace embeddings model.

    Args:
        model_name: Hugging Face model identifier (default: all-MiniLM-L6-v2).
        device: Execution device ('cpu' or 'cuda').
        normalize_embeddings: Whether to normalize vectors for cosine similarity.

    Returns:
        HuggingFaceEmbeddings instance.
    """
    global _EMBEDDING_INSTANCE

    if _EMBEDDING_INSTANCE is None:
        model_kwargs = {"device": device}
        encode_kwargs = {"normalize_embeddings": normalize_embeddings}
        _EMBEDDING_INSTANCE = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )

    return _EMBEDDING_INSTANCE
