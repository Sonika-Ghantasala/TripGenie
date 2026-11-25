"""TripGenie LLM Integration Package.

Provides local Ollama LLM integration (Qwen2.5 3B) connected to the
existing ChromaDB TripGenie travel knowledge base retriever.
"""

from .ollama_client import (
    DEFAULT_OLLAMA_MODEL,
    OllamaModelNotFoundError,
    OllamaServiceError,
    check_ollama_health,
    get_ollama_llm,
)
from .prompts import get_tripgenie_prompt
from .rag_chain import (
    TripGenieRAGChain,
    TripGenieResponse,
    format_documents_for_context,
    get_tripgenie_chain,
)

__all__ = [
    "DEFAULT_OLLAMA_MODEL",
    "OllamaServiceError",
    "OllamaModelNotFoundError",
    "check_ollama_health",
    "get_ollama_llm",
    "get_tripgenie_prompt",
    "TripGenieResponse",
    "TripGenieRAGChain",
    "format_documents_for_context",
    "get_tripgenie_chain",
]
