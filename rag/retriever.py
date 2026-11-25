"""Retriever module for TripGenie RAG.

Provides semantic similarity search against the ChromaDB travel knowledge base
with support for destination, category, and budget metadata filtering.
Returns structured results containing document text, full metadata, and
similarity scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from langchain_chroma import Chroma


@dataclass
class RetrievalResult:
    """Represents a single retrieved document chunk with its metadata and score."""

    text: str
    metadata: Dict[str, Any]
    score: float  # Cosine similarity score (higher = more relevant, typically 0.0 to 1.0)
    distance: float  # Raw Chroma vector distance

    @property
    def attraction_name(self) -> Optional[str]:
        return self.metadata.get("attraction_name") or self.metadata.get("name")

    @property
    def destination(self) -> Optional[str]:
        return self.metadata.get("destination")

    @property
    def category(self) -> Optional[str]:
        return self.metadata.get("category")

    @property
    def doc_type(self) -> Optional[str]:
        return self.metadata.get("doc_type")

    @property
    def area_or_location(self) -> Optional[str]:
        return self.metadata.get("area_or_location")

    @property
    def entry_fee_inr(self) -> Optional[float]:
        fee = self.metadata.get("entry_fee_inr")
        return fee if fee is not None and fee >= 0 else None

    @property
    def opening_hours(self) -> Optional[str]:
        return self.metadata.get("opening_hours")

    @property
    def source_url(self) -> Optional[str]:
        return self.metadata.get("source_url")


def build_chroma_filter(
    destination: Optional[str] = None,
    category: Optional[str] = None,
    budget_category: Optional[str] = None,
    doc_type: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build a ChromaDB-compliant metadata filter dictionary."""
    conditions: List[Dict[str, Any]] = []

    if destination:
        conditions.append({"destination": {"$eq": destination.strip()}})
    if category:
        conditions.append({"category": {"$eq": category.strip().lower()}})
    if budget_category:
        conditions.append({"budget_category": {"$eq": budget_category.strip().lower()}})
    if doc_type:
        conditions.append({"doc_type": {"$eq": doc_type.strip()}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class TripGenieRetriever:
    """Semantic search retriever over the TripGenie Chroma vector database."""

    def __init__(self, vector_store: Chroma):
        """Initialize the retriever with an active Chroma vector store."""
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        destination: Optional[str] = None,
        category: Optional[str] = None,
        budget_category: Optional[str] = None,
        doc_type: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """Perform semantic search with optional metadata filtering.

        Args:
            query: Natural language travel question or search phrase.
            top_k: Number of top matching documents to retrieve.
            destination: Optional filter (e.g., 'Goa', 'Ooty', 'Jaipur').
            category: Optional filter (e.g., 'historical', 'nature', 'beach').
            budget_category: Optional filter ('free', 'budget', 'moderate', 'luxury').
            doc_type: Optional filter ('attraction' or 'destination_guide').

        Returns:
            List of RetrievalResult objects ordered by relevance score descending.
        """
        chroma_filter = build_chroma_filter(
            destination=destination,
            category=category,
            budget_category=budget_category,
            doc_type=doc_type,
        )

        # Chroma's similarity_search_with_score returns (Document, distance)
        # For normalized embeddings with cosine distance, distance = 1 - cosine_similarity.
        # Thus, similarity_score = 1.0 - distance (or max(0.0, 1.0 - distance/2)).
        raw_results = self.vector_store.similarity_search_with_score(
            query=query,
            k=top_k,
            filter=chroma_filter,
        )

        results: List[RetrievalResult] = []
        for doc, distance in raw_results:
            # Calculate an intuitive cosine similarity score between 0.0 and 1.0
            # (Chroma default distance for cosine metric is 1 - similarity)
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            results.append(
                RetrievalResult(
                    text=doc.page_content,
                    metadata=doc.metadata,
                    score=round(score, 4),
                    distance=round(float(distance), 4),
                )
            )

        return results
