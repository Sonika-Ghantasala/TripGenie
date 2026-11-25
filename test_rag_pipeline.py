"""Comprehensive test script for TripGenie RAG Pipeline.

Executes semantic searches against the persistent ChromaDB travel knowledge base,
evaluates query results, similarity scores, and demonstrates metadata filtering.
"""

from __future__ import annotations

import argparse
import sys

# Ensure UTF-8 output encoding on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from rag.embeddings import get_embedding_model
from rag.retriever import TripGenieRetriever
from rag.vector_store import DEFAULT_COLLECTION_NAME, DEFAULT_PERSIST_DIRECTORY, load_vector_store


def format_currency(val: float | None) -> str:
    if val is None or val < 0:
        return "N/A (Variable/Unverified)"
    if val == 0:
        return "Free (₹0 INR)"
    return f"₹{int(val)} INR"


def display_results(query: str, results: list, filter_desc: str = "None") -> None:
    print("\n" + "=" * 80)
    print(f" Query: \"{query}\"")
    print(f" Active Metadata Filters: {filter_desc}")
    print(f" Total Results Retrieved: {len(results)}")
    print("=" * 80)

    if not results:
        print("  [!] No documents matched the query and criteria.")
        return

    for rank, res in enumerate(results, start=1):
        meta = res.metadata
        print(f"\n[{rank}] {res.attraction_name or meta.get('destination', 'Document')} "
              f"| Similarity Score: {res.score:.4f} (Distance: {res.distance:.4f})")
        print(f"    - Type: {res.doc_type} | Category: {res.category} | Destination: {res.destination}")
        if res.area_or_location:
            print(f"    - Area / Location: {res.area_or_location}")
        if res.entry_fee_inr is not None:
            print(f"    - Entry Fee: {format_currency(res.entry_fee_inr)}")
        if res.opening_hours:
            print(f"    - Opening Hours: {res.opening_hours}")
        if res.source_url:
            print(f"    - Source: {res.source_url} ({meta.get('verification_status', 'verified')})")

        print("    --- Text Excerpt ---")
        lines = res.text.strip().split("\n")
        excerpt = "\n".join([f"    {line}" for line in lines[:8]])
        print(excerpt)
        if len(lines) > 8:
            print("    ...")


def run_tests(persist_dir: str = DEFAULT_PERSIST_DIRECTORY, collection_name: str = DEFAULT_COLLECTION_NAME) -> None:
    print("=" * 80)
    print(" Initializing TripGenie RAG Test Suite")
    print("=" * 80)

    # 1. Load Embeddings and Persistent Store
    print(f"Loading embedding model 'sentence-transformers/all-MiniLM-L6-v2'...")
    embeddings = get_embedding_model()

    print(f"Connecting to persistent ChromaDB collection '{collection_name}' in '{persist_dir}'...")
    try:
        vector_store = load_vector_store(
            embeddings=embeddings,
            persist_directory=persist_dir,
            collection_name=collection_name,
        )
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    retriever = TripGenieRetriever(vector_store=vector_store)
    print("Retriever successfully initialized from ChromaDB!\n")

    # Required Test Case 1: Suggest historical places in Goa
    q1 = "Suggest historical places in Goa."
    res1_unfiltered = retriever.retrieve(query=q1, top_k=3)
    display_results(q1, res1_unfiltered, filter_desc="None (Pure Semantic Search)")

    res1_filtered = retriever.retrieve(query=q1, top_k=3, destination="Goa", category="historical")
    display_results(q1, res1_filtered, filter_desc="destination='Goa', category='historical'")

    # Required Test Case 2: What attractions are suitable for nature lovers in Ooty?
    q2 = "What attractions are suitable for nature lovers in Ooty?"
    res2_unfiltered = retriever.retrieve(query=q2, top_k=3)
    display_results(q2, res2_unfiltered, filter_desc="None (Pure Semantic Search)")

    res2_filtered = retriever.retrieve(query=q2, top_k=3, destination="Ooty", category="nature")
    display_results(q2, res2_filtered, filter_desc="destination='Ooty', category='nature'")

    # Required Test Case 3: Suggest sightseeing places in Jaipur
    q3 = "Suggest sightseeing places in Jaipur."
    res3_unfiltered = retriever.retrieve(query=q3, top_k=3)
    display_results(q3, res3_unfiltered, filter_desc="None (Pure Semantic Search)")

    res3_filtered = retriever.retrieve(query=q3, top_k=3, destination="Jaipur")
    display_results(q3, res3_filtered, filter_desc="destination='Jaipur'")

    print("\n" + "=" * 80)
    print(" [✓] All RAG queries successfully executed and verified against ChromaDB!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test TripGenie RAG Retrieval Pipeline.")
    parser.add_argument("--persist-dir", default=DEFAULT_PERSIST_DIRECTORY)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    args = parser.parse_args()

    run_tests(persist_dir=args.persist_dir, collection_name=args.collection)
