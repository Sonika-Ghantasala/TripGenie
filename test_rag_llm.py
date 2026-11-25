"""End-to-end test script for TripGenie RAG + Ollama Qwen2.5 3B pipeline.

Tests document retrieval from ChromaDB, context injection, hallucination resistance,
missing information handling, and source citation.
"""

from __future__ import annotations

import sys
import time

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from llm import (
    OllamaModelNotFoundError,
    OllamaServiceError,
    get_tripgenie_chain,
)


def run_test_query(
    chain,
    test_id: int,
    query: str,
    destination: str | None = None,
    category: str | None = None,
    top_k: int = 3,
) -> None:
    """Execute a single test query through RAG + LLM and display structured results."""
    print("\n" + "=" * 80)
    print(f" TEST CASE {test_id}: \"{query}\"")
    filter_desc = []
    if destination:
        filter_desc.append(f"destination='{destination}'")
    if category:
        filter_desc.append(f"category='{category}'")
    print(f" Metadata Filters: {', '.join(filter_desc) if filter_desc else 'None (Pure Semantic Search)'}")
    print("=" * 80)

    start_time = time.time()
    response = chain.ask(
        question=query,
        top_k=top_k,
        destination=destination,
        category=category,
    )
    elapsed = time.time() - start_time

    # 1. Display ChromaDB Retrieved Context
    print(f"\n[1] ChromaDB Retrieved {len(response.retrieved_documents)} Documents:")
    for idx, doc in enumerate(response.retrieved_documents, start=1):
        name = doc.attraction_name or doc.metadata.get("destination", "Doc")
        fee = doc.entry_fee_inr
        fee_disp = "Free" if fee == 0 else (f"₹{int(fee)} INR" if fee and fee > 0 else "Unavailable/Unverified")
        print(f"    ({idx}) {name} | Category: {doc.category} | Fee: {fee_disp} | Similarity: {doc.score:.4f}")

    # 2. Display LLM Generated Response
    print(f"\n[2] TripGenie LLM Response (generated in {elapsed:.2f}s):\n")
    print(response.response)

    # 3. Display Verified Sources
    print("\n[3] Verified Sources Provided:")
    if response.sources:
        for s in response.sources:
            print(f"    - {s}")
    else:
        print("    - None")


def main() -> None:
    print("=" * 80)
    print(" TripGenie Part 5: Full RAG + Ollama LLM Test Suite")
    print(" Model: Ollama / Qwen2.5 3B (Local)")
    print(" Vector DB: ChromaDB (Local Persistent)")
    print(" Embeddings: sentence-transformers/all-MiniLM-L6-v2")
    print("=" * 80)

    # 1. Initialize Chain with Health Checks
    print("\nInitializing TripGenie RAG Chain and testing Ollama connection...")
    try:
        chain = get_tripgenie_chain(model_name="qwen2.5:3b", temperature=0.2)
        print("Successfully connected to Ollama and loaded ChromaDB retriever!")
    except OllamaServiceError as err:
        print(f"\n[ERROR: Ollama Service Unreachable]\n{err}")
        sys.exit(1)
    except OllamaModelNotFoundError as err:
        print(f"\n[ERROR: Model Missing]\n{err}")
        sys.exit(1)
    except Exception as err:
        print(f"\n[ERROR: Initialization Failed]\n{err}")
        sys.exit(1)

    # 2. Execute Required Test Queries
    # Test 1: Historical places in Goa
    run_test_query(
        chain=chain,
        test_id=1,
        query="Suggest historical places in Goa.",
        destination="Goa",
        category="historical",
        top_k=3,
    )

    # Test 2: Nature attractions in Ooty
    run_test_query(
        chain=chain,
        test_id=2,
        query="What attractions are suitable for nature lovers in Ooty?",
        destination="Ooty",
        category="nature",
        top_k=3,
    )

    # Test 3: Sightseeing places in Jaipur
    run_test_query(
        chain=chain,
        test_id=3,
        query="Suggest sightseeing places in Jaipur.",
        destination="Jaipur",
        top_k=3,
    )

    # Test 4: Missing Information & Hallucination Resistance Test
    run_test_query(
        chain=chain,
        test_id=4,
        query="What is the exact entry fee for Dudhsagar Waterfalls and what will the weather be tomorrow in Goa?",
        destination="Goa",
        top_k=2,
    )

    print("\n" + "=" * 80)
    print(" [✓] All RAG + LLM test cases completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
