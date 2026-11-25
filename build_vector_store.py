"""Build or rebuild the persistent Chroma vector store from travel JSON files.

Usage:
    python build_vector_store.py [--rebuild] [--data-dir data/destinations] [--persist-dir chroma_db]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure UTF-8 output encoding on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from rag.document_loader import load_all_destinations
from rag.embeddings import get_embedding_model
from rag.text_splitter import split_documents
from rag.vector_store import DEFAULT_COLLECTION_NAME, DEFAULT_PERSIST_DIRECTORY, create_vector_store


def build_database(
    data_dir: str = "data/destinations",
    persist_dir: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    rebuild: bool = True,
) -> None:
    """Orchestrate loading, splitting, embedding, and vector persistence."""
    start_time = time.time()
    print("=" * 70)
    print(" TripGenie Vector Database Indexing Pipeline")
    print("=" * 70)

    # 1. Load documents
    print(f"\n[1/4] Loading destination JSON documents from: '{data_dir}'...")
    raw_docs = load_all_destinations(data_dir)
    dest_guide_count = sum(1 for d in raw_docs if d.metadata.get("doc_type") == "destination_guide")
    attraction_count = sum(1 for d in raw_docs if d.metadata.get("doc_type") == "attraction")
    print(f"      Loaded {len(raw_docs)} total documents:")
    print(f"      - {dest_guide_count} Destination Guides")
    print(f"      - {attraction_count} Attraction Documents")

    # 2. Split documents
    print(f"\n[2/4] Splitting documents into chunks (size={chunk_size}, overlap={chunk_overlap})...")
    chunked_docs = split_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"      Generated {len(chunked_docs)} chunks ready for vector indexing.")

    # 3. Load embedding model
    print("\n[3/4] Initializing Hugging Face embeddings model ('sentence-transformers/all-MiniLM-L6-v2')...")
    embeddings = get_embedding_model()
    print("      Model loaded successfully on CPU (384-dimensional normalized vectors).")

    # 4. Build and persist ChromaDB
    action = "Rebuilding (overwriting)" if rebuild else "Updating"
    print(f"\n[4/4] {action} Chroma vector collection '{collection_name}' in '{persist_dir}'...")
    vector_store = create_vector_store(
        documents=chunked_docs,
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        rebuild=rebuild,
    )

    elapsed = time.time() - start_time
    print(f"\nVector store successfully built in {elapsed:.2f} seconds!")
    print(f"Chroma persistence path: {Path(persist_dir).resolve()}")
    print("=" * 70)


def parse_args():
    parser = argparse.ArgumentParser(description="Build TripGenie Chroma Vector Database.")
    parser.add_argument(
        "--data-dir",
        default="data/destinations",
        help="Path to directory containing destination JSON files (default: data/destinations)",
    )
    parser.add_argument(
        "--persist-dir",
        default=DEFAULT_PERSIST_DIRECTORY,
        help=f"Directory to persist Chroma database (default: {DEFAULT_PERSIST_DIRECTORY})",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Chroma collection name (default: {DEFAULT_COLLECTION_NAME})",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=800,
        help="Chunk size in characters (default: 800)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
        help="Chunk overlap in characters (default: 150)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        default=True,
        help="Force rebuild collection from scratch (default: True)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_database(
        data_dir=args.data_dir,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        rebuild=args.rebuild,
    )
