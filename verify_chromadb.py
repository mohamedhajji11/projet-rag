#!/usr/bin/env python3
"""Quick check for ChromaDB collection size."""

import argparse
import chromadb


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ChromaDB collection")
    parser.add_argument("--path", default="data/index/chromadb", help="ChromaDB persist path")
    parser.add_argument("--collection", default="rag_corpus", help="Collection name")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=args.path)
    collections = [c.name for c in client.list_collections()]
    print(f"Collections: {collections}")

    collection = client.get_collection(args.collection)
    print(f"📊 Nombre de chunks dans ChromaDB : {collection.count()}")


if __name__ == "__main__":
    main()
