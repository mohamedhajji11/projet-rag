#!/usr/bin/env python3
"""
Mode BM25-only pour indexation sans Ollama/embeddings.
Crée les indices de base pour V1 et permet aux autres variantes de fonctionner
"""

import os
import sys
import sqlite3
import pickle
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
import logging

try:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    import chromadb
    from rank_bm25 import BM25Okapi
    import fitz  # PyMuPDF
    from tqdm import tqdm
except ImportError as e:
    print(f"ERROR: Missing dependency: {e}")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_file: str
    source_type: str
    chunk_idx: int
    tokens: int

class BM25OnlyIndexer:
    def __init__(self, corpus_path: str = "data/corpus", index_dir: str = "data/index"):
        self.corpus_path = Path(corpus_path)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        self.bm25_path = self.index_dir / "bm25_index.pkl"
        self.sqlite_path = self.index_dir / "metadata.db"
        self.chroma_dir = self.index_dir / "chromadb"
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=256,
            chunk_overlap=25,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_documents(self) -> List[Tuple[str, str, str]]:
        """Load all documents from corpus. Returns (text, filename, type)"""
        documents = []
        
        for doc_type in ["cours", "tds", "examens"]:
            type_dir = self.corpus_path / doc_type
            if not type_dir.exists():
                continue
                
            for file_path in type_dir.glob("*"):
                if file_path.suffix == ".txt":
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    map_type = {"cours": "cours", "tds": "td", "examens": "examen"}
                    documents.append((text, file_path.name, map_type[doc_type]))
        
        return documents
    
    def chunk_documents(self, documents: List[Tuple[str, str, str]]) -> List[Chunk]:
        """Split documents into chunks"""
        all_chunks = []
        chunk_counter = 0
        
        for text, filename, doc_type in documents:
            docs = self.splitter.split_text(text)
            for idx, doc_text in enumerate(docs):
                chunk_id = f"chunk_{chunk_counter}"
                tokens = len(doc_text.split())
                chunk = Chunk(
                    chunk_id=chunk_id,
                    text=doc_text,
                    source_file=filename,
                    source_type=doc_type,
                    chunk_idx=idx,
                    tokens=tokens
                )
                all_chunks.append(chunk)
                chunk_counter += 1
        
        return all_chunks
    
    def build_bm25(self, chunks: List[Chunk]):
        """Build BM25 index"""
        print("\n📚 Building BM25 index...")
        tokenized_chunks = []
        
        for chunk in tqdm(chunks, desc="BM25 tokenization"):
            tokens = chunk.text.lower().split()
            tokenized_chunks.append(tokens)
        
        bm25 = BM25Okapi(tokenized_chunks)
        
        with open(self.bm25_path, 'wb') as f:
            pickle.dump(bm25, f)
        
        size_mb = self.bm25_path.stat().st_size / (1024*1024)
        print(f"✓ BM25 index created and saved")
        print(f"  Index size: {size_mb:.2f} MB")
    
    def build_sqlite_metadata(self, chunks: List[Chunk]):
        """Store chunk metadata in SQLite"""
        print("\n💾 Building SQLite metadata...")
        
        conn = sqlite3.connect(self.sqlite_path)
        c = conn.cursor()
        
        # Create tables
        c.execute('''CREATE TABLE IF NOT EXISTS chunks
                     (chunk_id TEXT PRIMARY KEY,
                      source_file TEXT,
                      source_type TEXT,
                      chunk_idx INTEGER,
                      text_length INTEGER,
                      token_count INTEGER,
                      indexed_at TEXT,
                      embedding_model TEXT)''')
        
        c.execute('''CREATE TABLE IF NOT EXISTS corpus_stats
                     (total_chunks INTEGER,
                      total_tokens INTEGER,
                      avg_chunk_size REAL,
                      indexed_at TEXT)''')
        
        # Insert chunks
        now = datetime.now().isoformat()
        for chunk in tqdm(chunks, desc="Saving metadata"):
            c.execute('''INSERT OR REPLACE INTO chunks
                        (chunk_id, source_file, source_type, chunk_idx,
                         text_length, token_count, indexed_at, embedding_model)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                     (chunk.chunk_id, chunk.source_file, chunk.source_type,
                      chunk.chunk_idx, len(chunk.text), chunk.tokens,
                      now, "nomic-embed-text"))
        
        # Store stats
        total_chunks = len(chunks)
        total_tokens = sum(c.tokens for c in chunks)
        avg_chunk = total_tokens / total_chunks if total_chunks > 0 else 0
        
        c.execute('''INSERT OR REPLACE INTO corpus_stats
                    (total_chunks, total_tokens, avg_chunk_size, indexed_at)
                    VALUES (?, ?, ?, ?)''',
                 (total_chunks, total_tokens, avg_chunk, now))
        
        conn.commit()
        conn.close()
        
        print(f"✓ SQLite metadata saved ({total_chunks} chunks, {total_tokens} tokens)")
    
    def build_empty_chromadb(self, chunks: List[Chunk]):
        """Create ChromaDB collection with no embeddings (for compatibility)"""
        print("\n🗄️  Creating ChromaDB collection (no embeddings)...")
        
        client = chromadb.PersistentClient(path=str(self.chroma_dir))
        
        # Delete existing collection if it exists
        try:
            client.delete_collection(name="rag_corpus")
        except:
            pass
        
        # Create empty collection
        collection = client.create_collection(
            name="rag_corpus",
            metadata={"hnsw:space": "cosine"}
        )
        
        print(f"✓ ChromaDB collection 'rag_corpus' created (empty, no embeddings)")
        print(f"  Directory: {self.chroma_dir}")
    
    def run(self):
        """Execute full indexing pipeline"""
        print("=" * 70)
        print("🚀 P4 RAG Corpus Indexing (BM25-only mode)")
        print("=" * 70)
        
        print("\n📁 Loading documents from corpus...")
        documents = self.load_documents()
        if not documents:
            print("ERROR: No documents found in corpus!")
            return
        
        for text, filename, dtype in documents:
            print(f"  ✓ {filename} ({len(text)} chars, type: {dtype})")
        print(f"\n✓ Loaded {len(documents)} documents")
        
        print("\n✂️  Chunking documents...")
        chunks = self.chunk_documents(documents)
        total_tokens = sum(c.tokens for c in chunks)
        avg_size = total_tokens / len(chunks) if chunks else 0
        print(f"✓ Created {len(chunks)} chunks")
        print(f"  Total tokens: {total_tokens}")
        print(f"  Avg chunk size: {avg_size:.1f} tokens")
        
        self.build_bm25(chunks)
        self.build_sqlite_metadata(chunks)
        self.build_empty_chromadb(chunks)
        
        print("\n" + "=" * 70)
        print("✅ Indexing complete (BM25 + SQLite metadata only)")
        print("=" * 70)
        print(f"\n📍 Index location: {self.index_dir}")
        print(f"   - BM25: {self.bm25_path}")
        print(f"   - Metadata: {self.sqlite_path}")
        print(f"   - ChromaDB: {self.chroma_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index corpus (BM25-only mode)")
    parser.add_argument("--corpus-path", default="data/corpus", help="Path to corpus directory")
    parser.add_argument("--index-dir", default="data/index", help="Path to index directory")
    
    args = parser.parse_args()
    
    indexer = BM25OnlyIndexer(corpus_path=args.corpus_path, index_dir=args.index_dir)
    indexer.run()
