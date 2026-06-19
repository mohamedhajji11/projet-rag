#!/usr/bin/env python3
"""
RAG V2 — Dense Retrieval Baseline (ChromaDB + nomic-embed-text).

Phase 3: RAG Pipeline Variant 2
Dense retrieval using only semantic embeddings via ChromaDB.
Baseline for comparison with V1 (lexical) and V3 (hybrid).

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/rag/v2_dense.py "Qu'est-ce que le RAG ?"
    python src/rag/v2_dense.py --interactive
    python src/rag/v2_dense.py "question" --json --verbose
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, asdict

try:
    import chromadb
except ImportError as e:
    print(f"Error: ChromaDB not installed. Run: pip install chromadb")
    sys.exit(1)

try:
    import ollama
except ImportError as e:
    print(f"Error: Ollama client not installed. Run: pip install ollama")
    sys.exit(1)

try:
    import sqlite3
except ImportError:
    print("Error: sqlite3 required but not available")
    sys.exit(1)

# ============================================================================
# Configuration & Data Classes
# ============================================================================

@dataclass
class RAGConfig:
    """RAG configuration."""
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "mistral:7b-q4_K_M"
    temperature: float = 0.0
    top_k: int = 5
    system_prompt: str = (
        "Tu es un assistant IA expert. Réponds uniquement en fonction du contexte fourni. "
        "Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant le numéro de la source entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...'). "
        "Si l'information n'est pas disponible dans le contexte, réponds: 'Je ne dispose pas de cette information dans le corpus.'"
    )

# ============================================================================
# Dense Retriever (ChromaDB only)
# ============================================================================

class DenseRetriever:
    """Dense retrieval via ChromaDB embeddings only."""
    
    def __init__(self, index_dir: Path = Path("data/index"), config: RAGConfig = None):
        """Initialize dense retriever.
        
        Args:
            index_dir: Path to indexed corpus
            config: RAG configuration
        """
        self.config = config or RAGConfig()
        self.index_dir = Path(index_dir)
        
        if not self.index_dir.exists():
            raise FileNotFoundError(f"Index directory not found: {self.index_dir}")
        
        chromadb_path = self.index_dir / "chromadb"
        if not chromadb_path.exists():
            raise FileNotFoundError(f"ChromaDB index not found: {chromadb_path}")
        
        # Load ChromaDB client (persistent) with new API
        try:
            self.chroma_client = chromadb.PersistentClient(path=str(chromadb_path))
        except Exception as e:
            raise ValueError(f"Failed to initialize ChromaDB client: {e}")
        
        # Get collection
        try:
            self.collection = self.chroma_client.get_collection(name="rag_corpus")
        except Exception as e:
            raise ValueError(f"ChromaDB collection 'rag_corpus' not found: {e}")
        
        # Load metadata DB for chunk details
        metadata_db = self.index_dir / "metadata.db"
        if metadata_db.exists():
            self.conn = sqlite3.connect(str(metadata_db))
            self.conn.row_factory = sqlite3.Row
        else:
            self.conn = None
    
    def retrieve(self, query: str, top_k: int = None, selected_files: List[str] = None) -> tuple:
        """Retrieve top_k chunks via dense search (ChromaDB embeddings).
        
        Returns:
            (chunks, retrieval_time_ms)
        """
        if top_k is None:
            top_k = self.config.top_k
        
        start_time = time.perf_counter()
        
        if selected_files is not None and not selected_files:
            return [], (time.perf_counter() - start_time) * 1000

        try:
            # Generate embedding for query using Ollama (same model as indexed documents)
            from src.llm_client import LLMClient
            ollama_client = LLMClient(host=self.config.ollama_host)
            embedding_response = ollama_client.embeddings(
                model=self.config.embedding_model,
                prompt=query
            )
            query_embedding = embedding_response['embedding']
            
            # Build filter if specified
            where_filter = None
            if selected_files is not None:
                if len(selected_files) == 1:
                    where_filter = {"source_file": selected_files[0]}
                else:
                    where_filter = {"source_file": {"$in": selected_files}}

            # Query ChromaDB with pre-computed embeddings
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Parse results
            chunks = []
            if results['ids'] and results['ids'][0]:
                for i, chunk_id in enumerate(results['ids'][0]):
                    distance = results['distances'][0][i] if results['distances'] else None
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    
                    # Convert distance to similarity score (cosine distance → similarity)
                    # For cosine distance: similarity = 1 - distance
                    similarity_score = 1 - distance if distance is not None else 0.5
                    
                    # Fetch full chunk text from metadata
                    text = results['documents'][0][i] if results['documents'] else ""
                    
                    chunks.append({
                        'chunk_id': chunk_id,
                        'source_file': metadata.get('source_file', 'unknown'),
                        'source_type': metadata.get('source_type', 'unknown'),
                        'page': metadata.get('page', metadata.get('chunk_number', 0)),
                        'score': similarity_score,
                        'rank': i + 1,
                        'distance': distance,
                        'text': text
                    })
        
        except Exception as e:
            print(f"Error during dense retrieval: {e}")
            chunks = []
        
        retrieval_time_ms = (time.perf_counter() - start_time) * 1000
        return chunks, retrieval_time_ms

# ============================================================================
# RAG V2 Pipeline
# ============================================================================

class RAGV2:
    """RAG V2 — Dense Retrieval Pipeline."""
    
    def __init__(self, config: RAGConfig = None, index_dir: Path = Path("data/index")):
        """Initialize RAG V2 pipeline.
        
        Args:
            config: RAG configuration
            index_dir: Path to indexed corpus
        """
        self.config = config or RAGConfig()
        self.retriever = DenseRetriever(index_dir, self.config)
        from src.llm_client import LLMClient
        self.ollama_client = LLMClient(host=self.config.ollama_host)
    
    def retrieve(self, query: str, top_k: int = None, selected_files: List[str] = None) -> Dict:
        """Retrieve chunks via dense search.
        
        Returns:
            Dict with chunks and retrieval metrics
        """
        if top_k is None:
            top_k = self.config.top_k
        
        chunks, retrieval_time_ms = self.retriever.retrieve(query, top_k, selected_files)
        
        return {
            'chunks': chunks,
            'retrieval_time_ms': retrieval_time_ms,
            'chunks_retrieved': len(chunks),
            'top_k': top_k
        }
    
    def generate(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate answer from retrieved chunks.
        
        Args:
            query: User question
            chunks: Retrieved chunks
        
        Returns:
            Dict with answer and generation metrics
        """
        start_time = time.perf_counter()
        
        # Build context
        context_text = "\n\n".join([
            f"[Source {i}]: [{chunk['source_file']}]\n{chunk['text']}"
            for i, chunk in enumerate(chunks, 1)
        ])
        
        # Build prompt
        prompt = f"""Contexte:
{context_text}

Question: {query}

Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources sous forme de numéros entre crochets (ex: [1], [2]).
"""
        
        # Call Ollama
        try:
            response = self.ollama_client.generate(
                model=self.config.llm_model,
                prompt=prompt,
                system=self.config.system_prompt,
                stream=False,
                options={
                    "temperature": self.config.temperature,
                    "top_k": 40,
                    "top_p": 0.9,
                },
            )
            answer = response.get('response', '')
        except Exception as e:
            print(f"Error calling Ollama: {e}")
            answer = f"Error generating response: {e}"
        
        generation_time_ms = (time.perf_counter() - start_time) * 1000
        
        return {
            'answer': answer,
            'generation_time_ms': generation_time_ms
        }
    
    def answer(self, query: str, top_k: int = None, selected_files: List[str] = None) -> Dict:
        """Complete RAG V2 pipeline: retrieve + generate.
        
        Args:
            query: User question
            top_k: Number of chunks to retrieve
            selected_files: Optional list of file names to filter by
        
        Returns:
            Complete result dict
        """
        if top_k is None:
            top_k = self.config.top_k
        
        total_start = time.perf_counter()
        
        # Step 1: Retrieve
        retrieval_result = self.retrieve(query, top_k, selected_files)
        
        # Step 2: Generate
        generation_result = self.generate(query, retrieval_result['chunks'])
        
        total_time_ms = (time.perf_counter() - total_start) * 1000
        
        # Combine results
        return {
            'variant': 'V2_DENSE',
            'question': query,
            'answer': generation_result['answer'],
            'chunks': retrieval_result['chunks'],
            'metrics': {
                'retrieval_time_ms': retrieval_result['retrieval_time_ms'],
                'generation_time_ms': generation_result['generation_time_ms'],
                'total_time_ms': total_time_ms,
                'chunks_retrieved': retrieval_result['chunks_retrieved'],
                'top_k': top_k,
                'temperature': self.config.temperature
            },
            'timestamp': datetime.now().isoformat()
        }

# ============================================================================
# CLI Interface
# ============================================================================

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG V2 — Dense Retrieval Baseline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/rag/v2_dense.py "Qu'est-ce que le RAG ?"
  python src/rag/v2_dense.py --interactive
  python src/rag/v2_dense.py "question" --json
  python src/rag/v2_dense.py "question" --verbose --top-k 10
        """
    )
    
    parser.add_argument('question', nargs='?', default=None,
                       help='Question to answer')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Interactive mode')
    parser.add_argument('--json', '-j', action='store_true',
                       help='Output as JSON')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    parser.add_argument('--top-k', type=int, default=5,
                       help='Number of chunks to retrieve (default: 5)')
    parser.add_argument('--ollama-host', default='http://localhost:11434',
                       help='Ollama server URL')
    parser.add_argument('--index-dir', default='data/index',
                       help='Index directory')
    
    args = parser.parse_args()
    
    # Configure
    config = RAGConfig(
        ollama_host=args.ollama_host,
        top_k=args.top_k
    )
    
    print("\n" + "="*70)
    print("🔍 RAG V2 — Dense Retrieval Baseline")
    print("="*70)
    
    try:
        rag = RAGV2(config, Path(args.index_dir))
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print(f"Make sure to run: python src/ingestion/index_corpus.py")
        sys.exit(1)
    
    # Interactive mode
    if args.interactive:
        print("\n💬 Interactive mode (type 'quit' to exit)\n")
        while True:
            try:
                query = input("Question: ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not query:
                    continue
                
                result = rag.answer(query, args.top_k)
                
                print(f"\n📌 Answer:\n{result['answer']}")
                
                if result['chunks']:
                    print(f"\n📚 Sources ({len(result['chunks'])}):")
                    for chunk in result['chunks']:
                        print(f"  [{chunk['rank']}] {chunk['source_file']} (p.{chunk['page']}, score: {chunk['score']:.3f})")
                
                metrics = result['metrics']
                print(f"\n⏱️  Timing:")
                print(f"  Retrieval: {metrics['retrieval_time_ms']:.1f}ms")
                print(f"  Generation: {metrics['generation_time_ms']:.0f}ms")
                print(f"  Total: {metrics['total_time_ms']:.0f}ms")
                print()
            
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    # Single question mode
    elif args.question:
        result = rag.answer(args.question, args.top_k)
        
        if args.json:
            # JSON output
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            # Human-readable output
            print(f"\n📌 Answer:\n{result['answer']}")
            
            if result['chunks']:
                print(f"\n📚 Sources ({len(result['chunks'])}):")
                for chunk in result['chunks']:
                    print(f"  [{chunk['rank']}] {chunk['source_file']} (p.{chunk['page']}, similarity: {chunk['score']:.3f})")
            
            metrics = result['metrics']
            print(f"\n⏱️  Timing:")
            print(f"  Retrieval: {metrics['retrieval_time_ms']:.1f}ms")
            print(f"  Generation: {metrics['generation_time_ms']:.0f}ms")
            print(f"  Total: {metrics['total_time_ms']:.0f}ms")
        
        if args.verbose:
            print(f"\n🔧 Config:")
            print(f"  Model: {config.llm_model}")
            print(f"  Embeddings: {config.embedding_model}")
            print(f"  Temperature: {config.temperature}")
            print(f"  Top-K: {args.top_k}")
    
    # Help message
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
