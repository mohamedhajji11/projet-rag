#!/usr/bin/env python3
"""
RAG V3 — Hybrid Retrieval with Reciprocal Rank Fusion (RRF).

Phase 3: RAG Pipeline Variant 3
Combines BM25 (lexical) and dense retrieval (semantic) via RRF fusion.
Main research hypothesis: V3 should outperform V1 and V2.

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/rag/v3_hybrid.py "Qu'est-ce que le RAG ?"
    python src/rag/v3_hybrid.py --interactive
    python src/rag/v3_hybrid.py "question" --json --verbose
"""

import os
import sys
import json
import time
import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from rank_bm25 import BM25Okapi
except ImportError as e:
    print(f"Error: rank-bm25 not installed. Run: pip install rank-bm25")
    sys.exit(1)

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
    top_k_initial: int = 10  # Retrieve top_k from each method
    top_k_final: int = 5      # Final merged result
    rrf_k: float = 60.0       # RRF parameter (standard: 60)
    system_prompt: str = (
        "Tu es un assistant IA expert. Réponds uniquement en fonction du contexte fourni. "
        "Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant le numéro de la source entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...'). "
        "Si l'information n'est pas disponible dans le contexte, réponds: 'Je ne dispose pas de cette information dans le corpus.'"
    )

# ============================================================================
# Retrieval Functions (BM25 + Dense)
# ============================================================================

class HybridRetriever:
    """Hybrid retrieval combining BM25 and dense embeddings via RRF."""
    
    def __init__(self, index_dir: Path = Path("data/index"), config: RAGConfig = None):
        """Initialize hybrid retriever.
        
        Args:
            index_dir: Path to indexed corpus
            config: RAG configuration
        """
        self.config = config or RAGConfig()
        self.index_dir = Path(index_dir)
        
        if not self.index_dir.exists():
            raise FileNotFoundError(f"Index directory not found: {self.index_dir}")
        
        # Load BM25 index
        bm25_path = self.index_dir / "bm25_index.pkl"
        if not bm25_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {bm25_path}")
        
        with open(bm25_path, 'rb') as f:
            self.bm25 = pickle.load(f)
        
        # Load ChromaDB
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
        
        # Load metadata DB
        metadata_db = self.index_dir / "metadata.db"
        if metadata_db.exists():
            self.conn = sqlite3.connect(str(metadata_db))
            self.conn.row_factory = sqlite3.Row
        else:
            self.conn = None
        
        # Load all chunk texts (for BM25 scoring)
        self._load_chunks()
        
        # Pre-load all texts from ChromaDB into chunks_by_id
        self._load_texts_from_chroma()
        
        # Initialize Ollama client for embedding generation
        from src.llm_client import LLMClient
        self.ollama_client = LLMClient(host=self.config.ollama_host)
    
    def _load_chunks(self):
        """Load all chunks from database for BM25 lookup."""
        self.chunks_by_id = {}
        if self.conn:
            cursor = self.conn.cursor()
            cursor.execute("""
                SELECT chunk_id, source_file, source_type, chunk_number, token_count
                FROM chunks
                ORDER BY chunk_id
            """)
            for row in cursor.fetchall():
                self.chunks_by_id[row['chunk_id']] = {
                    'text': '',  # Will be filled by _load_texts_from_chroma
                    'source_file': row['source_file'],
                    'source_type': row['source_type'],
                    'page': row['chunk_number'],
                    'token_count': row['token_count']
                }
    
    def _load_texts_from_chroma(self):
        """Pre-load all chunk texts from ChromaDB into chunks_by_id."""
        if not self.chunks_by_id:
            return
        try:
            all_ids = list(self.chunks_by_id.keys())
            # ChromaDB .get() supports batch retrieval
            BATCH = 500
            for i in range(0, len(all_ids), BATCH):
                batch_ids = all_ids[i:i + BATCH]
                result = self.collection.get(
                    ids=batch_ids,
                    include=['documents']
                )
                if result and result.get('ids'):
                    for chunk_id, doc in zip(result['ids'], result['documents']):
                        if chunk_id in self.chunks_by_id:
                            self.chunks_by_id[chunk_id]['text'] = doc or ''
        except Exception as e:
            print(f"⚠ Warning: Could not pre-load texts from ChromaDB: {e}")
    
    def _retrieve_bm25(self, query: str, top_k: int, selected_files: List[str] = None) -> Tuple[List[Dict], float]:
        """Retrieve via BM25 lexical search.
        
        Returns:
            (ranked_chunks, retrieval_time_ms)
        """
        start_time = time.perf_counter()
        
        if selected_files is not None and not selected_files:
            return [], (time.perf_counter() - start_time) * 1000

        # Tokenize query
        query_tokens = query.lower().split()
        
        # Score all chunks
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top_k matching filter
        ranked_indices = sorted(
            range(len(scores)), 
            key=lambda i: scores[i], 
            reverse=True
        )
        
        chunks = []
        chunk_ids = list(self.chunks_by_id.keys())
        missing_ids = []
        temp_chunks = []
        rank = 1
        for idx in ranked_indices:
            if len(temp_chunks) >= top_k:
                break
            if idx >= len(chunk_ids):
                continue

            chunk_id = chunk_ids[idx]
            chunk_info = self.chunks_by_id[chunk_id]
            
            # Apply file filter if specified
            if selected_files is not None and chunk_info['source_file'] not in selected_files:
                continue

            entry = {
                'chunk_id': chunk_id,
                'source_file': chunk_info['source_file'],
                'source_type': chunk_info['source_type'],
                'page': chunk_info['page'],
                'score': float(scores[idx]),
                'rank': rank,
                'method': 'BM25',
                'text': chunk_info['text']
            }
            rank += 1
            temp_chunks.append(entry)
            if not chunk_info['text']:
                missing_ids.append(chunk_id)
        
        # Fallback: fetch missing texts from ChromaDB individually
        if missing_ids:
            try:
                result = self.collection.get(
                    ids=missing_ids,
                    include=['documents']
                )
                if result and result.get('ids'):
                    text_map = dict(zip(result['ids'], result['documents']))
                    for entry in temp_chunks:
                        if not entry['text'] and entry['chunk_id'] in text_map:
                            entry['text'] = text_map[entry['chunk_id']] or ''
                            self.chunks_by_id[entry['chunk_id']]['text'] = entry['text']
            except Exception as e:
                print(f"⚠ BM25 text fallback failed: {e}")
        
        chunks = temp_chunks
        
        time_ms = (time.perf_counter() - start_time) * 1000
        return chunks, time_ms
    
    def _retrieve_dense(self, query: str, top_k: int, selected_files: List[str] = None) -> Tuple[List[Dict], float]:
        """Retrieve via dense embeddings (ChromaDB).
        
        Returns:
            (ranked_chunks, retrieval_time_ms)
        """
        start_time = time.perf_counter()
        
        if selected_files is not None and not selected_files:
            return [], (time.perf_counter() - start_time) * 1000

        try:
            # Generate embedding for query using Ollama (same model as indexed documents)
            embedding_response = self.ollama_client.embeddings(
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
            
            chunks = []
            if results['ids'] and results['ids'][0]:
                for rank, chunk_id in enumerate(results['ids'][0], 1):
                    distance = results['distances'][0][rank - 1] if results['distances'] else None
                    metadata = results['metadatas'][0][rank - 1] if results['metadatas'] else {}
                    text = results['documents'][0][rank - 1] if results['documents'] else ""
                    
                    # Convert distance to similarity
                    similarity_score = 1 - distance if distance is not None else 0.5
                    
                    chunks.append({
                        'chunk_id': chunk_id,
                        'source_file': metadata.get('source_file', 'unknown'),
                        'source_type': metadata.get('source_type', 'unknown'),
                        'page': metadata.get('page', metadata.get('chunk_number', 0)),
                        'score': similarity_score,
                        'rank': rank,
                        'method': 'DENSE',
                        'text': text
                    })
        
        except Exception as e:
            print(f"Error during dense retrieval: {e}")
            chunks = []
        
        time_ms = (time.perf_counter() - start_time) * 1000
        return chunks, time_ms
    
    def _rrf_fusion(self, bm25_chunks: List[Dict], dense_chunks: List[Dict], 
                   k: float = 60.0) -> List[Dict]:
        """Fuse ranked lists via Reciprocal Rank Fusion (RRF).
        
        RRF score = 1 / (k + rank)
        
        Args:
            bm25_chunks: Ranked chunks from BM25
            dense_chunks: Ranked chunks from dense
            k: RRF parameter (default 60)
        
        Returns:
            Merged and re-ranked chunks
        """
        # Score each result via RRF
        rrf_scores = defaultdict(float)
        chunk_info = {}
        
        bm25_map = {c['chunk_id']: c for c in bm25_chunks}
        dense_map = {c['chunk_id']: c for c in dense_chunks}
        
        # BM25 contributions
        for chunk in bm25_chunks:
            chunk_id = chunk['chunk_id']
            rrf_scores[chunk_id] += 1 / (k + chunk['rank'])
            if chunk_id not in chunk_info:
                chunk_info[chunk_id] = chunk.copy()
            else:
                chunk_info[chunk_id]['methods'] = chunk_info[chunk_id].get('methods', []) + ['BM25']
        
        # Dense contributions
        for chunk in dense_chunks:
            chunk_id = chunk['chunk_id']
            rrf_scores[chunk_id] += 1 / (k + chunk['rank'])
            if chunk_id not in chunk_info:
                chunk_info[chunk_id] = chunk.copy()
            else:
                chunk_info[chunk_id]['methods'] = chunk_info[chunk_id].get('methods', []) + ['DENSE']
        
        # Sort by RRF score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        # Build result with fused metadata
        fused_chunks = []
        for new_rank, chunk_id in enumerate(sorted_ids, 1):
            chunk = chunk_info[chunk_id]
            chunk['score'] = rrf_scores[chunk_id]
            chunk['rank'] = new_rank
            chunk['method'] = 'RRF'
            
            # Save original scores and ranks
            chunk['bm25_rank'] = bm25_map.get(chunk_id, {}).get('rank', None)
            chunk['bm25_score'] = bm25_map.get(chunk_id, {}).get('score', None)
            chunk['dense_rank'] = dense_map.get(chunk_id, {}).get('rank', None)
            chunk['dense_score'] = dense_map.get(chunk_id, {}).get('score', None)
            
            fused_chunks.append(chunk)
        
        return fused_chunks
    
    def retrieve(self, query: str, top_k_initial: int = None, 
                 top_k_final: int = None, selected_files: List[str] = None) -> Tuple[List[Dict], Dict]:
        """Hybrid retrieval via RRF fusion.
        
        Returns:
            (fused_chunks, timing_dict)
        """
        if top_k_initial is None:
            top_k_initial = self.config.top_k_initial
        if top_k_final is None:
            top_k_final = self.config.top_k_final
        
        # Parallel retrieval
        timing = {}
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            bm25_future = executor.submit(self._retrieve_bm25, query, top_k_initial, selected_files)
            dense_future = executor.submit(self._retrieve_dense, query, top_k_initial, selected_files)
            
            bm25_chunks, bm25_time = bm25_future.result()
            dense_chunks, dense_time = dense_future.result()
        
        timing['bm25_ms'] = bm25_time
        timing['dense_ms'] = dense_time
        
        # RRF fusion
        fused_chunks = self._rrf_fusion(bm25_chunks, dense_chunks, self.config.rrf_k)
        
        # Keep top_k_final
        final_chunks = fused_chunks[:top_k_final]
        
        timing['total_retrieval_ms'] = bm25_time + dense_time
        
        return final_chunks, timing

# ============================================================================
# RAG V3 Pipeline
# ============================================================================

class RAGV3:
    """RAG V3 — Hybrid Retrieval with RRF."""
    
    def __init__(self, config: RAGConfig = None, index_dir: Path = Path("data/index")):
        """Initialize RAG V3 pipeline.
        
        Args:
            config: RAG configuration
            index_dir: Path to indexed corpus
        """
        self.config = config or RAGConfig()
        self.retriever = HybridRetriever(index_dir, self.config)
        from src.llm_client import LLMClient
        self.ollama_client = LLMClient(host=self.config.ollama_host)
    
    def retrieve(self, query: str, selected_files: List[str] = None) -> Dict:
        """Retrieve chunks via hybrid RRF fusion.
        
        Returns:
            Dict with chunks and retrieval metrics
        """
        chunks, timing = self.retriever.retrieve(
            query,
            self.config.top_k_initial,
            self.config.top_k_final,
            selected_files
        )
        
        return {
            'chunks': chunks,
            'retrieval_time_ms': timing['total_retrieval_ms'],
            'bm25_time_ms': timing['bm25_ms'],
            'dense_time_ms': timing['dense_ms'],
            'chunks_retrieved': len(chunks),
            'top_k_initial': self.config.top_k_initial,
            'top_k_final': self.config.top_k_final,
            'rrf_k': self.config.rrf_k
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
    
    def answer(self, query: str, selected_files: List[str] = None) -> Dict:
        """Complete RAG V3 pipeline: retrieve (RRF) + generate.
        
        Args:
            query: User question
            selected_files: Optional list of file names to filter by
        
        Returns:
            Complete result dict
        """
        total_start = time.perf_counter()
        
        # Step 1: Retrieve (hybrid RRF)
        retrieval_result = self.retrieve(query, selected_files)
        
        # Step 2: Generate
        generation_result = self.generate(query, retrieval_result['chunks'])
        
        total_time_ms = (time.perf_counter() - total_start) * 1000
        
        # Combine results
        return {
            'variant': 'V3_HYBRID_RRF',
            'question': query,
            'answer': generation_result['answer'],
            'chunks': retrieval_result['chunks'],
            'metrics': {
                'bm25_time_ms': retrieval_result['bm25_time_ms'],
                'dense_time_ms': retrieval_result['dense_time_ms'],
                'retrieval_time_ms': retrieval_result['retrieval_time_ms'],
                'generation_time_ms': generation_result['generation_time_ms'],
                'total_time_ms': total_time_ms,
                'chunks_retrieved': retrieval_result['chunks_retrieved'],
                'top_k_initial': retrieval_result['top_k_initial'],
                'top_k_final': retrieval_result['top_k_final'],
                'rrf_k': retrieval_result['rrf_k'],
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
        description="RAG V3 — Hybrid Retrieval with RRF (Reciprocal Rank Fusion)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/rag/v3_hybrid.py "Qu'est-ce que le RAG ?"
  python src/rag/v3_hybrid.py --interactive
  python src/rag/v3_hybrid.py "question" --json
  python src/rag/v3_hybrid.py "question" --verbose --top-k-initial 15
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
    parser.add_argument('--top-k-initial', type=int, default=10,
                       help='Initial top-k per retriever (default: 10)')
    parser.add_argument('--top-k-final', type=int, default=5,
                       help='Final merged top-k (default: 5)')
    parser.add_argument('--rrf-k', type=float, default=60.0,
                       help='RRF parameter (default: 60.0)')
    parser.add_argument('--ollama-host', default='http://localhost:11434',
                       help='Ollama server URL')
    parser.add_argument('--index-dir', default='data/index',
                       help='Index directory')
    
    args = parser.parse_args()
    
    # Configure
    config = RAGConfig(
        ollama_host=args.ollama_host,
        top_k_initial=args.top_k_initial,
        top_k_final=args.top_k_final,
        rrf_k=args.rrf_k
    )
    
    print("\n" + "="*70)
    print("🔀 RAG V3 — Hybrid Retrieval with RRF")
    print("="*70)
    
    try:
        rag = RAGV3(config, Path(args.index_dir))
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
                
                result = rag.answer(query)
                
                print(f"\n📌 Answer:\n{result['answer']}")
                
                if result['chunks']:
                    print(f"\n📚 Sources ({len(result['chunks'])}):")
                    for chunk in result['chunks']:
                        print(f"  [{chunk['rank']}] {chunk['source_file']} (p.{chunk['page']}, RRF: {chunk['score']:.3f})")
                
                metrics = result['metrics']
                print(f"\n⏱️  Timing Breakdown:")
                print(f"  BM25: {metrics['bm25_time_ms']:.1f}ms")
                print(f"  Dense: {metrics['dense_time_ms']:.1f}ms")
                print(f"  Retrieval (parallel): {metrics['retrieval_time_ms']:.1f}ms")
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
        result = rag.answer(args.question)
        
        if args.json:
            # JSON output
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            # Human-readable output
            print(f"\n📌 Answer:\n{result['answer']}")
            
            if result['chunks']:
                print(f"\n📚 Sources ({len(result['chunks'])}):")
                for chunk in result['chunks']:
                    print(f"  [{chunk['rank']}] {chunk['source_file']} (p.{chunk['page']}, RRF: {chunk['score']:.3f})")
            
            metrics = result['metrics']
            print(f"\n⏱️  Timing Breakdown:")
            print(f"  BM25 retrieval: {metrics['bm25_time_ms']:.1f}ms")
            print(f"  Dense retrieval: {metrics['dense_time_ms']:.1f}ms")
            print(f"  Total retrieval: {metrics['retrieval_time_ms']:.1f}ms (parallel)")
            print(f"  Generation: {metrics['generation_time_ms']:.0f}ms")
            print(f"  Total: {metrics['total_time_ms']:.0f}ms")
        
        if args.verbose:
            print(f"\n🔧 Config:")
            print(f"  Model: {config.llm_model}")
            print(f"  Embeddings: {config.embedding_model}")
            print(f"  Temperature: {config.temperature}")
            print(f"  Top-K (per method): {args.top_k_initial}")
            print(f"  Top-K (final): {args.top_k_final}")
            print(f"  RRF K: {args.rrf_k}")
    
    # Help message
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
