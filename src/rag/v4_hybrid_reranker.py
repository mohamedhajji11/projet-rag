#!/usr/bin/env python3
"""
RAG V4 — Hybrid Retrieval + Cross-Encoder Reranker.

Phase 3: RAG Pipeline Variant 4 (Bonus)
Extends V3 (BM25 + Dense + RRF) with a cross-encoder reranker
to refine the top-k results after fusion.

Hypothesis: V4 should improve precision over V3 by reranking with
a cross-encoder that scores (query, passage) pairs jointly.

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/rag/v4_hybrid_reranker.py "Qu'est-ce que le RAG ?"
    python src/rag/v4_hybrid_reranker.py --interactive
    python src/rag/v4_hybrid_reranker.py "question" --json --verbose
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from dataclasses import dataclass

# ============================================================================
# Dependency checks
# ============================================================================

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    print("Error: rank-bm25 not installed. Run: pip install rank-bm25")
    sys.exit(1)

try:
    import chromadb
except ImportError:
    print("Error: ChromaDB not installed. Run: pip install chromadb")
    sys.exit(1)

try:
    import ollama
except ImportError:
    print("Error: Ollama client not installed. Run: pip install ollama")
    sys.exit(1)

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    print("Error: sentence-transformers not installed. Run: pip install sentence-transformers")
    sys.exit(1)

import sqlite3

# Import V3 hybrid retriever
try:
    from src.rag.v3_hybrid import HybridRetriever, RAGConfig as V3RAGConfig
except ImportError:
    # Handle direct execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.rag.v3_hybrid import HybridRetriever, RAGConfig as V3RAGConfig

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class RAGV4Config:
    """RAG V4 configuration — extends V3 with reranker settings."""
    # LLM / Embedding settings (inherited from V3)
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "mistral:7b-instruct"
    temperature: float = 0.0

    # Retrieval settings
    top_k_initial: int = 15   # Retrieve more candidates for reranking
    top_k_reranked: int = 5   # Final top-k after reranking
    rrf_k: float = 60.0       # RRF parameter

    # Reranker settings
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = 16  # Batch size for cross-encoder

    # System prompt
    system_prompt: str = (
        "Tu es un assistant IA expert. Réponds uniquement en fonction du contexte fourni. "
        "Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant le numéro de la source entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...'). "
        "Si l'information n'est pas disponible dans le contexte, réponds: "
        "'Je ne dispose pas de cette information dans le corpus.'"
    )

# ============================================================================
# Cross-Encoder Reranker
# ============================================================================

class CrossEncoderReranker:
    """Cross-encoder reranker using sentence-transformers.

    Uses ms-marco-MiniLM-L-6-v2 (lightweight, CPU-friendly) to score
    (query, passage) pairs and rerank retrieved chunks.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 batch_size: int = 16):
        """Initialize cross-encoder reranker.

        Args:
            model_name: HuggingFace cross-encoder model name
            batch_size: Batch size for scoring
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self) -> CrossEncoder:
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            print(f"  Loading reranker: {self.model_name}...")
            self._model = CrossEncoder(self.model_name)
            print(f"  [OK] Reranker loaded")
        return self._model

    def rerank(self, query: str, chunks: List[Dict],
               top_k: int = 5) -> Tuple[List[Dict], float]:
        """Rerank chunks using the cross-encoder.

        Args:
            query: User query
            chunks: List of chunk dicts (must have 'text' key)
            top_k: Number of results to keep after reranking

        Returns:
            (reranked_chunks, reranking_time_ms)
        """
        if not chunks:
            return [], 0.0

        start_time = time.perf_counter()

        # Build (query, passage) pairs for the cross-encoder
        pairs = []
        for chunk in chunks:
            text = chunk.get('text', '')
            if not text:
                text = chunk.get('chunk_id', '')
            pairs.append([query, text])

        # Score all pairs with the cross-encoder
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        # Attach reranker scores and sort
        for i, chunk in enumerate(chunks):
            chunk['reranker_score'] = float(scores[i])
            chunk['original_rank'] = chunk.get('rank', i + 1)
            chunk['original_score'] = chunk.get('score', 0.0)

        # Sort by reranker score (descending)
        reranked = sorted(chunks, key=lambda c: c['reranker_score'], reverse=True)

        # Keep top_k and re-assign ranks
        final_chunks = reranked[:top_k]
        for new_rank, chunk in enumerate(final_chunks, 1):
            chunk['rank'] = new_rank
            chunk['score'] = chunk['reranker_score']
            chunk['method'] = 'RRF+RERANK'

        reranking_time_ms = (time.perf_counter() - start_time) * 1000

        return final_chunks, reranking_time_ms

# ============================================================================
# Reranking Retriever (wraps HybridRetriever + CrossEncoder)
# ============================================================================

class RerankingRetriever:
    """Retriever that combines V3 hybrid retrieval with cross-encoder reranking."""

    def __init__(self, index_dir: Path = Path("data/index"),
                 config: RAGV4Config = None):
        """Initialize hybrid + reranking retriever.

        Args:
            index_dir: Path to indexed corpus
            config: V4 configuration
        """
        self.config = config or RAGV4Config()

        # Build V3 config for hybrid retriever
        v3_config = V3RAGConfig(
            ollama_host=self.config.ollama_host,
            embedding_model=self.config.embedding_model,
            llm_model=self.config.llm_model,
            temperature=self.config.temperature,
            top_k_initial=self.config.top_k_initial,
            top_k_final=self.config.top_k_initial,  # Get all initial results
            rrf_k=self.config.rrf_k,
        )

        # Initialize hybrid retriever (V3)
        self.hybrid_retriever = HybridRetriever(index_dir, v3_config)

        # Initialize cross-encoder reranker
        self.reranker = CrossEncoderReranker(
            model_name=self.config.reranker_model,
            batch_size=self.config.reranker_batch_size
        )

    def retrieve(self, query: str, top_k: int = None, selected_files: List[str] = None) -> Tuple[List[Dict], Dict]:
        """Retrieve via hybrid RRF + cross-encoder reranking.

        Returns:
            (reranked_chunks, timing_dict)
        """
        top_k = top_k or self.config.top_k_reranked

        # Step 1: Hybrid retrieval (V3 RRF) — get more candidates
        rrf_chunks, hybrid_timing = self.hybrid_retriever.retrieve(
            query,
            top_k_initial=self.config.top_k_initial,
            top_k_final=self.config.top_k_initial,  # Don't cut yet
            selected_files=selected_files
        )

        # Step 2: Cross-encoder reranking
        reranked_chunks, reranking_time_ms = self.reranker.rerank(
            query, rrf_chunks, top_k=top_k
        )

        timing = {
            'bm25_ms': hybrid_timing.get('bm25_ms', 0),
            'dense_ms': hybrid_timing.get('dense_ms', 0),
            'hybrid_retrieval_ms': hybrid_timing.get('total_retrieval_ms', 0),
            'reranking_ms': reranking_time_ms,
            'total_retrieval_ms': hybrid_timing.get('total_retrieval_ms', 0) + reranking_time_ms
        }

        return reranked_chunks, timing

# ============================================================================
# RAG V4 Pipeline
# ============================================================================

class RAGV4:
    """RAG V4 — Hybrid Retrieval + Cross-Encoder Reranker."""

    def __init__(self, config: RAGV4Config = None,
                 index_dir: Path = Path("data/index")):
        """Initialize RAG V4 pipeline.

        Args:
            config: V4 configuration
            index_dir: Path to indexed corpus
        """
        self.config = config or RAGV4Config()
        self.retriever = RerankingRetriever(index_dir, self.config)
        from src.llm_client import LLMClient
        self.ollama_client = LLMClient(host=self.config.ollama_host)

    def retrieve(self, query: str, selected_files: List[str] = None) -> Dict:
        """Retrieve chunks via hybrid RRF + reranking.

        Returns:
            Dict with chunks and retrieval metrics
        """
        chunks, timing = self.retriever.retrieve(
            query, self.config.top_k_reranked, selected_files
        )

        return {
            'chunks': chunks,
            'retrieval_time_ms': timing['total_retrieval_ms'],
            'bm25_time_ms': timing['bm25_ms'],
            'dense_time_ms': timing['dense_ms'],
            'hybrid_retrieval_time_ms': timing['hybrid_retrieval_ms'],
            'reranking_time_ms': timing['reranking_ms'],
            'chunks_retrieved': len(chunks),
            'top_k_initial': self.config.top_k_initial,
            'top_k_reranked': self.config.top_k_reranked,
            'rrf_k': self.config.rrf_k,
            'reranker_model': self.config.reranker_model
        }

    def generate(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate answer from retrieved chunks.

        Args:
            query: User question
            chunks: Retrieved (and reranked) chunks

        Returns:
            Dict with answer and generation metrics
        """
        start_time = time.perf_counter()

        # Build context from reranked chunks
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
        """Complete RAG V4 pipeline: hybrid retrieve + rerank + generate.

        Args:
            query: User question
            selected_files: Optional list of file names to filter by

        Returns:
            Complete result dict
        """
        total_start = time.perf_counter()

        # Step 1: Retrieve + Rerank
        retrieval_result = self.retrieve(query, selected_files)

        # Step 2: Generate
        generation_result = self.generate(query, retrieval_result['chunks'])

        total_time_ms = (time.perf_counter() - total_start) * 1000

        return {
            'variant': 'V4_HYBRID_RERANKER',
            'question': query,
            'answer': generation_result['answer'],
            'chunks': retrieval_result['chunks'],
            'metrics': {
                'bm25_time_ms': retrieval_result['bm25_time_ms'],
                'dense_time_ms': retrieval_result['dense_time_ms'],
                'hybrid_retrieval_time_ms': retrieval_result['hybrid_retrieval_time_ms'],
                'reranking_time_ms': retrieval_result['reranking_time_ms'],
                'retrieval_time_ms': retrieval_result['retrieval_time_ms'],
                'generation_time_ms': generation_result['generation_time_ms'],
                'total_time_ms': total_time_ms,
                'chunks_retrieved': retrieval_result['chunks_retrieved'],
                'top_k_initial': retrieval_result['top_k_initial'],
                'top_k_reranked': retrieval_result['top_k_reranked'],
                'rrf_k': retrieval_result['rrf_k'],
                'reranker_model': retrieval_result['reranker_model'],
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
        description="RAG V4 — Hybrid Retrieval + Cross-Encoder Reranker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/rag/v4_hybrid_reranker.py "Qu'est-ce que le RAG ?"
  python src/rag/v4_hybrid_reranker.py --interactive
  python src/rag/v4_hybrid_reranker.py "question" --json
  python src/rag/v4_hybrid_reranker.py "question" --verbose --top-k-initial 20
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
    parser.add_argument('--top-k-initial', type=int, default=15,
                       help='Initial top-k before reranking (default: 15)')
    parser.add_argument('--top-k-reranked', type=int, default=5,
                       help='Final top-k after reranking (default: 5)')
    parser.add_argument('--rrf-k', type=float, default=60.0,
                       help='RRF parameter (default: 60.0)')
    parser.add_argument('--reranker-model', default='cross-encoder/ms-marco-MiniLM-L-6-v2',
                       help='Cross-encoder model for reranking')
    parser.add_argument('--ollama-host', default='http://localhost:11434',
                       help='Ollama server URL')
    parser.add_argument('--index-dir', default='data/index',
                       help='Index directory')

    args = parser.parse_args()

    # Configure
    config = RAGV4Config(
        ollama_host=args.ollama_host,
        top_k_initial=args.top_k_initial,
        top_k_reranked=args.top_k_reranked,
        rrf_k=args.rrf_k,
        reranker_model=args.reranker_model,
    )

    print("\n" + "="*70)
    print("🏆 RAG V4 — Hybrid Retrieval + Cross-Encoder Reranker")
    print("="*70)
    print(f"  Reranker: {config.reranker_model}")
    print(f"  Pipeline: BM25 + Dense → RRF (top {config.top_k_initial}) → Rerank → top {config.top_k_reranked}")

    try:
        rag = RAGV4(config, Path(args.index_dir))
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
                    print(f"\n📚 Sources ({len(result['chunks'])}:")
                    for chunk in result['chunks']:
                        orig_rank = chunk.get('original_rank', '?')
                        print(f"  [{chunk['rank']}] {chunk['source_file']} "
                              f"(rerank: {chunk['score']:.3f}, "
                              f"was rank {orig_rank})")

                metrics = result['metrics']
                print(f"\n⏱️  Timing Breakdown:")
                print(f"  BM25: {metrics['bm25_time_ms']:.1f}ms")
                print(f"  Dense: {metrics['dense_time_ms']:.1f}ms")
                print(f"  Hybrid retrieval: {metrics['hybrid_retrieval_time_ms']:.1f}ms")
                print(f"  Reranking: {metrics['reranking_time_ms']:.1f}ms")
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
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"\n📌 Answer:\n{result['answer']}")

            if result['chunks']:
                print(f"\n📚 Sources ({len(result['chunks'])}):")
                for chunk in result['chunks']:
                    orig_rank = chunk.get('original_rank', '?')
                    print(f"  [{chunk['rank']}] {chunk['source_file']} "
                          f"(rerank score: {chunk['score']:.3f}, "
                          f"original rank: {orig_rank})")

            metrics = result['metrics']
            print(f"\n⏱️  Timing Breakdown:")
            print(f"  BM25 retrieval: {metrics['bm25_time_ms']:.1f}ms")
            print(f"  Dense retrieval: {metrics['dense_time_ms']:.1f}ms")
            print(f"  Hybrid retrieval: {metrics['hybrid_retrieval_time_ms']:.1f}ms")
            print(f"  Reranking: {metrics['reranking_time_ms']:.1f}ms")
            print(f"  Total retrieval: {metrics['retrieval_time_ms']:.1f}ms")
            print(f"  Generation: {metrics['generation_time_ms']:.0f}ms")
            print(f"  Total: {metrics['total_time_ms']:.0f}ms")

        if args.verbose:
            print(f"\n🔧 Config:")
            print(f"  LLM Model: {config.llm_model}")
            print(f"  Embeddings: {config.embedding_model}")
            print(f"  Reranker: {config.reranker_model}")
            print(f"  Temperature: {config.temperature}")
            print(f"  Top-K initial (per method): {args.top_k_initial}")
            print(f"  Top-K reranked (final): {args.top_k_reranked}")
            print(f"  RRF K: {args.rrf_k}")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
