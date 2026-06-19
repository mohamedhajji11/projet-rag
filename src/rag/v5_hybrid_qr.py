#!/usr/bin/env python3
"""
RAG V5 — Hybrid Retrieval + Query Rewriting.

Phase 3: RAG Pipeline Variant 5 (Bonus)
Extends V3 (BM25 + Dense + RRF) with LLM-based query rewriting.
The LLM generates 3 reformulations of the original query, retrieves
using V3 for each, and fuses all results via multi-query RRF.

Hypothesis: V5 should improve recall/robustness by querying with
multiple perspectives of the same question.

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/rag/v5_hybrid_qr.py "Qu'est-ce que le RAG ?"
    python src/rag/v5_hybrid_qr.py --interactive
    python src/rag/v5_hybrid_qr.py "question" --json --verbose
"""

import os
import sys
import json
import re
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from dataclasses import dataclass
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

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

import sqlite3

# Import V3 hybrid retriever
try:
    from src.rag.v3_hybrid import HybridRetriever, RAGConfig as V3RAGConfig
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.rag.v3_hybrid import HybridRetriever, RAGConfig as V3RAGConfig

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class RAGV5Config:
    """RAG V5 configuration — extends V3 with query rewriting settings."""
    # LLM / Embedding settings
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "mistral:7b-instruct"
    temperature: float = 0.0

    # Retrieval settings
    top_k_initial: int = 10   # Top-k per retriever per query
    top_k_final: int = 5      # Final top-k after multi-query fusion
    rrf_k: float = 60.0       # RRF parameter

    # Query rewriting settings
    num_rewrites: int = 3     # Number of query reformulations
    rewrite_temperature: float = 0.7  # Higher temperature for diversity

    # System prompt for generation
    system_prompt: str = (
        "Tu es un assistant IA expert. Réponds uniquement en fonction du contexte fourni. "
        "Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant le numéro de la source entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...'). "
        "Si l'information n'est pas disponible dans le contexte, réponds: "
        "'Je ne dispose pas de cette information dans le corpus.'"
    )

# ============================================================================
# Query Rewriter
# ============================================================================

class QueryRewriter:
    """LLM-based query rewriter for multi-query retrieval.

    Generates multiple reformulations of the original question
    to capture different angles and improve recall.
    """

    REWRITE_PROMPT = """Tu es un assistant spécialisé en reformulation de questions.

Génère exactement {num_rewrites} reformulations différentes de la question suivante.
Chaque reformulation doit :
- Garder le même sens et la même intention
- Utiliser des mots ou structures différentes
- Couvrir différents aspects de la question
- Être en français

IMPORTANT: Réponds UNIQUEMENT avec les reformulations, une par ligne, numérotées.
N'ajoute aucune explication ou texte supplémentaire.

Question originale: {question}

Reformulations:"""

    def __init__(self, ollama_host: str = "http://localhost:11434",
                 llm_model: str = "mistral:7b-q4_K_M",
                 num_rewrites: int = 3,
                 temperature: float = 0.7):
        """Initialize query rewriter.

        Args:
            ollama_host: Ollama server URL
            llm_model: LLM model name
            num_rewrites: Number of reformulations to generate
            temperature: Temperature for diverse generation
        """
        self.ollama_host = ollama_host
        self.llm_model = llm_model
        self.num_rewrites = num_rewrites
        self.temperature = temperature
        from src.llm_client import LLMClient
        self.client = LLMClient(host=ollama_host)

    def rewrite(self, query: str) -> Tuple[List[str], float]:
        """Generate query reformulations.

        Args:
            query: Original user question

        Returns:
            (list_of_reformulations, rewriting_time_ms)
        """
        start_time = time.perf_counter()

        prompt = self.REWRITE_PROMPT.format(
            num_rewrites=self.num_rewrites,
            question=query
        )

        try:
            response = self.client.generate(
                model=self.llm_model,
                prompt=prompt,
                stream=False,
                options={
                    "temperature": self.temperature,
                    "top_k": 50,
                    "top_p": 0.95,
                    "num_predict": 300,
                }
            )

            raw_text = response.get('response', '')
            reformulations = self._parse_reformulations(raw_text)

        except Exception as e:
            print(f"  ⚠ Query rewriting failed: {e}")
            reformulations = []

        rewriting_time_ms = (time.perf_counter() - start_time) * 1000

        # Ensure we have exactly num_rewrites reformulations
        # Pad with variations if LLM didn't generate enough
        while len(reformulations) < self.num_rewrites:
            reformulations.append(query)  # Fallback: use original

        return reformulations[:self.num_rewrites], rewriting_time_ms

    def _parse_reformulations(self, raw_text: str) -> List[str]:
        """Parse LLM output into clean reformulations.

        Handles numbered lists (1. ..., 2. ...) and plain lines.
        """
        lines = raw_text.strip().split('\n')
        reformulations = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Remove common numbering patterns
            # "1. question" -> "question"
            # "1) question" -> "question"
            # "- question" -> "question"
            cleaned = re.sub(r'^[\d]+[.\)]\s*', '', line)
            cleaned = re.sub(r'^[-•*]\s*', '', cleaned)
            cleaned = cleaned.strip()

            if cleaned and len(cleaned) > 5:  # Min length filter
                reformulations.append(cleaned)

        return reformulations

# ============================================================================
# Multi-Query Retriever
# ============================================================================

class MultiQueryRetriever:
    """Retriever that rewrites queries and fuses multi-query results."""

    def __init__(self, index_dir: Path = Path("data/index"),
                 config: RAGV5Config = None):
        """Initialize multi-query retriever.

        Args:
            index_dir: Path to indexed corpus
            config: V5 configuration
        """
        self.config = config or RAGV5Config()

        # Build V3 config for hybrid retriever
        v3_config = V3RAGConfig(
            ollama_host=self.config.ollama_host,
            embedding_model=self.config.embedding_model,
            llm_model=self.config.llm_model,
            temperature=self.config.temperature,
            top_k_initial=self.config.top_k_initial,
            top_k_final=self.config.top_k_initial,
            rrf_k=self.config.rrf_k,
        )

        # Initialize hybrid retriever (V3)
        self.hybrid_retriever = HybridRetriever(index_dir, v3_config)

        # Initialize query rewriter
        self.query_rewriter = QueryRewriter(
            ollama_host=self.config.ollama_host,
            llm_model=self.config.llm_model,
            num_rewrites=self.config.num_rewrites,
            temperature=self.config.rewrite_temperature,
        )

    def _retrieve_single(self, query: str, selected_files: List[str] = None) -> Tuple[List[Dict], Dict]:
        """Retrieve for a single query using V3 hybrid."""
        return self.hybrid_retriever.retrieve(
            query,
            top_k_initial=self.config.top_k_initial,
            top_k_final=self.config.top_k_initial,
            selected_files=selected_files
        )

    def _multi_query_rrf_fusion(self, all_results: List[List[Dict]],
                                 k: float = 60.0) -> List[Dict]:
        """Fuse results from multiple queries via RRF.

        Each query contributes its own ranking. Chunks appearing
        in multiple query results get boosted.

        Args:
            all_results: List of chunk lists (one per query)
            k: RRF parameter

        Returns:
            Fused and re-ranked chunks
        """
        rrf_scores = defaultdict(float)
        chunk_info = {}

        for query_idx, chunks in enumerate(all_results):
            for chunk in chunks:
                chunk_id = chunk['chunk_id']
                rrf_scores[chunk_id] += 1.0 / (k + chunk['rank'])

                if chunk_id not in chunk_info:
                    chunk_info[chunk_id] = chunk.copy()
                    chunk_info[chunk_id]['query_hits'] = 1
                else:
                    chunk_info[chunk_id]['query_hits'] = \
                        chunk_info[chunk_id].get('query_hits', 0) + 1

        # Sort by fused RRF score
        sorted_ids = sorted(
            rrf_scores.keys(),
            key=lambda x: rrf_scores[x],
            reverse=True
        )

        fused_chunks = []
        for new_rank, chunk_id in enumerate(sorted_ids, 1):
            chunk = chunk_info[chunk_id]
            chunk['score'] = rrf_scores[chunk_id]
            chunk['rank'] = new_rank
            chunk['method'] = 'MULTI_QUERY_RRF'
            fused_chunks.append(chunk)

        return fused_chunks

    def retrieve(self, query: str, top_k: int = None, selected_files: List[str] = None) -> Tuple[List[Dict], Dict]:
        """Multi-query retrieval pipeline.

        1. Rewrite query into multiple reformulations
        2. Retrieve for each query (parallel)
        3. Fuse via multi-query RRF
        4. Return top-k final results

        Returns:
            (fused_chunks, timing_dict)
        """
        top_k = top_k or self.config.top_k_final

        # Step 1: Query rewriting
        reformulations, rewriting_time_ms = self.query_rewriter.rewrite(query)

        # Build full query list: original + reformulations
        all_queries = [query] + reformulations

        # Step 2: Parallel retrieval for all queries
        retrieval_start = time.perf_counter()
        all_results = []
        all_timings = []

        with ThreadPoolExecutor(max_workers=min(4, len(all_queries))) as executor:
            futures = {
                executor.submit(self._retrieve_single, q, selected_files): i
                for i, q in enumerate(all_queries)
            }

            for future in as_completed(futures):
                idx = futures[future]
                try:
                    chunks, timing = future.result()
                    all_results.append((idx, chunks))
                    all_timings.append(timing)
                except Exception as e:
                    print(f"  ⚠ Retrieval failed for query {idx}: {e}")
                    all_results.append((idx, []))

        # Sort results by query index to maintain order
        all_results.sort(key=lambda x: x[0])
        chunk_lists = [chunks for _, chunks in all_results]

        retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000

        # Step 3: Multi-query RRF fusion
        fusion_start = time.perf_counter()
        fused_chunks = self._multi_query_rrf_fusion(chunk_lists, self.config.rrf_k)
        fusion_time_ms = (time.perf_counter() - fusion_start) * 1000

        # Keep top_k final
        final_chunks = fused_chunks[:top_k]

        # Aggregate timing
        avg_bm25 = sum(t.get('bm25_ms', 0) for t in all_timings) / max(len(all_timings), 1)
        avg_dense = sum(t.get('dense_ms', 0) for t in all_timings) / max(len(all_timings), 1)

        timing = {
            'rewriting_ms': rewriting_time_ms,
            'retrieval_ms': retrieval_time_ms,
            'fusion_ms': fusion_time_ms,
            'avg_bm25_ms': avg_bm25,
            'avg_dense_ms': avg_dense,
            'total_retrieval_ms': rewriting_time_ms + retrieval_time_ms + fusion_time_ms,
            'num_queries': len(all_queries),
            'reformulations': reformulations,
        }

        return final_chunks, timing

# ============================================================================
# RAG V5 Pipeline
# ============================================================================

class RAGV5:
    """RAG V5 — Hybrid Retrieval + Query Rewriting."""

    def __init__(self, config: RAGV5Config = None,
                 index_dir: Path = Path("data/index")):
        """Initialize RAG V5 pipeline.

        Args:
            config: V5 configuration
            index_dir: Path to indexed corpus
        """
        self.config = config or RAGV5Config()
        self.retriever = MultiQueryRetriever(index_dir, self.config)
        from src.llm_client import LLMClient
        self.ollama_client = LLMClient(host=self.config.ollama_host)

    def retrieve(self, query: str, selected_files: List[str] = None) -> Dict:
        """Retrieve chunks via multi-query hybrid retrieval.

        Returns:
            Dict with chunks and retrieval metrics
        """
        chunks, timing = self.retriever.retrieve(
            query, self.config.top_k_final, selected_files
        )

        return {
            'chunks': chunks,
            'retrieval_time_ms': timing['total_retrieval_ms'],
            'rewriting_time_ms': timing['rewriting_ms'],
            'multi_retrieval_time_ms': timing['retrieval_ms'],
            'fusion_time_ms': timing['fusion_ms'],
            'avg_bm25_time_ms': timing['avg_bm25_ms'],
            'avg_dense_time_ms': timing['avg_dense_ms'],
            'chunks_retrieved': len(chunks),
            'num_queries': timing['num_queries'],
            'reformulations': timing['reformulations'],
            'top_k_initial': self.config.top_k_initial,
            'top_k_final': self.config.top_k_final,
            'rrf_k': self.config.rrf_k,
        }

    def generate(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate answer from retrieved chunks.

        Args:
            query: User question
            chunks: Retrieved chunks from multi-query fusion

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
        """Complete RAG V5 pipeline: rewrite + multi-retrieve + generate.

        Args:
            query: User question
            selected_files: Optional list of file names to filter by

        Returns:
            Complete result dict
        """
        total_start = time.perf_counter()

        # Step 1: Multi-query retrieval (rewrite + retrieve + fuse)
        retrieval_result = self.retrieve(query, selected_files)

        # Step 2: Generate
        generation_result = self.generate(query, retrieval_result['chunks'])

        total_time_ms = (time.perf_counter() - total_start) * 1000

        return {
            'variant': 'V5_HYBRID_QUERY_REWRITING',
            'question': query,
            'answer': generation_result['answer'],
            'chunks': retrieval_result['chunks'],
            'reformulations': retrieval_result['reformulations'],
            'metrics': {
                'rewriting_time_ms': retrieval_result['rewriting_time_ms'],
                'multi_retrieval_time_ms': retrieval_result['multi_retrieval_time_ms'],
                'fusion_time_ms': retrieval_result['fusion_time_ms'],
                'avg_bm25_time_ms': retrieval_result['avg_bm25_time_ms'],
                'avg_dense_time_ms': retrieval_result['avg_dense_time_ms'],
                'retrieval_time_ms': retrieval_result['retrieval_time_ms'],
                'generation_time_ms': generation_result['generation_time_ms'],
                'total_time_ms': total_time_ms,
                'chunks_retrieved': retrieval_result['chunks_retrieved'],
                'num_queries': retrieval_result['num_queries'],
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
        description="RAG V5 — Hybrid Retrieval + Query Rewriting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/rag/v5_hybrid_qr.py "Qu'est-ce que le RAG ?"
  python src/rag/v5_hybrid_qr.py --interactive
  python src/rag/v5_hybrid_qr.py "question" --json
  python src/rag/v5_hybrid_qr.py "question" --verbose --num-rewrites 5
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
    parser.add_argument('--num-rewrites', type=int, default=3,
                       help='Number of query reformulations (default: 3)')
    parser.add_argument('--rrf-k', type=float, default=60.0,
                       help='RRF parameter (default: 60.0)')
    parser.add_argument('--ollama-host', default='http://localhost:11434',
                       help='Ollama server URL')
    parser.add_argument('--index-dir', default='data/index',
                       help='Index directory')

    args = parser.parse_args()

    # Configure
    config = RAGV5Config(
        ollama_host=args.ollama_host,
        top_k_initial=args.top_k_initial,
        top_k_final=args.top_k_final,
        num_rewrites=args.num_rewrites,
        rrf_k=args.rrf_k,
    )

    print("\n" + "="*70)
    print("✏️  RAG V5 — Hybrid Retrieval + Query Rewriting")
    print("="*70)
    print(f"  Rewrites: {config.num_rewrites} reformulations per query")
    print(f"  Pipeline: Rewrite → V3 Hybrid × {config.num_rewrites + 1} → Multi-Query RRF → top {config.top_k_final}")

    try:
        rag = RAGV5(config, Path(args.index_dir))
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

                # Show reformulations
                if result.get('reformulations'):
                    print(f"\n📝 Reformulations:")
                    for i, r in enumerate(result['reformulations'], 1):
                        print(f"  {i}. {r}")

                print(f"\n📌 Answer:\n{result['answer']}")

                if result['chunks']:
                    print(f"\n📚 Sources ({len(result['chunks'])}):")
                    for chunk in result['chunks']:
                        hits = chunk.get('query_hits', 1)
                        print(f"  [{chunk['rank']}] {chunk['source_file']} "
                              f"(RRF: {chunk['score']:.4f}, "
                              f"matched {hits}/{result['metrics']['num_queries']} queries)")

                metrics = result['metrics']
                print(f"\n⏱️  Timing Breakdown:")
                print(f"  Query rewriting: {metrics['rewriting_time_ms']:.0f}ms")
                print(f"  Multi-retrieval ({metrics['num_queries']} queries): {metrics['multi_retrieval_time_ms']:.0f}ms")
                print(f"  RRF fusion: {metrics['fusion_time_ms']:.1f}ms")
                print(f"  Total retrieval: {metrics['retrieval_time_ms']:.0f}ms")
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
            # Show reformulations
            if result.get('reformulations'):
                print(f"\n📝 Query Reformulations:")
                for i, r in enumerate(result['reformulations'], 1):
                    print(f"  {i}. {r}")

            print(f"\n📌 Answer:\n{result['answer']}")

            if result['chunks']:
                print(f"\n📚 Sources ({len(result['chunks'])}):")
                for chunk in result['chunks']:
                    hits = chunk.get('query_hits', 1)
                    print(f"  [{chunk['rank']}] {chunk['source_file']} "
                          f"(RRF: {chunk['score']:.4f}, "
                          f"matched {hits}/{result['metrics']['num_queries']} queries)")

            metrics = result['metrics']
            print(f"\n⏱️  Timing Breakdown:")
            print(f"  Query rewriting: {metrics['rewriting_time_ms']:.0f}ms")
            print(f"  Multi-retrieval ({metrics['num_queries']} queries): {metrics['multi_retrieval_time_ms']:.0f}ms")
            print(f"  RRF fusion: {metrics['fusion_time_ms']:.1f}ms")
            print(f"  Total retrieval: {metrics['retrieval_time_ms']:.0f}ms")
            print(f"  Generation: {metrics['generation_time_ms']:.0f}ms")
            print(f"  Total: {metrics['total_time_ms']:.0f}ms")

        if args.verbose:
            print(f"\n🔧 Config:")
            print(f"  LLM Model: {config.llm_model}")
            print(f"  Embeddings: {config.embedding_model}")
            print(f"  Temperature: {config.temperature}")
            print(f"  Rewrites: {config.num_rewrites}")
            print(f"  Top-K initial: {args.top_k_initial}")
            print(f"  Top-K final: {args.top_k_final}")
            print(f"  RRF K: {args.rrf_k}")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
