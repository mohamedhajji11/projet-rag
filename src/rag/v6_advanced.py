#!/usr/bin/env python3
"""
RAG V6 — MMR + Query Expansion + Multi-Hop.

Phase 4 (Bonus): RAG Pipeline Variant 6
Extends V3 (BM25 + Dense + RRF) with three advanced retrieval techniques:

  1. Query Expansion  : LLM enrichit la requête avec des termes sémantiques
                        pour améliorer le recall BM25 et dense.

  2. MMR              : Maximal Marginal Relevance — sélectionne les chunks
                        les plus pertinents ET les plus diversifiés, évitant
                        la redondance dans le contexte envoyé au LLM.

  3. Multi-Hop        : Raisonnement en chaîne. Après un premier retrieval,
                        le LLM génère une sous-question de suivi pour combler
                        les lacunes d'information, puis on effectue un second
                        retrieval sur cette sous-question. Les deux ensembles
                        de chunks sont fusionnés via MMR.

Pipeline :
    Query → [Expansion] → [V3 Hybrid BM25+Dense+RRF] → [MMR]
          ↓
    [Multi-Hop Hop 1] LLM génère Q2
          ↓
    [V3 Hybrid sur Q2] → [MMR fusion globale] → Génération finale

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/rag/v6_advanced.py "Qu'est-ce que le RAG ?"
    python src/rag/v6_advanced.py --interactive
    python src/rag/v6_advanced.py "question" --json --verbose
    python src/rag/v6_advanced.py "question" --hops 2 --lambda 0.6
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
import math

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
class RAGV6Config:
    """RAG V6 configuration — MMR + Query Expansion + Multi-Hop."""

    # LLM / Embedding settings
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "mistral:7b-instruct"
    temperature: float = 0.0

    # Retrieval settings
    top_k_initial: int = 20   # Wide retrieval for MMR candidates
    top_k_final: int = 5      # Final chunks after MMR

    # RRF parameter
    rrf_k: float = 60.0

    # Query Expansion settings
    use_expansion: bool = True
    expand_terms: int = 5       # Number of expansion terms to generate

    # MMR settings
    mmr_lambda: float = 0.5    # λ: 1=pure relevance, 0=pure diversity
    use_mmr: bool = True

    # Multi-Hop settings
    use_multihop: bool = True
    num_hops: int = 2           # Number of retrieval hops (excluding first)
    hop_top_k: int = 10         # Candidates per hop

    # System prompt for final generation
    system_prompt: str = (
        "Tu es un assistant IA expert. Réponds uniquement en fonction du contexte fourni. "
        "Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant "
        "le numéro de la source entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...'). "
        "Si l'information n'est pas disponible dans le contexte, réponds: "
        "'Je ne dispose pas de cette information dans le corpus.'"
    )


# ============================================================================
# Query Expander
# ============================================================================

class QueryExpander:
    """LLM-based query expander.

    Generates additional search terms / synonyms to enrich the original
    query and improve recall in both BM25 (lexical) and dense retrieval.
    """

    EXPANSION_PROMPT = """Tu es un expert en recherche d'information.

Génère exactement {n} termes ou expressions clés supplémentaires pour enrichir la recherche documentaire sur la question suivante.
Ces termes doivent :
- Être des synonymes, termes connexes ou aspects liés à la question
- Aider à trouver des documents pertinents qui ne contiendraient pas exactement les mots de la question
- Être en français (ou en anglais si le domaine est technique)
- Être concis (1 à 4 mots chacun)

IMPORTANT: Réponds UNIQUEMENT avec les termes, un par ligne, sans numérotation ni explication.

Question: {question}

Termes d'expansion:"""

    def __init__(self, ollama_host: str = "http://localhost:11434",
                 llm_model: str = "mistral:7b-instruct",
                 expand_terms: int = 5):
        self.ollama_host = ollama_host
        self.llm_model = llm_model
        self.expand_terms = expand_terms
        from src.llm_client import LLMClient
        self.client = LLMClient(host=ollama_host)

    def expand(self, query: str) -> Tuple[str, List[str], float]:
        """Expand query with additional search terms.

        Args:
            query: Original user question

        Returns:
            (expanded_query_str, list_of_terms, expansion_time_ms)
        """
        start = time.perf_counter()
        terms = []

        prompt = self.EXPANSION_PROMPT.format(
            n=self.expand_terms,
            question=query
        )

        try:
            response = self.client.generate(
                model=self.llm_model,
                prompt=prompt,
                stream=False,
                options={
                    "temperature": 0.3,
                    "top_k": 40,
                    "top_p": 0.9,
                    "num_predict": 150,
                }
            )
            raw = response.get('response', '')
            terms = self._parse_terms(raw)
        except Exception as e:
            print(f"  ⚠ Query expansion failed: {e}")
            terms = []

        expansion_time_ms = (time.perf_counter() - start) * 1000

        # Build enriched query string
        if terms:
            expanded = f"{query} {' '.join(terms)}"
        else:
            expanded = query

        return expanded, terms, expansion_time_ms

    def _parse_terms(self, raw: str) -> List[str]:
        """Parse LLM output into clean term list."""
        lines = raw.strip().split('\n')
        terms = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Remove numbering
            cleaned = re.sub(r'^[\d]+[.\)]\s*', '', line)
            cleaned = re.sub(r'^[-•*]\s*', '', cleaned).strip()
            if cleaned and 2 <= len(cleaned) <= 60:
                terms.append(cleaned)
        return terms[:self.expand_terms]


# ============================================================================
# MMR Selector
# ============================================================================

class MMRSelector:
    """Maximal Marginal Relevance (MMR) chunk selector.

    Selects a diverse yet relevant subset of retrieved chunks.

    MMR score = λ × sim(q, dᵢ) - (1-λ) × max_{dⱼ ∈ S} sim(dᵢ, dⱼ)

    where:
      - sim(q, dᵢ)  = relevance of chunk i to query
      - sim(dᵢ, dⱼ) = text similarity between chunk i and already-selected j
      - λ            = trade-off parameter (1 = pure relevance, 0 = pure diversity)
      - S            = set of already selected chunks
    """

    def __init__(self, lambda_: float = 0.5):
        """
        Args:
            lambda_: MMR trade-off. 0.5 = balanced, 1.0 = pure relevance.
        """
        self.lambda_ = lambda_

    def _text_jaccard(self, text_a: str, text_b: str) -> float:
        """Jaccard similarity between two texts (token level).

        Fast approximation to cosine similarity for text diversity.
        """
        tokens_a = set(text_a.lower().split())
        tokens_b = set(text_b.lower().split())
        if not tokens_a or not tokens_b:
            return 0.0
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        return len(intersection) / len(union)

    def _relevance_score(self, chunk: Dict) -> float:
        """Normalize chunk relevance to [0, 1] range.

        Uses 'score' field (RRF score) or falls back to rank-based score.
        """
        raw = chunk.get('score', 0.0)
        # RRF scores are typically in range [0, 0.033] for single retriever
        # and up to ~0.066 for dual. Normalise to 0-1 using rank.
        rank = chunk.get('rank', 1)
        # Rank-based normalisation (rank 1 = best)
        rank_score = 1.0 / rank if rank > 0 else 0.0
        return rank_score

    def select(self, chunks: List[Dict], top_k: int) -> Tuple[List[Dict], List[float]]:
        """Select top_k chunks via MMR.

        Args:
            chunks: Candidate chunks with 'text', 'score', 'rank' fields
            top_k: Number of chunks to select

        Returns:
            (selected_chunks, mmr_scores)
        """
        if not chunks:
            return [], []

        top_k = min(top_k, len(chunks))
        selected_indices: List[int] = []
        remaining_indices = list(range(len(chunks)))
        mmr_scores: List[float] = []

        while len(selected_indices) < top_k and remaining_indices:
            best_idx = None
            best_mmr = float('-inf')

            for i in remaining_indices:
                # Relevance score (normalised to 0-1)
                relevance = self._relevance_score(chunks[i])

                # Redundancy: max similarity with already selected
                if selected_indices:
                    redundancy = max(
                        self._text_jaccard(chunks[i]['text'], chunks[j]['text'])
                        for j in selected_indices
                    )
                else:
                    redundancy = 0.0

                # MMR formula
                mmr = self.lambda_ * relevance - (1.0 - self.lambda_) * redundancy

                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = i

            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
            mmr_scores.append(best_mmr)

        # Build output, re-assigning ranks
        selected = []
        for new_rank, (orig_idx, mmr_s) in enumerate(
                zip(selected_indices, mmr_scores), 1):
            chunk = chunks[orig_idx].copy()
            chunk['mmr_score'] = round(mmr_s, 6)
            chunk['original_rank'] = chunk.get('rank', orig_idx + 1)
            chunk['rank'] = new_rank
            chunk['method'] = chunk.get('method', '') + '+MMR'
            selected.append(chunk)

        return selected, mmr_scores


# ============================================================================
# Multi-Hop Sub-Question Generator
# ============================================================================

class HopQuestionGenerator:
    """LLM-based follow-up question generator for multi-hop retrieval.

    Given the original question and the chunks retrieved so far,
    generates a targeted sub-question to retrieve missing information.
    """

    HOP_PROMPT = """Tu es un assistant de recherche expert.

Question originale: {question}

Informations déjà trouvées (résumé du contexte actuel):
{context_summary}

Sur la base de ces informations, quelle question de suivi précise permettrait de trouver des informations complémentaires importantes pour répondre complètement à la question originale ?

IMPORTANT: Réponds UNIQUEMENT avec la question de suivi, sans explication.

Question de suivi:"""

    def __init__(self, ollama_host: str = "http://localhost:11434",
                 llm_model: str = "mistral:7b-instruct"):
        self.ollama_host = ollama_host
        self.llm_model = llm_model
        from src.llm_client import LLMClient
        self.client = LLMClient(host=ollama_host)

    def generate_hop_question(self, original_query: str,
                               current_chunks: List[Dict]) -> Tuple[str, float]:
        """Generate a follow-up question based on current context.

        Args:
            original_query: The user's original question
            current_chunks: Chunks retrieved so far

        Returns:
            (hop_question, generation_time_ms)
        """
        start = time.perf_counter()

        # Build a brief context summary (first 200 chars per chunk)
        context_lines = []
        for i, chunk in enumerate(current_chunks[:5], 1):
            text = chunk.get('text', '')[:200].replace('\n', ' ')
            context_lines.append(f"[{i}] {text}...")
        context_summary = '\n'.join(context_lines) if context_lines else "(aucun contexte)"

        prompt = self.HOP_PROMPT.format(
            question=original_query,
            context_summary=context_summary
        )

        hop_question = ""
        try:
            response = self.client.generate(
                model=self.llm_model,
                prompt=prompt,
                stream=False,
                options={
                    "temperature": 0.2,
                    "top_k": 30,
                    "top_p": 0.9,
                    "num_predict": 80,
                }
            )
            raw = response.get('response', '').strip()
            # Clean up
            hop_question = re.sub(r'^(Question\s*de\s*suivi\s*:\s*)', '', raw,
                                  flags=re.IGNORECASE).strip()
            hop_question = hop_question.strip('"\'')
        except Exception as e:
            print(f"  ⚠ Hop question generation failed: {e}")
            hop_question = original_query  # Fallback: repeat original

        gen_time_ms = (time.perf_counter() - start) * 1000
        return hop_question, gen_time_ms


# ============================================================================
# Multi-Hop Retriever
# ============================================================================

class MultiHopRetriever:
    """Orchestrates multi-hop retrieval with MMR and query expansion.

    Full pipeline:
        1. Query Expansion → enriched query
        2. V3 Hybrid Retrieval (BM25 + Dense + RRF) → wide candidates
        3. MMR selection → diverse top-k
        4. For each hop:
           a. LLM generates follow-up question
           b. V3 Hybrid Retrieval on follow-up
           c. Merge with existing chunks pool
           d. MMR re-selection on full pool
        5. Return final MMR-selected chunks
    """

    def __init__(self, index_dir: Path = Path("data/index"),
                 config: RAGV6Config = None):
        self.config = config or RAGV6Config()

        # Build V3 config
        v3_config = V3RAGConfig(
            ollama_host=self.config.ollama_host,
            embedding_model=self.config.embedding_model,
            llm_model=self.config.llm_model,
            temperature=self.config.temperature,
            top_k_initial=self.config.top_k_initial,
            top_k_final=self.config.top_k_initial,  # Get all candidates
            rrf_k=self.config.rrf_k,
        )
        self.hybrid_retriever = HybridRetriever(index_dir, v3_config)

        # Sub-components
        self.expander = QueryExpander(
            ollama_host=self.config.ollama_host,
            llm_model=self.config.llm_model,
            expand_terms=self.config.expand_terms
        )
        self.mmr = MMRSelector(lambda_=self.config.mmr_lambda)
        self.hop_generator = HopQuestionGenerator(
            ollama_host=self.config.ollama_host,
            llm_model=self.config.llm_model
        )

    def _retrieve(self, query: str, top_k: int,
                  selected_files: List[str] = None) -> Tuple[List[Dict], Dict]:
        """Single-pass V3 hybrid retrieval."""
        return self.hybrid_retriever.retrieve(
            query,
            top_k_initial=top_k,
            top_k_final=top_k,
            selected_files=selected_files
        )

    def _merge_dedup(self, pool: List[Dict], new_chunks: List[Dict]) -> List[Dict]:
        """Merge two chunk lists, deduplicating by chunk_id."""
        seen = {c['chunk_id'] for c in pool}
        merged = pool.copy()
        for chunk in new_chunks:
            if chunk['chunk_id'] not in seen:
                merged.append(chunk)
                seen.add(chunk['chunk_id'])
        return merged

    def retrieve(self, query: str,
                 selected_files: List[str] = None) -> Tuple[List[Dict], Dict]:
        """Full V6 retrieval pipeline.

        Returns:
            (final_chunks, timing_and_meta_dict)
        """
        timings = {}
        meta = {
            'expansion_terms': [],
            'hop_questions': [],
            'total_candidates': 0,
        }

        # ----------------------------------------------------------------
        # Step 1: Query Expansion
        # ----------------------------------------------------------------
        if self.config.use_expansion:
            expanded_query, terms, exp_time = self.expander.expand(query)
            timings['expansion_ms'] = exp_time
            meta['expansion_terms'] = terms
        else:
            expanded_query = query
            timings['expansion_ms'] = 0.0
            meta['expansion_terms'] = []

        # ----------------------------------------------------------------
        # Step 2: Initial V3 Hybrid Retrieval on expanded query
        # ----------------------------------------------------------------
        t0 = time.perf_counter()
        hop0_chunks, hop0_timing = self._retrieve(
            expanded_query, self.config.top_k_initial, selected_files
        )
        timings['hop0_retrieval_ms'] = (time.perf_counter() - t0) * 1000
        timings['hop0_bm25_ms'] = hop0_timing.get('bm25_ms', 0)
        timings['hop0_dense_ms'] = hop0_timing.get('dense_ms', 0)

        # Pool of all candidates
        chunk_pool = hop0_chunks.copy()

        # ----------------------------------------------------------------
        # Step 3: Multi-Hop — generate follow-up questions and retrieve
        # ----------------------------------------------------------------
        hop_times = []
        hop_gen_times = []

        if self.config.use_multihop:
            # Run MMR on initial pool to give the LLM the best context
            current_selection, _ = self.mmr.select(
                chunk_pool, min(self.config.top_k_final, len(chunk_pool))
            )

            for hop_idx in range(self.config.num_hops):
                # Generate sub-question
                hop_q, gen_time = self.hop_generator.generate_hop_question(
                    query, current_selection
                )
                hop_gen_times.append(gen_time)
                meta['hop_questions'].append(hop_q)

                # Retrieve for sub-question (using original non-expanded query base
                # combined with hop question for better precision)
                hop_query = hop_q
                t_hop = time.perf_counter()
                new_chunks, _ = self._retrieve(
                    hop_query, self.config.hop_top_k, selected_files
                )
                hop_times.append((time.perf_counter() - t_hop) * 1000)

                # Merge into pool (dedup)
                chunk_pool = self._merge_dedup(chunk_pool, new_chunks)

                # Update current selection for next hop's context
                current_selection, _ = self.mmr.select(
                    chunk_pool,
                    min(self.config.top_k_final, len(chunk_pool))
                )

        timings['hop_retrieval_ms_list'] = hop_times
        timings['hop_gen_ms_list'] = hop_gen_times
        timings['multihop_total_ms'] = sum(hop_times) + sum(hop_gen_times)

        meta['total_candidates'] = len(chunk_pool)

        # ----------------------------------------------------------------
        # Step 4: Final MMR selection on complete pool
        # ----------------------------------------------------------------
        t_mmr = time.perf_counter()
        if self.config.use_mmr:
            final_chunks, mmr_scores = self.mmr.select(
                chunk_pool, self.config.top_k_final
            )
        else:
            # No MMR: just take top-k by score
            chunk_pool_sorted = sorted(
                chunk_pool, key=lambda c: c.get('score', 0), reverse=True
            )
            final_chunks = chunk_pool_sorted[:self.config.top_k_final]
            for new_rank, chunk in enumerate(final_chunks, 1):
                chunk['rank'] = new_rank
        timings['mmr_ms'] = (time.perf_counter() - t_mmr) * 1000

        # Aggregate total retrieval time
        timings['total_retrieval_ms'] = (
            timings['expansion_ms'] +
            timings['hop0_retrieval_ms'] +
            timings['multihop_total_ms'] +
            timings['mmr_ms']
        )
        timings.update(meta)

        return final_chunks, timings


# ============================================================================
# RAG V6 Pipeline
# ============================================================================

class RAGV6:
    """RAG V6 — MMR + Query Expansion + Multi-Hop."""

    def __init__(self, config: RAGV6Config = None,
                 index_dir: Path = Path("data/index")):
        self.config = config or RAGV6Config()
        self.retriever = MultiHopRetriever(index_dir, self.config)
        from src.llm_client import LLMClient
        self.ollama_client = LLMClient(host=self.config.ollama_host)

    def retrieve(self, query: str,
                 selected_files: List[str] = None) -> Dict:
        """Retrieve chunks via V6 pipeline.

        Returns:
            Dict with chunks and retrieval metrics
        """
        chunks, timing = self.retriever.retrieve(query, selected_files)

        return {
            'chunks': chunks,
            'retrieval_time_ms': timing['total_retrieval_ms'],
            'expansion_time_ms': timing['expansion_ms'],
            'hop0_retrieval_time_ms': timing['hop0_retrieval_ms'],
            'multihop_time_ms': timing['multihop_total_ms'],
            'mmr_time_ms': timing['mmr_ms'],
            'chunks_retrieved': len(chunks),
            'total_candidates': timing.get('total_candidates', 0),
            'expansion_terms': timing.get('expansion_terms', []),
            'hop_questions': timing.get('hop_questions', []),
            'top_k_initial': self.config.top_k_initial,
            'top_k_final': self.config.top_k_final,
            'mmr_lambda': self.config.mmr_lambda,
            'num_hops': self.config.num_hops,
        }

    def generate(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate answer from V6 retrieved chunks.

        Args:
            query: User question
            chunks: MMR-selected diverse chunks

        Returns:
            Dict with answer and generation metrics
        """
        start_time = time.perf_counter()

        # Build context
        context_text = "\n\n".join([
            f"[Source {i}]: [{chunk['source_file']}]\n{chunk['text']}"
            for i, chunk in enumerate(chunks, 1)
        ])

        prompt = f"""Contexte:
{context_text}

Question: {query}

Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources sous forme de numéros entre crochets (ex: [1], [2]).
"""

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

    def answer(self, query: str,
               selected_files: List[str] = None) -> Dict:
        """Complete RAG V6 pipeline: expand + multihop + MMR + generate.

        Args:
            query: User question
            selected_files: Optional list of file names to filter by

        Returns:
            Complete result dict
        """
        total_start = time.perf_counter()

        # Step 1: Multi-hop retrieval with expansion + MMR
        retrieval_result = self.retrieve(query, selected_files)

        # Step 2: Generate
        generation_result = self.generate(query, retrieval_result['chunks'])

        total_time_ms = (time.perf_counter() - total_start) * 1000

        return {
            'variant': 'V6_MMR_EXPANSION_MULTIHOP',
            'question': query,
            'answer': generation_result['answer'],
            'chunks': retrieval_result['chunks'],
            'expansion_terms': retrieval_result['expansion_terms'],
            'hop_questions': retrieval_result['hop_questions'],
            'metrics': {
                'expansion_time_ms': retrieval_result['expansion_time_ms'],
                'hop0_retrieval_time_ms': retrieval_result['hop0_retrieval_time_ms'],
                'multihop_time_ms': retrieval_result['multihop_time_ms'],
                'mmr_time_ms': retrieval_result['mmr_time_ms'],
                'retrieval_time_ms': retrieval_result['retrieval_time_ms'],
                'generation_time_ms': generation_result['generation_time_ms'],
                'total_time_ms': total_time_ms,
                'chunks_retrieved': retrieval_result['chunks_retrieved'],
                'total_candidates': retrieval_result['total_candidates'],
                'top_k_initial': retrieval_result['top_k_initial'],
                'top_k_final': retrieval_result['top_k_final'],
                'mmr_lambda': retrieval_result['mmr_lambda'],
                'num_hops': retrieval_result['num_hops'],
                'temperature': self.config.temperature,
            },
            'timestamp': datetime.now().isoformat()
        }


# ============================================================================
# CLI Interface
# ============================================================================

def _print_result(result: Dict, verbose: bool = False):
    """Pretty-print a V6 result."""
    # Expansion terms
    if result.get('expansion_terms'):
        print(f"\n🔍 Query Expansion ({len(result['expansion_terms'])} termes):")
        for term in result['expansion_terms']:
            print(f"   + {term}")

    # Hop questions
    if result.get('hop_questions'):
        print(f"\n🔗 Multi-Hop ({len(result['hop_questions'])} sous-question(s)):")
        for i, q in enumerate(result['hop_questions'], 1):
            print(f"   Hop {i}: {q}")

    print(f"\n📌 Réponse:\n{result['answer']}")

    if result['chunks']:
        print(f"\n📚 Sources ({len(result['chunks'])}) "
              f"[{result['metrics']['total_candidates']} candidats → MMR → {len(result['chunks'])}]:")
        for chunk in result['chunks']:
            mmr_s = chunk.get('mmr_score', 0)
            orig_r = chunk.get('original_rank', '?')
            print(f"  [{chunk['rank']}] {chunk['source_file']} "
                  f"(MMR: {mmr_s:.4f}, rang original: {orig_r})")

    m = result['metrics']
    print(f"\n⏱️  Timing Breakdown:")
    print(f"  Query Expansion:   {m['expansion_time_ms']:.0f} ms")
    print(f"  Retrieval initial: {m['hop0_retrieval_time_ms']:.0f} ms")
    print(f"  Multi-Hop total:   {m['multihop_time_ms']:.0f} ms")
    print(f"  MMR sélection:     {m['mmr_time_ms']:.1f} ms")
    print(f"  ─── Retrieval:     {m['retrieval_time_ms']:.0f} ms")
    print(f"  Génération:        {m['generation_time_ms']:.0f} ms")
    print(f"  ═══ TOTAL:         {m['total_time_ms']:.0f} ms")

    if verbose:
        print(f"\n🔧 Config:")
        print(f"  LLM: {result.get('variant')}")
        print(f"  MMR λ: {m['mmr_lambda']}")
        print(f"  Hops: {m['num_hops']}")
        print(f"  Top-K initial: {m['top_k_initial']}")
        print(f"  Top-K final: {m['top_k_final']}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG V6 — MMR + Query Expansion + Multi-Hop",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/rag/v6_advanced.py "Qu'est-ce que le RAG ?"
  python src/rag/v6_advanced.py --interactive
  python src/rag/v6_advanced.py "question" --json
  python src/rag/v6_advanced.py "question" --hops 2 --mmr-lambda 0.6 --verbose
  python src/rag/v6_advanced.py "question" --no-expansion --no-multihop  (MMR only)
        """
    )

    parser.add_argument('question', nargs='?', default=None,
                        help='Question to answer')
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='Interactive mode')
    parser.add_argument('--json', '-j', action='store_true',
                        help='Output as JSON')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output with config details')

    # Retrieval params
    parser.add_argument('--top-k-initial', type=int, default=20,
                        help='Initial candidates (default: 20)')
    parser.add_argument('--top-k-final', type=int, default=5,
                        help='Final chunks after MMR (default: 5)')
    parser.add_argument('--rrf-k', type=float, default=60.0,
                        help='RRF parameter (default: 60.0)')

    # MMR params
    parser.add_argument('--mmr-lambda', type=float, default=0.5,
                        help='MMR λ: 1=relevance, 0=diversity (default: 0.5)')
    parser.add_argument('--no-mmr', action='store_true',
                        help='Disable MMR (use raw score ranking)')

    # Expansion params
    parser.add_argument('--expand-terms', type=int, default=5,
                        help='Number of expansion terms (default: 5)')
    parser.add_argument('--no-expansion', action='store_true',
                        help='Disable query expansion')

    # Multi-hop params
    parser.add_argument('--hops', type=int, default=2,
                        help='Number of retrieval hops (default: 2)')
    parser.add_argument('--hop-top-k', type=int, default=10,
                        help='Candidates per hop (default: 10)')
    parser.add_argument('--no-multihop', action='store_true',
                        help='Disable multi-hop retrieval')

    # System
    parser.add_argument('--ollama-host', default='http://localhost:11434',
                        help='Ollama server URL')
    parser.add_argument('--index-dir', default='data/index',
                        help='Index directory')

    args = parser.parse_args()

    config = RAGV6Config(
        ollama_host=args.ollama_host,
        top_k_initial=args.top_k_initial,
        top_k_final=args.top_k_final,
        rrf_k=args.rrf_k,
        mmr_lambda=args.mmr_lambda,
        use_mmr=not args.no_mmr,
        expand_terms=args.expand_terms,
        use_expansion=not args.no_expansion,
        num_hops=args.hops,
        hop_top_k=args.hop_top_k,
        use_multihop=not args.no_multihop,
    )

    print("\n" + "=" * 70)
    print("🧠 RAG V6 — MMR + Query Expansion + Multi-Hop")
    print("=" * 70)
    print(f"  Expansion:  {'✓ activée' if config.use_expansion else '✗ désactivée'} "
          f"({config.expand_terms} termes)")
    print(f"  MMR:        {'✓ activé' if config.use_mmr else '✗ désactivé'} "
          f"(λ={config.mmr_lambda})")
    print(f"  Multi-Hop:  {'✓ activé' if config.use_multihop else '✗ désactivé'} "
          f"({config.num_hops} hop(s))")
    print(f"  Pipeline:   Expansion → V3 Hybrid (×{config.num_hops + 1}) → MMR → top {config.top_k_final}")

    try:
        rag = RAGV6(config, Path(args.index_dir))
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        print("Assurez-vous d'avoir lancé: python src/ingestion/index_corpus.py")
        sys.exit(1)

    # Interactive mode
    if args.interactive:
        print("\n💬 Mode interactif (tapez 'quit' pour quitter)\n")
        while True:
            try:
                query = input("Question: ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if not query:
                    continue

                result = rag.answer(query)
                _print_result(result, args.verbose)
                print()

            except KeyboardInterrupt:
                print("\n\nAu revoir !")
                break
            except Exception as e:
                print(f"Erreur: {e}")

    # Single question mode
    elif args.question:
        result = rag.answer(args.question)

        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            _print_result(result, args.verbose)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
