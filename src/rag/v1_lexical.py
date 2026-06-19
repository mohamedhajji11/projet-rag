#!/usr/bin/env python3
"""
V1 — RAG Lexical (BM25 only).

Baseline pipeline using only lexical retrieval via BM25.
No embeddings, no reranking.

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/rag/v1_lexical.py "Qu'est-ce que le RAG ?"
    python src/rag/v1_lexical.py --interactive
    python src/rag/v1_lexical.py --top-k 3 --temperature 0
"""

import os
import sys
import time
import json
import pickle
import argparse
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

try:
    from dotenv import load_dotenv
    import ollama
    import chromadb
except ImportError as e:
    print(f"Error: Missing dependencies. Run: pip install -r requirements.txt")
    sys.exit(1)

# Load environment
load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

class RAGConfig:
    """RAG pipeline configuration."""
    
    def __init__(self, ollama_host: str = None, llm_model: str = None, temperature: float = None, top_k: int = None):
        self.variant = "V1_LEXICAL"
        self.ollama_base_url = ollama_host or os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
        self.llm_model = llm_model or os.getenv('OLLAMA_MODEL', 'mistral:7b-q4_K_M')
        self.temperature = temperature if temperature is not None else float(os.getenv('TEMPERATURE', '0'))
        self.top_k = top_k if top_k is not None else int(os.getenv('TOP_K', '5'))
        self.max_tokens = 150
        
        self.bm25_path = Path(os.getenv('BM25_INDEX_PATH', 'data/index/bm25_index.pkl'))
        self.sqlite_path = Path(os.getenv('SQLITE_DB_PATH', 'data/index/metadata.db'))
        
        self.system_prompt = """Tu es un assistant IA expert en répondre aux questions basées sur un corpus fourni.

Règles CRITIQUES :
1. Réponds UNIQUEMENT en utilisant les extraits fournis ci-dessous.
2. Si l'information n'est pas dans les extraits, dis explicitement : "Cette information n'est pas disponible dans le corpus fourni."
3. Pour CHAQUE affirmation, cite TOUJOURS la source en insérant le numéro entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...').
4. Ne génère jamais d'informations qui ne sont pas dans les extraits.
5. Sois concis et précis."""

# ============================================================================
# BM25 Retriever
# ============================================================================

class BM25Retriever:
    """BM25-based lexical retrieval."""
    
    def __init__(self, bm25_path: Path, sqlite_path: Path, index_dir: Path = None):
        """Initialize retriever.
        
        Args:
            bm25_path: Path to BM25 index
            sqlite_path: Path to metadata DB
            index_dir: Path to index directory (for ChromaDB)
        """
        self.bm25_path = bm25_path
        self.sqlite_path = sqlite_path
        self.bm25 = None
        self.chunks_cache = None
        self.chroma_collection = None
        
        # Try to load ChromaDB for full text
        if index_dir is None:
            index_dir = bm25_path.parent
        
        try:
            chromadb_path = Path(index_dir) / "chromadb"
            if chromadb_path.exists():
                chroma_client = chromadb.PersistentClient(path=str(chromadb_path))
                self.chroma_collection = chroma_client.get_collection(name="rag_corpus")
        except Exception as e:
            print(f"⚠ Warning: Could not load ChromaDB: {e}")
        
        self._load_indices()
    
    
    def _load_indices(self):
        """Load BM25 index and metadata."""
        if not self.bm25_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {self.bm25_path}")
        
        # Load BM25
        with open(self.bm25_path, 'rb') as f:
            self.bm25 = pickle.load(f)
        
        # Load metadata
        if self.sqlite_path.exists():
            self._load_metadata()
    
    def _load_metadata(self):
        """Load chunk metadata from SQLite."""
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM chunks ORDER BY chunk_id")
        self.chunks_cache = [dict(row) for row in cursor.fetchall()]
        conn.close()
    
    def retrieve(self, query: str, top_k: int = 5, selected_files: List[str] = None) -> List[Dict]:
        """Retrieve top-k chunks via BM25.
        
        Args:
            query: User question
            top_k: Number of results to return
            selected_files: Optional list of file names to filter by
        
        Returns:
            List of dicts with chunk_id, text, source, score
        """
        if selected_files is not None and not selected_files:
            return []

        # Tokenize query
        query_tokens = query.lower().split()
        
        # BM25 score
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k matching filter
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        results = []
        for idx in sorted_indices:
            if len(results) >= top_k:
                break
            if idx < len(self.chunks_cache):
                chunk = self.chunks_cache[idx]
                
                # Apply file filter if specified
                if selected_files is not None and chunk['source_file'] not in selected_files:
                    continue
                    
                result_item = {
                    'chunk_id': chunk['chunk_id'],
                    'source_file': chunk['source_file'],
                    'source_type': chunk['source_type'],
                    'text': chunk.get('text', ''),
                    'page': chunk.get('chunk_idx', chunk.get('page', 0)),
                    'score': float(scores[idx]),
                    'rank': len(results) + 1
                }
                
                # If text is missing from cache, try to fetch from ChromaDB
                if not result_item['text'] and self.chroma_collection:
                    try:
                        chroma_result = self.chroma_collection.get(
                            ids=[chunk['chunk_id']],
                            include=['documents']
                        )
                        if chroma_result['documents']:
                            result_item['text'] = chroma_result['documents'][0]
                    except Exception as e:
                        pass  # Silently fail, use empty text
                
                results.append(result_item)
        
        return results

# ============================================================================
# RAG Pipeline V1
# ============================================================================

class RAGV1:
    """RAG Pipeline V1 — Lexical (BM25 only)."""
    
    def __init__(self, config: RAGConfig = None):
        """Initialize RAG pipeline."""
        self.config = config or RAGConfig()
        index_dir = self.config.bm25_path.parent
        self.retriever = BM25Retriever(self.config.bm25_path, self.config.sqlite_path, index_dir)
        from src.llm_client import LLMClient
        self.ollama_client = LLMClient(host=self.config.ollama_base_url)
    
    def retrieve(self, query: str, top_k: int = None, selected_files: List[str] = None) -> Tuple[List[Dict], float]:
        """Retrieve relevant chunks.
        
        Returns:
            (chunks, retrieval_time)
        """
        top_k = top_k or self.config.top_k
        
        start = time.perf_counter()
        chunks = self.retriever.retrieve(query, top_k, selected_files)
        retrieval_time = time.perf_counter() - start
        
        return chunks, retrieval_time
    
    def generate(self, query: str, chunks: List[Dict]) -> Tuple[str, float]:
        """Generate response using retrieved chunks.
        
        Returns:
            (response, generation_time)
        """
        # Build context
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(f"[Source {i}]: [{chunk['source_file']}] (type: {chunk['source_type']})")
            context_parts.append(f"Text: {chunk.get('text', '')}")
            context_parts.append("")
        
        context = "\n".join(context_parts)
        
        # Build prompt
        prompt = f"""{self.config.system_prompt}
        
{context}

Question: {query}

Réponse (cite toujours tes sources sous forme de numéros entre crochets, ex: [1], [2]):"""
        
        # Generate via Ollama
        start = time.perf_counter()
        try:
            response = self.ollama_client.generate(
                model=self.config.llm_model,
                prompt=prompt,
                stream=False,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens
                }
            )
            generation_time = time.perf_counter() - start
            return response['response'], generation_time
        except Exception as e:
            return f"Error: {e}", time.perf_counter() - start
    
    def answer(self, query: str, top_k: int = None, verbose: bool = False, selected_files: List[str] = None) -> Dict:
        """Complete RAG pipeline.
        
        Returns:
            Result dict with question, answer, chunks, metrics
        """
        start_total = time.perf_counter()
        
        # Retrieve
        chunks, retrieval_time = self.retrieve(query, top_k or self.config.top_k, selected_files)
        
        # Generate
        response, generation_time = self.generate(query, chunks)
        
        total_time = time.perf_counter() - start_total
        
        result = {
            'variant': self.config.variant,
            'question': query,
            'answer': response,
            'chunks': chunks,
            'metrics': {
                'retrieval_time_ms': retrieval_time * 1000,
                'generation_time_ms': generation_time * 1000,
                'total_time_ms': total_time * 1000,
                'chunks_retrieved': len(chunks),
                'temperature': self.config.temperature,
                'top_k': len(chunks)
            },
            'timestamp': datetime.now().isoformat()
        }
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"RAG Pipeline: {self.config.variant}")
            print(f"{'='*70}")
            print(f"\n📝 Question:\n{query}")
            print(f"\n🔍 Retrieved chunks: {len(chunks)}")
            for i, chunk in enumerate(chunks, 1):
                print(f"  {i}. {chunk['source_file']} (score: {chunk['score']:.3f})")
            print(f"\n💬 Answer:\n{response}")
            print(f"\n⏱️  Metrics:")
            print(f"  Retrieval: {retrieval_time*1000:.1f}ms")
            print(f"  Generation: {generation_time*1000:.1f}ms")
            print(f"  Total: {total_time*1000:.1f}ms")
        
        return result

# ============================================================================
# CLI & Interactive Mode
# ============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="V1 RAG — Lexical Retrieval (BM25 only)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/rag/v1_lexical.py "Qu'est-ce que le RAG ?"
  python src/rag/v1_lexical.py --interactive
  python src/rag/v1_lexical.py --top-k 3 --temperature 0
  python src/rag/v1_lexical.py --question "Comment le RAG hybride fonctionne ?" --json
        """
    )
    
    parser.add_argument('question', nargs='?', help='Question to answer')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    parser.add_argument('--top-k', type=int, default=5, help='Number of chunks to retrieve')
    parser.add_argument('--temperature', type=float, default=0, help='LLM temperature')
    parser.add_argument('--json', action='store_true', help='Output JSON')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Initialize
    config = RAGConfig()
    config.temperature = args.temperature
    config.top_k = args.top_k
    
    try:
        rag = RAGV1(config)
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("\nIndex not found. Run first:")
        print("  python src/ingestion/index_corpus.py")
        sys.exit(1)
    
    # Mode
    if args.interactive:
        print(f"\n🚀 V1 RAG Interactive Mode (top-k={args.top_k})")
        print("Type 'quit' or 'exit' to stop.\n")
        
        while True:
            try:
                question = input("❓ Question: ").strip()
                if question.lower() in ['quit', 'exit']:
                    break
                
                result = rag.answer(question, verbose=True)
                
                if args.json:
                    print(f"\nJSON: {json.dumps(result, indent=2)}")
            
            except KeyboardInterrupt:
                print("\n\nExit.")
                break
    
    elif args.question or (args.question is None and len(sys.argv) > 1):
        question = args.question or sys.argv[1]
        result = rag.answer(question, verbose=True)
        
        if args.json:
            print(f"\n\nJSON:\n{json.dumps(result, indent=2)}")
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
