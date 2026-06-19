#!/usr/bin/env python3
"""
Test latency and compatibility of P4 RAG setup on CPU.

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python src/test_latency.py
    python src/test_latency.py --model mistral:7b-q4_K_M
    python src/test_latency.py --verbose
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass

try:
    import ollama
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Error: Required packages not installed. Run: pip install -r requirements.txt")
    print(f"Details: {e}")
    sys.exit(1)

# Load environment
load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class Config:
    """Latency test configuration."""
    ollama_base_url: str = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    llm_model: str = os.getenv('OLLAMA_MODEL', 'mistral:7b-instruct')
    embed_model: str = os.getenv('EMBEDDING_MODEL', 'nomic-embed-text')
    temperature: float = 0.0
    num_predict: int = 50
    top_k: int = int(os.getenv('TOP_K', '5'))
    verbose: bool = False
    num_warmup: int = 1
    num_runs: int = 3

# ============================================================================
# Test Prompts
# ============================================================================

TEST_PROMPTS = [
    {
        "name": "short",
        "prompt": "Q: What is RAG? A:",
        "tokens_approx": 12
    },
    {
        "name": "medium",
        "prompt": "Q: Explain how hybrid RAG combines BM25 and embeddings for better retrieval. A:",
        "tokens_approx": 30
    },
    {
        "name": "long",
        "prompt": "Q: Compare the latency and accuracy tradeoffs between RAG variants V1 (BM25), V2 (dense), V3 (hybrid), V4 (reranker), and V5 (query rewriting) on a CPU-constrained machine. Discuss how chunking parameters affect performance. A:",
        "tokens_approx": 80
    }
]

EMBEDDING_PROMPTS = [
    {
        "name": "short",
        "text": "RAG",
        "tokens_approx": 1
    },
    {
        "name": "medium",
        "text": "Retrieval-Augmented Generation for improving LLM accuracy",
        "tokens_approx": 9
    },
    {
        "name": "long",
        "text": "Hybrid RAG combines BM25 lexical retrieval with dense embeddings via Reciprocal Rank Fusion to balance keyword specificity with semantic understanding for better performance on specialized French corpora in constrained CPU environments.",
        "tokens_approx": 38
    }
]

# ============================================================================
# Utility Functions
# ============================================================================

def format_bytes(bytes_val: int) -> str:
    """Format bytes to human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:.1f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.1f} TB"

def format_time(seconds: float) -> str:
    """Format time to human-readable string."""
    if seconds < 1:
        return f"{seconds*1000:.1f} ms"
    return f"{seconds:.2f} s"

def print_section(title: str, width: int = 70):
    """Print a formatted section header."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)

def print_subsection(title: str, width: int = 70):
    """Print a formatted subsection header."""
    print("\n" + "-" * width)
    print(f"  {title}")
    print("-" * width)

# ============================================================================
# Ollama Connection Tests
# ============================================================================

def test_ollama_connection(config: Config) -> bool:
    """Test Ollama API connectivity."""
    print_section("1. Ollama Connection Test")
    
    try:
        client = ollama.Client(host=config.ollama_base_url)
        models = client.list()
        
        print(f"\n✓ Connected to Ollama at: {config.ollama_base_url}")
        print(f"✓ Available models ({len(models.models)}):")
        
        for model in models.models:
            model_name = model.model
            model_size = format_bytes(model.size)
            print(f"    • {model_name:30s} ({model_size})")
        
        # Check for required models
        model_names = [m.model for m in models.models]
        llm_found = any(config.llm_model in m for m in model_names)
        embed_found = any(config.embed_model in m for m in model_names)
        
        if not llm_found:
            print(f"\n⚠ Warning: {config.llm_model} not found!")
            print(f"  Available LLMs: {[m for m in model_names if not any(x in m for x in ['embed', 'embedding'])]}")
            return False
        
        if not embed_found:
            print(f"\n⚠ Warning: {config.embed_model} not found!")
            print(f"  Available embeddings: {[m for m in model_names if any(x in m for x in ['embed', 'embedding'])]}")
            return False
        
        print(f"\n✓ Required models found:")
        print(f"    • LLM: {config.llm_model}")
        print(f"    • Embeddings: {config.embed_model}")
        
        return True
    
    except Exception as e:
        print(f"\n✗ Connection failed: {e}")
        print(f"\n  Troubleshooting:")
        print(f"    1. Ensure Ollama is running: ollama serve")
        print(f"    2. Check base URL: {config.ollama_base_url}")
        print(f"    3. Pull models: ollama pull {config.llm_model}")
        print(f"    4. Pull embeddings: ollama pull {config.embed_model}")
        return False

# ============================================================================
# LLM Latency Tests
# ============================================================================

def test_llm_latency(config: Config) -> Dict:
    """Test LLM generation latency."""
    print_section("2. LLM Generation Latency Test")
    print(f"\nModel: {config.llm_model}")
    print(f"Temperature: {config.temperature}")
    print(f"Max tokens per generation: {config.num_predict}")
    
    results = {}
    client = ollama.Client(host=config.ollama_base_url)
    
    for test_case in TEST_PROMPTS:
        print_subsection(f"{test_case['name'].upper()} Prompt (~{test_case['tokens_approx']} tokens)")
        
        latencies = []
        
        # Warmup
        try:
            start = time.perf_counter()
            client.generate(
                model=config.llm_model,
                prompt=test_case['prompt'],
                stream=False,
                options={
                    "temperature": config.temperature,
                    "num_predict": config.num_predict
                }
            )
            warmup_time = time.perf_counter() - start
            print(f"  Warmup: {format_time(warmup_time)}")
        except Exception as e:
            print(f"  ✗ Warmup failed: {e}")
            return results
        
        # Multiple runs
        for run_num in range(config.num_runs):
            try:
                start = time.perf_counter()
                response = client.generate(
                    model=config.llm_model,
                    prompt=test_case['prompt'],
                    stream=False,
                    options={
                        "temperature": config.temperature,
                        "num_predict": config.num_predict
                    }
                )
                latency = time.perf_counter() - start
                latencies.append(latency)
                
                tokens_generated = len(response['response'].split())
                print(f"  Run {run_num + 1}: {format_time(latency)} ({tokens_generated} tokens)")
            
            except Exception as e:
                print(f"  ✗ Run {run_num + 1} failed: {e}")
        
        # Statistics
        if latencies:
            avg_latency = sum(latencies) / len(latencies)
            min_latency = min(latencies)
            max_latency = max(latencies)
            
            print(f"\n  Stats:")
            print(f"    Min: {format_time(min_latency)}")
            print(f"    Avg: {format_time(avg_latency)}")
            print(f"    Max: {format_time(max_latency)}")
            
            results[test_case['name']] = {
                'avg': avg_latency,
                'min': min_latency,
                'max': max_latency,
                'runs': latencies
            }
    
    return results

# ============================================================================
# Embedding Latency Tests
# ============================================================================

def test_embedding_latency(config: Config) -> Dict:
    """Test embedding generation latency."""
    print_section("3. Embedding Generation Latency Test")
    print(f"\nModel: {config.embed_model}")
    
    results = {}
    client = ollama.Client(host=config.ollama_base_url)
    
    for test_case in EMBEDDING_PROMPTS:
        print_subsection(f"{test_case['name'].upper()} Text (~{test_case['tokens_approx']} tokens)")
        
        latencies = []
        
        # Multiple runs (embeddings are typically fast)
        for run_num in range(config.num_runs):
            try:
                start = time.perf_counter()
                response = client.embeddings(
                    model=config.embed_model,
                    prompt=test_case['text']
                )
                latency = time.perf_counter() - start
                latencies.append(latency)
                
                embed_dim = len(response['embedding'])
                print(f"  Run {run_num + 1}: {format_time(latency)} ({embed_dim}D embedding)")
            
            except Exception as e:
                print(f"  ✗ Run {run_num + 1} failed: {e}")
        
        # Statistics
        if latencies:
            avg_latency = sum(latencies) / len(latencies)
            min_latency = min(latencies)
            max_latency = max(latencies)
            
            print(f"\n  Stats:")
            print(f"    Min: {format_time(min_latency)}")
            print(f"    Avg: {format_time(avg_latency)}")
            print(f"    Max: {format_time(max_latency)}")
            
            results[test_case['name']] = {
                'avg': avg_latency,
                'min': min_latency,
                'max': max_latency,
                'runs': latencies
            }
    
    return results

# ============================================================================
# Summary & Recommendations
# ============================================================================

def print_summary(llm_results: Dict, embed_results: Dict):
    """Print summary and recommendations."""
    print_section("4. Summary & CPU Performance Projections")
    
    print("\n📊 LLM Generation (50 tokens per question):")
    if llm_results.get('medium'):
        avg = llm_results['medium']['avg']
        print(f"    Average latency: {format_time(avg)}")
    
    print("\n📊 Embedding (per 256-token chunk):")
    if embed_results.get('medium'):
        avg = embed_results['medium']['avg']
        print(f"    Average latency: {format_time(avg)}")
    
    print("\n⚡ Expected RAG Pipeline Latency (CPU):")
    print("""
    V1 (BM25 only):
        • Retrieval (BM25): ~50ms
        • Generation (50 tokens): ~8-15s
        • Total per query: ~8-15s
    
    V2 (Dense only):
        • Embedding query: ~0.5-2s
        • Retrieval (ChromaDB): ~100ms
        • Generation (50 tokens): ~8-15s
        • Total per query: ~9-17s
    
    V3 (Hybrid RAG):
        • BM25 retrieval: ~50ms
        • Dense retrieval: ~1-2s
        • RRF fusion: ~10ms
        • Generation (50 tokens): ~8-15s
        • Total per query: ~9-18s
    
    V4 (Hybrid + Reranker):
        • Hybrid retrieval: ~9-18s
        • Reranker (MiniLM, top-15→top-5): ~1-3s
        • Generation (50 tokens): ~8-15s
        • Total per query: ~18-36s
    
    V5 (Hybrid + Query Rewriting):
        • Query rewriting (3 variants): ~10-30s
        • Hybrid retrieval × 3: ~27-54s
        • RRF fusion of results: ~50ms
        • Generation (50 tokens): ~8-15s
        • Total per query: ~45-100s
    """)
    
    print("\n💡 Optimization Tips for CPU:")
    print("""
    1. Chunking:
        • Use chunk_size=256, overlap=25 for balanced latency
        • Avoid chunk_size > 512 on CPU (slower embeddings)
    
    2. Top-K:
        • Reduce top_k from 10 to 5 for faster retrieval
        • Still captures ~90% of relevant documents
    
    3. Reranker (V4):
        • Use MiniLM-L-6-v2 (lightest cross-encoder)
        • Skip reranker if latency > 20s is critical
    
    4. Query Rewriting (V5):
        • Generate max 2 reformulations instead of 3
        • Or skip entirely if latency critical
    
    5. Model Selection:
        • mistral:7b-q4_K_M is solid choice
        • Consider smaller quantization (q2_K) if latency > 25s
    
    6. Batch Processing:
        • Process 5-10 questions in parallel if possible
        • Use threading to hide I/O latency
    """)
    
    print("\n📋 Latency Budget per P4 Project Phase:")
    print("""
    Phase 5 (Evaluation on 30 questions):
        • V1: 30 × 10s = 5 minutes
        • V2: 30 × 13s = 6.5 minutes
        • V3: 30 × 14s = 7 minutes
        • V4: 30 × 25s = 12.5 minutes (skip if time-critical)
        • V5: 30 × 70s = 35 minutes (bonus only)
        
        Total for Phase 5: ~30 minutes (V1-V3) to 50 minutes (V1-V4)
    """)

# ============================================================================
# Main
# ============================================================================

def main():
    """Run latency tests."""
    parser = argparse.ArgumentParser(
        description="Test P4 RAG latency on CPU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python src/test_latency.py
    python src/test_latency.py --model mistral:7b-q4_K_M
    python src/test_latency.py --verbose --runs 5
        """
    )
    
    parser.add_argument('--model', default=None, help='LLM model to test')
    parser.add_argument('--embedding', default=None, help='Embedding model to test')
    parser.add_argument('--runs', type=int, default=3, help='Number of test runs')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Create config
    config = Config(verbose=args.verbose, num_runs=args.runs)
    if args.model:
        config.llm_model = args.model
    if args.embedding:
        config.embed_model = args.embedding
    
    print(f"\n🚀 P4 RAG Latency Test")
    print(f"   Project: Projet P4 — RAG Hybride Contextualisé")
    print(f"   Student: HAJJI Mohamed (T22002)")
    print(f"   Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Run tests
    if not test_ollama_connection(config):
        sys.exit(1)
    
    llm_results = test_llm_latency(config)
    embed_results = test_embedding_latency(config)
    
    print_summary(llm_results, embed_results)
    
    # Save results
    results = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'ollama_base_url': config.ollama_base_url,
            'llm_model': config.llm_model,
            'embed_model': config.embed_model,
            'temperature': config.temperature,
            'num_runs': config.num_runs,
        },
        'llm_results': {k: {**v, 'runs': [f"{t:.2f}s" for t in v['runs']]} for k, v in llm_results.items()},
        'embed_results': {k: {**v, 'runs': [f"{t:.2f}s" for t in v['runs']]} for k, v in embed_results.items()},
    }
    
    results_file = Path('logs') / 'latency_results.json'
    results_file.parent.mkdir(exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to: {results_file}")
    print_section("LATENCY TEST COMPLETE")

if __name__ == "__main__":
    main()
