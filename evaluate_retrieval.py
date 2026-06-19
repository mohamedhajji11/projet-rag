#!/usr/bin/env python3
"""
PHASE 3 & 5: Evaluation - Retrieval Performance (V1, V2, V3, V4, V5)

Évalue les cinq variantes RAG sur le goldset.
Métriques réelles : Precision@K, Recall, MRR (via source_type ground truth).

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — P4 RAG Hybride Contextualisé

Usage:
    python evaluate_retrieval.py
    python evaluate_retrieval.py --goldset data/goldset.csv --variants v1
    python evaluate_retrieval.py --variants all
    python evaluate_retrieval.py --variants v1,v3 --output data/results/evaluation_complete.csv
"""

import sys
import csv
import time
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
import sqlite3

try:
    from tqdm import tqdm
    import pandas as pd
except ImportError:
    print("ERROR: Missing pandas or tqdm. Run: pip install pandas tqdm")
    sys.exit(1)


# ============================================================================
# Data Class
# ============================================================================

@dataclass
class RetrievalMetrics:
    """Retrieval evaluation metrics for one query."""
    query_id: int
    query: str
    variant: str
    top_k: int
    retrieved_count: int
    retrieval_time_ms: float
    has_relevant: bool
    precision: float
    recall: float
    mrr: float
    retrieved_sources: List[str]
    retrieved_scores: List[float]


# ============================================================================
# Source Type → Files Mapping (real MRR ground truth)
# ============================================================================

def _get_source_type_map(index_dir: Path) -> Dict[str, List[str]]:
    """Map 'cours', 'td', 'examen', 'multi' → actual source filenames in SQLite."""
    mapping: Dict[str, List[str]] = {"cours": [], "td": [], "examen": [], "multi": []}
    db_path = index_dir / "metadata.db"
    if not db_path.exists():
        return mapping
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT source_file FROM chunks")
        files = [row[0] for row in cursor.fetchall()]
        conn.close()
        for f in files:
            fl = f.lower()
            if "cours"  in fl: mapping["cours"].append(f)
            if "td"     in fl: mapping["td"].append(f)
            if "examen" in fl: mapping["examen"].append(f)
        mapping["multi"] = list(set(
            mapping["cours"] + mapping["td"] + mapping["examen"]
        ))
    except Exception:
        pass
    return mapping


def resolve_expected_sources(source_type: str, index_dir: Path) -> List[str]:
    """Return expected source filenames for a given goldset source_type."""
    mapping = _get_source_type_map(index_dir)
    return mapping.get(source_type.strip().lower(), [])


# ============================================================================
# Evaluator
# ============================================================================

class RetrievalEvaluator:
    """Evaluate retrieval performance across RAG variants."""

    def __init__(
        self,
        goldset_path: str = "data/goldset.csv",
        index_dir: str = "data/index",
        top_k: int = 5,
    ):
        self.goldset_path = Path(goldset_path)
        self.index_dir = Path(index_dir)
        self.top_k = top_k
        self.source_map = _get_source_type_map(self.index_dir)

        self.questions = self._load_goldset()
        self.retrievers = self._init_retrievers()

    # ------------------------------------------------------------------
    def _load_goldset(self) -> List[Dict]:
        # Try common fallback paths
        if not self.goldset_path.exists():
            for alt in [
                Path("data/goldset.csv"),
                Path("data/index/goldset.csv"),
                Path("data/index/goldset_30_questions.csv"),
            ]:
                if alt.exists():
                    self.goldset_path = alt
                    break

        if not self.goldset_path.exists():
            print(f"ERROR: Goldset not found: {self.goldset_path}")
            sys.exit(1)

        questions = []
        with open(self.goldset_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                source_type = row.get("source_type", "général").strip().lower()
                expected    = self.source_map.get(source_type, [])
                questions.append({
                    "id":               len(questions) + 1,
                    "question":         row.get("question", row.get("q", "")),
                    "ground_truth":     row.get("ground_truth", ""),
                    "source_type":      source_type,
                    "expected_sources": expected,
                })

        with_sources = sum(1 for q in questions if q["expected_sources"])
        print(f"[OK] Loaded {len(questions)} questions (MRR computable: {with_sources}/{len(questions)})")
        return questions

    # ------------------------------------------------------------------
    def _init_retrievers(self) -> Dict:
        retrievers: Dict = {}

        # V1 — BM25
        try:
            from src.rag.v1_lexical import BM25Retriever
            retrievers["v1"] = BM25Retriever(
                self.index_dir / "bm25_index.pkl",
                self.index_dir / "metadata.db",
                self.index_dir,
            )
            print("[OK] V1 (BM25) initialized")
        except Exception as e:
            print(f"[!] V1 failed: {e}")

        # V2 — Dense
        try:
            from src.rag.v2_dense import DenseRetriever
            retrievers["v2"] = DenseRetriever(self.index_dir)
            print("[OK] V2 (Dense) initialized")
        except Exception as e:
            print(f"[!] V2 failed: {e}")

        # V3 — Hybrid RRF
        try:
            from src.rag.v3_hybrid import HybridRetriever
            retrievers["v3"] = HybridRetriever(self.index_dir)
            print("[OK] V3 (Hybrid) initialized")
        except Exception as e:
            print(f"[!] V3 failed: {e}")

        # V4 — Hybrid + Reranker
        try:
            from src.rag.v4_hybrid_reranker import RerankingRetriever
            retrievers["v4"] = RerankingRetriever(self.index_dir)
            print("[OK] V4 (Hybrid + Reranker) initialized")
        except Exception as e:
            print(f"[!] V4 failed: {e}")

        # V5 — Hybrid + Query Rewriting
        try:
            from src.rag.v5_hybrid_qr import MultiQueryRetriever
            retrievers["v5"] = MultiQueryRetriever(self.index_dir)
            print("[OK] V5 (Hybrid + QR) initialized")
        except Exception as e:
            print(f"[!] V5 failed: {e}")

        return retrievers

    # ------------------------------------------------------------------
    def _calc_mrr(self, expected: List[str], chunks: List[Dict]) -> float:
        """Real MRR: 1/rank of first chunk whose source matches expected sources."""
        if not expected:
            return 0.0
        for rank, chunk in enumerate(chunks, 1):
            if chunk.get("source_file", "") in expected:
                return 1.0 / rank
        return 0.0

    # ------------------------------------------------------------------
    def evaluate_variant(self, variant: str, retriever) -> List[RetrievalMetrics]:
        results = []
        for q in tqdm(self.questions, desc=f"Evaluating {variant.upper()}"):
            try:
                t0 = time.perf_counter()
                raw = retriever.retrieve(q["question"], self.top_k)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                chunks = raw[0] if isinstance(raw, tuple) else raw
                if not isinstance(chunks, list):
                    chunks = []

                sources = [c.get("source_file", "unknown") for c in chunks]
                scores  = [c.get("score", 0.0) for c in chunks]
                expected = q["expected_sources"]

                relevant = [s for s in sources if s in expected]
                n = len(chunks)
                precision = len(relevant) / n if n > 0 else 0.0
                recall    = (len(set(relevant)) / len(set(expected))
                             if expected else (1.0 if n > 0 else 0.0))
                mrr = self._calc_mrr(expected, chunks)

                results.append(RetrievalMetrics(
                    query_id=q["id"],
                    query=q["question"][:80],
                    variant=variant,
                    top_k=self.top_k,
                    retrieved_count=n,
                    retrieval_time_ms=elapsed_ms,
                    has_relevant=len(relevant) > 0,
                    precision=precision,
                    recall=recall,
                    mrr=mrr,
                    retrieved_sources=sources,
                    retrieved_scores=scores,
                ))
            except Exception as e:
                print(f"\n[x] Error on Q{q['id']} ({variant}): {e}")
        return results

    # ------------------------------------------------------------------
    def run(self, variants: Optional[List[str]] = None) -> List[RetrievalMetrics]:
        print("\n" + "=" * 75)
        print("🔍 Retrieval Evaluation — Real MRR via source-type ground truth")
        print("=" * 75)

        all_results: List[RetrievalMetrics] = []
        selected = variants or list(self.retrievers.keys())

        for variant in selected:
            retriever = self.retrievers.get(variant)
            if retriever is None:
                print(f"[!] Variant not available: {variant}")
                continue
            print(f"\n>> Testing {variant.upper()}...")
            res = self.evaluate_variant(variant, retriever)
            all_results.extend(res)

            if res:
                avg_t = sum(r.retrieval_time_ms for r in res) / len(res)
                avg_p = sum(r.precision for r in res) / len(res)
                avg_r = sum(r.recall for r in res) / len(res)
                avg_m = sum(r.mrr for r in res) / len(res)
                print(f"  [OK] {variant.upper()}: Latence={avg_t:.1f}ms  "
                      f"Precision={avg_p:.3f}  Recall={avg_r:.3f}  MRR={avg_m:.3f}")

        return all_results

    # ------------------------------------------------------------------
    def save_results(
        self,
        results: List[RetrievalMetrics],
        output_path: str = "data/results/evaluation_complete.csv",
    ) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "query_id", "query", "variant", "retrieved_count",
            "precision", "mrr", "recall", "retrieval_time_ms",
            "retrieved_sources", "retrieved_scores",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "query_id":         r.query_id,
                    "query":            r.query,
                    "variant":          r.variant,
                    "retrieved_count":  r.retrieved_count,
                    "precision":        f"{r.precision:.3f}",
                    "mrr":              f"{r.mrr:.3f}",
                    "recall":           f"{r.recall:.3f}",
                    "retrieval_time_ms": f"{r.retrieval_time_ms:.1f}",
                    "retrieved_sources": "|".join(r.retrieved_sources),
                    "retrieved_scores":  "|".join(f"{s:.3f}" for s in r.retrieved_scores),
                })
        print(f"\n[OK] Results saved to {output_path}")

    # ------------------------------------------------------------------
    def print_summary(self, results: List[RetrievalMetrics]) -> None:
        if not results:
            return
        df = pd.DataFrame([asdict(r) for r in results])
        for col in ["precision", "mrr", "recall", "retrieval_time_ms"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        print("\n" + "=" * 75)
        print("📈 EVALUATION SUMMARY (Real MRR via source-type GT)")
        print("=" * 75)
        for variant, grp in df.groupby("variant"):
            print(f"\n{variant.upper()}:")
            print(f"  Questions     : {len(grp)}")
            print(f"  Latence (avg) : {grp['retrieval_time_ms'].mean():.1f} ms")
            print(f"  Precision@K   : {grp['precision'].mean():.3f}")
            print(f"  Recall        : {grp['recall'].mean():.3f}")
            print(f"  MRR (real)    : {grp['mrr'].mean():.3f}  ← source-type GT")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval variants (V1–V5) with real MRR"
    )
    parser.add_argument("--goldset",   default="data/goldset.csv",
                        help="Goldset CSV (default: data/goldset.csv)")
    parser.add_argument("--index-dir", default="data/index",
                        help="Index directory (default: data/index)")
    parser.add_argument("--top-k",     type=int, default=5,
                        help="Top-K retrieval (default: 5)")
    parser.add_argument("--variant",   default=None,
                        help="Single variant: v1 / v2 / v3 / v4 / v5")
    parser.add_argument("--variants",  default=None,
                        help="Comma-separated: v1,v2,v3  or  all")
    parser.add_argument("--output",    default="data/results/evaluation_complete.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    evaluator = RetrievalEvaluator(
        goldset_path=args.goldset,
        index_dir=args.index_dir,
        top_k=args.top_k,
    )

    requested: Optional[List[str]] = None
    if args.variant:
        requested = [args.variant]
    elif args.variants:
        if args.variants.strip().lower() == "all":
            requested = list(evaluator.retrievers.keys())
        else:
            requested = [v.strip() for v in args.variants.split(",") if v.strip()]

    results = evaluator.run(variants=requested)
    evaluator.save_results(results, args.output)
    evaluator.print_summary(results)

    print("\n" + "=" * 75)
    print("✅ Evaluation complete")
    print("=" * 75)
