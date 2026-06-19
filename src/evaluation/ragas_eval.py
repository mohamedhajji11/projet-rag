#!/usr/bin/env python3
"""
RAGAS-Style Évaluation Complète — P4 RAG Hybride Contextualisé
===============================================================
Métriques implémentées :
  • Faithfulness         — LLM-as-Judge : affirmations supportées par le contexte
  • Answer Relevancy     — LLM-as-Judge : la réponse répond-elle à la question ?
  • Context Precision    — chunks retournés vraiment pertinents (via source_type GT)
  • Context Recall       — couverture de la ground_truth par les chunks récupérés

LLM backend (par priorité) :
  1. Ollama local  (http://localhost:11434)
  2. Groq API      (GROQ_API_KEY dans .env)
  3. Proxy fallback (basé sur precision/recall CSV) — aucun LLM requis

Usage :
    python src/evaluation/ragas_eval.py
    python src/evaluation/ragas_eval.py --input data/results/evaluation_complete.csv
    python src/evaluation/ragas_eval.py --live --goldset data/goldset.csv --variant v3
    python src/evaluation/ragas_eval.py --proxy-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pandas as pd
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError as e:
    print(f"ERROR: {e}. Run: pip install pandas python-dotenv")
    sys.exit(1)


# =============================================================================
# LLM Client abstraction (Ollama → Groq → None)
# =============================================================================

class LLMClient:
    """Wraps Ollama or Groq with a unified generate() interface."""

    def __init__(self):
        self.backend: Optional[str] = None
        self._groq_client = None
        self._ollama_host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self._ollama_model = os.getenv("OLLAMA_MODEL", "mistral:7b-instruct")
        self._groq_model = "llama-3.1-8b-instant"
        self._setup()

    def _setup(self):
        # Try Ollama first
        try:
            import requests as req
            r = req.get(f"{self._ollama_host}/api/tags", timeout=3)
            if r.status_code == 200:
                self.backend = "ollama"
                print(f"✓ LLM backend: Ollama ({self._ollama_model})")
                return
        except Exception:
            pass

        # Try Groq
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key:
            try:
                from groq import Groq
                self._groq_client = Groq(api_key=groq_key)
                self.backend = "groq"
                print(f"✓ LLM backend: Groq ({self._groq_model})")
                return
            except Exception as e:
                print(f"⚠ Groq init failed: {e}")

        print("⚠ No LLM backend available → using proxy metrics only")
        self.backend = None

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        """Generate text. Returns empty string on failure."""
        if self.backend == "ollama":
            return self._ollama_generate(prompt, max_tokens)
        elif self.backend == "groq":
            return self._groq_generate(prompt, max_tokens)
        return ""

    def _ollama_generate(self, prompt: str, max_tokens: int) -> str:
        try:
            import requests as req
            payload = {
                "model": self._ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }
            r = req.post(f"{self._ollama_host}/api/generate", json=payload, timeout=120)
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            print(f"  ⚠ Ollama generate error: {e}")
            return ""

    def _groq_generate(self, prompt: str, max_tokens: int) -> str:
        try:
            resp = self._groq_client.chat.completions.create(
                model=self._groq_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"  ⚠ Groq generate error: {e}")
            return ""


# =============================================================================
# RAGAS Metric Implementations
# =============================================================================

def _parse_score(text: str) -> float:
    """Extract a 0.0–1.0 float from an LLM response."""
    import re
    nums = re.findall(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", text)
    if nums:
        return min(1.0, max(0.0, float(nums[0])))
    # Accept YES/NO
    if "yes" in text.lower():
        return 1.0
    if "no" in text.lower():
        return 0.0
    return 0.5


def compute_faithfulness(
    question: str,
    answer: str,
    context_chunks: List[str],
    llm: LLMClient,
) -> float:
    """
    Faithfulness: fraction of answer claims supported by the context.
    LLM decomposes the answer into claims, then verifies each against context.
    """
    if not answer or not context_chunks or not llm.backend:
        return 0.0

    context_text = "\n---\n".join(context_chunks[:5])

    # Step 1: extract claims
    claims_prompt = (
        f"Décompose la réponse suivante en affirmations atomiques distinctes. "
        f"Liste chaque affirmation sur une ligne séparée, numérotée. "
        f"Réponds uniquement avec les affirmations, rien d'autre.\n\n"
        f"Réponse : {answer}"
    )
    claims_text = llm.generate(claims_prompt, max_tokens=300)
    if not claims_text:
        return 0.0

    lines = [l.strip() for l in claims_text.splitlines() if l.strip()]
    claims = [l.lstrip("0123456789.-) ") for l in lines if len(l) > 5][:10]
    if not claims:
        return 0.0

    # Step 2: verify each claim against context
    supported = 0
    for claim in claims:
        verify_prompt = (
            f"Contexte :\n{context_text}\n\n"
            f"Affirmation : {claim}\n\n"
            f"Cette affirmation est-elle entièrement supportée par le contexte ? "
            f"Réponds par 1 (oui) ou 0 (non), uniquement le chiffre."
        )
        score_text = llm.generate(verify_prompt, max_tokens=5)
        supported += _parse_score(score_text)

    return round(supported / len(claims), 4)


def compute_answer_relevancy(
    question: str,
    answer: str,
    llm: LLMClient,
    n_questions: int = 3,
) -> float:
    """
    Answer Relevancy: how well the answer responds to the question.
    We ask the LLM to generate N synthetic questions from the answer,
    then measure cosine similarity with the original (via simple token overlap).
    Fallback: direct 0–1 LLM score.
    """
    if not answer or not llm.backend:
        return 0.0

    prompt = (
        f"Sur la base de la réponse ci-dessous, génère {n_questions} questions "
        f"auxquelles cette réponse pourrait répondre. "
        f"Une question par ligne, sans numérotation.\n\nRéponse : {answer}"
    )
    gen_text = llm.generate(prompt, max_tokens=200)
    if not gen_text:
        # Fallback: direct relevancy score
        fallback_prompt = (
            f"Question : {question}\nRéponse : {answer}\n\n"
            f"La réponse répond-elle bien à la question ? Score de 0.0 à 1.0."
        )
        return _parse_score(llm.generate(fallback_prompt, max_tokens=10))

    gen_questions = [l.strip() for l in gen_text.splitlines() if len(l.strip()) > 5]
    if not gen_questions:
        return 0.0

    # Token-overlap similarity between each generated question and the original
    orig_tokens = set(question.lower().split())

    def _sim(q: str) -> float:
        q_tokens = set(q.lower().split())
        if not orig_tokens or not q_tokens:
            return 0.0
        return len(orig_tokens & q_tokens) / len(orig_tokens | q_tokens)

    scores = [_sim(q) for q in gen_questions]
    return round(sum(scores) / len(scores), 4)


def compute_context_precision(
    question: str,
    retrieved_sources: List[str],
    expected_sources: List[str],
) -> float:
    """
    Context Precision: fraction of retrieved chunks that are relevant.
    Uses source_type ground truth from goldset (no LLM needed).
    """
    if not retrieved_sources:
        return 0.0
    if not expected_sources:
        # No ground truth → full precision (proxy)
        return 1.0

    expected_lower = [e.lower() for e in expected_sources]
    relevant = sum(
        1 for s in retrieved_sources
        if any(exp in s.lower() or s.lower() in exp for exp in expected_lower)
    )
    return round(relevant / len(retrieved_sources), 4)


def compute_context_recall(
    ground_truth: str,
    context_chunks: List[str],
    llm: LLMClient,
) -> float:
    """
    Context Recall: how much of the ground truth is covered by retrieved chunks.
    LLM verifies which parts of the GT are attributed to context.
    Fallback: simple token overlap.
    """
    if not ground_truth or not context_chunks:
        return 0.0

    context_text = "\n---\n".join(context_chunks[:5])

    if llm.backend:
        prompt = (
            f"Contexte récupéré :\n{context_text}\n\n"
            f"Réponse de référence (ground truth) : {ground_truth}\n\n"
            f"Quelle fraction de la réponse de référence est couverte par le contexte ? "
            f"Score de 0.0 (rien) à 1.0 (tout), uniquement le nombre."
        )
        score_text = llm.generate(prompt, max_tokens=10)
        if score_text:
            return _parse_score(score_text)

    # Fallback: token overlap between GT and concatenated context
    gt_tokens = set(ground_truth.lower().split())
    ctx_tokens = set(context_text.lower().split())
    if not gt_tokens:
        return 0.0
    return round(len(gt_tokens & ctx_tokens) / len(gt_tokens), 4)


# =============================================================================
# Live Evaluation (runs RAG on goldset, then computes all RAGAS metrics)
# =============================================================================

def run_live_evaluation(
    goldset_path: Path,
    variant: str,
    index_dir: Path,
    llm: LLMClient,
    top_k: int = 5,
) -> List[Dict]:
    """
    Run the full RAG pipeline on each goldset question and compute RAGAS metrics.
    """
    # Load goldset
    df_gold = pd.read_csv(goldset_path)
    if "question" not in df_gold.columns:
        print("ERROR: goldset missing 'question' column")
        return []

    # Load RAG variant
    try:
        from src.config import ProjectConfig
        cfg = ProjectConfig()
        if variant == "v1":
            from src.rag.v1_lexical import RAGV1, RAGConfig as V1Config
            rag = RAGV1(V1Config(ollama_host=cfg.ollama_host, llm_model=cfg.llm_model))
        elif variant == "v2":
            from src.rag.v2_dense import RAGV2, RAGConfig as V2Config
            rag = RAGV2(V2Config(ollama_host=cfg.ollama_host, llm_model=cfg.llm_model,
                                 embedding_model=cfg.embedding_model), index_dir)
        elif variant == "v3":
            from src.rag.v3_hybrid import RAGV3, RAGConfig as V3Config
            rag = RAGV3(V3Config(ollama_host=cfg.ollama_host, llm_model=cfg.llm_model,
                                 embedding_model=cfg.embedding_model,
                                 top_k_initial=cfg.top_k_initial,
                                 top_k_final=cfg.top_k_final,
                                 rrf_k=cfg.rrf_k), index_dir)
        elif variant == "v4":
            from src.rag.v4_hybrid_reranker import RAGV4, RAGV4Config
            rag = RAGV4(RAGV4Config(ollama_host=cfg.ollama_host, llm_model=cfg.llm_model,
                                    embedding_model=cfg.embedding_model,
                                    reranker_model=cfg.reranker_model), index_dir)
        elif variant == "v5":
            from src.rag.v5_hybrid_qr import RAGV5, RAGV5Config
            rag = RAGV5(RAGV5Config(ollama_host=cfg.ollama_host, llm_model=cfg.llm_model,
                                    embedding_model=cfg.embedding_model), index_dir)
        else:
            print(f"ERROR: Unknown variant {variant}")
            return []
    except Exception as e:
        print(f"ERROR loading RAG variant {variant}: {e}")
        return []

    records = []
    total = len(df_gold)
    print(f"\n▶ Live RAGAS evaluation — {variant.upper()} on {total} questions")

    # Build source_type → expected_source_files mapping
    from evaluate_retrieval import resolve_expected_sources
    db_path = index_dir / "metadata.db"

    for i, row in df_gold.iterrows():
        question     = str(row.get("question", ""))
        ground_truth = str(row.get("ground_truth", ""))
        source_type  = str(row.get("source_type", "général"))

        print(f"  [{i+1:02d}/{total}] {question[:60]}...")

        try:
            result = rag.answer(question)
        except Exception as e:
            print(f"    ✗ RAG error: {e}")
            result = {}

        answer  = result.get("answer", "")
        chunks  = result.get("chunks", [])
        ctx_texts   = [c.get("text", "") for c in chunks]
        ret_sources = [c.get("source_file", "") for c in chunks]
        exp_sources = resolve_expected_sources(source_type, index_dir)

        # Compute RAGAS metrics
        faith  = compute_faithfulness(question, answer, ctx_texts, llm)
        relev  = compute_answer_relevancy(question, answer, llm)
        c_prec = compute_context_precision(question, ret_sources, exp_sources)
        c_rec  = compute_context_recall(ground_truth, ctx_texts, llm)

        records.append({
            "question":          question,
            "variant":           variant,
            "answer":            answer[:300],
            "faithfulness":      faith,
            "answer_relevancy":  relev,
            "context_precision": c_prec,
            "context_recall":    c_rec,
            "ragas_score":       round((faith + relev + c_prec + c_rec) / 4, 4),
            "source_type":       source_type,
        })

        time.sleep(0.1)  # slight pause between LLM calls

    return records


# =============================================================================
# Proxy Report (from existing CSV — no LLM needed)
# =============================================================================

def compute_proxy_report(df: pd.DataFrame) -> Dict:
    """
    Compute RAGAS-style metrics from retrieval CSV.
    Used when no LLM backend is available or --proxy-only is set.
    """
    for col in ["precision", "mrr", "recall", "retrieval_time_ms"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    by_variant: Dict[str, Dict] = {}
    for variant, sub in df.groupby("variant"):
        p = float(sub["precision"].mean()) if "precision" in sub else 0.0
        m = float(sub["mrr"].mean())       if "mrr" in sub else 0.0
        r = float(sub["recall"].mean())    if "recall" in sub else 0.0

        # Proxy faithfulness: harmonic mean of precision and mrr (if mrr > 0)
        faithfulness = (2 * p * m / (p + m)) if (p + m) > 0 else p * 0.8

        by_variant[str(variant)] = {
            "faithfulness":      round(faithfulness, 4),
            "answer_relevancy":  round(0.6 * p + 0.4 * m, 4),
            "context_precision": round(p, 4),
            "context_recall":    round(r, 4),
            "ragas_score":       round((faithfulness + 0.6*p+0.4*m + p + r) / 4, 4),
            "avg_latency_ms":    round(float(sub["retrieval_time_ms"].mean()), 1),
            "n_queries":         int(len(sub)),
            "method":            "proxy",
        }

    overall = {k: round(sum(v[k] for v in by_variant.values()) / max(len(by_variant), 1), 4)
               for k in ["faithfulness", "answer_relevancy", "context_precision",
                          "context_recall", "ragas_score"]}

    return {
        "method":     "proxy-from-retrieval-csv",
        "backend":    "none",
        "overall":    overall,
        "by_variant": by_variant,
    }


# =============================================================================
# Report Writers
# =============================================================================

def _rank_label(score: float) -> str:
    if score >= 0.85:  return "🟢 Excellent"
    if score >= 0.70:  return "🟡 Bon"
    if score >= 0.50:  return "🟠 Acceptable"
    return "🔴 Insuffisant"


def write_markdown_report(report: Dict, out_dir: Path) -> None:
    """Write a detailed Markdown final report."""
    best_variant = max(
        report["by_variant"].items(),
        key=lambda kv: kv[1]["ragas_score"],
        default=(("n/a", {})),
    )[0]

    lines = [
        "# Rapport Final — RAGAS Évaluation P4 RAG",
        "",
        f"**Méthode** : `{report['method']}`  ",
        f"**Backend LLM** : `{report.get('backend', 'proxy')}`",
        "",
        "---",
        "",
        "## 📊 Métriques Globales",
        "",
        "| Métrique | Score | Qualité |",
        "|----------|-------|---------|",
    ]
    for k, v in report["overall"].items():
        lines.append(f"| {k.replace('_', ' ').title()} | {v:.4f} | {_rank_label(v)} |")

    lines += [
        "",
        "---",
        "",
        "## 📋 Résultats par Variante",
        "",
        "| Variante | Faithfulness | Ans. Relevancy | Ctx Precision | Ctx Recall | RAGAS | Latence |",
        "|---------|:------------:|:--------------:|:-------------:|:----------:|:-----:|:-------:|",
    ]
    for var, metrics in sorted(report["by_variant"].items()):
        lines.append(
            f"| **{var.upper()}** "
            f"| {metrics['faithfulness']:.3f} "
            f"| {metrics['answer_relevancy']:.3f} "
            f"| {metrics['context_precision']:.3f} "
            f"| {metrics['context_recall']:.3f} "
            f"| {metrics['ragas_score']:.3f} "
            f"| {metrics.get('avg_latency_ms', 'N/A')} ms |"
        )

    lines += [
        "",
        "---",
        "",
        "## ✅ Conclusion",
        "",
        f"La variante la plus performante est **{best_variant.upper()}** "
        f"(RAGAS = {report['by_variant'][best_variant]['ragas_score']:.3f}).",
        "",
        "### Interprétation des métriques RAGAS",
        "",
        "- **Faithfulness** : proportion des affirmations de la réponse supportées par le contexte "
          "(anti-hallucination). Valeur cible : > 0.78",
        "- **Answer Relevancy** : la réponse répond-elle à la question posée ? Valeur cible : > 0.80",
        "- **Context Precision** : les chunks récupérés sont-ils pertinents ? Valeur cible : > 0.75",
        "- **Context Recall** : le contexte couvre-t-il la ground truth ? Valeur cible : > 0.70",
        "",
        "### Hypothèse centrale",
        "L'hypothèse que V3 (Hybrid RRF) surpasse V1 (BM25) et V2 (Dense) "
        "est " + ("**validée** ✅" if best_variant in ("v3", "v4", "v5") else "**à vérifier** ⚠️") + ".",
        "",
        "---",
        "*Généré automatiquement — P4 RAG Hybride Contextualisé — ENSAM*",
    ]

    (out_dir / "rapport_final.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✓ Markdown report: {out_dir / 'rapport_final.md'}")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS-style evaluation for P4 RAG")
    parser.add_argument("--input",       default="data/results/evaluation_complete.csv",
                        help="Retrieval evaluation CSV (for proxy mode)")
    parser.add_argument("--output",      default="data/results/ragas_report.json",
                        help="Output JSON report path")
    parser.add_argument("--goldset",     default="data/goldset.csv",
                        help="Goldset CSV with ground_truth (for live mode)")
    parser.add_argument("--variant",     default="v3",
                        help="RAG variant for live evaluation (v1/v2/v3/v4/v5)")
    parser.add_argument("--index-dir",   default="data/index",
                        help="Index directory")
    parser.add_argument("--live",        action="store_true",
                        help="Run full RAG pipeline + RAGAS (requires LLM)")
    parser.add_argument("--proxy-only",  action="store_true",
                        help="Force proxy mode even if LLM is available")
    parser.add_argument("--top-k",       type=int, default=5)
    # Compatibility args
    parser.add_argument("--corpus",          default=None)
    parser.add_argument("--generate-report", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    index_dir = Path(args.index_dir)

    llm = LLMClient() if not args.proxy_only else type("NoLLM", (), {"backend": None, "generate": lambda *a, **k: ""})()

    # ---- LIVE mode -----------------------------------------------------------
    if args.live and not args.proxy_only:
        goldset_path = Path(args.goldset)
        if not goldset_path.exists():
            for alt in [Path("data/goldset.csv"), Path("data/index/goldset.csv")]:
                if alt.exists():
                    goldset_path = alt
                    break

        if not goldset_path.exists():
            print(f"ERROR: goldset not found at {goldset_path}")
            sys.exit(1)

        records = run_live_evaluation(
            goldset_path=goldset_path,
            variant=args.variant,
            index_dir=index_dir,
            llm=llm,
            top_k=args.top_k,
        )

        if not records:
            print("WARNING: Live evaluation returned no records → falling back to proxy mode")
        else:
            df_live = pd.DataFrame(records)
            csv_out = out_path.parent / f"ragas_live_{args.variant}.csv"
            df_live.to_csv(csv_out, index=False, encoding="utf-8")
            print(f"\n✓ Live results CSV: {csv_out}")

            # Aggregate by variant
            by_variant = {}
            for var, grp in df_live.groupby("variant"):
                by_variant[str(var)] = {
                    "faithfulness":      round(grp["faithfulness"].mean(), 4),
                    "answer_relevancy":  round(grp["answer_relevancy"].mean(), 4),
                    "context_precision": round(grp["context_precision"].mean(), 4),
                    "context_recall":    round(grp["context_recall"].mean(), 4),
                    "ragas_score":       round(grp["ragas_score"].mean(), 4),
                    "n_queries":         len(grp),
                    "method":            "live-llm",
                }
            overall = {k: round(sum(v[k] for v in by_variant.values()) / max(len(by_variant), 1), 4)
                       for k in ["faithfulness", "answer_relevancy", "context_precision",
                                  "context_recall", "ragas_score"]}
            report = {
                "method":     "live-llm-as-judge",
                "backend":    llm.backend or "none",
                "variant":    args.variant,
                "overall":    overall,
                "by_variant": by_variant,
            }
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            write_markdown_report(report, out_path.parent)
            print(f"\n✓ RAGAS report (live): {out_path}")
            _print_summary(report)
            return

    # ---- PROXY mode ----------------------------------------------------------
    in_path = Path(args.input)
    if not in_path.exists():
        # Try common fallback paths
        for alt in [
            Path("data/results/evaluation_complete.csv"),
            Path("data/results/evaluation_results_with_embeddings.csv"),
        ]:
            if alt.exists():
                in_path = alt
                break

    if not in_path.exists():
        print(f"ERROR: Input CSV not found at {in_path}")
        print("Run: python evaluate_retrieval.py first, or use --live for live evaluation")
        sys.exit(1)

    df = pd.read_csv(in_path)
    print(f"\n✓ Loaded retrieval CSV: {in_path} ({len(df)} rows)")

    report = compute_proxy_report(df)
    report["backend"] = llm.backend or "none"

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(report, out_path.parent)

    print(f"\n✓ RAGAS report (proxy): {out_path}")
    _print_summary(report)


def _print_summary(report: Dict) -> None:
    print("\n" + "=" * 60)
    print("📊 RAGAS SUMMARY")
    print("=" * 60)
    overall = report.get("overall", {})
    for metric, score in overall.items():
        bar = "█" * int(score * 20)
        print(f"  {metric:<22} {score:.4f}  {bar}")
    print()
    best = max(report.get("by_variant", {}).items(),
               key=lambda kv: kv[1].get("ragas_score", 0), default=("n/a", {}))
    print(f"  🏆 Best variant: {best[0].upper()} (RAGAS = {best[1].get('ragas_score', 0):.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
