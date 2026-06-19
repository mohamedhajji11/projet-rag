#!/usr/bin/env python3
"""
check_compatibility.py — Projet P4 RAG (HAJJI Mohamed T22002)
Vérification compatibilité CPU + test de latence des modèles Ollama

Usage:
    python scripts/check_compatibility.py
    python scripts/check_compatibility.py --quick     # test rapide (1 question seulement)
    python scripts/check_compatibility.py --full      # benchmark complet 5 questions
"""

import sys
import time
import platform
import argparse
import subprocess
from pathlib import Path

# ─── Couleurs terminal ────────────────────────────────────────────────────────
class C:
    RED    = "\033[0;31m"
    GREEN  = "\033[0;32m"
    YELLOW = "\033[1;33m"
    BLUE   = "\033[0;34m"
    CYAN   = "\033[0;36m"
    BOLD   = "\033[1m"
    NC     = "\033[0m"

def ok(msg):   print(f"{C.GREEN}  ✓{C.NC}  {msg}")
def fail(msg): print(f"{C.RED}  ✗{C.NC}  {msg}")
def warn(msg): print(f"{C.YELLOW}  ⚠{C.NC}  {msg}")
def info(msg): print(f"{C.BLUE}  ℹ{C.NC}  {msg}")
def head(msg): print(f"\n{C.BOLD}{C.CYAN}{'─'*60}\n  {msg}\n{'─'*60}{C.NC}")

# ─── Configuration modèles recommandés par contrainte ─────────────────────────
MODEL_PROFILES = {
    "mistral:7b-instruct-q4_K_M": {
        "desc": "LLM principal — qualité/vitesse équilibrée (recommandé CPU)",
        "size_gb": 4.1,
        "ram_min_gb": 8,
        "expected_tok_per_sec_cpu": (3, 8),
        "quantization": "Q4_K_M",
        "role": "LLM"
    },
    "mistral:7b-q4_0": {
        "desc": "LLM alternatif — plus rapide, légèrement moins précis",
        "size_gb": 3.8,
        "ram_min_gb": 6,
        "expected_tok_per_sec_cpu": (4, 10),
        "quantization": "Q4_0",
        "role": "LLM"
    },
    "nomic-embed-text": {
        "desc": "Embeddings multilingues — léger et efficace (recommandé)",
        "size_gb": 0.27,
        "ram_min_gb": 1,
        "expected_ms_cpu": (50, 300),
        "role": "EMBED"
    },
}

TEST_QUESTIONS = [
    "Qu'est-ce que le gradient descent ?",
    "Explique le principe du RAG en une phrase.",
    "Quelle est la différence entre BM25 et les embeddings denses ?",
    "Comment fonctionne la rétropropagation ?",
    "Qu'est-ce que la Reciprocal Rank Fusion ?",
]

# =============================================================================
# 1. INFORMATIONS SYSTÈME
# =============================================================================
def check_system():
    head("1. INFORMATIONS SYSTÈME")

    # OS
    os_info = platform.system()
    os_ver  = platform.version()
    print(f"  Système     : {os_info} {platform.release()}")
    print(f"  Architecture: {platform.machine()}")
    print(f"  Python      : {sys.version.split()[0]}")

    # RAM
    try:
        import psutil
        ram_total = psutil.virtual_memory().total / (1024**3)
        ram_avail = psutil.virtual_memory().available / (1024**3)
        print(f"  RAM Total   : {ram_total:.1f} Go")
        print(f"  RAM Libre   : {ram_avail:.1f} Go")
        if ram_total < 8:
            warn(f"RAM insuffisante ({ram_total:.1f} Go < 8 Go recommandés pour mistral:7b)")
        else:
            ok(f"RAM suffisante ({ram_total:.1f} Go)")
    except ImportError:
        warn("psutil non installé — pip install psutil")

    # CPU
    try:
        import psutil
        cpu_count = psutil.cpu_count(logical=False)
        cpu_logical = psutil.cpu_count(logical=True)
        cpu_freq = psutil.cpu_freq()
        print(f"  CPU Cœurs   : {cpu_count} physiques / {cpu_logical} logiques")
        if cpu_freq:
            print(f"  CPU Freq    : {cpu_freq.current:.0f} MHz (max: {cpu_freq.max:.0f} MHz)")
        if cpu_logical < 4:
            warn(f"CPU faible ({cpu_logical} threads) — latence élevée attendue (>30s/question)")
        elif cpu_logical < 8:
            warn(f"CPU moyen ({cpu_logical} threads) — latence 15-25s/question")
        else:
            ok(f"CPU OK ({cpu_logical} threads) — latence 8-15s/question estimée")
    except ImportError:
        pass

    # GPU (pour confirmer l'absence)
    gpu_available = False
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            warn(f"GPU détecté : {gpu_name} — mais la contrainte projet impose CPU uniquement.")
            gpu_available = True
        else:
            ok("Pas de GPU CUDA — mode CPU confirmé (conforme contrainte projet).")
    except ImportError:
        ok("torch non chargé avec CUDA — mode CPU confirmé.")

    return gpu_available

# =============================================================================
# 2. VÉRIFICATION OLLAMA
# =============================================================================
def check_ollama():
    head("2. VÉRIFICATION OLLAMA")

    # Version
    try:
        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=5)
        version = result.stdout.strip() or result.stderr.strip()
        ok(f"Ollama disponible : {version}")
    except FileNotFoundError:
        fail("Ollama non installé. Lancez : curl -fsSL https://ollama.com/install.sh | sh")
        return False
    except Exception as e:
        fail(f"Erreur Ollama : {e}")
        return False

    # API accessible
    try:
        import httpx
        resp = httpx.get("http://localhost:11434/api/tags", timeout=5)
        if resp.status_code == 200:
            models_data = resp.json()
            installed = [m["name"] for m in models_data.get("models", [])]
            ok(f"API Ollama accessible (HTTP 200)")
            print(f"\n  Modèles installés ({len(installed)}) :")
            for m in installed:
                print(f"    • {m}")
            return installed
        else:
            warn(f"API Ollama répond HTTP {resp.status_code}")
            return []
    except Exception:
        warn("API Ollama non accessible. Lancez : ollama serve &")
        return []

# =============================================================================
# 3. RECOMMANDATION DE MODÈLE
# =============================================================================
def recommend_model(ram_gb=None):
    head("3. RECOMMANDATION DE MODÈLE (selon contrainte CPU)")

    print(f"\n  {'Modèle':<40} {'RAM min':<10} {'Quant.':<10} {'Rôle'}")
    print(f"  {'─'*40} {'─'*9} {'─'*9} {'─'*10}")
    for name, p in MODEL_PROFILES.items():
        role_tag = f"[{p['role']}]"
        print(f"  {name:<40} {p['ram_min_gb']} Go{'':<6} {p['quantization'] if 'quantization' in p else 'N/A':<10} {role_tag}")

    print(f"""
  Recommandation pour votre projet P4 :
  ┌──────────────────────────────────────────────────────┐
  │  LLM     → mistral:7b-instruct-q4_K_M               │
  │            (Q4_K_M = meilleur équilibre qualité/RAM) │
  │  EMBED   → nomic-embed-text                          │
  │            (274 Mo, multilingue, local via Ollama)   │
  │  RERANK  → cross-encoder/ms-marco-MiniLM-L-6-v2     │
  │            (80 Mo HuggingFace, CPU-friendly)         │
  └──────────────────────────────────────────────────────┘

  Pourquoi Q4_K_M et non Q4_0 ?
    • Q4_0 : plus rapide (+15%) mais perd ~2% de précision
    • Q4_K_M : quantisation "k-quants" — préserve mieux
      les couches d'attention → meilleure faithfulness
    • Pour l'évaluation RAGAS (temperature=0), Q4_K_M
      produit des scores plus stables et reproductibles.
""")

# =============================================================================
# 4. TEST DE LATENCE LLM
# =============================================================================
def test_llm_latency(model: str, questions: list, n_questions: int = 2):
    head(f"4. TEST LATENCE LLM — {model}")

    try:
        import ollama as ollama_client
    except ImportError:
        fail("pip install ollama manquant.")
        return

    results = []
    questions_to_test = questions[:n_questions]

    for i, question in enumerate(questions_to_test, 1):
        print(f"\n  Question {i}/{len(questions_to_test)} : {question[:60]}...")
        try:
            t_start = time.perf_counter()
            response = ollama_client.chat(
                model=model,
                messages=[{"role": "user", "content": question}],
                options={"temperature": 0, "num_predict": 100}
            )
            t_end = time.perf_counter()
            latency = t_end - t_start
            answer = response["message"]["content"][:80].replace("\n", " ")
            tokens_out = response.get("eval_count", 0)
            tok_per_sec = tokens_out / latency if latency > 0 and tokens_out > 0 else 0

            results.append(latency)
            print(f"  ┌─ Latence     : {C.BOLD}{latency:.2f}s{C.NC}")
            print(f"  ├─ Tokens/s    : {tok_per_sec:.1f}")
            print(f"  └─ Réponse     : {answer}...")

            if latency < 15:
                ok(f"Latence excellente pour CPU ({latency:.1f}s)")
            elif latency < 25:
                ok(f"Latence acceptable pour CPU ({latency:.1f}s — conforme <25s)")
            else:
                warn(f"Latence élevée ({latency:.1f}s > 25s) — à documenter dans l'article")

        except Exception as e:
            fail(f"Erreur lors du test : {e}")

    if results:
        avg = sum(results) / len(results)
        print(f"\n  Moyenne latence LLM : {avg:.2f}s")
        print(f"  Min : {min(results):.2f}s  |  Max : {max(results):.2f}s")
        return avg

# =============================================================================
# 5. TEST DE LATENCE EMBEDDING
# =============================================================================
def test_embed_latency(model: str = "nomic-embed-text", n_tests: int = 5):
    head(f"5. TEST LATENCE EMBEDDING — {model}")

    try:
        import ollama as ollama_client
    except ImportError:
        fail("pip install ollama manquant.")
        return

    test_texts = [
        "Le gradient descent est une méthode d'optimisation.",
        "BM25 est un algorithme de recherche lexicale basé sur TF-IDF amélioré.",
        "Les réseaux de neurones utilisent la rétropropagation pour apprendre.",
        "La Reciprocal Rank Fusion combine les scores de plusieurs retriever.",
        "RAGAS évalue les pipelines RAG avec faithfulness et context recall.",
    ]

    latencies = []
    print(f"\n  Génération de {n_tests} embeddings...")
    for i, text in enumerate(test_texts[:n_tests], 1):
        try:
            t_start = time.perf_counter()
            resp = ollama_client.embeddings(model=model, prompt=text)
            t_end = time.perf_counter()
            lat = t_end - t_start
            latencies.append(lat)
            print(f"  [{i}] {lat*1000:.0f}ms — dim={len(resp['embedding'])}")
        except Exception as e:
            fail(f"Erreur embedding [{i}] : {e}")

    if latencies:
        avg_ms = sum(latencies) / len(latencies) * 1000
        print(f"\n  Latence moyenne embedding : {avg_ms:.0f}ms")
        if avg_ms < 500:
            ok(f"Embedding très rapide ({avg_ms:.0f}ms) — optimal pour indexation")
        elif avg_ms < 2000:
            ok(f"Embedding acceptable ({avg_ms:.0f}ms)")
        else:
            warn(f"Embedding lent ({avg_ms:.0f}ms) — l'indexation corpus sera longue")
        return avg_ms

# =============================================================================
# 6. TEST CROSS-ENCODER RERANKER
# =============================================================================
def test_reranker():
    head("6. TEST CROSS-ENCODER (ms-marco-MiniLM-L-6-v2)")

    try:
        from sentence_transformers import CrossEncoder
        print("  Chargement du modèle...")
        t0 = time.perf_counter()
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        t_load = time.perf_counter() - t0
        ok(f"Modèle chargé en {t_load:.1f}s")

        query = "Qu'est-ce que le RAG hybride ?"
        passages = [
            "Le RAG hybride combine la recherche lexicale BM25 et la recherche dense par embeddings.",
            "Le gradient descent est utilisé pour entraîner les réseaux de neurones.",
            "La Reciprocal Rank Fusion fusionne les listes de résultats de plusieurs retriever.",
        ]

        t0 = time.perf_counter()
        scores = model.predict([(query, p) for p in passages])
        t_rerank = time.perf_counter() - t0

        print(f"\n  Reranking de {len(passages)} passages :")
        ranked = sorted(zip(scores, passages), reverse=True)
        for score, passage in ranked:
            relevance = "✓ Pertinent" if score > 0 else "✗ Non pertinent"
            print(f"  [{score:+.3f}] {relevance}: {passage[:70]}...")

        ok(f"Reranking effectué en {t_rerank*1000:.0f}ms pour {len(passages)} passages")
        if t_rerank < 1.0:
            ok("Reranker très rapide sur CPU — adapté à top_k=15→5")
        else:
            warn(f"Reranker lent ({t_rerank:.1f}s) — impactera la latence V4")

        return t_rerank

    except ImportError:
        fail("sentence-transformers non installé : pip install sentence-transformers")
    except Exception as e:
        fail(f"Erreur reranker : {e}")

# =============================================================================
# 7. RÉSUMÉ ET RECOMMANDATIONS
# =============================================================================
def print_summary(llm_latency, embed_latency_ms, rerank_latency):
    head("7. RÉSUMÉ ET ESTIMATION LATENCE PAR VARIANTE")

    if not all([llm_latency, embed_latency_ms, rerank_latency]):
        warn("Données incomplètes — estimation partielle.")
        return

    embed_s = (embed_latency_ms or 0) / 1000
    rerank_s = rerank_latency or 0

    estimates = {
        "V1 BM25":                 llm_latency,
        "V2 Dense":                embed_s * 1.5 + llm_latency,
        "V3 Hybride (BM25+Dense)": embed_s * 1.5 + 0.5 + llm_latency,
        "V4 +Reranker":            embed_s * 1.5 + 0.5 + rerank_s + llm_latency,
        "V5 +QueryRewriting":      embed_s * 1.5 + 0.5 + llm_latency * 1.4,
    }

    print(f"\n  {'Variante':<35} {'Estimée':<12} {'Seuil':<10} {'Statut'}")
    print(f"  {'─'*35} {'─'*11} {'─'*9} {'─'*10}")
    for variant, est in estimates.items():
        status = f"{C.GREEN}OK{C.NC}" if est < 25 else f"{C.YELLOW}LENT{C.NC}"
        print(f"  {variant:<35} ~{est:>5.1f}s      < 25s     {status}")

    print(f"""
  Conseils pour votre machine :
    1. Activez 'num_threads' dans Ollama :
       OLLAMA_NUM_PARALLEL=1 ollama serve &
    2. Fermez tous les autres programmes pendant les benchmarks
    3. Utilisez temperature=0 pour la reproductibilité (pas de variabilité)
    4. Si latence > 25s : réduisez top_k de 5 à 3, ou chunk_size à 128
    5. Documentez la latence mesurée — c'est une donnée scientifique valide

  Fichier de config recommandé (.env) :
    LLM_MODEL=mistral:7b-instruct-q4_K_M
    EMBED_MODEL=nomic-embed-text
    TOP_K=5
    RRF_K=60
    TEMPERATURE=0
    MAX_TOKENS=512
""")

# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Vérification compatibilité CPU — Projet P4 RAG")
    parser.add_argument("--quick", action="store_true", help="Test rapide (1 question LLM)")
    parser.add_argument("--full",  action="store_true", help="Benchmark complet (5 questions)")
    parser.add_argument("--model", default="mistral:7b-instruct-q4_K_M", help="Modèle LLM à tester")
    args = parser.parse_args()

    print(f"\n{C.BOLD}{C.CYAN}{'='*60}")
    print(f"  Projet P4 — Vérification Compatibilité CPU")
    print(f"  HAJJI Mohamed (T22002) — ENSAM")
    print(f"{'='*60}{C.NC}")

    n_llm_questions = 1 if args.quick else (5 if args.full else 2)

    # Exécution des checks
    check_system()
    installed_models = check_ollama()
    recommend_model()

    llm_latency     = None
    embed_latency   = None
    rerank_latency  = None

    if installed_models:
        # Choisir le modèle disponible
        target_model = args.model
        if target_model not in (installed_models or []):
            # Fallback sur le premier modèle disponible
            candidates = [m for m in (installed_models or []) if "mistral" in m]
            if candidates:
                target_model = candidates[0]
                warn(f"Modèle {args.model} non trouvé → utilisation de {target_model}")
            else:
                warn(f"Aucun modèle Mistral trouvé — test LLM ignoré.")
                target_model = None

        if target_model:
            llm_latency = test_llm_latency(target_model, TEST_QUESTIONS, n_llm_questions)

        if "nomic-embed-text" in (installed_models or []):
            embed_latency = test_embed_latency("nomic-embed-text")
        else:
            warn("nomic-embed-text non installé — lancez : ollama pull nomic-embed-text")
    else:
        warn("Ollama non accessible — tests LLM et embedding ignorés.")

    rerank_latency = test_reranker()
    print_summary(llm_latency, embed_latency, rerank_latency)

    print(f"{C.BOLD}{'='*60}")
    print(f"  Diagnostic terminé.")
    print(f"  Résultats à documenter dans votre article (section 4.3)")
    print(f"{'='*60}{C.NC}\n")

if __name__ == "__main__":
    main()
