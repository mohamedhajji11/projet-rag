#!/usr/bin/env python3
"""
Serveur FastMCP pour le projet P4 RAG.
Expose le pipeline RAG (variantes V1-V5) et les ressources du corpus au format MCP.

Corrections appliquées:
- Bug sqlite3.datetime corrigé → datetime.now()
- Cache lazy des instances RAG (singleton par variante)
- Gestion d'erreurs améliorée

Usage:
    fastmcp run src/mcp_server/server.py
"""

import sys
import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from fastmcp import FastMCP
except ImportError:
    print("FastMCP non installé. Run: pip install fastmcp")
    sys.exit(1)

# Ensure src is in pythonpath
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.v1_lexical import RAGV1, RAGConfig as V1Config
from src.rag.v2_dense import RAGV2, RAGConfig as V2Config
from src.rag.v3_hybrid import RAGV3, RAGConfig as V3Config

try:
    from src.rag.v4_hybrid_reranker import RAGV4, RAGV4Config
    V4_AVAILABLE = True
except ImportError:
    V4_AVAILABLE = False

try:
    from src.rag.v5_hybrid_qr import RAGV5, RAGV5Config
    V5_AVAILABLE = True
except ImportError:
    V5_AVAILABLE = False


# Initialize FastMCP Server
mcp = FastMCP("P4_RAG_Server")

INDEX_DIR = ROOT / "data" / "index"

# ============================================================================
# RAG Instance Cache (lazy singleton per variant)
# ============================================================================

_rag_cache: Dict[str, object] = {}


def _get_rag_instance(variant: str):
    """Get or create a cached RAG instance for the given variant.

    Avoids re-instantiating the RAG pipeline on every request,
    which is very slow especially for V4 (cross-encoder loading)
    and V5 (multiple components).

    Args:
        variant: RAG variant key ('v1', 'v2', 'v3', 'v4', 'v5')

    Returns:
        RAG pipeline instance

    Raises:
        ValueError: If variant is unknown or unavailable
    """
    if variant in _rag_cache:
        return _rag_cache[variant]

    if variant == "v1":
        instance = RAGV1(V1Config())
    elif variant == "v2":
        instance = RAGV2(V2Config(), INDEX_DIR)
    elif variant == "v3":
        instance = RAGV3(V3Config(), INDEX_DIR)
    elif variant == "v4":
        if not V4_AVAILABLE:
            raise ValueError("Variant V4 is not available (missing dependencies).")
        instance = RAGV4(RAGV4Config(), INDEX_DIR)
    elif variant == "v5":
        if not V5_AVAILABLE:
            raise ValueError("Variant V5 is not available (missing dependencies).")
        instance = RAGV5(RAGV5Config(), INDEX_DIR)
    else:
        raise ValueError(f"Unknown variant: {variant}. Supported: v1, v2, v3, v4, v5.")

    _rag_cache[variant] = instance
    return instance


# ============================================================================
# Resources
# ============================================================================

@mcp.resource("corpus://list")
def list_corpus_files() -> str:
    """Retourne la liste des fichiers originaux indexés dans le corpus."""
    try:
        conn = sqlite3.connect(INDEX_DIR / "metadata.db")
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT source_file FROM chunks")
        files = [row[0] for row in cursor.fetchall()]
        conn.close()
        return json.dumps({"files": files}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})

@mcp.resource("corpus://stats")
def corpus_stats() -> str:
    """Retourne les statistiques de l'indexation (nombre de chunks, types, etc)."""
    try:
        conn = sqlite3.connect(INDEX_DIR / "metadata.db")
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM chunks")
        total_chunks = cursor.fetchone()[0]

        cursor.execute("SELECT source_type, COUNT(*) FROM chunks GROUP BY source_type")
        by_type = {row[0]: row[1] for row in cursor.fetchall()}

        conn.close()
        return json.dumps({
            "total_chunks": total_chunks,
            "chunks_by_type": by_type
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})

# ============================================================================
# Tools
# ============================================================================

@mcp.tool()
def retrieve_and_answer(query: str, variant: str = "v3") -> str:
    """
    Exécute le pipeline RAG pour répondre à une question.

    Args:
        query: La question posée par l'utilisateur.
        variant: La variante RAG à utiliser ('v1', 'v2', 'v3', 'v4', 'v5'). Par défaut 'v3'.
    """
    variant = variant.lower().strip()

    try:
        rag = _get_rag_instance(variant)
        result = rag.answer(query)

        return json.dumps({
            "answer": result.get("answer", ""),
            "sources": [
                {
                    "file": c.get("source_file"),
                    "rank": c.get("rank"),
                    "score": c.get("score"),
                    "text": c.get("text", ""),
                    "chunk_id": c.get("chunk_id", ""),
                }
                for c in result.get("chunks", [])
            ],
            "variant": variant,
            "metrics": result.get("metrics", {})
        }, indent=2, ensure_ascii=False)

    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": f"Pipeline error: {str(e)}"})

@mcp.tool()
def compute_metrics() -> str:
    """
    Renvoie le dernier rapport d'évaluation des variantes RAG.
    """
    report_path = ROOT / "data" / "results" / "ragas_report.json"
    if not report_path.exists():
        return json.dumps({"error": "No evaluation report found. Please run the benchmark first."})

    with open(report_path, "r", encoding="utf-8") as f:
        return f.read()

# Session memory to keep context across A2A interactions
session_memory: List[Dict[str, Any]] = []

@mcp.tool()
def save_session_interaction(question: str, answer: str, validation: str) -> str:
    """
    Sauvegarde une interaction complète dans la mémoire de session du serveur.
    """
    interaction = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "validation_result": validation
    }
    session_memory.append(interaction)

    # Save to disk as well
    log_file = ROOT / "data" / "results" / "session_logs.jsonl"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(interaction, ensure_ascii=False) + "\n")

    return json.dumps({"status": "success", "history_length": len(session_memory)})

@mcp.tool()
def get_session_history() -> str:
    """Récupère l'historique complet de la session."""
    return json.dumps(session_memory, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    print("Démarrage du serveur FastMCP pour P4 RAG...")
    # By default, running this file will run the stdio server
    mcp.run()
