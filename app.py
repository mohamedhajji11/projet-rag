#!/usr/bin/env python3
"""
Interface Web — P4 RAG Hybride Contextualisé.

Backend FastAPI exposant les variantes RAG (V1-V5) via API REST
et servant l'interface web frontend.

Usage:
    python app.py
    # ou
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Étudiant: HAJJI Mohamed (T22002)
Module: IA Agentique — ENSAM
"""

import os
import sys
import json
import sqlite3
import time
import traceback
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

# Ensure project root is in path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
except ImportError:
    print("❌ FastAPI non installé. Run: pip install fastapi uvicorn[standard]")
    sys.exit(1)

try:
    import uvicorn
except ImportError:
    print("❌ Uvicorn non installé. Run: pip install uvicorn[standard]")
    sys.exit(1)

# ============================================================================
# App Configuration
# ============================================================================

app = FastAPI(
    title="P4 RAG Hybride Contextualisé",
    description="Interface web pour le système RAG hybride avec 5 variantes de retrieval",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

INDEX_DIR = ROOT / "data" / "index"
STATIC_DIR = ROOT / "static"

# Create static dir if needed
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ============================================================================
# RAG Instance Cache
# ============================================================================

_rag_cache: Dict[str, Any] = {}
_available_variants: Dict[str, bool] = {}
_active_model: str = os.getenv("OLLAMA_MODEL", "mistral:7b-instruct")


def _check_variants():
    """Check which RAG variants are available."""
    global _available_variants

    variants = {}
    import traceback

    # V1
    try:
        from src.rag.v1_lexical import RAGV1, RAGConfig as V1Config
        variants["v1"] = True
    except BaseException as e:
        print(f"[-] V1 import failed:")
        traceback.print_exc()
        variants["v1"] = False

    # V2
    try:
        from src.rag.v2_dense import RAGV2, RAGConfig as V2Config
        variants["v2"] = True
    except BaseException as e:
        print(f"[-] V2 import failed:")
        traceback.print_exc()
        variants["v2"] = False

    # V3
    try:
        from src.rag.v3_hybrid import RAGV3, RAGConfig as V3Config
        variants["v3"] = True
    except BaseException as e:
        print(f"[-] V3 import failed:")
        traceback.print_exc()
        variants["v3"] = False

    # V4
    try:
        from src.rag.v4_hybrid_reranker import RAGV4, RAGV4Config
        variants["v4"] = True
    except BaseException as e:
        print(f"[-] V4 import failed:")
        traceback.print_exc()
        variants["v4"] = False

    # V5
    try:
        from src.rag.v5_hybrid_qr import RAGV5, RAGV5Config
        variants["v5"] = True
    except BaseException as e:
        print(f"[-] V5 import failed:")
        traceback.print_exc()
        variants["v5"] = False

    # V6
    try:
        from src.rag.v6_advanced import RAGV6, RAGV6Config
        variants["v6"] = True
    except BaseException as e:
        print(f"[-] V6 import failed:")
        traceback.print_exc()
        variants["v6"] = False

    _available_variants = variants
    return variants


def _get_rag_instance(variant: str):
    """Get or create a cached RAG instance."""
    if variant in _rag_cache:
        return _rag_cache[variant]

    from src.config import ProjectConfig
    project_config = ProjectConfig()

    # Use the globally active model (can be changed at runtime via /api/set-model)
    active_llm = _active_model

    if variant == "v1":
        from src.rag.v1_lexical import RAGV1, RAGConfig as V1Config
        config = V1Config(
            ollama_host=project_config.ollama_host,
            llm_model=active_llm,
            temperature=project_config.temperature
        )
        instance = RAGV1(config)
    elif variant == "v2":
        from src.rag.v2_dense import RAGV2, RAGConfig as V2Config
        config = V2Config(
            ollama_host=project_config.ollama_host,
            llm_model=active_llm,
            embedding_model=project_config.embedding_model,
            temperature=project_config.temperature,
            top_k=project_config.top_k
        )
        instance = RAGV2(config, INDEX_DIR)
    elif variant == "v3":
        from src.rag.v3_hybrid import RAGV3, RAGConfig as V3Config
        config = V3Config(
            ollama_host=project_config.ollama_host,
            llm_model=active_llm,
            embedding_model=project_config.embedding_model,
            temperature=project_config.temperature,
            top_k_initial=project_config.top_k_initial,
            top_k_final=project_config.top_k_final,
            rrf_k=project_config.rrf_k
        )
        instance = RAGV3(config, INDEX_DIR)
    elif variant == "v4":
        from src.rag.v4_hybrid_reranker import RAGV4, RAGV4Config
        config = RAGV4Config(
            ollama_host=project_config.ollama_host,
            llm_model=active_llm,
            embedding_model=project_config.embedding_model,
            temperature=project_config.temperature,
            top_k_initial=project_config.top_k_initial,
            top_k_reranked=project_config.top_k_reranked,
            rrf_k=project_config.rrf_k,
            reranker_model=project_config.reranker_model,
            reranker_batch_size=project_config.reranker_batch_size
        )
        instance = RAGV4(config, INDEX_DIR)
    elif variant == "v5":
        from src.rag.v5_hybrid_qr import RAGV5, RAGV5Config
        config = RAGV5Config(
            ollama_host=project_config.ollama_host,
            llm_model=active_llm,
            embedding_model=project_config.embedding_model,
            temperature=project_config.temperature,
            top_k_initial=project_config.top_k_initial,
            top_k_final=project_config.top_k_final,
            rrf_k=project_config.rrf_k,
            num_rewrites=project_config.num_rewrites,
            rewrite_temperature=project_config.rewrite_temperature
        )
        instance = RAGV5(config, INDEX_DIR)
    elif variant == "v6":
        from src.rag.v6_advanced import RAGV6, RAGV6Config
        config = RAGV6Config(
            ollama_host=project_config.ollama_host,
            llm_model=active_llm,
            embedding_model=project_config.embedding_model,
            temperature=project_config.temperature,
            top_k_initial=project_config.mmr_candidates,
            top_k_final=project_config.top_k_final,
            rrf_k=project_config.rrf_k,
            mmr_lambda=project_config.mmr_lambda,
            use_mmr=project_config.use_mmr,
            expand_terms=project_config.expand_terms,
            use_expansion=project_config.use_expansion,
            num_hops=project_config.num_hops,
            hop_top_k=project_config.hop_top_k,
            use_multihop=project_config.use_multihop,
        )
        instance = RAGV6(config, INDEX_DIR)
    else:
        raise ValueError(f"Variante inconnue: {variant}")

    _rag_cache[variant] = instance
    return instance


# ============================================================================
# Request / Response Models
# ============================================================================

class AskRequest(BaseModel):
    question: str
    variant: str = "v3"
    selected_files: Optional[list[str]] = None


class CompareRequest(BaseModel):
    question: str
    variants: list[str] = ["v1", "v2", "v3"]
    selected_files: Optional[list[str]] = None


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check():
    """Check system health including Ollama and Groq status."""
    ollama_status = False
    ollama_models = []
    error_msg = None
    ollama_host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    try:
        import requests as req_lib
        r = req_lib.get(f"{ollama_host}/api/tags", timeout=5)
        r.raise_for_status()
        data = r.json()
        ollama_status = True
        ollama_models = [m.get("name", m.get("model", "")) for m in data.get("models", [])]
    except Exception as e:
        ollama_status = False
        error_msg = str(e)

    # Check Groq Key
    from dotenv import load_dotenv
    load_dotenv()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_status = len(groq_key) > 0

    # Check index
    index_exists = (INDEX_DIR / "metadata.db").exists() and (INDEX_DIR / "chromadb").exists()

    return {
        "status": "ok",
        "ollama": {
            "running": ollama_status,
            "models": ollama_models,
            "configured_model": _active_model,
            "error": error_msg
        },
        "groq": {
            "configured": groq_status
        },
        "index": {
            "exists": index_exists,
            "path": str(INDEX_DIR)
        },
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/models")
async def list_models():
    """List all available Ollama and Groq models."""
    global _active_model
    ollama_host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    groq_models = [
        {
            "name": "groq/llama-3.3-70b-versatile",
            "size_gb": 0,
            "family": "llama3.3",
            "params": "70B",
            "quant": "API",
            "active": _active_model == "groq/llama-3.3-70b-versatile",
        },
        {
            "name": "groq/llama-3.1-8b-instant",
            "size_gb": 0,
            "family": "llama3.1",
            "params": "8B",
            "quant": "API",
            "active": _active_model == "groq/llama-3.1-8b-instant",
        },
        {
            "name": "groq/mixtral-8x7b-32768",
            "size_gb": 0,
            "family": "mixtral",
            "params": "8x7B",
            "quant": "API",
            "active": _active_model == "groq/mixtral-8x7b-32768",
        },
        {
            "name": "groq/gemma2-9b-it",
            "size_gb": 0,
            "family": "gemma2",
            "params": "9B",
            "quant": "API",
            "active": _active_model == "groq/gemma2-9b-it",
        }
    ]
    
    models = []
    try:
        import requests as req_lib
        r = req_lib.get(f"{ollama_host}/api/tags", timeout=5)
        r.raise_for_status()
        data = r.json()
        for m in data.get("models", []):
            caps = m.get("capabilities", [])
            # Only LLM models (not embedding-only)
            if "completion" in caps or ("embedding" not in caps and caps):
                models.append({
                    "name": m.get("name", ""),
                    "size_gb": round(m.get("size", 0) / 1e9, 1),
                    "family": m.get("details", {}).get("family", "unknown"),
                    "params": m.get("details", {}).get("parameter_size", "?"),
                    "quant": m.get("details", {}).get("quantization_level", "?"),
                    "active": m.get("name", "") == _active_model,
                })
    except Exception as e:
        pass
        
    all_models = models + groq_models
    return {"models": all_models, "active": _active_model}


class SetModelRequest(BaseModel):
    model: str


@app.post("/api/set-model")
async def set_model(request: SetModelRequest):
    """Change the active LLM model (clears RAG cache)."""
    global _active_model, _rag_cache
    _active_model = request.model.strip()
    # Clear cache so next request picks up new model
    _rag_cache.clear()
    os.environ["OLLAMA_MODEL"] = _active_model
    return {"status": "ok", "active_model": _active_model, "cache_cleared": True}


@app.get("/api/variants")
async def list_variants():
    """List available RAG variants with descriptions."""
    variants = _check_variants()

    descriptions = {
        "v1": {
            "name": "V1 — BM25 Lexical",
            "description": "Recherche par mots-clés (BM25 Okapi)",
            "icon": "",
            "speed": "ultra-rapide",
            "method": "Lexical"
        },
        "v2": {
            "name": "V2 — Dense Semantic",
            "description": "Embeddings nomic-embed-text via ChromaDB",
            "icon": "",
            "speed": "lent",
            "method": "Sémantique"
        },
        "v3": {
            "name": "V3 — Hybrid RRF",
            "description": "BM25 + Dense fusionnés par Reciprocal Rank Fusion",
            "icon": "",
            "speed": "équilibré",
            "method": "Hybride"
        },
        "v4": {
            "name": "V4 — Hybrid + Reranker",
            "description": "V3 + cross-encoder reranking",
            "icon": "",
            "speed": "modéré",
            "method": "Hybride + Reranker"
        },
        "v5": {
            "name": "V5 — Hybrid + Query Rewriting",
            "description": "V3 + reformulation LLM multi-query",
            "icon": "",
            "speed": "lent",
            "method": "Hybride + Rewriting"
        },
        "v6": {
            "name": "V6 — MMR + Expansion + Multi-Hop",
            "description": "Query Expansion + Hybrid RRF + MMR diversification + Multi-Hop raisonnement",
            "icon": "",
            "speed": "avancé",
            "method": "MMR + Expansion + Multi-Hop"
        },
    }

    result = []
    for key, available in variants.items():
        info = descriptions.get(key, {})
        info["id"] = key
        info["available"] = available
        result.append(info)

    return {"variants": result}


@app.get("/api/corpus/stats")
async def corpus_stats():
    """Get corpus statistics."""
    try:
        db_path = INDEX_DIR / "metadata.db"
        if not db_path.exists():
            return {"error": "Base de données non trouvée. Lancez: python src/ingestion/index_corpus.py"}

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Total chunks
        cursor.execute("SELECT COUNT(*) as total FROM chunks")
        total_chunks = cursor.fetchone()["total"]

        # By source type
        cursor.execute("SELECT source_type, COUNT(*) as count FROM chunks GROUP BY source_type")
        by_type = {row["source_type"]: row["count"] for row in cursor.fetchall()}

        # Distinct files
        cursor.execute("SELECT DISTINCT source_file FROM chunks")
        files = [row["source_file"] for row in cursor.fetchall()]

        # Total tokens
        cursor.execute("SELECT SUM(token_count) as total_tokens FROM chunks")
        row = cursor.fetchone()
        total_tokens = row["total_tokens"] if row["total_tokens"] else 0

        conn.close()

        return {
            "total_chunks": total_chunks,
            "total_tokens": total_tokens,
            "total_files": len(files),
            "files": files,
            "chunks_by_type": by_type
        }
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/ask")
def ask_question(request: AskRequest):
    """Ask a question using a specific RAG variant."""
    variant = request.variant.lower().strip()
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide")

    # Check variant availability
    variants = _check_variants()
    if variant not in variants:
        raise HTTPException(status_code=400, detail=f"Variante inconnue: {variant}")
    if not variants[variant]:
        raise HTTPException(
            status_code=400,
            detail=f"Variante {variant.upper()} non disponible (dépendances manquantes)"
        )

    try:
        rag = _get_rag_instance(variant)
        total_start = time.perf_counter()
        
        # Check signature compatibility and call with selected_files
        import inspect
        sig = inspect.signature(rag.answer)
        if "selected_files" in sig.parameters:
            result = rag.answer(question, selected_files=request.selected_files)
        else:
            result = rag.answer(question)
            
        total_elapsed = (time.perf_counter() - total_start) * 1000

        # Normalize response
        chunks = []
        for c in result.get("chunks", []):
            chunks.append({
                "chunk_id": c.get("chunk_id", ""),
                "source_file": c.get("source_file", "unknown"),
                "source_type": c.get("source_type", "unknown"),
                "page": c.get("page", 0),
                "score": round(c.get("score", 0), 4),
                "rank": c.get("rank", 0),
                "method": c.get("method", variant.upper()),
                "text": c.get("text", "")[:500],  # Limit text preview
                "bm25_rank": c.get("bm25_rank"),
                "bm25_score": round(c["bm25_score"], 4) if c.get("bm25_score") is not None else None,
                "dense_rank": c.get("dense_rank"),
                "dense_score": round(c["dense_score"], 4) if c.get("dense_score") is not None else None,
            })

        metrics = result.get("metrics", {})

        return {
            "answer": result.get("answer", ""),
            "variant": variant,
            "question": question,
            "chunks": chunks,
            "metrics": {
                "bm25_time_ms": round(metrics.get("bm25_time_ms", 0), 1),
                "dense_time_ms": round(metrics.get("dense_time_ms", 0), 1),
                "retrieval_time_ms": round(metrics.get("retrieval_time_ms", 0), 1),
                "generation_time_ms": round(metrics.get("generation_time_ms", 0), 1),
                "total_time_ms": round(metrics.get("total_time_ms", total_elapsed), 1),
            },
            "timestamp": datetime.now().isoformat()
        }

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Index non trouvé. Lancez d'abord: python src/ingestion/index_corpus.py\n{str(e)}"
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur pipeline RAG: {str(e)}")


@app.post("/api/compare")
def compare_variants(request: CompareRequest):
    """Compare multiple variants on the same question."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide")

    variants = _check_variants()
    results = []

    for variant in request.variants:
        variant = variant.lower().strip()
        if variant not in variants or not variants[variant]:
            results.append({
                "variant": variant,
                "error": f"Variante {variant.upper()} non disponible",
                "answer": "",
                "chunks": [],
                "metrics": {}
            })
            continue

        try:
            rag = _get_rag_instance(variant)
            total_start = time.perf_counter()
            
            # Check signature compatibility and call with selected_files
            import inspect
            sig = inspect.signature(rag.answer)
            if "selected_files" in sig.parameters:
                result = rag.answer(question, selected_files=request.selected_files)
            else:
                result = rag.answer(question)
                
            total_elapsed = (time.perf_counter() - total_start) * 1000

            chunks = []
            for c in result.get("chunks", []):
                chunks.append({
                    "chunk_id": c.get("chunk_id", ""),
                    "source_file": c.get("source_file", "unknown"),
                    "score": round(c.get("score", 0), 4),
                    "rank": c.get("rank", 0),
                    "text": c.get("text", "")[:300],
                    "bm25_rank": c.get("bm25_rank"),
                    "bm25_score": round(c["bm25_score"], 4) if c.get("bm25_score") is not None else None,
                    "dense_rank": c.get("dense_rank"),
                    "dense_score": round(c["dense_score"], 4) if c.get("dense_score") is not None else None,
                })

            metrics = result.get("metrics", {})
            results.append({
                "variant": variant,
                "answer": result.get("answer", ""),
                "chunks": chunks,
                "metrics": {
                    "retrieval_time_ms": round(metrics.get("retrieval_time_ms", 0), 1),
                    "generation_time_ms": round(metrics.get("generation_time_ms", 0), 1),
                    "total_time_ms": round(metrics.get("total_time_ms", total_elapsed), 1),
                },
            })
        except Exception as e:
            results.append({
                "variant": variant,
                "error": str(e),
                "answer": "",
                "chunks": [],
                "metrics": {}
            })

    return {
        "question": question,
        "results": results,
        "timestamp": datetime.now().isoformat()
    }




# ============================================================================
# Export Results API
# ============================================================================

class ExportRequest(BaseModel):
    format: str = "json"
    question: str = ""
    results: list = []


@app.post("/api/export")
async def export_results(request: ExportRequest):
    """Export single or multi-variant results as JSON, CSV, or Markdown."""
    from fastapi.responses import Response
    import csv as csv_module, io, json as _json

    fmt = request.format.lower().strip()
    results = request.results
    question = request.question
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if not results:
        raise HTTPException(status_code=400, detail="Aucun resultat a exporter")

    if fmt == "json":
        payload = {"question": question, "exported_at": datetime.now().isoformat(),
                   "model": _active_model, "results": results}
        return Response(content=_json.dumps(payload, ensure_ascii=False, indent=2),
                        media_type="application/json",
                        headers={"Content-Disposition": f"attachment; filename=rag_export_{ts}.json"})

    elif fmt == "csv":
        buf = io.StringIO()
        w = csv_module.writer(buf)
        w.writerow(["question","variant","answer","total_ms","retrieval_ms","generation_ms","chunks"])
        for r in results:
            m = r.get("metrics", {})
            w.writerow([question, r.get("variant",""), r.get("answer","").replace("\n"," "),
                        m.get("total_time_ms",""), m.get("retrieval_time_ms",""),
                        m.get("generation_time_ms",""), len(r.get("chunks",[]))])
        return Response(content=buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=rag_export_{ts}.csv"})

    elif fmt == "markdown":
        lines = ["# Export RAG — P4 RAG Hybride Contextualise", "",
                 f"**Question :** {question}", f"**Modele LLM :** `{_active_model}`",
                 f"**Date :** {datetime.now().strftime('%d/%m/%Y %H:%M')}", "", "---", ""]
        for r in results:
            m = r.get("metrics", {})
            lines += [f"## {r.get('variant','').upper()}", "",
                      f"**Latence :** {m.get('total_time_ms',0):.0f} ms | "
                      f"**Retrieval :** {m.get('retrieval_time_ms',0):.0f} ms | "
                      f"**Generation :** {m.get('generation_time_ms',0):.0f} ms", "",
                      "### Reponse", "", r.get("answer","_Pas de reponse_"), ""]
            chunks = r.get("chunks", [])
            if chunks:
                lines += ["### Sources", "", "| # | Fichier | Score |", "|---|---------|-------|"]
                for i, c in enumerate(chunks[:5], 1):
                    lines.append(f"| {i} | {c.get('source_file','?')} | {c.get('score',0):.4f} |")
                lines.append("")
            lines += ["---", ""]
        lines.append("*P4 RAG Hybride — ENSAM — HAJJI Mohamed (T22002)*")
        return Response(content="\n".join(lines), media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=rag_export_{ts}.md"})

    raise HTTPException(status_code=400, detail=f"Format non supporte: {fmt}. Utilisez: json, csv, markdown")

# ============================================================================
# Dynamic Corpus Management API
# ============================================================================

from fastapi import UploadFile, File, Form
import threading

class DeleteFileRequest(BaseModel):
    path: str


@app.get("/api/corpus/files")
async def list_corpus_files():
    """List all files in the corpus directory grouped by type."""
    from src.config import ProjectConfig
    config = ProjectConfig()
    corpus_dir = config.corpus_dir
    
    files = []
    if corpus_dir.exists():
        for p in sorted(corpus_dir.glob('**/*')):
            if p.is_file() and not p.name.startswith('.'):
                # Determine type based on parent directory
                rel_path = p.relative_to(corpus_dir)
                parts = rel_path.parts
                source_type = "général"
                if len(parts) > 1:
                    if parts[0] == "cours":
                        source_type = "cours"
                    elif parts[0] in ["td", "tds"]:
                        source_type = "td"
                    elif parts[0] in ["examen", "examens"]:
                        source_type = "examen"
                
                files.append({
                    "name": p.name,
                    "path": str(rel_path.as_posix()),
                    "size_kb": round(p.stat().st_size / 1024, 1),
                    "type": source_type
                })
    return {"files": files}


@app.post("/api/corpus/upload")
async def upload_corpus_file(
    file: UploadFile = File(...),
    doc_type: str = Form("general")
):
    """Upload a new document to the corpus."""
    from src.config import ProjectConfig
    config = ProjectConfig()
    corpus_dir = config.corpus_dir
    
    # Target directory mapping
    type_subdirs = {
        "cours": "cours",
        "td": "tds",
        "examen": "examens",
        "general": ""
    }
    
    subdir_name = type_subdirs.get(doc_type.lower(), "")
    target_dir = corpus_dir / subdir_name
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the file
    file_path = target_dir / file.filename
    try:
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        return {"status": "ok", "message": f"Fichier {file.filename} importé avec succès"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur d'upload : {str(e)}")


@app.post("/api/corpus/delete")
async def delete_corpus_file(request: DeleteFileRequest):
    """Delete a document from the corpus."""
    from src.config import ProjectConfig
    config = ProjectConfig()
    corpus_dir = config.corpus_dir
    
    file_path = (corpus_dir / request.path).resolve()
    # Security check: ensure path is within corpus_dir
    if not str(file_path).startswith(str(corpus_dir.resolve())):
        raise HTTPException(status_code=400, detail="Accès non autorisé")
        
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Fichier non trouvé")
        
    try:
        file_path.unlink()
        return {"status": "ok", "message": "Fichier supprimé"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de suppression : {str(e)}")


# Global status dict for indexing progress
_indexing_status = {
    "status": "idle", # 'idle', 'running', 'success', 'error'
    "message": "",
    "start_time": None,
    "duration_seconds": 0
}

def _run_indexing_bg():
    global _indexing_status, _rag_cache
    _indexing_status["status"] = "running"
    _indexing_status["message"] = "Initialisation de l'indexation..."
    start = time.perf_counter()
    try:
        from index_corpus import CorpusIndexer
        # Initialize and run
        _indexing_status["message"] = "Chargement des documents et découpage (chunking)..."
        indexer = CorpusIndexer()
        
        # Load and chunk
        docs = indexer.load_documents()
        chunks = indexer.chunk_documents(docs)
        
        # Index BM25
        _indexing_status["message"] = "Construction de l'index BM25 (recherche lexicale)..."
        indexer.index_bm25(chunks)
        
        # Index ChromaDB
        _indexing_status["message"] = "Génération des embeddings et indexation vectorielle dans ChromaDB..."
        indexer.index_chromadb(chunks)
        
        # Index SQLite
        _indexing_status["message"] = "Enregistrement des métadonnées dans la base de données..."
        indexer.index_sqlite(chunks)
        
        # Save index report
        indexer.stats.index_duration_seconds = time.perf_counter() - start
        indexer.save_index_report()
        
        # Clear cached RAG instances so they reload the new index
        _rag_cache.clear()
        
        _indexing_status["status"] = "success"
        _indexing_status["message"] = "Indexation terminée avec succès !"
        _indexing_status["duration_seconds"] = round(time.perf_counter() - start, 1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        _indexing_status["status"] = "error"
        _indexing_status["message"] = f"Erreur lors de l'indexation : {str(e)}"


@app.post("/api/corpus/reindex")
async def rebuild_index():
    """Trigger a background indexing process."""
    global _indexing_status
    if _indexing_status["status"] == "running":
        return {"status": "running", "message": "Indexation déjà en cours"}
        
    thread = threading.Thread(target=_run_indexing_bg)
    thread.daemon = True
    thread.start()
    return {"status": "started", "message": "Indexation lancée en arrière-plan"}


@app.get("/api/corpus/reindex-status")
async def reindex_status():
    """Get current status of indexing process."""
    return _indexing_status


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("[*] P4 RAG -- Interface Web Locale")
    print("=" * 60)
    print(f"[DIR] Projet: {ROOT}")
    print(f"[WEB] URL: http://localhost:8000")
    print(f"[API] Health: http://localhost:8000/api/health")
    print("=" * 60 + "\n")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
