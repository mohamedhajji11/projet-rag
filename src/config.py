#!/usr/bin/env python3
"""
Configuration centralisée pour le projet P4 RAG Hybride Contextualisé.

Toutes les variantes RAG et composants du projet utilisent cette config
comme source unique de vérité pour les paramètres partagés.

Usage:
    from src.config import ProjectConfig
    config = ProjectConfig()
    # ou avec surcharge:
    config = ProjectConfig(llm_model="mistral:7b-instruct", top_k=10)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Racine du projet (deux niveaux au-dessus de src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ProjectConfig:
    """Configuration centralisée du projet P4 RAG.

    Charge les valeurs depuis les variables d'environnement (.env)
    avec des valeurs par défaut sensibles.
    """

    # --- Ollama / LLM ---
    ollama_host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "mistral:7b-instruct")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    )
    context_model: str = field(
        default_factory=lambda: os.getenv("CONTEXT_MODEL", "llama3.2")
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0"))
    )
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "")
    )

    # --- Retrieval ---
    top_k: int = field(
        default_factory=lambda: int(os.getenv("TOP_K", "5"))
    )
    top_k_initial: int = 10
    top_k_final: int = 5
    rrf_k: float = 60.0

    # --- V4 Reranker ---
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = 16
    top_k_reranked: int = 5

    # --- V5 Query Rewriting ---
    num_rewrites: int = 3
    rewrite_temperature: float = 0.7

    # --- V6 MMR + Query Expansion + Multi-Hop ---
    mmr_lambda: float = 0.5       # λ MMR : 1=pure pertinence, 0=pure diversité
    mmr_candidates: int = 20      # Nombre de candidats avant sélection MMR
    use_mmr: bool = True          # Activer/désactiver MMR
    expand_terms: int = 5         # Nombre de termes d'expansion générés
    use_expansion: bool = True    # Activer/désactiver l'expansion
    num_hops: int = 2             # Nombre de hops multi-hop
    hop_top_k: int = 10           # Candidats par hop
    use_multihop: bool = True     # Activer/désactiver le multi-hop

    # --- Paths ---
    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    corpus_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "corpus")
    index_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "index")
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "results")
    bm25_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "index" / "bm25_index.pkl")
    sqlite_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "index" / "metadata.db")
    chromadb_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "index" / "chromadb")

    # --- System Prompt ---
    system_prompt: str = (
        "Tu es un assistant IA expert. Réponds uniquement en fonction du contexte fourni. "
        "Cite toujours tes sources: [Source: filename]. "
        "Si l'information n'est pas disponible dans le contexte, réponds: "
        "'Je ne dispose pas de cette information dans le corpus.'"
    )

    def __post_init__(self):
        """Ensure output directories exist."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
