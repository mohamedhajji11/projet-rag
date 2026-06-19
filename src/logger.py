#!/usr/bin/env python3
"""
Logging structuré pour le projet P4 RAG.

Fournit un logger configuré avec format uniforme pour tous les modules.

Usage:
    from src.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Message")
    logger.error("Erreur: %s", err)
"""

import logging
import sys
from pathlib import Path

# Racine du projet
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOG_DIR = _PROJECT_ROOT / "logs"
_LOG_DIR.mkdir(parents=True, exist_ok=True)

_LOG_FORMAT = "%(asctime)s [%(levelname)-7s] %(name)-25s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Flag pour éviter de configurer le root logger plusieurs fois
_configured = False


def _configure_root_logger() -> None:
    """Configure le root logger une seule fois."""
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Console handler (UTF-8)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))

    # Ensure UTF-8 on Windows
    if hasattr(console_handler.stream, "reconfigure"):
        try:
            console_handler.stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    root.addHandler(console_handler)

    # File handler
    try:
        file_handler = logging.FileHandler(
            _LOG_DIR / "p4_rag.log", encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        root.addHandler(file_handler)
    except Exception:
        pass  # Ne pas crasher si le fichier de log ne peut pas être créé

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Retourne un logger configuré pour le module donné.

    Args:
        name: Nom du module (typiquement __name__)

    Returns:
        Logger configuré
    """
    _configure_root_logger()
    return logging.getLogger(name)
