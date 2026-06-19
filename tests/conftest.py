"""Shared fixtures for P4 RAG tests."""

import sys
from pathlib import Path

import pytest

# Ensure src is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_chunks():
    """Provide sample chunk dicts for testing retrieval logic."""
    return [
        {
            "chunk_id": "doc1_chunk_0001",
            "source_file": "cours_01_reseaux_neurones.txt",
            "source_type": "cours",
            "text": "Un réseau de neurones artificiels est composé de couches...",
            "score": 0.95,
            "rank": 1,
            "method": "BM25",
            "page": 0,
        },
        {
            "chunk_id": "doc1_chunk_0002",
            "source_file": "cours_01_reseaux_neurones.txt",
            "source_type": "cours",
            "text": "La rétropropagation du gradient permet d'entraîner...",
            "score": 0.82,
            "rank": 2,
            "method": "BM25",
            "page": 1,
        },
        {
            "chunk_id": "doc2_chunk_0001",
            "source_file": "cours_02_transformers_attention.txt",
            "source_type": "cours",
            "text": "Le mécanisme d'attention permet au modèle de se concentrer...",
            "score": 0.78,
            "rank": 3,
            "method": "DENSE",
            "page": 0,
        },
        {
            "chunk_id": "doc3_chunk_0001",
            "source_file": "cours_03_rag_retrieval.txt",
            "source_type": "cours",
            "text": "Le RAG (Retrieval-Augmented Generation) combine la recherche...",
            "score": 0.75,
            "rank": 4,
            "method": "DENSE",
            "page": 0,
        },
        {
            "chunk_id": "doc3_chunk_0002",
            "source_file": "td_01_backpropagation.txt",
            "source_type": "tds",
            "text": "Exercice 1: Calculer le gradient pour un perceptron...",
            "score": 0.60,
            "rank": 5,
            "method": "BM25",
            "page": 0,
        },
    ]


@pytest.fixture
def sample_bm25_chunks():
    """BM25-ranked chunks for RRF testing."""
    return [
        {"chunk_id": "A", "rank": 1, "score": 5.2, "source_file": "doc1.txt",
         "source_type": "cours", "text": "Text A", "method": "BM25", "page": 0},
        {"chunk_id": "B", "rank": 2, "score": 4.1, "source_file": "doc2.txt",
         "source_type": "cours", "text": "Text B", "method": "BM25", "page": 0},
        {"chunk_id": "C", "rank": 3, "score": 3.5, "source_file": "doc3.txt",
         "source_type": "tds", "text": "Text C", "method": "BM25", "page": 0},
    ]


@pytest.fixture
def sample_dense_chunks():
    """Dense-ranked chunks for RRF testing."""
    return [
        {"chunk_id": "B", "rank": 1, "score": 0.95, "source_file": "doc2.txt",
         "source_type": "cours", "text": "Text B", "method": "DENSE", "page": 0},
        {"chunk_id": "D", "rank": 2, "score": 0.88, "source_file": "doc4.txt",
         "source_type": "cours", "text": "Text D", "method": "DENSE", "page": 0},
        {"chunk_id": "A", "rank": 3, "score": 0.82, "source_file": "doc1.txt",
         "source_type": "cours", "text": "Text A", "method": "DENSE", "page": 0},
    ]
