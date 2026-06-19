# P4 RAG Hybride Contextualisé

**Projet Métier — IA Agentique**  
**Étudiant:** HAJJI Mohamed (T22002)  
**Module:** IA Agentique — ENSAM

---

## 📋 Description

Système RAG (Retrieval-Augmented Generation) hybride contextualisé avec **5 variantes de retrieval**, un **serveur MCP**, un **orchestrateur A2A** (Agent-to-Agent), et un **pipeline d'évaluation** complet.

Le projet explore et compare différentes stratégies de retrieval sur un corpus éducatif français en IA/ML/DL, avec une hypothèse centrale : **l'approche hybride (V3) surpasse les approches pures lexicale (V1) ou sémantique (V2)**.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Utilisateur                               │
└──────────────────┬──────────────────────────────────────────┘
                   │
          ┌────────▼─────────┐
          │  Orchestrateur   │  (A2A workflow)
          │     A2A          │
          └───┬──────────┬───┘
              │          │
     ┌────────▼───┐  ┌───▼────────────┐
     │  Agent     │  │   Agent        │
     │ Retrieval  │  │  Validation    │
     │  (MCP)     │  │ (LLM-as-Judge)│
     └────┬───────┘  └───────────────┘
          │
   ┌──────▼──────┐
   │ Serveur MCP │  (FastMCP, stdio)
   │  (server.py)│
   └──────┬──────┘
          │
   ┌──────▼──────────────────────┐
   │     Pipeline RAG            │
   │  ┌────┬────┬────┬────┐     │
   │  │ V1 │ V2 │ V3 │V4/5│     │
   │  └────┴────┴────┴────┘     │
   └──────┬──────────────────────┘
          │
   ┌──────▼──────────────────────┐
   │      Index / Storage        │
   │  BM25 │ ChromaDB │ SQLite  │
   └─────────────────────────────┘
```

### Variantes RAG

| Variante | Méthode | Description |
|----------|---------|-------------|
| **V1** | BM25 (lexical) | Baseline — recherche par mots-clés |
| **V2** | Dense (semantic) | Embeddings nomic-embed-text via ChromaDB |
| **V3** | Hybrid RRF | BM25 + Dense fusionnés par Reciprocal Rank Fusion |
| **V4** | Hybrid + Reranker | V3 + cross-encoder reranking (bonus) |
| **V5** | Hybrid + Query Rewriting | V3 + reformulation LLM multi-query (bonus) |

---

## 🚀 Installation

### Prérequis

- Python 3.10+
- [Ollama](https://ollama.ai/) installé et lancé (`ollama serve`)

### Setup

```bash
# 1. Cloner le projet
cd projet_metier

# 2. Créer un environnement virtuel
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 3. Installer les dépendances
pip install -r requirements_p4.txt

# 4. Télécharger les modèles Ollama
ollama pull mistral:7b-instruct
ollama pull nomic-embed-text
ollama pull llama3.2

# 5. Indexer le corpus
python src/ingestion/index_corpus.py
```

---

## 📖 Usage

### Interroger une variante RAG

```bash
# V1 — Lexical
python src/rag/v1_lexical.py "Qu'est-ce que le RAG ?"

# V2 — Dense
python src/rag/v2_dense.py "Comment fonctionne l'attention ?"

# V3 — Hybrid (recommandé)
python src/rag/v3_hybrid.py "Comparez BM25 et dense retrieval" --verbose

# V4 — Hybrid + Reranker
python src/rag/v4_hybrid_reranker.py "Qu'est-ce que le RAG ?" --interactive

# V5 — Hybrid + Query Rewriting
python src/rag/v5_hybrid_qr.py "Expliquez le Transformer" --num-rewrites 3
```

### Mode interactif

```bash
python src/rag/v3_hybrid.py --interactive
```

### Serveur MCP

```bash
# Démarrer le serveur MCP (stdio)
fastmcp run src/mcp_server/server.py
```

### Orchestrateur A2A

```bash
# Workflow complet: Retrieval → Validation → Log
python src/agents/orchestrator.py "Qu'est-ce que le RAG ?" --variant v3
```

### Évaluation & Benchmark

```bash
# Évaluation retrieval sur le goldset (30 questions)
python evaluate_retrieval.py --variants all

# Benchmark avec rapport HTML
python src/evaluation/benchmark.py

# Rapport RAGAS
python src/evaluation/ragas_eval.py

# Visualisations
python src/evaluation/visualizer.py
```

---

## 📂 Structure du Projet

```
projet_metier/
├── src/
│   ├── config.py              # Configuration centralisée
│   ├── logger.py              # Logging structuré
│   ├── rag/                   # Variantes RAG (V1-V5)
│   │   ├── v1_lexical.py      #   BM25 only
│   │   ├── v2_dense.py        #   ChromaDB embeddings
│   │   ├── v3_hybrid.py       #   BM25 + Dense + RRF
│   │   ├── v4_hybrid_reranker.py  # + Cross-encoder
│   │   └── v5_hybrid_qr.py   #   + Query rewriting
│   ├── agents/                # Agents A2A
│   │   ├── agent_retrieval.py #   Client MCP
│   │   ├── agent_validation.py#   LLM-as-Judge
│   │   └── orchestrator.py    #   Workflow A2A
│   ├── mcp_server/            # Serveur MCP
│   │   └── server.py          #   FastMCP (stdio)
│   ├── evaluation/            # Évaluation & métriques
│   │   ├── benchmark.py       #   Benchmark HTML
│   │   ├── ragas_eval.py      #   Rapport RAGAS
│   │   └── visualizer.py      #   Graphiques (matplotlib)
│   └── ingestion/             # Indexation du corpus
│       ├── clean_corpus.py    #   Nettoyage texte
│       └── index_corpus.py    #   BM25 + ChromaDB + SQLite
├── data/
│   ├── corpus/                # Fichiers sources (lecture seule)
│   ├── index/                 # Index générés
│   ├── results/               # Résultats d'évaluation
│   └── goldset.csv            # 30 questions de test
├── tests/                     # Tests unitaires
├── docs/                      # Documentation CDC
├── requirements_p4.txt        # Dépendances Python
└── README.md                  # Ce fichier
```

---

## 📊 Résultats

| Métrique | V1 (BM25) | V2 (Dense) | V3 (Hybrid) |
|----------|-----------|------------|-------------|
| **Latence** | 16.7ms | 2,300ms | 226ms |
| **Precision@5** | 100% | 100% | 100% |
| **Méthode** | Lexical | Sémantique | Hybride |

**Conclusion :** V3 (Hybrid RRF) offre le meilleur compromis vitesse/qualité pour un usage production.

---

## 🧪 Tests

```bash
# Lancer tous les tests
python -m pytest tests/ -v

# Tests spécifiques
python -m pytest tests/test_rrf_fusion.py -v
python -m pytest tests/test_config.py -v
```

---

## ⚙️ Configuration

Le fichier `.env` à la racine contrôle les paramètres principaux :

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral:7b-instruct
EMBEDDING_MODEL=nomic-embed-text
TEMPERATURE=0
TOP_K=5
```

---

## 📝 Licence

Projet académique — ENSAM, Module IA Agentique.
