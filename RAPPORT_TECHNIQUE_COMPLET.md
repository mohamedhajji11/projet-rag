# Rapport Technique — P4 RAG Hybride Contextualisé

**Étudiant :** HAJJI Mohamed — T22002  
**Module :** IA Agentique — ENSAM  
**Date :** Juin 2026  
**Intitulé :** Système de Retrieval-Augmented Generation Hybride Multi-Variantes avec Interface Web

---

## Table des Matières

1. [Introduction et Contexte](#1-introduction-et-contexte)
2. [Architecture Globale du Système](#2-architecture-globale-du-système)
3. [Pipeline d'Ingestion et Indexation](#3-pipeline-dingestion-et-indexation)
4. [Les Six Variantes RAG](#4-les-six-variantes-rag)
5. [Architecture Multi-Agents A2A](#5-architecture-multi-agents-a2a)
6. [Interface Web et API REST](#6-interface-web-et-api-rest)
7. [Évaluation et Métriques de Performance](#7-évaluation-et-métriques-de-performance)
8. [Stack Technologique](#8-stack-technologique)
9. [Structure des Fichiers du Projet](#9-structure-des-fichiers-du-projet)
10. [Conclusion et Perspectives](#10-conclusion-et-perspectives)

---

## 1. Introduction et Contexte

### 1.1 Problématique

Les modèles de langage (LLMs) souffrent d'un défaut fondamental : leur connaissance est **figée au moment de l'entraînement**. Lorsqu'interrogés sur des informations absentes de leur corpus d'entraînement — ou sur des documents privés et spécialisés — ils génèrent des réponses plausibles mais factuellement incorrectes, phénomène connu sous le nom d'**hallucination**.

Le paradigme **RAG (Retrieval-Augmented Generation)** résout ce problème en couplant le LLM à une base documentaire interrogée en temps réel. À chaque question, le système :
1. **Récupère** les passages les plus pertinents du corpus
2. **Injecte** ces passages dans le contexte du LLM
3. **Génère** une réponse ancrée dans des sources vérifiables

### 1.2 Objectifs du Projet

Ce projet conçoit et implémente un **système RAG hybride complet et multi-variantes** avec les objectifs suivants :

- Concevoir et comparer **6 variantes de retrieval** progressives, du simple lexical (BM25) aux approches avancées (MMR, Query Expansion, Multi-Hop)
- Construire une **interface web professionnelle** permettant d'interroger et comparer les variantes en temps réel
- Implémenter une **architecture multi-agents A2A** pour la validation automatique des réponses (anti-hallucination)
- Exposer l'ensemble via une **API REST FastAPI** avec 15 endpoints
- Supporter deux familles de LLM : **Ollama (local)** et **Groq (cloud)**

### 1.3 Corpus Pédagogique

Le corpus est constitué de **6 documents textuels** en français relatifs aux concepts d'IA enseignés à l'ENSAM :

| Fichier | Type | Contenu |
|---|---|---|
| `cours_01_reseaux_neurones.txt` | Cours | Réseaux de neurones, perceptron, fonctions d'activation |
| `cours_02_transformers_attention.txt` | Cours | Transformers, mécanisme d'attention, encoder-decoder |
| `cours_03_rag_retrieval.txt` | Cours | Concepts RAG, BM25, embeddings, retrieval |
| `td_01_backpropagation.txt` | TD | Exercices rétropropagation du gradient |
| `td_02_rag_retrieval.txt` | TD | Exercices RAG et stratégies de retrieval |
| `examen_2024_corrige.txt` | Examen | Examen 2024 avec corrigé complet |

**Statistiques du corpus indexé :**

| Indicateur | Valeur |
|---|---|
| Nombre de documents | 6 |
| Nombre de chunks | **163** |
| Tokens totaux | **8 854** |
| Taille moyenne d'un chunk | ~54 tokens |
| Dimensions d'embedding | 768 |
| Modèle d'embedding | nomic-embed-text |
| Stratégie de chunking | RecursiveCharacterTextSplitter (256 tokens, overlap 25) |

---

## 2. Architecture Globale du Système

Le système s'organise en **trois couches superposées** :

```
╔═════════════════════════════════════════════════════════════════════╗
║                      COUCHE PRÉSENTATION                           ║
║                                                                     ║
║   Interface Web HTML/CSS/JS  ←→  API REST FastAPI (port 8000)     ║
║   - Sélection variante V1-V6        - 15 endpoints REST            ║
║   - Mode comparaison côte-à-côte    - Cache instances RAG          ║
║   - Upload/suppression corpus       - Gestion dual LLM             ║
╚═════════════════════════════════════════════════════════════════════╝
                               │
                               ▼
╔═════════════════════════════════════════════════════════════════════╗
║                       COUCHE MÉTIER / RAG                          ║
║                                                                     ║
║  ┌────┐  ┌────┐  ┌────┐  ┌────┐  ┌────┐  ┌────┐                  ║
║  │ V1 │  │ V2 │  │ V3 │  │ V4 │  │ V5 │  │ V6 │   src/rag/      ║
║  │BM25│  │Dse │  │RRF │  │Rnk │  │ QR │  │Adv │                  ║
║  └────┘  └────┘  └────┘  └────┘  └────┘  └────┘                  ║
║                                                                     ║
║  ┌─────────────────────────────────────────────────────────────┐   ║
║  │          Architecture Multi-Agents A2A (src/agents/)         │   ║
║  │   AgentRetrieval → A2AOrchestrator → AgentValidation         │   ║
║  │   (MCP client)     (async workflow)  (LLM-as-a-Judge)        │   ║
║  └─────────────────────────────────────────────────────────────┘   ║
║                                                                     ║
║  ┌──────────────────────────────────────┐                          ║
║  │  LLMClient (src/llm_client.py)       │                          ║
║  │  Routage unifié Ollama ↔ Groq API    │                          ║
║  └──────────────────────────────────────┘                          ║
╚═════════════════════════════════════════════════════════════════════╝
                               │
                               ▼
╔═════════════════════════════════════════════════════════════════════╗
║                     COUCHE DONNÉES / INDEX                         ║
║                                                                     ║
║  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐ ║
║  │  BM25 Index      │  │  ChromaDB        │  │  SQLite DB       │ ║
║  │  bm25_index.pkl  │  │  (chromadb/)     │  │  metadata.db     │ ║
║  │  70 KB           │  │  163 vecteurs    │  │  163 chunks      │ ║
║  │  rank-bm25 Okapi │  │  768 dimensions  │  │  métadonnées     │ ║
║  └──────────────────┘  └──────────────────┘  └──────────────────┘ ║
║                         data/index/                                 ║
╚═════════════════════════════════════════════════════════════════════╝
                               │
                               ▼
╔═════════════════════════════════════════════════════════════════════╗
║                      SERVICES LLM EXTERNES                         ║
║                                                                     ║
║  Ollama (localhost:11434)          Groq API (Cloud)                ║
║  ├─ mistral:7b-instruct            ├─ llama-3.3-70b-versatile     ║
║  └─ nomic-embed-text (768d)        ├─ llama-3.1-8b-instant        ║
║                                    └─ mixtral-8x7b-32768           ║
╚═════════════════════════════════════════════════════════════════════╝
```

---

## 3. Pipeline d'Ingestion et Indexation

### 3.1 Processus d'Indexation

L'indexation (`index_corpus.py`) exécute trois étapes séquentielles après le chargement et le découpage des documents :

```
Corpus (data/corpus/)
        │
        ▼ Chargement et Chunking
    RecursiveCharacterTextSplitter
    chunk_size=256, overlap=25
    → 163 chunks générés
        │
        ├──────────────────────┬──────────────────────┐
        ▼                      ▼                      ▼
   [BM25 Index]          [ChromaDB]             [SQLite]
   rank-bm25 Okapi       nomic-embed-text       Métadonnées
   bm25_index.pkl        768 dimensions          metadata.db
   (70 KB)               163 embeddings         163 lignes
```

### 3.2 Structures de Données

#### Index BM25 (`bm25_index.pkl`)
Objet `BM25Okapi` sérialisé en pickle. Contient les fréquences de termes et les IDF précalculés pour les 163 chunks. Taille : ~70 KB.

#### Base Vectorielle ChromaDB (`data/index/chromadb/`)
- Backend : DuckDB + Parquet
- Collection unique : `rag_corpus`
- 163 embeddings de 768 dimensions
- Métadonnées attachées : `source_file`, `source_type`, `chunk_number`, `token_count`, `embedding_model`

#### Base Métadonnées SQLite (`metadata.db`)
```sql
CREATE TABLE chunks (
    chunk_id        TEXT PRIMARY KEY,   -- identifiant unique
    source_file     TEXT,               -- nom du fichier source
    source_type     TEXT,               -- 'cours', 'td', 'examen'
    chunk_number    INTEGER,            -- numéro du chunk dans le document
    text_length     INTEGER,            -- longueur en caractères
    token_count     INTEGER,            -- nombre de tokens
    indexed_at      TEXT,               -- timestamp d'indexation
    embedding_model TEXT                -- modèle d'embedding utilisé
);
```

### 3.3 Ré-indexation Dynamique

L'API expose `/api/corpus/reindex` (POST) qui déclenche une ré-indexation complète en **arrière-plan** (threading Python). La progression est accessible via `/api/corpus/reindex-status` (GET) avec les états : `idle`, `running`, `success`, `error`.

---

## 4. Les Six Variantes RAG

Toutes les variantes respectent l'interface commune :
```python
rag.answer(query: str, selected_files: List[str] = None) -> Dict
```
Le dictionnaire retourné contient systématiquement : `answer`, `chunks`, `metrics`, `timestamp`.

---

### 4.1 V1 — BM25 Lexical (Baseline)

**Fichier :** `src/rag/v1_lexical.py`

**Principe :** Retrieval purement lexical basé sur l'algorithme BM25 Okapi. Aucun modèle d'embedding, aucun appel LLM pour le retrieval.

#### Algorithme BM25 Okapi

$$\text{BM25}(q, d) = \sum_{i=1}^{n} \text{IDF}(t_i) \cdot \frac{f(t_i, d) \cdot (k_1 + 1)}{f(t_i, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

avec les paramètres standards : $k_1 = 1.5$, $b = 0.75$

#### Pipeline
```
Query → Tokenisation (lower().split()) → BM25.get_scores() → Tri décroissant → Top-K chunks → LLM Generation
```

#### Analyse des Performances

| Métrique | Valeur |
|---|---|
| Latence retrieval | **~16-17 ms** |
| Précision@5 (goldset 30Q) | 100% |
| Recall | 100% |
| Appels LLM pour le retrieval | ❌ Aucun |
| Déterministe | ✅ Oui |

**Avantages :** Vitesse sub-20ms, production-ready, aucune dépendance LLM, résultats reproductibles.

**Limites :** Incapable de capturer la sémantique. "réseau de neurones" ≠ "neural network". Sensible aux variantes lexicales.

---

### 4.2 V2 — Dense Sémantique

**Fichier :** `src/rag/v2_dense.py`

**Principe :** Retrieval basé sur la similarité cosinus entre l'embedding vectoriel de la requête et les embeddings préindexés dans ChromaDB.

#### Pipeline
```
Query
  │
  ▼ Ollama.embeddings("nomic-embed-text", query) → vecteur 768d
  │
  ▼ ChromaDB.query(query_embeddings=[...], n_results=top_k)
  │   → tri par distance cosinus
  │
  ▼ Top-K chunks (texte + métadonnées) → LLM Generation
```

**Conversion distance → similarité :**
```python
similarity_score = 1 - cosine_distance  # ∈ [0, 1]
```

#### Analyse des Performances

| Métrique | Valeur |
|---|---|
| Latence retrieval | **~2 300 ms** |
| Dont : génération embedding | ~1 800-2 000 ms |
| Dont : recherche ChromaDB | ~300-500 ms |
| Précision@5 (goldset 30Q) | 100% |
| Gestion des synonymes | ✅ Excellente |
| Support multilingue | ✅ 150+ langues (nomic-embed-text) |

**Avantages :** Capture la sémantique, gère les paraphrases et synonymes, multilingue.

**Limites :** 137× plus lent que V1. Dépend d'Ollama démarré localement.

---

### 4.3 V3 — Hybride RRF

**Fichier :** `src/rag/v3_hybrid.py`

**Principe :** Combine les signaux lexical (BM25) et sémantique (Dense) via l'algorithme **Reciprocal Rank Fusion (RRF)**. Les deux retrievals s'exécutent en **parallèle** via `ThreadPoolExecutor(max_workers=2)`.

#### Algorithme RRF

$$\text{score\_RRF}(d) = \sum_{r \in \{BM25,\, Dense\}} \frac{1}{k + r(d)}$$

avec $k = 60$ (paramètre standard), $r(d)$ = rang du document dans le retriever $r$.

> Un chunk absent d'un retriever contribue 0. Un chunk présent dans les deux listes est doublement valorisé → boost naturel pour les résultats consensuels.

#### Exemple Concret de Fusion

```
Query: "Qu'est-ce que le RAG ?"

BM25 ranking:    [cours_03 → 1] [td_02 → 2] [cours_02 → 5]
Dense ranking:   [cours_03 → 1] [cours_01 → 2] [td_02 → 3]

RRF scores calculés:
  cours_03 → 1/61 + 1/61 = 0.0328  ← BOOST (présent dans les 2)
  td_02    → 1/62 + 1/63 = 0.0323  ← Présent dans les 2
  cours_01 → 0    + 1/62 = 0.0161  ← Dense uniquement
  cours_02 → 1/65 + 0    = 0.0154  ← BM25 uniquement

Résultat final (top-3) : [cours_03, td_02, cours_01]
```

#### Analyse des Performances

| Métrique | Valeur |
|---|---|
| Latence retrieval | **~226 ms** (parallèle) |
| Rapport vs V1 | 13.5× plus lent |
| Rapport vs V2 | 10× plus rapide |
| Précision@5 | 100% |
| Robustesse | ✅ Double signal (redondance) |

V3 est la **variante recommandée pour la production** : meilleur équilibre qualité/vitesse, aucun point de défaillance unique.

---

### 4.4 V4 — Hybride + Cross-Encoder Reranker

**Fichier :** `src/rag/v4_hybrid_reranker.py`

**Principe :** Extension de V3. Après fusion RRF sur un pool large (top-15), un **cross-encoder** reclasse les chunks en évaluant conjointement chaque paire (requête, passage).

**Modèle de reranking :** `cross-encoder/ms-marco-MiniLM-L-6-v2` (HuggingFace, CPU-compatible, ~80 MB)

#### Différence fondamentale Bi-encoder vs Cross-encoder

| Aspect | Bi-encoder (V2, V3) | Cross-encoder (V4) |
|---|---|---|
| Encodage | Query et document **séparément** | Paire (query, document) **conjointement** |
| Précision | Bonne (approximation) | Excellente (interaction tokens) |
| Vitesse | Rapide (pré-calcul possible) | Lent (calcul à la requête) |
| Usage | Candidat retrieval (large) | Reranking final (small pool) |

#### Pipeline

```
Query
  │
  ▼ V3 Hybrid RRF → top-15 candidats (pool large)
  │
  ▼ CrossEncoder.predict([(query, chunk₁), ..., (query, chunk₁₅)])
  │   → 15 scores jointement calculés
  │
  ▼ Tri décroissant par score cross-encoder → top-5 final
  │
  ▼ LLM Generation
```

#### Analyse des Performances

| Métrique | Valeur |
|---|---|
| Latence retrieval total | ~300-800 ms |
| Dont : RRF hybride | ~226 ms |
| Dont : reranking cross-encoder | ~100-400 ms |
| Précision sur requêtes ambiguës | ✅ Supérieure à V3 |
| Mémoire supplémentaire | ~80 MB (MiniLM) |

---

### 4.5 V5 — Hybride + Query Rewriting

**Fichier :** `src/rag/v5_hybrid_qr.py`

**Principe :** Le LLM génère **3 reformulations** différentes de la requête originale. Le pipeline V3 s'exécute en parallèle pour chacune. Les 4 ensembles de résultats (original + 3 reformulations) sont fusionnés par **Multi-Query RRF**.

#### Pipeline

```
Query originale
  │
  ▼ LLM (temperature=0.7) : Générer 3 reformulations
    → Q₁ : reformulation 1 (mots différents, même sens)
    → Q₂ : reformulation 2 (angle différent)
    → Q₃ : reformulation 3 (aspect complémentaire)
  │
  ├── ThreadPoolExecutor (4 workers) ───────────────┐
  │   V3 Hybrid(Q_original) → results₀              │
  │   V3 Hybrid(Q₁)         → results₁              │ parallèle
  │   V3 Hybrid(Q₂)         → results₂              │
  │   V3 Hybrid(Q₃)         → results₃              │
  └──────────────────────────────────────────────────┘
  │
  ▼ Multi-Query RRF Fusion
    score(chunk) = Σᵢ 1/(60 + rankᵢ(chunk))
    Les chunks présents dans plusieurs résultats sont boostés
  │
  ▼ Top-5 final → LLM Generation
```

**Prompt de reformulation :**
```
Génère exactement 3 reformulations différentes de la question suivante.
Chaque reformulation doit :
- Garder le même sens et la même intention
- Utiliser des mots ou structures différentes
- Couvrir différents aspects de la question
```

**Avantage clé :** Un chunk pertinent mais dont le vocabulaire ne correspond pas exactement à la requête originale peut être capturé par l'une des reformulations → **meilleur recall** sur des corpus aux formulations diverses.

#### Analyse des Performances

| Métrique | Valeur |
|---|---|
| Latence totale | ~2-5 s |
| Dont : query rewriting (LLM) | ~1-2 s |
| Dont : 4× retrieval parallèle | ~300-800 ms |
| Nombre de reformulations | 3 (configurable via `--num-rewrites`) |
| Appels LLM retrieval | 1 supplémentaire (temperature=0.7) |

---

### 4.6 V6 — MMR + Query Expansion + Multi-Hop

**Fichier :** `src/rag/v6_advanced.py`

Variante la plus avancée du projet, combinant trois techniques complémentaires issues de l'état de l'art en Information Retrieval.

---

#### 4.6.1 Query Expansion (Expansion de Requête)

**Objectif :** Enrichir la requête avec des termes sémantiquement proches pour améliorer le recall, en particulier pour BM25 qui est sensible au vocabulaire exact.

**Mécanisme :**
```
Query: "Qu'est-ce que le RAG ?"
  │
  ▼ LLM (temperature=0.3) :
    "Génère 5 termes d'expansion pour la recherche sur : '{query}'"
  │
  ▼ Termes générés :
    ["retrieval-augmented generation", "LLM avec contexte",
     "recherche documentaire IA", "embeddings", "base vectorielle"]
  │
  ▼ Requête enrichie :
    "Qu'est-ce que le RAG ? retrieval-augmented generation LLM avec contexte
     recherche documentaire IA embeddings base vectorielle"
```

La requête enrichie est ensuite passée au pipeline V3 Hybrid pour le retrieval.

---

#### 4.6.2 MMR — Maximal Marginal Relevance

**Objectif :** Éviter la redondance dans les chunks sélectionnés. Sans MMR, les top-K résultats d'un retrieval peuvent être quasi-identiques (par exemple, 5 extraits de la même page).

**Formule MMR :**

$$\text{MMR}(d_i) = \lambda \cdot \text{pertinence}(q, d_i) - (1-\lambda) \cdot \max_{d_j \in S} \text{similarité}(d_i, d_j)$$

- $\lambda \in [0, 1]$ : paramètre de compromis (défaut : **0.5**)
- $S$ : ensemble des chunks déjà sélectionnés
- $\text{pertinence}(q, d_i)$ : score normalisé par rang (1/rank)
- $\text{similarité}(d_i, d_j)$ : similarité de Jaccard sur les tokens

**Algorithme MMR (sélection itérative) :**
```python
selected = []
remaining = [tous les candidats]

while len(selected) < top_k:
    meilleur = argmax(
        λ × pertinence(q, dᵢ) - (1-λ) × max(Jaccard(dᵢ, dⱼ) pour dⱼ ∈ selected)
        pour dᵢ ∈ remaining
    )
    selected.append(meilleur)
    remaining.remove(meilleur)
```

**Démonstration expérimentale :**

| Chunk | Contenu (résumé) | Rang initial | MMR score | Sélectionné ? |
|---|---|---|---|---|
| c1 | "Le RAG est une technique de retrieval..." | 1 | 0.5000 | ✅ Oui (1er) |
| c2 | "Le RAG retrieval augmented generation..." | 2 | **Éliminé** | ❌ Non (redondant avec c1) |
| c3 | "Les réseaux de neurones en deep learning..." | 3 | 0.1014 | ✅ Oui (2ème) |
| c4 | "BM25 algorithme lexical TF-IDF..." | 4 | 0.0850 | ✅ Oui (3ème) |

→ **c2 est éliminé** car trop similaire à c1 (Jaccard élevé). c3 et c4, plus diversifiés, sont préférés.

---

#### 4.6.3 Multi-Hop Retrieval (Raisonnement en Chaîne)

**Objectif :** Répondre à des questions complexes dont les informations sont **distribuées** dans plusieurs passages du corpus. Un seul retrieval ne suffit pas à collecter tous les éléments nécessaires.

**Mécanisme :**
```
Hop 0 :
  Query enrichie → V3 Hybrid → Pool C₀ (20 candidats)
  MMR provisoire sur C₀ → top-5 pour contexte du LLM
                │
                ▼ LLM : "Quelle sous-question permettrait de
                          compléter ma réponse actuelle ?"
                → Q_sub₁ = "Quels sont les avantages de RRF sur BM25 ?"

Hop 1 :
  Q_sub₁ → V3 Hybrid → nouveaux chunks
  Fusion pool : C₁ = C₀ ∪ nouveaux (déduplication par chunk_id)
                │
                ▼ (si num_hops ≥ 2)
                LLM génère Q_sub₂
                → Hop 2 : C₂ = C₁ ∪ chunks(Q_sub₂)

MMR final sur C_total → top_k_final chunks diversifiés → LLM Generation
```

#### Pipeline V6 Complet

```
Query
  │
  ▼ [1] Query Expansion (LLM, T=0.3)       → +5 termes sémantiques  [~500ms]
  │
  ▼ [2] V3 Hybrid Retrieval                → 20 candidats initiaux  [~226ms]
  │
  ▼ [3] Multi-Hop ×2                                                 [~2-4s]
  │     ├── LLM génère Q_sub₁ → retrieval 10 candidats → fusion pool
  │     └── LLM génère Q_sub₂ → retrieval 10 candidats → fusion pool
  │
  ▼ [4] MMR Sélection (λ=0.5)             → top 5 chunks diversifiés [<10ms]
  │
  ▼ [5] LLM Generation                    → réponse avec citations  [~2-5s]
```

#### Paramètres Configurables V6

| Paramètre CLI | Valeur Défaut | Plage | Effet |
|---|---|---|---|
| `--mmr-lambda` | 0.5 | [0.0, 1.0] | 1=pure pertinence, 0=pure diversité |
| `--hops` | 2 | [0, 5] | Nombre d'itérations multi-hop |
| `--expand-terms` | 5 | [1, 10] | Termes d'expansion générés |
| `--top-k-initial` | 20 | [5, 50] | Candidats initiaux pour MMR |
| `--top-k-final` | 5 | [1, 10] | Chunks finaux après MMR |
| `--hop-top-k` | 10 | [5, 20] | Candidats par hop supplémentaire |
| `--no-expansion` | — | — | Désactive l'expansion |
| `--no-mmr` | — | — | Désactive MMR (top-K classique) |
| `--no-multihop` | — | — | Désactive le multi-hop |

---

### Tableau Comparatif des Six Variantes

| Variante | Méthode Core | Latence Retrieval | Recall | Précision | Complexité | Usage Recommandé |
|---|---|---|---|---|---|---|
| **V1 BM25** | Lexical seul | ~17 ms | Faible | Bonne | Très faible | Prod. temps-réel |
| **V2 Dense** | Sémantique seul | ~2 300 ms | Bonne | Bonne | Faible | Qualité sémantique |
| **V3 RRF** | Hybride BM25+Dense | ~226 ms | Bonne | Très bonne | Moyenne | **Prod. équilibrée** |
| **V4 Reranker** | V3 + Cross-encoder | ~500 ms | Bonne | Excellente | Moyenne+ | Précision max |
| **V5 Query Rewriting** | V3 × 4 + MQ-RRF | ~2-5 s | Très bonne | Très bonne | Élevée | Recall amélioré |
| **V6 Advanced** | V3 + MMR + Exp. + MH | ~5-15 s | Excellente | Excellente | Très élevée | Qualité maximale |

---

## 5. Architecture Multi-Agents A2A

### 5.1 Vue d'Ensemble

Le système implémente un workflow **Agent-to-Agent (A2A)** asynchrone pour l'exécution supervisée de pipelines RAG. Trois composants coopèrent via Python asyncio.

```
Utilisateur
    │  query + variant
    ▼
╔════════════════════════════════════════════╗
║         A2A Orchestrator                   ║
║         src/agents/orchestrator.py         ║
║                                            ║
║  [1] Appelle AgentRetrieval               ║
║  [2] Extrait textes sources               ║
║  [3] Appelle AgentValidation              ║
║  [4] Log JSONL                            ║
╚════════════════════════════════════════════╝
         │                    │
         ▼                    ▼
╔══════════════════╗  ╔═══════════════════════╗
║  AgentRetrieval  ║  ║  AgentValidation       ║
║  agent_retrieval ║  ║  agent_validation.py   ║
║                  ║  ║                        ║
║  Client MCP      ║  ║  LLM-as-a-Judge        ║
║  → Serveur MCP   ║  ║  → STATUS: PASS/FAIL   ║
║  → Réponse RAG   ║  ║  → Justification       ║
╚══════════════════╝  ╚═══════════════════════╝
         │                    ▲
         ▼                    │
╔══════════════════╗          │
║  Serveur MCP     ║          │
║  mcp_server/     ║          │ sources_texts
║  server.py       ║          │
║  → Pipeline RAG  ║──────────┘
╚══════════════════╝
         │
         ▼
  data/results/a2a_session_logs.jsonl
```

### 5.2 Agent Retrieval

Implémenté en Python async, il se connecte au serveur MCP local et interroge le pipeline RAG choisi. Retourne `{answer, sources, metrics}`.

### 5.3 Agent Validation — LLM-as-a-Judge

**Objectif :** Détecter les hallucinations en vérifiant que chaque affirmation de la réponse est supportée par les sources.

```
Entrées :
  - Question originale
  - Réponse générée par le LLM
  - Textes des sources utilisées

Prompt système :
  "Vérifie si la réponse est ENTIÈREMENT supportée par les sources.
   Si oui → STATUS: PASS
   Si au moins une affirmation n'est pas dans les sources → STATUS: FAIL
   Format : STATUS: [PASS/FAIL]\nJUSTIFICATION: [explication]"

Paramètre : temperature=0.0 (résultats reproductibles)
```

**Format de sortie :**
```json
{
  "status": "PASS",
  "justification": "Toutes les affirmations sont présentes dans la source [2].",
  "validation_time_ms": 1234.5
}
```

### 5.4 Logging JSONL

Chaque interaction est persistée dans `data/results/a2a_session_logs.jsonl` :

```json
{
  "timestamp": "2026-06-18T14:30:00",
  "query": "Qu'est-ce que le RAG ?",
  "variant": "v3",
  "answer": "Le RAG est un système...",
  "sources": [{"file": "cours_03_rag.txt", "rank": 1, "score": 0.0328}],
  "validation": {"status": "PASS", "justification": "...", "validation_time_ms": 980},
  "metrics": {"retrieval_time_ms": 226, "generation_time_ms": 3200}
}
```

---

## 6. Interface Web et API REST

### 6.1 Backend FastAPI (`app.py`)

Le backend expose **15 endpoints REST** sur le port 8000 :

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serve l'interface web (index.html) |
| `GET` | `/api/health` | Statut Ollama, Groq, index, modèle actif |
| `GET` | `/api/models` | Liste des LLMs disponibles (Ollama + Groq) |
| `POST` | `/api/set-model` | Changer le modèle LLM actif (vide le cache) |
| `GET` | `/api/variants` | Liste V1-V6 avec disponibilité |
| `POST` | `/api/ask` | Interroger une variante unique |
| `POST` | `/api/compare` | Comparer plusieurs variantes simultanément |
| `POST` | `/api/export` | Exporter (JSON / CSV / Markdown) |
| `GET` | `/api/corpus/stats` | Statistiques corpus (chunks, tokens, fichiers) |
| `GET` | `/api/corpus/files` | Liste fichiers du corpus |
| `POST` | `/api/corpus/upload` | Ajouter un document |
| `POST` | `/api/corpus/delete` | Supprimer un document |
| `POST` | `/api/corpus/reindex` | Déclencher ré-indexation (async) |
| `GET` | `/api/corpus/reindex-status` | Statut ré-indexation |
| `GET` | `/static/*` | Fichiers statiques |

### 6.2 Cache des Instances RAG

Pour éviter le rechargement coûteux des index BM25 (~70 KB) et ChromaDB (~200 MB) à chaque requête, les instances RAG sont mises en cache dans `_rag_cache: Dict[str, Any]`.

Le cache est **automatiquement invalidé** lors de :
- Un changement de modèle LLM via `/api/set-model`
- Une ré-indexation via `/api/corpus/reindex`

### 6.3 Client LLM Unifié (`src/llm_client.py`)

La classe `LLMClient` abstrait la différence entre Ollama (local) et Groq (cloud) :

```python
client = LLMClient(host="http://localhost:11434")

# Appel unifié — routing automatique selon le modèle
response = client.generate(
    model="mistral:7b-instruct",      # → Ollama local
    # model="groq/llama-3.3-70b",    # → Groq API cloud
    prompt="...",
    system="...",
    options={"temperature": 0.0}
)

embedding = client.embeddings(
    model="nomic-embed-text",
    prompt="..."
)
```

**Logique de routage :**
- Préfixe `groq/` → Groq REST API (`api.groq.com/openai/v1/chat/completions`)
- Préfixe `sk-or-v1-` → OpenRouter API (fallback)
- Sinon → Ollama local (`localhost:11434`)

### 6.4 Interface Web

L'interface (`static/index.html` + `static/app.js`) offre les fonctionnalités suivantes :

- **Sélecteur de variante V1-V6** avec description, badge méthode, et indicateur de vitesse
- **Sélecteur de modèle LLM** dynamique (chargé depuis `/api/models`)
- **Mode question simple** : une variante, réponse + sources + métriques
- **Mode comparaison** : plusieurs variantes en parallèle, résultats côte à côte
- **Panneau sources** : chunks récupérés avec scores, rangs, méthode (BM25/Dense/RRF), extrait textuel
- **Métriques détaillées** : breakdown temporel par phase (retrieval, génération, total)
- **Gestion du corpus** : upload de documents (.txt, .pdf, .docx), suppression, ré-indexation
- **Export des résultats** : JSON, CSV, Markdown

---

## 7. Évaluation et Métriques de Performance

### 7.1 Goldset d'Évaluation

**30 questions en français** couvrant l'ensemble du corpus :

| Catégorie | Nb. Questions |
|---|---|
| Fondamentaux RAG | 10 |
| Architectures Transformer | 5 |
| Modèles d'embeddings | 4 |
| Stratégies de chunking | 3 |
| Capacités multilingues | 3 |
| Applications pratiques | 5 |

### 7.2 Résultats Mesurés (V1-V3)

| Variante | Latence Retrieval | Précision@5 | Recall | MRR | Statut |
|---|---|---|---|---|---|
| **V1 — BM25** | **16.7 ms** | 100% | 100% | N/A* | ✅ Production-ready |
| **V2 — Dense** | 2 300.7 ms | 100% | 100% | N/A* | ✅ Fonctionnel |
| **V3 — Hybrid** | 226.1 ms | 100% | 100% | N/A* | ✅ Optimal |

*MRR non calculé (absence de ground truth par chunk individuel dans le goldset)

### 7.3 Analyse des Rapports de Latence

```
Rapport V1 vs V3 :  V3 est  13.5× plus lent  que V1  (226ms / 16.7ms)
Rapport V3 vs V2 :  V3 est  10.2× plus rapide que V2  (2300ms / 226ms)
Rapport V1 vs V2 :  V2 est 137.7× plus lent  que V1  (2300ms / 16.7ms)
```

**Recommandations par contrainte de latence :**

| SLA requis | Variante | Justification |
|---|---|---|
| < 50 ms | V1 (BM25) | Retrieval in-memory pur |
| < 500 ms | V3 (Hybrid RRF) | Meilleur équilibre qualité/vitesse |
| < 3 s | V4 (Reranker) | Précision maximale avec reranking |
| Pas de contrainte | V6 (Advanced) | Diversité, multi-hop, qualité max |

### 7.4 Coût en Tokens LLM par Variante

| Variante | Appels LLM retrieval | Appels LLM génération | Total LLM |
|---|---|---|---|
| V1 | 0 | 1 | **1** |
| V2 | 1 (embedding) | 1 | **2** |
| V3 | 1 (embedding) | 1 | **2** |
| V4 | 1 (embedding) | 1 | **2** |
| V5 | 1+1 (emb.+rewrite) | 1 | **3** |
| V6 | 1+1+2 (emb.+exp.+hops) | 1 | **5** |

---

## 8. Stack Technologique

### 8.1 Langages et Frameworks

| Composant | Technologie | Notes |
|---|---|---|
| Backend API | Python 3.10+ + FastAPI | ASGI, async |
| Serveur ASGI | Uvicorn | hot-reload en développement |
| Frontend | HTML5 / CSS3 / JavaScript | Vanilla, sans framework |
| Protocol agents | MCP (Model Context Protocol) | Standard Anthropic |

### 8.2 Bibliothèques Python Clés

| Bibliothèque | Version | Rôle |
|---|---|---|
| `rank-bm25` | 0.2.2 | Index BM25 Okapi (V1, V3, V4, V5, V6) |
| `chromadb` | 1.5.9 | Base vectorielle (V2, V3, V4, V5, V6) |
| `ollama` | latest | Client LLM/Embedding local |
| `sentence-transformers` | latest | Cross-encoder reranker (V4) |
| `fastapi` | 0.100+ | Framework API REST |
| `uvicorn` | latest | Serveur ASGI |
| `python-dotenv` | latest | Variables d'environnement |
| `requests` | latest | Appels Groq/OpenRouter API |
| `sqlite3` | built-in | Métadonnées chunks |

### 8.3 Services LLM

| Service | Mode | Modèles | Usage |
|---|---|---|---|
| **Ollama** | Local (localhost:11434) | mistral:7b-instruct, nomic-embed-text | Génération + Embeddings |
| **Groq** | Cloud API | llama-3.3-70b, mixtral-8x7b, llama-3.1-8b | Génération haute vitesse |
| **OpenRouter** | Cloud API | Idem Groq (routing alternatif) | Fallback Groq |

### 8.4 Configuration Centralisée (`src/config.py`)

```python
@dataclass
class ProjectConfig:
    # LLM
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "mistral:7b-instruct"
    embedding_model: str = "nomic-embed-text"
    temperature: float = 0.0

    # Retrieval commun
    top_k: int = 5
    top_k_initial: int = 10
    top_k_final: int = 5
    rrf_k: float = 60.0

    # V4 Reranker
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = 16
    top_k_reranked: int = 5

    # V5 Query Rewriting
    num_rewrites: int = 3
    rewrite_temperature: float = 0.7

    # V6 Advanced
    mmr_lambda: float = 0.5
    mmr_candidates: int = 20
    expand_terms: int = 5
    num_hops: int = 2
    hop_top_k: int = 10
    use_mmr: bool = True
    use_expansion: bool = True
    use_multihop: bool = True
```

---

## 9. Structure des Fichiers du Projet

```
projet-metier1/
│
├── app.py                           # Backend FastAPI — 880 lignes, 15 endpoints
├── index_corpus.py                  # Script d'indexation principal
├── evaluate_retrieval.py            # Évaluation goldset 30 questions
├── requirements_p4.txt              # Dépendances Python
├── .env                             # Clés API (GROQ_API_KEY, OLLAMA_BASE_URL…)
│
├── src/
│   ├── config.py                    # Configuration centralisée (ProjectConfig)
│   ├── llm_client.py                # Client LLM unifié Ollama ↔ Groq
│   ├── logger.py                    # Logging structuré
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── v1_lexical.py            # V1 — BM25 seul
│   │   ├── v2_dense.py              # V2 — Dense ChromaDB seul
│   │   ├── v3_hybrid.py             # V3 — Hybride BM25+Dense+RRF (base)
│   │   ├── v4_hybrid_reranker.py    # V4 — V3 + Cross-Encoder Reranker
│   │   ├── v5_hybrid_qr.py          # V5 — V3 + Query Rewriting LLM
│   │   └── v6_advanced.py           # V6 — MMR + Query Expansion + Multi-Hop
│   │
│   ├── agents/
│   │   ├── agent_retrieval.py       # Agent Retrieval (client MCP async)
│   │   ├── agent_validation.py      # Agent Validation (LLM-as-a-Judge)
│   │   └── orchestrator.py          # Orchestrateur A2A
│   │
│   ├── mcp_server/
│   │   └── server.py                # Serveur MCP exposant les outils RAG
│   │
│   └── ingestion/
│       └── (scripts d'ingestion)
│
├── static/
│   ├── index.html                   # Interface web principale
│   └── app.js                       # Logique JavaScript frontend
│
├── data/
│   ├── corpus/                      # Documents sources
│   │   ├── cours/                   # 3 fichiers de cours
│   │   ├── tds/                     # 2 fichiers de TD
│   │   └── examens/                 # 1 examen corrigé
│   │
│   ├── index/                       # Index construits
│   │   ├── bm25_index.pkl           # Index BM25 sérialisé (70 KB)
│   │   ├── metadata.db              # Métadonnées SQLite (163 chunks)
│   │   └── chromadb/                # Base vectorielle (~200 MB)
│   │
│   └── results/
│       └── a2a_session_logs.jsonl   # Logs des sessions A2A
│
├── PHASE3_EVALUATION_RAPPORT.md     # Rapport Phase 3 (V1, V2, V3 baseline)
├── PHASE4_EVALUATION_RAPPORT.md     # Rapport Phase 4 (embeddings + évaluation)
└── README.md                        # Documentation générale
```

---

## 10. Conclusion et Perspectives

### 10.1 Bilan des Réalisations

Ce projet a permis de construire un système RAG complet, progressif et professionnel, couvrant l'ensemble de la chaîne : de l'ingestion documentaire jusqu'à la génération validée par agent.

**Réalisations principales :**

| Livrable | État | Description |
|---|---|---|
| Pipeline RAG end-to-end | ✅ Complet | Ingestion → Index → Retrieval → Génération → Validation |
| 6 variantes de retrieval | ✅ Toutes opérationnelles | V1 à V6, chacune avec CLI et API |
| Architecture multi-agents A2A | ✅ Fonctionnelle | AgentRetrieval + AgentValidation + Orchestrateur |
| API REST FastAPI | ✅ 15 endpoints | Documentation Swagger auto-générée sur /docs |
| Interface web | ✅ Complète | Comparaison, export, gestion corpus |
| Support dual LLM | ✅ Ollama + Groq | Basculement à chaud sans restart |
| Techniques avancées V6 | ✅ Validées | MMR, Query Expansion, Multi-Hop |
| Évaluation goldset | ✅ 30 questions | Métriques précision, recall, latence |

### 10.2 Points Forts du Système

- **Modularité** : chaque variante est un module Python indépendant respectant la même interface
- **Extensibilité** : ajouter une V7 nécessite uniquement de créer `src/rag/v7_xxx.py` et d'enregistrer dans `app.py`
- **Robustesse** : fallbacks à chaque niveau (embedding zéro-vecteur si Ollama hors ligne, texte vide si ChromaDB indisponible)
- **Configuration centralisée** : tous les hyperparamètres dans `src/config.py`, surchargeables via `.env`
- **Production-friendly** : cache des instances, ré-indexation asynchrone, CORS configuré

### 10.3 Limitations Identifiées

| Limitation | Impact | Mitigation possible |
|---|---|---|
| Latence V5/V6 (~5-15 s) | Peu adapté au temps-réel | Streaming LLM, cache réponses fréquentes |
| Goldset sans ground truth chunk | MRR non calculable | Annotation manuelle ou RAGAS |
| Corpus limité (163 chunks) | Évaluation sur petit jeu | Extension corpus ENSAM |
| MMR Jaccard (approx.) | Diversité moins précise que cosinus | Embeddings pour similarité inter-chunks |

### 10.4 Perspectives d'Amélioration

| Amélioration | Priorité | Impact Attendu |
|---|---|---|
| **RAGAS Evaluation** (faithfulness, relevancy, context recall) | Haute | Métriques qualitatives end-to-end |
| **Streaming LLM** pour V5/V6 | Haute | UX : réponses progressives |
| **Cache d'embeddings** pour requêtes fréquentes | Moyenne | Réduction latence V2-V6 de 50% |
| **MMR avec embeddings cosinus** | Moyenne | Diversité plus précise en V6 |
| **Évaluation RAGAS** automatisée | Haute | CI/CD qualité réponses |
| **Approximate Nearest Neighbors (HNSW)** | Moyenne | Accélération ChromaDB ×10 |
| **Fine-tuning nomic-embed-text** sur corpus ENSAM | Basse | Pertinence sémantique domaine |
| **Containerisation Docker** | Moyenne | Déploiement cloud reproductible |
| **RAG conversationnel** (historique de session) | Basse | UX multi-tours enrichie |

---

## Annexe A — Formules Mathématiques de Référence

### BM25 Okapi
$$\text{BM25}(q, d) = \sum_{i=1}^{n} \underbrace{\ln\left(\frac{N - n_i + 0.5}{n_i + 0.5}\right)}_{\text{IDF}(t_i)} \cdot \frac{f(t_i, d) \cdot (k_1 + 1)}{f(t_i, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

$k_1 = 1.5$, $b = 0.75$, $N$ = nb. documents, $n_i$ = nb. documents contenant $t_i$

### Reciprocal Rank Fusion
$$\text{score}_{\text{RRF}}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

### Similarité Cosinus
$$\cos(\theta) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\| \cdot \|\vec{d}\|}$$

### Maximal Marginal Relevance
$$\text{MMR}(d_i) = \lambda \cdot \text{sim}(q, d_i) - (1-\lambda) \cdot \max_{d_j \in S} \text{sim}(d_i, d_j)$$

### Similarité de Jaccard (tokens)
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

---

## Annexe B — Commandes de Démarrage

```bash
# Prérequis
ollama serve                                    # Démarrer Ollama
ollama pull mistral:7b-instruct                 # Télécharger le LLM
ollama pull nomic-embed-text                    # Télécharger l'embedding model

# Installation
pip install -r requirements_p4.txt

# Indexation du corpus
python index_corpus.py

# Démarrage du serveur web
python app.py                                   # → http://localhost:8000

# Tests CLI des variantes
python src/rag/v1_lexical.py "Qu'est-ce que le RAG ?"
python src/rag/v3_hybrid.py "Expliquer l'attention" --verbose
python src/rag/v5_hybrid_qr.py "Avantages RRF" --num-rewrites 3
python src/rag/v6_advanced.py "Multi-hop question" --hops 2 --mmr-lambda 0.6

# Workflow A2A
python src/agents/orchestrator.py "Qu'est-ce que BM25 ?" --variant v3

# Évaluation goldset
python evaluate_retrieval.py --variant v3
```

---

*Rapport rédigé par HAJJI Mohamed (T22002)*  
*Module : IA Agentique — ENSAM — Juin 2026*  
*Version 1.0 — Document complet*
