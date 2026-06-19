# CAHIER DES CHARGES v2

**Projet P4 — RAG Hybride Contextualisé**  
*Version améliorée — Hypothèse personnalisée + Prompts par étape*

| **Étudiant** | HAJJI Mohamed |
| **Code** | T22002 |
| **Projet** | P4 — RAG |
| **Encadrant** | Prof. Hajji Tarik |
| **Corpus cible** | Cours + TDs + Examens corrigés (français, ENSAM) |
| **Contrainte matérielle** | CPU uniquement — pas de GPU dédié |
| **Variantes RAG** | V1 BM25 \| V2 Dense \| V3 Hybride \| V4 +Reranker \| V5 +QueryRewriting |
| **Version** | v2 — Hypothèse corrigée + section prompts |
| **Date** | Mai 2026 |

---

## 1. Contexte et Problématique

### 1.1 Contexte Général
Ce projet s’inscrit dans le module IA Agentique (4A Sec8, ENSAM Meknès). La dominante scientifique est le RAG (Retrieval-Augmented Generation). La pile complète obligatoire couvre : LLM local (Ollama), mémoire session + persistante, pipeline RAG, tools, serveur MCP et logique A2A.

### 1.2 Contrainte Matérielle Spécifique

> **Machine : CPU uniquement (pas de GPU dédié)**  
>  
> - Impact sur les choix techniques :  
>   - LLM : utiliser mistral:7b-q4_K_M (quantisé 4-bit) via Ollama — seul modèle raisonnable sur CPU  
>   - Embeddings : nomic-embed-text (Ollama) ou sentence-transformers paraphrase-multilingual-mpnet-base-v2  
>   - Latence attendue : 8-25s/question selon la variante — à documenter, pas à cacher  
>   - Reranker : cross-encoder/ms-marco-MiniLM-L-6-v2 (le plus léger disponible)  
>   - Seuils de métriques ajustés en conséquence (voir section 5)

### 1.3 Question de Recherche

> **Question principale**  
>  
> Le RAG hybride (BM25 + embeddings multilingues + RRF) surpasse-t-il les approches mono-retriever sur un corpus universitaire francophone hétérogène (cours, TDs, examens) en termes de faithfulness, de context recall et de taux d’hallucination, dans un contexte d’exécution locale sur CPU contraint ?

### 1.4 Hypothèse Officielle (v2 — Personnalisée)

> **🎯 Hypothèse de Travail HAJJI Mohamed — P4**  
>  
> *"Sur un corpus universitaire francophone hétérogène composé de cours, TDs et examens corrigés (domaine ingénierie / IA, ENSAM), une stratégie RAG hybride combinant BM25 et des embeddings multilingues (nomic-embed-text) via Reciprocal Rank Fusion (RRF), augmentée d’un reranker cross-encoder léger (ms-marco-MiniLM-L-6-v2), produit une faithfulness supérieure à 0.78 et un taux d’hallucination inférieur à 18%, surpassant significativement le RAG lexical seul (BM25) et le RAG dense seul, dans un contexte d’exécution locale sur CPU sans GPU dédié."*  
>  
> *Pourquoi 0.78 et non 0.80 ? — Seuils ajustés à la contrainte CPU : le LLM quantisé 4-bit dégrade légèrement les scores vs un modèle full-precision. Des seuils irréalistes = hypothèse automatiquement rejetée même si le système est excellent.*

### 1.5 Questions de Recherche Dérivées

- **QR1 (principale)** : Le RAG hybride V3 surpasse-t-il BM25 (V1) et dense seul (V2) sur notre corpus ?
- **QR2 (performance/coût)** : Quel est le compromis latence/qualité entre V3, V4 (+reranker) et V5 (+query rewriting) sur CPU ?
- **QR3 (angle original)** : Les 3 types de documents (cours, TDs, examens) ont-ils le même impact sur les performances de chaque variante RAG ?

> *Note sur QR3 : c’est ton angle de différenciation. Tester chaque variante séparément sur cours / TDs / examens et comparer les résultats. Un cours (texte long dense) se comporte différemment d’un examen (format Q/R court) pour le retrieval.*

---

## 2. Architecture Technique

### 2.1 Pile Complète

| Couche | Technologie (CPU-compatible) | Rôle |
|--------|------------------------------|------|
| LLM Local | Ollama + mistral:7b-q4_K_M | Génération réponse depuis contexte retrievé |
| Embeddings | nomic-embed-text (Ollama local) | Vectorisation des chunks et requêtes |
| RAG (dominante) | BM25 + ChromaDB + RRF + Reranker MiniLM | 5 variantes comparatives V1→V5 |
| Mémoire | Session (dict) + SQLite + ChromaDB | Historique et enrichissement des requêtes |
| MCP | FastMCP — tools RAG + resources corpus | Interface modulaire agent ↔ ressources |
| A2A | Agent Retrieval + Agent Validation (JSON) | Validation croisée des citations |

### 2.2 Variantes RAG à Comparer

| # | Variante | Composants | Statut |
|---|----------|------------|--------|
| V1 | RAG Lexical | rank-bm25 seul | Baseline obligatoire |
| V2 | RAG Dense | nomic-embed-text + ChromaDB | Baseline obligatoire |
| V3 | RAG Hybride | V1 + V2 + RRF (k=60) | Winner attendu — obligatoire |
| V4 | Hybride + Reranker | V3 + cross-encoder MiniLM-L-6-v2 | Bonus qualité |
| V5 | Hybride + Query Rewriting | V3 + LLM reformule la question | Bonus robustesse |

---

## 3. Corpus et Données

### 3.1 Description du Corpus

| Type de document | Caractéristiques | Impact RAG |
|------------------|------------------|------------|
| Cours magistraux | Texte long et dense, structuré par chapitres | Favorise le dense RAG — sémantique riche |
| TDs (exercices) | Format question + réponse, mix math/texte | Favorise le lexical RAG — termes spécifiques |
| Examens corrigés | Réponses courtes, jargon technique | Hétérogène — cas d’usage pour hybride |

- Volume minimum : 20 documents | ~50 pages | toutes catégories représentées
- Format : PDF (primairement), TXT, Markdown
- Langue : français avec termes techniques anglais (LLM, embedding, gradient, softmax...)
- Nettoyage obligatoire : suppression en-têtes/pieds de page répétitifs, numéros de page, normalisation UTF-8

### 3.2 Stratégies de Chunking à Tester

- chunk_size = 256 tokens, overlap = 25 (10%) — configuration de départ recommandée
- chunk_size = 512 tokens, overlap = 50 — à comparer si les résultats sont insuffisants
- Outil : LangChain RecursiveCharacterTextSplitter — découpe par paragraphes, puis phrases
- Documenter l’impact de la taille des chunks sur les métriques dans l’article

---

## 4. Planning et Jalons

| Phase | Tâches | Durée | Livrable |
|-------|--------|-------|----------|
| Phase 0 Cadrage | Question de recherche, hypothèse, choix corpus, métriques | 1 sem. | Fiche de cadrage |
| Phase 1 Setup | Ollama, ChromaDB, rank-bm25, LangChain, RAGAS, FastMCP | 3 jours | README install |
| Phase 2 Corpus | Collecte, nettoyage, chunking, indexation BM25+vectorielle | 1 sem. | Index reproductible |
| Phase 3 RAG | Impl. V1/V2/V3 + tests unitaires. Bonus V4/V5. | 10 jours | Code pipeline RAG |
| Phase 4 MCP+A2A | Serveur FastMCP, Agent Retrieval, Agent Validation, logs JSON | 1 sem. | Serveur MCP + agents |
| Phase 5 Eval | Goldset 30+ questions, benchmark RAGAS comparatif, CSV | 1 sem. | Rapport métriques CSV |
| Phase 6 Article | Article 8-15p, slides 12-18, README technique complet | 1 sem. | Article + Slides |
| Phase 7 Demo | Scénario stable, répétition soutenance | 3 jours | Démo finale |

---

## 5. Métriques d’Évaluation (Ajustées CPU)

| Métrique | Description | Outil | Seuil CPU |
|----------|-------------|-------|-----------|
| Faithfulness | Affirmations supportées par le contexte | RAGAS | > 0.78 |
| Answer Relevancy | Réponse pertinente vs question | RAGAS | > 0.75 |
| Context Precision | Chunks retrievés vraiment utiles | RAGAS | > 0.68 |
| Context Recall | Chunks nécessaires bien retrievés | RAGAS | > 0.63 |
| Taux hallucination | Affirmations non supportées | RAGAS / LLM-judge | < 18% |
| Latence | Temps total retrieval + génération | time.perf_counter() | < 25s CPU |
| Taux citation | % réponses avec ≥1 citation source | Script custom | > 78% |

> *Important : toujours utiliser temperature=0 lors de l’évaluation pour garantir la reproductibilité.*

---

## 6. Livrables

| Livrable | Contenu | Poids |
|----------|---------|-------|
| Article scientifique | 8-15 pages — intro / état de l’art / méthodologie / architecture / expérimentation / résultats / discussion / conclusion | 30% |
| Code source | Architecture modulaire, commenté, tests, README reproductible | 30% |
| Présentation orale | 12-18 slides, démo live, discussion critique résultats | 20% |
| Prototype / Démo | Scénario complet, métriques affichées, comparaison variantes visible | 20% |

---

## 7. Prompts Indépendants par Étape

Chaque prompt ci-dessous est autonome et utilisable directement dans Claude, ChatGPT ou tout autre LLM. Copie-colle le prompt tel quel, en remplaçant les parties entre [crochets] par tes informations réelles.

> **Comment utiliser ces prompts**  
> 1. Chaque prompt est indépendant — pas besoin de contexte précédent  
> 2. Les parties entre [CROCHETS] sont à remplir avec tes vraies données  
> 3. Si le LLM génère quelque chose d’inutile, ajoute : "Sois précis, pratique et concis"  
> 4. Tu peux utiliser plusieurs fois le même prompt en changeant les paramètres  

---

### 7.1 Phase 0 — Cadrage

#### Prompt : Valider l’hypothèse de recherche
> **Contexte :** Avant de commencer à coder, tu veux vérifier que ton hypothèse est bien formulée.  
> **Prompt :**  
> Tu es un expert en recherche appliquée en IA.  
> Je travaille sur un projet RAG pour mon cours de master à l’ENSAM.  
> Corpus : cours universitaires, TDs et examens corrigés en français.  
> Contrainte : CPU uniquement, pas de GPU.  
> Mon hypothèse : "Un RAG hybride (BM25 + nomic-embed-text + RRF) augmenté d’un reranker cross-encoder produit une faithfulness > 0.78 et un taux d’hallucination < 18%, surpassant BM25 seul et dense seul."  
> Tâche :  
> 1. Évalue si cette hypothèse est testable, précise et réaliste pour une machine CPU.  
> 2. Identifie les failles ou ambiguïtés.  
> 3. Propose une version améliorée si nécessaire.  
> 4. Donne-moi 3 sous-questions de recherche dérivées.  
> **Note :** Utilise ta vraie hypothèse.

#### Prompt : Construire le goldset de 30 questions
> **Contexte :** Tu dois créer ton jeu de test AVANT de coder le système pour éviter tout biais.  
> **Prompt :**  
> Tu es un expert en évaluation de systèmes RAG.  
> Je dois construire un goldset de 30 questions pour évaluer mon pipeline RAG sur un corpus universitaire français composé de : cours magistraux, TDs, examens corrigés.  
> Domaine : [PRECISER TON DOMAINE]  
> Génère 30 questions réparties :  
> - 10 factuelles simples (réponse dans 1 chunk)  
> - 10 inférentielles (raisonnement sur 1 chunk)  
> - 10 multi-source (2+ chunks différents)  
> Pour chaque question : question, ground truth, type, source_type (cours/TD/examen).  
> Format CSV.

---

### 7.2 Phase 1 — Setup Environnement

#### Prompt : Générer le script d’installation complet
> **Prompt :** (script bash `setup.sh` pour Ubuntu, installation Ollama, mistral:7b-q4_K_M, nomic-embed-text, Python 3.11, dépendances, structure de dossiers, tests)

#### Prompt : Vérifier la compatibilité CPU du modèle
> **Prompt :** (choix du modèle Ollama, quantisation, embedding model, commande de test de latence selon ta machine)

---

### 7.3 Phase 2 — Corpus et Indexation

#### Prompt : Script de nettoyage du corpus PDF
> **Prompt :** (script Python `src/ingestion/clean_corpus.py` utilisant PyMuPDF, nettoyage en-têtes/pieds, normalisation, rapport)

#### Prompt : Script de chunking et indexation double (BM25 + ChromaDB)
> **Prompt :** (script `src/ingestion/index_corpus.py`, chunk_size=256/512, overlap, embeddings via Ollama, ChromaDB, BM25 pickle, SQLite pour métadonnées, idempotent)

---

### 7.4 Phase 3 — Pipeline RAG (Les 5 Variantes)

#### V1 RAG Lexical BM25
> **Prompt :** `src/rag/v1_lexical.py` — charge BM25, top_k=5, prompt système standard, appel Ollama, retour dict avec answer, chunks, sources, latence.

#### V2 RAG Dense
> **Prompt :** `src/rag/v2_dense.py` — embedding question, ChromaDB search, mêmes conventions que V1.

#### V3 RAG Hybride avec RRF
> **Prompt :** `src/rag/v3_hybrid.py` — parallélise BM25 et dense (top 10 chacun), RRF (k=60), fusion et garde top_k=5, mesure temps séparé.

#### V4+V5 (Bonus) : Reranker et Query Rewriting
> **Prompt :**  
> - `src/rag/v4_hybrid_reranker.py` : V3 avec top_k=15 → reranker cross-encoder → top_k=5  
> - `src/rag/v5_hybrid_qr.py` : génère 3 reformulations de la question par Ollama, applique V3 sur chacune, fusion par RRF

---

### 7.5 Phase 4 — MCP + A2A

#### Serveur MCP avec FastMCP
> **Prompt :** `src/mcp_server/server.py` — ressources : corpus_list, corpus_stats ; outils : retrieve(variant), compute_metrics, save_session, load_session ; logs JSON, tests.

#### Agents A2A (Retrieval + Validation)
> **Prompt :**  
> - `agent_retrieval.py` : reçoit question → appelle MCP → envoie JSON à agent_validation  
> - `agent_validation.py` : vérifie les citations  
> - `orchestrator.py` : coordination + logs

---

### 7.6 Phase 5 — Évaluation et Métriques

#### Benchmark comparatif RAGAS
> **Prompt :** `src/evaluation/benchmark.py` — charge goldset, pour chaque variante et chaque question : appel RAG, latence, métriques RAGAS, sauvegarde CSV, rapport résumé.

#### Visualisations comparatives
> **Prompt :** `src/evaluation/visualize_results.py` — 4 graphiques : barres (faithfulness par variante), scatter latence/faithfulness, heatmap métriques, barres groupées par type de document.

---

### 7.7 Phase 6 — Rédaction Article

#### Section Expérimentation
> **Prompt :** (plan détaillé pour 2-3 pages : protocole, résultats, analyse par type de document, compromis qualité/latence, limites)

#### État de l’art
> **Prompt :** (plan structuré avec références : RAG fondamental, BM25 vs dense, hybride+RRF, reranking, français/spécialisé, RAGAS, tableau des lacunes)

---

### 7.8 Phase 7 — Démo et Soutenance

#### Questions difficiles du jury
> **Prompt :** (10 questions difficiles + meilleures réponses sur choix techniques, limites, généralisabilité, compromis, originalité)

#### Script de démo stable
> **Prompt :** `demo.py` — interface terminal rich, questions hardcodées, affichage V1 vs V3, métriques, dialogue A2A, option --mock pour secours sans Ollama.

---

*CDC v2 finalisé — HAJJI Mohamed (T22002) — Projet P4 RAG*  
*Hypothèse personnalisée CPU + 14 prompts indépendants couvrant les 8 phases du projet*