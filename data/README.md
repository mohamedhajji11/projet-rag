# data/ — Organisation du Corpus P4 RAG

## Structure

```
data/
├── corpus/              ← Fichiers sources originaux (NE PAS MODIFIER)
│   ├── cours/           ← Cours magistraux (3 fichiers)
│   ├── tds/             ← Travaux dirigés avec corrections (2 fichiers)
│   └── examens/         ← Examens corrigés (1 fichier)
│
├── corpus_clean/        ← Généré par : python src/ingestion/clean_corpus.py
│   ├── cours/
│   ├── tds/
│   └── examens/
│
├── index/               ← Généré par : python src/ingestion/index_corpus.py
│   ├── chromadb/        ← Base vectorielle ChromaDB persistée
│   ├── bm25.pkl         ← Index BM25 sérialisé (pickle)
│   └── meta.db          ← SQLite : métadonnées chunks (source, type_doc, page)
│
├── results/             ← Généré par : python src/evaluation/benchmark.py
│   ├── benchmark_results.csv
│   └── figures/         ← PNG 300dpi pour l'article
│
└── goldset.csv          ← 30 questions de test (NE PAS MODIFIER après évaluation)
```

## Corpus (exemples réalistes IA/ML/DL)

| Fichier | Type | Contenu | Tokens ~|
|---------|------|---------|---------|
| cours_01_reseaux_neurones.txt | cours | MLP, fonctions activation, backprop, optimisation | ~1200 |
| cours_02_transformers_attention.txt | cours | Attention, Transformer, LLM, Embeddings | ~1000 |
| cours_03_rag_retrieval.txt | cours | RAG pipeline, BM25, Dense, Hybride, RAGAS | ~1100 |
| td_01_backpropagation.txt | td | 4 exercices corrigés sur backprop et gradient | ~900 |
| td_02_rag_retrieval.txt | td | 3 exercices corrigés sur BM25, RRF, Faithfulness | ~800 |
| examen_2024_corrige.txt | examen | 8 questions corrigées, évaluation RAG | ~1000 |

## Goldset (30 questions)

Répartition :
- 10 questions factuelles (réponse directe dans 1 chunk)
- 10 questions inférentielles (raisonnement sur 1 chunk)
- 10 questions multi-source (nécessitent 2+ documents)

Répartition par type_doc :
- cours : 15 questions (q001-q015)
- td : 7 questions (q016-q022)
- examen : 4 questions (q023-q026)
- multi : 4 questions (q027-q030)

## Règles importantes

1. corpus/ = lecture seule. Ne jamais modifier les fichiers sources.
2. goldset.csv = figé. Ne pas modifier après le début de l'évaluation.
3. index/ est régénérable. Supprimer et relancer index_corpus.py si chunking change.
4. results/ n'est pas versionné sur Git (trop volumineux).

## .gitignore recommandé

```
data/corpus_clean/
data/index/
data/results/
logs/
```

## Commandes utiles

```bash
# Régénérer tout l'index depuis zéro
rm -rf data/index/ data/corpus_clean/
python src/ingestion/clean_corpus.py
python src/ingestion/index_corpus.py

# Lancer le benchmark complet (prévoir 60-120 min sur CPU)
python src/evaluation/benchmark.py

# Générer les figures pour l'article
python src/evaluation/visualize_results.py
```
