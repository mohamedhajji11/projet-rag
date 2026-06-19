# Rapport Final — RAGAS Évaluation P4 RAG

**Méthode** : `proxy-from-retrieval-csv`  
**Backend LLM** : `none`

---

## 📊 Métriques Globales

| Métrique | Score | Qualité |
|----------|-------|---------|
| Faithfulness | 0.5478 | 🟠 Acceptable |
| Answer Relevancy | 0.5620 | 🟠 Acceptable |
| Context Precision | 0.4267 | 🔴 Insuffisant |
| Context Recall | 0.6111 | 🟠 Acceptable |
| Ragas Score | 0.5369 | 🟠 Acceptable |

---

## 📋 Résultats par Variante

| Variante | Faithfulness | Ans. Relevancy | Ctx Precision | Ctx Recall | RAGAS | Latence |
|---------|:------------:|:--------------:|:-------------:|:----------:|:-----:|:-------:|
| **V1** | 0.548 | 0.562 | 0.427 | 0.611 | 0.537 | 0.3 ms |

---

## ✅ Conclusion

La variante la plus performante est **V1** (RAGAS = 0.537).

### Interprétation des métriques RAGAS

- **Faithfulness** : proportion des affirmations de la réponse supportées par le contexte (anti-hallucination). Valeur cible : > 0.78
- **Answer Relevancy** : la réponse répond-elle à la question posée ? Valeur cible : > 0.80
- **Context Precision** : les chunks récupérés sont-ils pertinents ? Valeur cible : > 0.75
- **Context Recall** : le contexte couvre-t-il la ground truth ? Valeur cible : > 0.70

### Hypothèse centrale
L'hypothèse que V3 (Hybrid RRF) surpasse V1 (BM25) et V2 (Dense) est **à vérifier** ⚠️.

---
*Généré automatiquement — P4 RAG Hybride Contextualisé — ENSAM*