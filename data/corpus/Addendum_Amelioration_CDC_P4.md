# Addendum d'Amelioration - CDC Projet P4 (RAG)

## 11. Risques et Plan de Mitigation

| ID | Risque | Probabilite | Impact | Mitigation | Plan de secours |
|---|---|---|---|---|---|
| R1 | Qualite faible du corpus (bruit, doublons, OCR mediocre) | Moyen | Eleve | Pipeline de nettoyage + controle qualite sur echantillon | Remplacer les documents faibles et reindexer |
| R2 | Retrieval non pertinent sur requetes francophones techniques | Moyen | Eleve | Tester plusieurs embeddings multilingues + BM25 + RRF | Ajuster chunking et ajouter reranker |
| R3 | Latence trop elevee (>10s) | Moyen | Moyen | Optimiser top-k, taille contexte, cache embeddings | Basculer vers modele plus leger |
| R4 | Hallucinations persistantes du LLM | Faible a moyen | Eleve | Prompt strict + citations obligatoires + validation agent | Retour explicite "information absente" |
| R5 | Echec composant MCP ou agent A2A | Faible | Moyen | Timeouts, retries, logs, mode degrade | Continuer reponse avec avertissement |
| R6 | Non-reproductibilite des resultats | Moyen | Eleve | Versionning dependances + seed + protocole fixe | Script unique de reproduction benchmark |

## 12. Criteres d'Acceptation (mesurables)

### F1 - Ingestion / Indexation
- Le systeme charge au minimum 20 documents et indexe sans erreur.
- Les metadonnees minimales sont presentes: source, date, identifiant chunk.
- Reindexation complete possible en une commande.

### F2 - RAG Multi-variantes
- Les variantes lexicale, dense et hybride sont executables via un parametre unique.
- Chaque execution produit un journal avec la variante, top-k, latence et sources.

### F3 - Generation avec citations
- 80% minimum des reponses incluent au moins une citation exploitable.
- Si information absente du corpus: la reponse l'indique explicitement.

### F4 - Memoire
- Memoire session active sur toute conversation courante.
- Memoire persistante relue correctement apres redemarrage.

### F5 - MCP
- Au moins 1 resource corpus + 2 tools exposes via MCP.
- Journalisation de chaque appel MCP (timestamp, entree, sortie, statut).

### F6 - A2A
- Agent Retrieval et Agent Validation echangeant des messages JSON valides.
- En cas d'indisponibilite Validation: reponse fournie avec warning trace.

## 13. Exigences Non Fonctionnelles

### Performance
- Latence moyenne par requete <= 10 secondes sur le goldset.
- Indexation initiale <= 30 minutes pour le corpus cible.

### Robustesse
- Taux d'echec pipeline < 5% sur 100 requetes de test.
- Gestion explicite des erreurs (timeouts, documents corrompus, indisponibilite service).

### Qualite / Reproductibilite
- Meme protocole, meme seed, meme config => resultats comparables.
- Toutes les versions de dependances sont figees.

### Securite / Confidentialite
- Execution locale prioritaire, sans envoi automatique de donnees sensibles.
- Journaux sans informations personnelles non necessaires.

## 14. Contraintes Environnement Materiel et Logiciel

### Materiel cible (minimum recommande)
- CPU: 6 coeurs
- RAM: 16 Go (32 Go recommande)
- Stockage libre: 20 Go
- GPU: optionnel (utile pour acceleration embeddings/reranker)

### Logiciel
- OS: Windows 10/11, Linux, ou macOS
- Python: 3.10+
- Ollama: version stable recente
- Dependances: requirements.txt versionne

## 15. Gouvernance des Donnees (Corpus)

- Origine des documents: cours/TD/FAQ/documentation autorises pour usage pedagogique.
- Respect des droits: pas de contenu protegee sans autorisation.
- Donnees personnelles: exclusion des informations sensibles/identifiantes du corpus.
- Traceabilite: chaque chunk doit conserver un lien vers sa source.
- Politique de retention: corpus et index conserves uniquement pour la duree du projet.

## 16. Mini Plan de Validation Finale

- Test T1: ingestion complete + verification metadonnees.
- Test T2: benchmark comparatif lexical vs dense vs hybride sur goldset.
- Test T3: verification automatique du taux de citation.
- Test T4: simulation panne Agent Validation (mode degrade attendu).
- Test T5: reproduction complete des metriques via script unique.

## 17. Texte court a inserer dans la conclusion du CDC

Ce CDC est complete par des criteres d'acceptation mesurables, une analyse de risques avec mitigations, des exigences non fonctionnelles explicites et un cadre de gouvernance des donnees. L'objectif est de garantir un prototype techniquement robuste, scientifiquement evaluable et reproductible dans un contexte academique local.
