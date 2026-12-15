# Changelog

Historique des versions du code (`config.CODE_VERSION`), établi à partir de l'historique Git du dépôt.
Chaque entrée indique les fichiers modifiés et les expériences affectées.

## Après 1.3.0 (15 décembre 2026, présentation seulement, `CODE_VERSION` inchangée)

| Changement | Fichiers | Expériences affectées |
|---|---|---|
| Tables de synthèse du mémoire en PDF (E1, E2, E6, E7, E8, tests appariés), écrites seulement après recalcul indépendant des CSV bruts et comparaison aux fichiers de synthèse | `synthesis_tables.py` (nouveau) | aucune (présentation) |
| Appel automatique des tables de synthèse en fin de validation et de tests appariés | `validate_results.py`, `paired_tests.py` | aucune (présentation) |
| Dossier `results/llm_logs` renommé `results/llm_reports`, avec un sous-dossier par famille de modèle (`gemini`, `claude`) ; dossiers `results/excel` et `results/logs`, inutilisés, supprimés | `config.py`, `llm_assistant.py`, `dashboard/experiment_wrappers.py`, `.gitignore` | E10 (rangement) |
| Fichiers de campagne E10 copiés dans `results/csv/E10/<régime>/<famille>` et reprise fondée sur cette copie : la campagne d'un modèle n'écrase plus celle de l'autre | `experiments.py` | E10 (rangement) |
| Tableau de bord réorganisé : espaces Simulation et Campagnes, parcours en cinq étapes, barre d'état avec lancement unique, conflits mis en évidence sur le graphe, textes en français accentué, nom et logo BD-CeNN. Lancement interactif bloqué pendant une campagne ; rapport LLM effacé à chaque nouvelle simulation. Description en français : réponse du modèle contrôlée contre le texte, origine de chaque valeur affichée, attente bornée, lecture locale de secours | `main.py`, `dashboard/`, `scenarios/`, `.streamlit/config.toml` | aucune (interface) |
| Interface de type poste de travail : arbre du projet, bandeau, onglets à languettes, cadres à titre et barre d'état. Une page par étape, ce qui corrige le graphe tracé trop étroit après un lancement. Vue d'ensemble des résultats, animation qui rejoue l'optimisation changement par changement (reconstituée avec les graines du solveur et vérifiée sur l'historique), axes gradués à la même échelle, fond clair ou sombre et quadrillage au choix | `main.py`, `dashboard/`, `tests/test_replay.py`, `.streamlit/config.toml` | aucune (interface) |
| Le PDF de la page Export est produit par le générateur de l'expérience E10, avec ses libellés (« taux de conformité aux contrôles SEM ») ; second générateur supprimé. Module inutilisé `dashboard/experiment_runner_async.py` supprimé | `dashboard/pdf_export.py`, `dashboard/tab_export.py` | aucune (interface) |
| Graphiques sur fond sombre par défaut, barres et courbes animées à l'affichage, bouton Stop écarté des commandes, explications déplacées dans les bulles d'aide « ? », symbole Claude ou Gemini à côté du nom du modèle (marques d'Anthropic et de Google, fichiers du paquet @lobehub/icons, licence MIT) | `main.py`, `dashboard/`, `dashboard/model_icon.py` (nouveau) | aucune (interface) |
| Limite de débit de Gemini (erreur 429 citant « billing ») classée `RATE_LIMIT` et relancée, au lieu d'arrêter la campagne comme un crédit Anthropic épuisé. Audits numérique et sémantique inchangés | `llm_assistant.py`, `tests/test_llm_errors.py` (nouveau) | E10 (relances) |

## 1.3.0 (14 décembre 2026, version de référence du mémoire, tag v1.3.0)

| Changement | Fichiers | Expériences affectées |
|---|---|---|
| Sélection des cas E10 dans le dashboard (`E10_CASES`, `case_ids`, statut `NOT_SELECTED`) | `config.py`, `experiments.py`, `dashboard/` | E10 |
| Claude 5.5 : aucun paramètre d'échantillonnage transmis (temperature, top_p, top_k, seed) | `llm_assistant.py` | E10 |
| Correction du motif de rubrique `_section_pattern` | `llm_assistant.py` | E10 |
| Directive ZH-1.4 : recommandation rattachée à une valeur du cas, sinon hypothèse à tester ; tâche E reformulée | `llm_assistant.py` | E10 |
| Audit SEM-1.3 : contrôles S9 (recommandations étayées), S10 (aucun vecteur recopié), S11 (aucune supériorité générique face à une baseline de coût égal) | `llm_assistant.py` | E10 |
| Rapport PDF : libellé « taux de conformité aux contrôles », mise en page des tableaux | `llm_assistant.py` | E10 (présentation) |
| Témoin de variabilité E7 : W propre, graine algorithmique t(s) = 30000 + s, niveau 0 dans les CSV, la table et la figure | `config.py`, `experiments.py`, `validate_results.py` | E7 |
| Vérificateur numérique : un tiret entre deux numéros de cellule (« lien 0-5 ») n'est plus lu comme un signe moins | `llm_assistant.py`, `verifier.py` | E10 |
| Claude : réflexion adaptative (effort low, 16000 jetons), repli automatique sans réflexion si la réponse est tronquée, mode archivé dans le PDF | `llm_assistant.py`, `dashboard/theme.py` | E10 |
| Vérificateur : attribution des énumérations (« Random et Greedy … C_CCI = 3 et C_CCI = 2 ») et sujet implicite BD-CeNN pour les canaux et forme « canal c à la cellule i » | `verifier.py` | E10 |
| Prompt : compteurs de conflits attribués explicitement au BD-CeNN ; tâche C distingue Random (tirage aléatoire) des heuristiques gloutonnes | `llm_assistant.py` | E10 |
| Audit SEM-1.3 : contrôles S12 (compteur fourni déclaré absent) et S13 (sens des comparaisons chiffrées) | `llm_assistant.py` | E10 |
| Vérificateur : une méthode suivie de sa propre valeur (« DSATUR (12) ») n'est plus prise pour le sujet de la revendication suivante | `verifier.py` | E10 |
| E7 : écart absolu ΔJ = J(x, W_ref) − J(x_ref, W_ref) dans les CSV brut et résumé, défini même si J_ref = 0 | `experiments.py` | E7 |
| E1 : référence exacte sur les 30 topologies de S1 (énumération des 6561 allocations), écart de chaque méthode à l'optimum J*, figure (a)/(b), graphe d'une allocation optimale et table de validation | `experiments.py`, `validate_results.py`, `dashboard/experiment_wrappers.py` | E1 |
| Tests appariés BD-CeNN contre chaque baseline sur E2, E3, E4 et E6 : différence appariée, IC 95 %, Wilcoxon avec correction de Holm, taille d'effet (nouveau script, aucune expérience modifiée) | `paired_tests.py` | nouvelle analyse |

Commits : `8bc13de` (21 novembre 2026), `db73ed0` (13 décembre 2026), puis commit du témoin E7.

## 1.2.0 (14 novembre 2026, commit `46461b2`)

| Changement | Fichiers | Expériences affectées |
|---|---|---|
| Second fournisseur LLM (API Anthropic) à côté de Gemini, catalogue de modèles | `llm_assistant.py`, `requirements.txt` | E10 |
| Modèle verrouillé pendant une campagne (`lock_campaign_model`) | `llm_assistant.py`, `experiments.py`, `dashboard/campaign_manager.py` | E10 |
| Codes d'échec `CREDIT_EXHAUSTED`, arrêt de campagne sur quota ou crédit épuisé | `llm_assistant.py`, `experiments.py` | E10 |
| Sélecteur de modèle et carte des paramètres LLM | `dashboard/`, `main.py` | aucune (interface) |

Dans `experiments.py`, seules les fonctions de E10 sont modifiées.

## 1.1.0 (16 octobre 2026, commit `36d1d5e` ; dernières corrections le 20 octobre, commit `def4143`)

Version des résultats E1 à E9 du mémoire. Corrections du solveur, des expériences E7, E8 et E9, de la validation des CSV et du vérificateur LLM.

## Portée des changements depuis 1.1.0

Aucun module de calcul n'a changé depuis la période 1.1.0 :

| Module | Dernière modification |
|---|---|
| `bdcenn_solver.py` | 18 octobre 2026 (`ada557f`) |
| `baselines.py` | 16 octobre 2026 (`36d1d5e`) |
| `metrics.py` | 16 octobre 2026 (`36d1d5e`) |
| `data_generator.py` | 16 octobre 2026 (`36d1d5e`) |
| `graph_model.py` | 16 octobre 2026 (`36d1d5e`) |
| `validate_results.py` | 19 octobre 2026 (`8678fce`) |
| `verifier.py` | 20 octobre 2026 (`8242dba`) |

Dans `experiments.py`, les modifications postérieures au 20 octobre ne touchent que E10.
Les résultats E2 à E6 et E8 produits en 1.1.0 sont donc identiques à ceux que produirait 1.3.0.
E1 (ajout de la référence exacte), E7 (ajout du témoin) et E9 (CSV bruts à régénérer, coûts identiques, temps mesurés à nouveau) sont relancées en 1.3.0. E10 est produite intégralement en 1.3.0.
