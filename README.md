# Attribution de Canaux et de Fréquences par BD-CeNN et LLM

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Academic%20Use-grey.svg)](./LICENSE)


# BD-CeNN + LLM

**Attribution neuro-symbolique de canaux radio sous contraintes d'interference**

Framework complet pour l'optimisation de l'attribution de frequences dans les
reseaux cellulaires, combinant un solveur BD-CeNN (Binary Discretized Cellular
Neural Network) avec un assistant LLM (Google Gemini) audite par un garde-fou
regex independant.

## Fonctionnalites

- **Solveur BD-CeNN multistart** avec mises a jour locales asynchrones
- **Baselines heuristiques** : Random, Greedy (multi-ordres), DSATUR
- **Deux modeles d'interference** :
  - CCI-only (co-canal strict)
  - CCI+ACI (co-canal + fuite de canal adjacent via matrice M)
- **Assistant LLM** en francais avec directive Zero-Hallucination
- **Auditeur regex independant** verifiant chaque nombre cite par le LLM
- **Interface Streamlit** en six pages, dans l'arbre du projet à gauche :
  1. Réseau (scénarios S1 à S7, saisie manuelle ou description en français)
  2. Régimes et solveur (CCI-only, CCI+ACI, réglages R et S)
  3. Résultats (vue d'ensemble, animation, convergence, comparaison ; fond clair ou sombre, quadrillage)
  4. Rapport LLM (rapport et contrôles numériques et sémantiques)
  5. Export (CSV, JSON, PDF, ZIP)
  6. Campagnes E1 à E10 (exécution en arrière-plan, journal en direct)
- **Auto-sauvegarde** dans `outputs/interactive_runs/{cochannel|adjacent}/`
- **10 campagnes d'experiences** reproductibles : 30 graines de topologie (1 a 30)
  et graines algorithmiques appariees (10001 a 10030), strictement decouplees

## Architecture

Le code est organisé en couches. Aucune n'utilise une couche placée au-dessus d'elle : le calcul
ignore l'interface et le modèle de langage, et les expériences E1 à E9 s'exécutent sans clé d'API.

```mermaid
flowchart TB
    UI["<b>Interface</b><br/>main.py, dashboard/"]
    RUN["<b>Orchestration</b><br/>experiment_runner.py, experiments.py"]
    LLM["<b>Rapport et contrôle</b><br/>llm_assistant.py, verifier.py"]
    VAL["<b>Validation et restitution</b><br/>validate_results.py, paired_tests.py,<br/>synthesis_tables.py, export_manager.py"]
    CALC["<b>Calcul</b><br/>data_generator.py, graph_model.py,<br/>bdcenn_solver.py, baselines.py, metrics.py"]
    UI --> RUN
    RUN --> LLM
    RUN --> VAL
    RUN --> CALC
    VAL --> CALC
```

Une flèche se lit « utilise ». `config.py` (paramètres), `data_structures/` (objets échangés) et
`scenarios/` (S1 à S7) complètent ces couches.

### Modules

```text
BD_CeNN_LLM/
|
|   Interface
|-- main.py                          # Point d'entrée, menu et pages
|-- dashboard/
|   |-- simulation.py                # Commandes, état courant, bandeau, barre d'état
|   |-- session_manager.py           # Clés de session
|   |-- bootstrap.py                 # Topologies générées au premier démarrage
|   |
|   |-- tab_config.py                # Page Réseau
|   |-- network_description.py       #   Lecture d'une description en français
|   |-- tab_simulation.py            # Page Régimes et solveur
|   |-- tab_results.py               # Page Résultats
|   |-- tab_graph.py                 #   Vue d'ensemble
|   |-- tab_replay.py                #   Animation
|   |-- replay.py                    #   Reconstitution de l'optimisation
|   |-- tab_convergence.py           #   Convergence
|   |-- tab_comparison.py            #   Comparaison
|   |-- tab_llm_report.py            # Page Rapport LLM
|   |-- tab_export.py                # Page Export
|   |-- pdf_export.py                #   Rapport d'audit en PDF
|   |-- tab_experiments.py           # Page Campagnes E1 à E10
|   |-- campaign_manager.py          #   Exécution en arrière-plan
|   |-- experiment_wrappers.py       #   Appel et description de chaque expérience
|   |-- log_capture.py               #   Journal en direct
|   |
|   |-- theme.py                     # Feuille de style
|   |-- plot_theme.py                # Fond et quadrillage des graphiques
|   |-- components.py                # Composants communs
|   |-- chart_factory.py             # Courbes et histogrammes
|   |-- graph_renderer.py            # Graphe du réseau
|   |-- formatting.py                # Nombres au format français
|   |-- branding.py                  # Nom et logo du logiciel
|   |-- model_icon.py                # Symbole Claude ou Gemini près du nom du modèle
|   |-- toast.py                     # Notifications
|   |-- interactive_save.py          # Sauvegarde automatique des simulations
|   |-- assets/                      # Logo et page de l'animation
|
|   Orchestration
|-- experiment_runner.py             # Les quatre méthodes sur une topologie
|-- experiments.py                   # Campagnes E1 à E10
|
|   Rapport et contrôle
|-- llm_assistant.py                 # Gemini et Claude, prompt, audit sémantique
|-- verifier.py                      # Contrôle de chaque nombre cité
|
|   Validation et restitution
|-- validate_results.py              # Recalcul à partir des CSV bruts, tableaux PDF
|-- paired_tests.py                  # Tests appariés (Wilcoxon, correction de Holm)
|-- synthesis_tables.py              # Tableaux de synthèse du mémoire
|-- export_manager.py                # Exports CSV, JSON, ZIP
|-- visualize_scenarios.py           # Figures des scénarios
|
|   Calcul
|-- data_generator.py                # Positions et matrice W
|-- graph_model.py                   # Réseau, coûts et conflits, CCI-only et CCI+ACI
|-- bdcenn_solver.py                 # Solveur BD-CeNN multistart
|-- baselines.py                     # Random, Greedy, DSATUR
|-- metrics.py                       # Matrice M, coûts, compteurs de conflits
|
|   Éléments communs
|-- config.py                        # Paramètres et graines
|-- data_structures/                 # Topologie, résultat, simulation, audit
|-- scenarios/                       # Définition de S1 à S7
|-- tests/                           # Tests pytest
|-- requirements.txt                 # Dépendances
|-- CHANGELOG.md                     # Versions et expériences concernées
```

### Données et résultats

| Dossier | Contenu |
|---|---|
| `data/` | Topologies de référence, graines 1 à 30 de chaque scénario |
| `results/csv/` | Données brutes et synthèses des campagnes, par expérience et par régime |
| `results/figures/` | Figures des campagnes |
| `results/validation/` | Rapports de validation et tableaux PDF du mémoire |
| `results/llm_reports/` | Expérience E10, par modèle (`gemini/`, `claude/`) et par régime |
| `results/dashboard_runs/` | Simulations enregistrées avec le bouton « Enregistrer » |
| `outputs/interactive_runs/` | Sauvegarde automatique de chaque simulation interactive |

## Installation
### 1. Cloner le dépôt
```bash
git clone https://github.com/Nelson-Ngombo/Attribution_canaux-frequences_avec_BDCeNN_LLM.git
cd Attribution_canaux-frequences_avec_BDCeNN_LLM
```

For LLM features, create a .env file at the project root: GOOGLE_API_KEY=your_api_key_here
### 2.  Créer et activer un environnement virtuel
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
.\venv\Scripts\activate    # Windows
```

### 3.  Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4.  Exécution principale

```bash
streamlit run main.py
```
Le dashboard s'ouvre dans votre navigateur (http://localhost:8501).
Au premier demarrage, il genere automatiquement les 30 topologies par
scenario (fichier data/scenarios_data.json).

Aucune autre commande terminale n'est necessaire : tout se fait depuis
l'interface (generation, simulations, campagnes, exports, tests).

## Lancement d'une simulation interactive
### 1. Réseau
Choisissez un scénario S1 à S7, réglez N, K, A et θ à la main, ou décrivez le réseau en français :
le LLM en extrait les paramètres, que vous validez.

### 2. Régimes et solveur
Choisissez les régimes (CCI-only, CCI+ACI) et les réglages R et S du BD-CeNN. Cliquez ensuite sur
« Lancer la simulation » dans le bandeau : les quatre méthodes s'exécutent sur le même réseau.
Les fichiers sont enregistrés dans `outputs/interactive_runs/{cochannel|adjacent}/`.

### 3. Résultats
Quatre vues : vue d'ensemble (graphe, mesures, coûts, convergence), animation de l'optimisation,
convergence du BD-CeNN, comparaison des méthodes. Le cadre « Affichage » règle le fond, clair ou sombre, et le quadrillage.

### 4. Rapport LLM et 5. Export
Rapport rédigé par le modèle choisi dans la barre latérale, puis contrôlé valeur par valeur.
Export en CSV, JSON, PDF et ZIP.

## Lancement d'une campagne d'expériences
Ouvrez la page « Campagnes E1 à E10 » dans la barre latérale, cochez les expériences E1 à E10, puis lancez.
Le journal s'affiche en temps réel. Les résultats sont enregistrés dans `results/csv/E{n}/` et
`results/figures/E{n}/`, avec séparation stricte cochannel / adjacent.

## Author
Nelson N. – 2e ICE/EN

Encadreur principal : Prof. Kyandoghere Kyamakya

Co-encadreur: Ass. Ir. Bisuta, Ir.Gédeon Nkishi, Ir.Exaucé Maruba

Laboratoire d'attache:Bastion-Lab

## Licence : 
Ce projet est réalisé dans le cadre d'un travail de mémoire universitaire. Le code source est fourni à des fins de recherche et d'évaluation académique.
Toute réutilisation, modification ou citation de ce travail doit impérativement mentionner l'auteur et les superviseurs académiques cités ci-dessus.
Pour toute question ou collaboration, veuillez contacter l'auteur via le dépôt GitHub.