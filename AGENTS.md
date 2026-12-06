# AGENTS.md — la carte du projet

Ce fichier est le point d'entrée pour toute personne **ou agent IA** (Claude Code, Copilot, Cursor…) qui travaille
sur Think 404. Lisez-le avant de modifier le code.

## En une phrase
Think 404 est un agent qui obtient pour chaque question une réponse de qualité suffisante au plus faible coût
environnemental, en s'appuyant sur `master_environmental_dataset.csv`.

## Règle d'or
**Le LLM comprend et explique ; le code calcule et décide.** Aucun chiffre d'impact (énergie, CO₂, eau) ni de
qualité ne doit être produit par un LLM : ils viennent toujours du dataset, via `src/think404/core/`.

## Où trouver quoi
| Besoin | Fichier |
|---|---|
| Charger / nettoyer les données, domaine → benchmark | `src/think404/core/data.py` |
| Choisir le modèle (score, alternatives, Pareto, confiance) | `src/think404/core/engine.py` |
| Formules d'impact, bilan net, simulation d'hébergeur | `src/think404/core/impact.py` |
| Rapport ESG PDF | `src/think404/core/report.py` |
| Cascade de l'agent (niveaux 0/1/2) | `src/think404/agent/agent.py` |
| Réponses sans LLM (calcul, unités, cache) | `src/think404/agent/level0.py` |
| Appels Gemini et repli hors ligne | `src/think404/agent/llm.py` |
| Cache des réponses déjà calculées, journal des requêtes | `src/think404/agent/memory.py` (`data/answer_cache.json`, `data/logs/requests.jsonl`) |
| Évaluation vs baselines | `src/think404/evaluation/run_eval.py`, `questions.json` |
| Interface | `src/think404/app.py` (lancé par `streamlit_app.py`) |
| Données fictives de test | `src/think404/demo.py` |
| Tests | `tests/` |

Documentation détaillée : [`docs/architecture.md`](docs/architecture.md), [`docs/dataset.md`](docs/dataset.md),
[`docs/development.md`](docs/development.md).

## Commandes
```bash
make install   # pip install -e ".[dev]"
make test      # pytest (hors ligne, données fictives générées automatiquement)
make lint      # ruff
make run       # streamlit run streamlit_app.py
make eval      # évaluation -> reports/
```

## Conventions
- Python ≥ 3.10, style vérifié par `ruff` (ligne ≤ 120).
- Les noms de colonnes du dataset sont des constantes dans `core/data.py` (`E`, `C`, `W`, `TTFT`…) : ne pas les retaper.
- Toute nouvelle fonction de `core/` ou `agent/` est accompagnée d'un test dans `tests/`.
- Les tests ne doivent jamais appeler d'API externe (la fixture supprime `GEMINI_API_KEY`).
- Toute donnée externe ajoutée est déclarée dans `DATA_DISCLOSURE.md`.

## À ne pas faire
- Committer `data/master_environmental_dataset.csv` (> 100 Mo) : committer `data/clean_dataset.parquet`.
- Committer une clé API (`.env` est ignoré par git).
- Présenter des résultats calculés sur les données de démo.
