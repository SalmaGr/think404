# Guide de développement

## Installation
```bash
git clone https://github.com/SalmaGr/think404.git && cd think404
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                    # puis renseigner GEMINI_API_KEY (optionnel)
```

## Données
```bash
# Vrai dataset (pour les résultats) :
cp /chemin/master_environmental_dataset.csv data/
python scripts/prepare_data.py                          # -> data/clean_dataset.parquet
# Données fictives (pour développer sans le dataset) :
python scripts/make_demo_data.py                        # -> data/demo_dataset.csv
```
Ordre de chargement : `clean_dataset.parquet` → `master_environmental_dataset.csv` → `demo_dataset.csv`.
Un autre dossier peut être indiqué avec `THINK404_DATA_DIR`.

## Lancer
```bash
streamlit run streamlit_app.py           # ou : make run
python -m think404.evaluation.run_eval   # ou : make eval  -> reports/results_summary.csv
```

## Tester
```bash
pytest                                   # toute la suite (≈ 5 s)
pytest tests/test_engine.py -v           # un fichier, en détail
pytest -k level0                         # par mot-clé
pytest --cov=think404 --cov-report=term-missing   # couverture
ruff check src tests                     # style
```
Les tests génèrent eux-mêmes un jeu de données fictif dans un dossier temporaire et désactivent la clé Gemini :
ils ne dépendent ni du vrai CSV ni du réseau.

| Fichier | Ce qui est vérifié |
|---|---|
| `test_data.py` | Nettoyage : %, dates mois/jour, noms corrompus, colonnes vides, variantes |
| `test_impact.py` | Formules CO₂/eau, probabilité, bilan net, simulation d'hébergeur |
| `test_engine.py` | Seuil de qualité, priorité éco, effet de la longueur, Pareto, hébergeurs autorisés |
| `test_level0.py` | Calculs, conversions, cache, et refus des questions qui exigent un LLM |
| `test_agent.py` | Chemins niveau 0 et niveau 1, ordre des outils, option « forcer un LLM » |
| `test_evaluation.py` | Think 404 émet moins de CO₂ que « toujours le meilleur » avec une perte de qualité limitée |
| `test_app.py` | L'interface démarre et répond sans erreur |

## Test manuel (avant la démo)
1. `streamlit run streamlit_app.py`, vérifier qu'aucun bandeau « données de DÉMO » ne s'affiche.
2. Assistant : `15% de 240` → niveau 0 ; `Écris une fonction Python qui trie une liste` → niveau 1 + devis.
3. Ouvrir « Pourquoi ce choix ? » et cliquer sur « Vérifier la stabilité ».
4. Explorer : changer de domaine, vérifier la frontière de Pareto.
5. Organisation : générer le rapport PDF.
6. Couper le Wi-Fi et refaire l'étape 2 : l'application doit rester fonctionnelle (mode hors ligne).

## Flux Git
- Branche par fonctionnalité : `feat/devis`, `fix/encodage`… ; PR vers `main`.
- La CI (`.github/workflows/ci.yml`) lance ruff et pytest sur Python 3.10 et 3.12 à chaque push et PR.
- Ne jamais committer `.env`, le CSV brut ni `reports/`.

## Déploiement (Streamlit Community Cloud)
Point d'entrée : `streamlit_app.py` ; dépendances : `requirements.txt` ; secret : `GEMINI_API_KEY`.
