# Déclaration d'usage des données

## Données fournies
- `master_environmental_dataset.csv` (MindShift 3.0) : **seule source** des impacts (énergie, CO₂, eau),
  des scores de qualité (benchmarks) et des performances (latence, débit).
- `data/clean_dataset.parquet` : version **nettoyée** de ce même fichier (valeurs « -- » → vide,
  conversion des nombres), produite par `scripts/prepare_data.py`. Aucune donnée ajoutée.

## Données et hypothèses externes
| Élément | Valeur par défaut | Source / statut |
|---|---|---|
| Volume d'une piscine olympique | 2 500 m³ | Dimensions réglementaires d'un bassin olympique (50 × 25 × 2 m) |
| Datacenter local (page Organisation) | PUE 1,6 · CIF 0,50 kgCO₂/kWh · WUE site 0,5 L/kWh · WUE source 3,142 L/kWh · 1,5 kW au repos | **Hypothèses réglables** dans l'interface, à remplacer par des valeurs sourcées (ex. mix électrique tunisien) |
| Questions d'évaluation (`src/think404/evaluation/questions.json`) | 30 questions | Rédigées par l'équipe |
| Cache FAQ (`data/faq_cache.json`) | 3 exemples | Rédigés par l'équipe |

## Services externes
- API Google Gemini (optionnelle ; modèles `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.8-flash`) :
  classification des questions, reformulation, réponse de démonstration, auto-évaluation.
  **Aucun chiffre d'impact, de qualité ou de performance n'est produit par le LLM** : tous viennent du dataset.
- Sans clé API, l'application fonctionne en mode hors ligne (classifieur à règles).

## Chiffres de contexte (présentation uniquement)
- Les chiffres d'introduction sur l'empreinte des LLM (consommation des datacenters, entraînement, eau)
  proviennent de sources publiques citées sur les diapositives. Ils ne sont **pas utilisés** dans les calculs.

## Données de démonstration
- `scripts/make_demo_data.py` génère des données **fictives** au format du dataset, uniquement pour les tests
  automatiques. Elles ne sont **jamais** utilisées pour les résultats présentés.
