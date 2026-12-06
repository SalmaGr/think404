# Déclaration d'usage des données

## Données fournies
- `master_environmental_dataset.csv` (MindShift 3.0) : seule source des impacts (énergie, CO₂, eau), des scores de
  qualité (benchmarks) et des performances (latence, débit).

## Données et hypothèses externes
| Élément | Valeur par défaut | Source / statut |
|---|---|---|
| Volume d'une piscine olympique | 2 500 m³ | Dimensions réglementaires d'un bassin olympique (50 × 25 × 2 m) |
| Paramètres du datacenter local (PUE, CIF, WUE, puissance au repos) | PUE 1,6 · CIF 0,50 · WUE 0,5 / 3,142 · 1,5 kW | **Hypothèses réglables**, à remplacer par des valeurs sourcées (ex. mix électrique tunisien) |
| Questions d'évaluation (`eval/questions.json`) | 30 questions | Rédigées par l'équipe |
| Cache FAQ (`data/faq_cache.json`) | 3 exemples | Rédigés par l'équipe, à adapter |

## Services externes
- API Google Gemini (optionnelle) : classification des questions, reformulation, réponse de démonstration,
  auto-évaluation. Aucun chiffre d'impact n'est produit par le LLM.

## Données de démonstration
- `scripts/make_demo_data.py` génère des données **fictives** au format du dataset, uniquement pour les tests.
  Elles ne sont jamais utilisées pour les résultats présentés.
