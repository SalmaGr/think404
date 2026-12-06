# 🌱 Think 404 – Zéro réflexion inutile

*404 = introuvable : chez nous, c'est la réflexion inutile qui est introuvable.* Chaque question reçoit juste assez d'IA : pas de LLM quand un calcul suffit, une réflexion minimale pour les questions simples, et un modèle puissant seulement quand c'est nécessaire.

[![CI](https://github.com/SalmaGr/think404/actions/workflows/ci.yml/badge.svg)](https://github.com/SalmaGr/think404/actions/workflows/ci.yml)

**MindShift 3.0 · GDSC ENET'Com · Hackathon IA & durabilité**

Think 404 est un **agent IA** qui obtient, pour chaque question, une réponse de qualité suffisante au plus faible coût
environnemental (énergie, CO₂, eau). Il s'appuie sur `master_environmental_dataset.csv` (82 modèles, 402 instantanés).

## Le problème
Les utilisateurs envoient presque toutes leurs requêtes au modèle le plus puissant, avec des réponses longues,
y compris pour des tâches simples. Or, à qualité proche, l'empreinte d'une requête varie fortement d'un modèle,
d'un niveau de réflexion et d'une longueur de réponse à l'autre.

## La solution : une cascade verte pilotée par un agent
| Étape | Ce que fait Think 404 |
|---|---|
| 🧾 Devis | Affiche l'empreinte estimée **avant** l'envoi (modèle par défaut vs choix Think 404) |
| 🟢 Niveau 0 | Résout sans LLM quand c'est possible : calcul, conversion d'unités, cache FAQ |
| 🟡 Niveau 1 | Choisit le modèle, le **niveau de réflexion** et la **longueur** offrant le meilleur compromis, puis adapte le prompt |
| ✅ Vérification | Auto-évaluation de la réponse |
| 🟠 Niveau 2 | Passe à un modèle supérieur **seulement** si la réponse est insuffisante |
| 🔍 Pourquoi ? | Étapes de décision, formules avec les vrais chiffres, confiance (%), taux de change qualité↔CO₂, stabilité |

**Principe clé : le LLM comprend et explique, le code calcule et décide.** Aucun chiffre n'est produit par le LLM.

### Ce qui distingue Think 404
- Trois leviers combinés : **modèle, niveau de réflexion, longueur** (+ niveau 0 sans LLM).
- Objectif **environnemental** (énergie, CO₂ **et eau**) sur des modèles commerciaux réels.
- **Bilan net** : le coût du routeur lui-même est déduit des économies.
- **Incertitude** exploitée (colonnes `Std`) : probabilité que le choix soit vraiment plus sobre.
- **Gouvernance** : hébergeurs autorisés, mode stress hydrique, projections, comparateur cloud/local, rapport ESG PDF.

État de l'art : FrugalGPT (Chen et al., 2023) a montré qu'adaptation de prompt, cache et cascade réduisent fortement
le **coût financier** des LLM. Think 404 applique ces principes à l'**empreinte environnementale**, avec des données
réelles et des décisions explicables.

## Structure du projet
```
Think 404/
├── AGENTS.md                 ← la carte du projet (à lire en premier)
├── README.md
├── docs/
│   ├── architecture.md       ← composants, flux, choix techniques
│   ├── dataset.md            ← colonnes, nettoyage, formules vérifiées
│   └── development.md        ← installation, tests, flux Git, déploiement
├── src/think404/
│   ├── core/                 ← données, moteur de décision, impact, rapport
│   ├── agent/                ← cascade 0/1/2, niveau 0, appels LLM
│   ├── evaluation/           ← 30 questions, comparaison aux baselines
│   ├── app.py                ← interface Streamlit
│   └── demo.py               ← données fictives pour les tests
├── tests/                    ← 30 tests pytest (hors ligne)
├── scripts/                  ← prepare_data.py, make_demo_data.py
├── notebooks/                ← exploration du dataset
├── data/                     ← clean_dataset.parquet, faq_cache.json
├── .github/workflows/ci.yml  ← lint + tests à chaque push
└── streamlit_app.py · pyproject.toml · Makefile · LICENSE · DATA_DISCLOSURE.md
```

## Données
- **`data/clean_dataset.parquet`** : le dataset officiel `master_environmental_dataset.csv` (59 921 lignes, 82 modèles,
  402 instantanés), nettoyé par `scripts/prepare_data.py`. C'est le fichier que l'application utilise.
- **Le CSV original** (75 Mo, au-delà de la limite de GitHub pour un fichier du dépôt) est publié dans la page
  [Releases](https://github.com/SalmaGr/think404/releases) sous le nom `master_environmental_dataset.zip`.
  Pour régénérer le fichier nettoyé : décompresser le CSV dans `data/`, puis `python scripts/prepare_data.py`.

## Démarrage rapide
```bash
pip install -e ".[dev]"
cp /chemin/master_environmental_dataset.csv data/ && python scripts/prepare_data.py
export GEMINI_API_KEY="votre_clé"      # optionnel : sans clé, mode hors ligne
streamlit run streamlit_app.py
```

## Tests et évaluation
```bash
pytest          # 30 tests, ~5 s, sans dataset ni réseau
make eval       # évaluation sur 30 questions -> reports/results_summary.csv
```
L'évaluation compare A « toujours le meilleur modèle », B « toujours le moins cher », C « au hasard »,
Think 404 « modèle seul » et Think 404 complet. Détails : [docs/development.md](docs/development.md).

## Méthode
- **Qualité** : benchmark du domaine (LiveCodeBench, AIME, GPQA, IFBench, AA-LCR…), rapporté au meilleur modèle.
- **Impact** : scénario *Combined* du dataset ; formules vérifiées (CO₂ = E × CIF ; eau = E × (WUE_site/PUE + WUE_source)).
- **Score** : `(1−p)·qualité − p·impact`, sous contrainte qualité ≥ seuil, `p` = priorité utilisateur.
- **Confiance** : P(choix < référence) avec deux lois normales (moyenne, écart-type du dataset).

Voir [docs/architecture.md](docs/architecture.md) et [docs/dataset.md](docs/dataset.md).

## Limites
- Les impacts sont des **estimations modélisées** du dataset, pas des mesures.
- Un bon score de benchmark ne garantit pas une bonne réponse à une question précise : d'où l'auto-évaluation et l'escalade.
- En démonstration, la réponse est générée par un modèle Gemini de gamme équivalente ; l'impact affiché est celui du modèle recommandé.
- Le simulateur cloud/local repose sur des hypothèses réglables (PUE, CIF, puissance au repos).

## Données externes
Voir [DATA_DISCLOSURE.md](DATA_DISCLOSURE.md).

## Licence
MIT
