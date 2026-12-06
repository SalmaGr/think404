# Données

> Ce projet n'utilise pas de base de données : la source unique est le fichier
> `master_environmental_dataset.csv` fourni par MindShift 3.0. Ce document remplace le `database.md` habituel.

## Le fichier
- 59 926 lignes × 109 colonnes ; une ligne = **instantané (date) × modèle × catégorie de longueur**.
- Période : 10/09/2025 → 18/11/2026 (402 instantanés) ; 82 modèles, 8 fournisseurs.
- `Query Length` = nombre de tokens **générés** (300, 1 000, 1 500, 2 000), pas la taille du prompt.

## Colonnes utilisées
| Rôle | Colonnes |
|---|---|
| Identification | `SnapshotDate`, `Model`, `Company`, `Size`, `Hardware`, `Host`, `length`, `Query Length` |
| Qualité | `Artificial Analysis Intelligence Index`, `LiveCodeBench`, `SciCode`, `HumanEval`, `AIME 2025`, `Math 500`, `GPQA Diamond`, `MMLU-Pro`, `IFBench`, `AA-LCR`, `AA-OmniscienceAccuracy`, `tau2-Bench`, `Terminal-Bench Hard` |
| Performance | `First AnswerToken (s)`, `MedianTokens/s` |
| Infrastructure | `PUE`, `CIF`, `WUE (Site)`, `WUE (Source)` |
| Impact | `Mean/Std Combined Energy (Wh)`, `Mean/Std Combined Carbon (gCO2e)`, `Mean/Std Combined Water (Site & Source, mL)` |

## Nettoyage (`core/data.py → clean`)
1. Détection du séparateur et de l'encodage.
2. Correction des noms de colonnes mal encodés (`â€“` → `–`, `ðœÂ²-Bench` → `tau2-Bench`).
3. Conversion des pourcentages en texte (`"76%"` → `0.76`) et des nombres stockés en texte.
4. Dates au format **mois/jour/année**.
5. Suppression des colonnes vides (ex. `Chatbot Arena`) et des doublons.
6. Ajout de `base_model` et `variant` : `GPT-5 (high)` → `GPT-5`, `high`.

Pour produire le fichier léger utilisé par l'application et versionné sur GitHub :
```bash
python scripts/prepare_data.py data/master_environmental_dataset.csv   # -> data/clean_dataset.parquet
```

## Formules vérifiées
Vérifiées dans `notebooks/Think404_EDA.ipynb` et par `tests/test_impact.py` :
- CO₂ = Énergie × CIF
- Eau sur site = Énergie × WUE(site) / PUE
- Eau à la source = Énergie × WUE(source)
- Combined = (Max + Min) / 2

## Domaine → benchmark
Défini dans `DOMAIN_BENCH` (`core/data.py`). Le premier benchmark renseigné pour au moins 3 modèles du dernier
instantané est retenu ; à défaut, l'Intelligence Index.

## Données externes
Voir [`../DATA_DISCLOSURE.md`](../DATA_DISCLOSURE.md).
