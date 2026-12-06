# Architecture

## Vue d'ensemble
```
                 ┌──────────────────────── Interface Streamlit (app.py) ────────────────────────┐
                 │  Assistant · Explorer · Évaluation · Organisation                            │
                 └───────────────┬───────────────────────────────────────────────┬──────────────┘
                                 ▼                                               ▼
        ┌──────────── Agent (agent/agent.py) ────────────┐          Évaluation (evaluation/)
        │ 0. level0.solve  → calcul, unités, cache        │          30 questions × 5 stratégies
        │ 1. llm.classify  → domaine, difficulté          │
        │    engine.recommend → modèle, réflexion, long.  │
        │    llm.adapt_prompt → prompt sobre              │
        │    llm.answer / llm.judge → réponse, contrôle   │
        │ 2. escalade si réponse insuffisante             │
        │    impact.net_balance → bilan net               │
        └───────────────┬─────────────────────────────────┘
                        ▼
        Cœur déterministe (core/) : data · engine · impact · report
                        ▼
        data/clean_dataset.parquet  (issu de master_environmental_dataset.csv)
```

## Couches
1. **Données** (`core/data.py`) : lecture robuste (séparateur, encodage), nettoyage (pourcentages, dates mois/jour,
   noms de colonnes corrompus, colonnes vides), choix du benchmark par domaine.
2. **Décision** (`core/engine.py`) : pour une requête (domaine, longueur, priorité, seuil, hébergeurs autorisés) :
   - qualité relative = score du benchmark / meilleur score ;
   - impact = combinaison normalisée énergie / CO₂ / eau (poids de l'eau réglable) ;
   - score = `(1−p)·qualité − p·impact`, sous la contrainte qualité ≥ seuil ;
   - sorties : choix, 4 alternatives, référence, entonnoir, taux de change, confiance, variantes, longueurs.
3. **Impact** (`core/impact.py`) : formules, bilan net (avec le coût du routeur), probabilité P(A < B),
   simulation d'un autre hébergeur.
4. **Agent** (`agent/`) : cascade 0 → 1 → 2 et trace de chaque outil appelé. Le LLM (Gemini) ne sert qu'au
   langage ; un repli hors ligne garantit que la démo fonctionne sans réseau.
5. **Présentation** (`app.py`, `core/report.py`).

## Choix techniques
| Choix | Raison |
|---|---|
| Agent avec outils déterministes plutôt que RAG | Les données sont tabulaires : un RAG chercherait du texte et pourrait inventer des chiffres |
| Enchaînement fixe plutôt qu'agent autonome | Prévisible et fiable en démonstration |
| Gemini (gratuit) + repli hors ligne | Pas de dépendance critique au réseau |
| Streamlit | Interface complète en peu de code |
| Package `src/` + pytest + CI | Code testable, installable et vérifié à chaque push |

## Limites connues
Voir la section « Limites » du README.
