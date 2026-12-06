"""Évaluation de Think 404 face à 3 stratégies de référence, sur 30 questions.

Pour chaque question (domaine et difficulté annotés), on compare l'impact (énergie, CO2, eau,
d'après le dataset) et la qualité (score du benchmark du domaine, rapporté au meilleur modèle) de :
  - Baseline A « toujours le meilleur modèle » (longueur Medium)
  - Baseline B « toujours le moins cher » (le plus sobre, sans contrôle de qualité, Medium)
  - Baseline C « modèle au hasard » (espérance sur tous les modèles, Medium)
  - Think 404 « modèle seul » (routeur, même longueur Medium) -> effet du choix du modèle
  - Think 404 complet (niveau 0 + routeur + longueur adaptée + surcoût du routeur)
Usage : python -m think404.evaluation.run_eval
"""
from __future__ import annotations

import json
import os

import pandas as pd

from think404.agent import level0
from think404.agent.llm import suggest_length
from think404.core.data import C, E, W, load
from think404.core.engine import Request, recommend
from think404.core.impact import router_overhead

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTER_CALLS = 2  # classification + reformulation (approximation conservatrice)


def evaluate(df: pd.DataFrame, priority: float = 0.5, quality_floor: float = 0.85,
             speed_weight: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    with open(os.path.join(HERE, "questions.json"), encoding="utf-8") as f:
        qs = json.load(f)
    ovh = router_overhead(df, ROUTER_CALLS)
    rows = []
    for it in qs:
        base_req = Request(domain=it["domain"], length="Medium", priority=priority, quality_floor=quality_floor,
                           speed_weight=speed_weight)
        rec = recommend(df, base_req)
        d = rec.candidates

        def add(strategy, e, c, w, q, level=None, lat=None):
            rows.append({"question": it["q"], "domaine": it["domain"], "stratégie": strategy,
                         "energie_wh": e, "co2_g": c, "eau_ml": w, "qualite": q, "latence_s": lat, "niveau": level})

        best, cheap = rec.baseline, d.loc[d[C].idxmin()]
        add("A · Toujours le meilleur", best[E], best[C], best[W], best["quality"], lat=best["latency_s"])
        add("B · Toujours le moins cher", cheap[E], cheap[C], cheap[W], cheap["quality"], lat=cheap["latency_s"])
        add("C · Au hasard", d[E].mean(), d[C].mean(), d[W].mean(), d["quality"].mean(), lat=d["latency_s"].mean())
        ch = rec.chosen
        add("Think 404 · modèle seul", ch[E], ch[C], ch[W], ch["quality"], lat=ch["latency_s"])

        if level0.solve(it["q"]):
            add("Think 404 · complet", 0.0, 0.0, 0.0, 1.0, level=0, lat=0.0)
            continue
        length = suggest_length(it["difficulty"], it["domain"])
        rec2 = recommend(df, Request(domain=it["domain"], length=length, priority=priority,
                                     quality_floor=quality_floor, speed_weight=speed_weight))
        u = rec2.chosen
        add("Think 404 · complet", u[E] + ovh["energy_wh"], u[C] + ovh["carbon_g"], u[W] + ovh["water_ml"],
            u["quality"], level=1, lat=u["latency_s"])

    detail = pd.DataFrame(rows)
    summary = detail.groupby("stratégie", sort=False).agg(
        energie_wh=("energie_wh", "sum"), co2_g=("co2_g", "sum"), eau_ml=("eau_ml", "sum"),
        qualite_moy=("qualite", "mean"), latence_moy_s=("latence_s", "mean"))
    ref = summary.loc["A · Toujours le meilleur"]
    for k in ("energie_wh", "co2_g", "eau_ml"):
        summary[f"{k}_vs_A_%"] = 100 * (summary[k] - ref[k]) / ref[k]
    summary["qualite_vs_A_pts"] = 100 * (summary["qualite_moy"] - ref["qualite_moy"])
    summary["latence_vs_A_%"] = 100 * (summary["latence_moy_s"] - ref["latence_moy_s"]) / ref["latence_moy_s"]
    n0 = int((detail.query("stratégie == 'Think 404 · complet'")["niveau"] == 0).sum())
    summary.attrs["niveau0"] = f"{n0}/{len(qs)} questions résolues sans LLM"
    return summary, detail


if __name__ == "__main__":
    s, d = evaluate(load())
    pd.set_option("display.width", 200)
    print(s.round(2))
    print(s.attrs["niveau0"])
    from think404.core.data import ROOT
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    s.round(3).to_csv(out / "results_summary.csv")
    d.round(4).to_csv(out / "results_detail.csv", index=False)
    print("Résultats ->", out)
