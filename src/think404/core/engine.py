"""Moteur de décision Think 404 : routage multi-objectif sur le dataset."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import C_SD, LENGTHS, TPS, TTFT, C, E, W, bench_for, snapshot
from .impact import prob_lower, row_impact


@dataclass
class Request:
    domain: str = "Général"
    length: str = "Medium"
    priority: float = 0.5          # 0 = qualité max, 1 = sobriété max
    speed_weight: float = 0.2      # importance de la rapidité (0 = ignorée, 1 = seul critère)
    max_latency: float | None = None  # contrainte : délai de réponse maximal (s), None = aucune
    quality_floor: float = 0.85    # part minimale du meilleur score du domaine
    water_weight: float = 1 / 3    # poids de l'eau dans l'impact (mode stress hydrique)
    allowed_hosts: list | None = None
    date: object = None


@dataclass
class Recommendation:
    request: Request
    bench: str
    candidates: pd.DataFrame
    chosen: pd.Series
    alternatives: dict
    baseline: pd.Series
    funnel: dict
    exchange_rate: dict
    confidence: dict
    reasoning_variants: pd.DataFrame
    length_options: pd.DataFrame
    notes: list = field(default_factory=list)


def _norm(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0


def candidates(df: pd.DataFrame, req: Request, bench: str) -> pd.DataFrame:
    snap = snapshot(df, req.date)
    d = snap[snap["length"] == req.length].dropna(subset=[bench, E, C, W]).copy()
    if req.allowed_hosts:
        d = d[d["Host"].isin(req.allowed_hosts)]
    d = d.sort_values(bench, ascending=False).drop_duplicates("Model")
    if d.empty:
        return d
    d["quality"] = d[bench] / d[bench].max()
    ww = req.water_weight
    d["impact"] = ((1 - ww) / 2) * _norm(d[E]) + ((1 - ww) / 2) * _norm(d[C]) + ww * _norm(d[W])
    d["latency_s"] = d[TTFT].fillna(0) + d["Query Length"] / d[TPS].replace(0, np.nan)
    d["latency_s"] = d["latency_s"].fillna(d["latency_s"].max())
    w = weights(req)
    # Compromis à trois critères : qualité (+), consommation (−), délai de réponse (−, échelle log)
    d["slowness"] = _norm(np.log1p(d["latency_s"]))
    d["score"] = w["qualité"] * _norm(d["quality"]) - w["sobriété"] * d["impact"] - w["rapidité"] * d["slowness"]
    d["feasible"] = d["quality"] >= req.quality_floor
    if req.max_latency:
        d["feasible"] &= d["latency_s"] <= req.max_latency
    return d


def weights(req: Request) -> dict:
    """Poids du compromis (somme = 1) à partir de la priorité qualité↔sobriété et de l'importance de la rapidité."""
    s = min(max(req.speed_weight, 0.0), 1.0)
    p = min(max(req.priority, 0.0), 1.0)
    return {"qualité": (1 - p) * (1 - s), "sobriété": p * (1 - s), "rapidité": s}


def pareto(d: pd.DataFrame, q="quality", cost=C) -> pd.DataFrame:
    d = d.sort_values(cost)
    keep, best = [], -np.inf
    for i, r in d.iterrows():
        if r[q] > best:
            keep.append(i)
            best = r[q]
    return d.loc[keep]


def recommend(df: pd.DataFrame, req: Request) -> Recommendation:
    bench = bench_for(df, req.domain)
    d = candidates(df, req, bench)
    notes = []
    if d.empty:
        raise ValueError("Aucun modèle ne dispose des données nécessaires pour ce domaine.")
    feas = d[d["feasible"]]
    if len(feas) == 0 and req.max_latency:
        q_ok = d[d["quality"] >= req.quality_floor]
        if len(q_ok):
            fastest = q_ok.loc[q_ok["latency_s"].idxmin()]
            notes.append(f"Aucun modèle au-dessus du seuil de qualité ne répond en {req.max_latency:g} s : délai "
                         f"maximal ignoré (le plus rapide : {fastest['Model']}, {fastest['latency_s']:.1f} s).")
            feas = q_ok
    if len(feas) == 0:
        notes.append("Aucun modèle n'atteint le seuil de qualité : seuil ignoré.")
        feas = d
    chosen = feas.loc[feas["score"].idxmax()]
    alternatives = {
        "⚖️ Meilleur compromis": chosen,
        "🌱 Le plus sobre": feas.loc[feas[C].idxmin()],
        "⚡ Le plus rapide": feas.loc[feas["latency_s"].idxmin()],
        "🏆 Meilleure qualité": d.loc[d["quality"].idxmax()],
    }
    baseline = d.loc[d["quality"].idxmax()]

    # Taux de change qualité <-> CO2 (entre le choix et la meilleure qualité)
    dq = (baseline["quality"] - chosen["quality"]) * 100
    dc = baseline[C] - chosen[C]
    exchange = {"delta_quality_pts": dq, "delta_carbon_g": dc,
                "g_per_point": dc / dq if dq > 0 else None,
                "ratio": baseline[C] / chosen[C] if chosen[C] else None}

    # Confiance : probabilité que le choix soit plus sobre que la baseline et que le 2e meilleur
    second = feas.drop(chosen.name).sort_values("score", ascending=False).head(1)
    conf = {"vs_baseline": prob_lower(chosen[C], chosen.get(C_SD, 0), baseline[C], baseline.get(C_SD, 0))}
    if len(second):
        s = second.iloc[0]
        conf["vs_second"] = prob_lower(chosen[C], chosen.get(C_SD, 0), s[C], s.get(C_SD, 0))
        conf["second_model"] = s["Model"]

    # Levier « niveau de réflexion » : variantes du même modèle de base
    variants = d[d["base_model"] == chosen["base_model"]][
        ["Model", "variant", bench, E, C, W, TTFT]].sort_values(C)

    # Levier « longueur » : même modèle, autres longueurs
    snap = snapshot(df, req.date)
    lens = snap[snap["Model"] == chosen["Model"]][["length", "Query Length", E, C, W]]
    lens = lens.set_index("length").reindex([x for x in LENGTHS if x in set(lens["length"])]).reset_index()

    funnel = {"modèles_au_total": int(snapshot(df, req.date)["Model"].nunique()),
              "avec_score_domaine": int(len(d)), "au_dessus_du_seuil": int(d["feasible"].sum()),
              "poids": weights(req)}
    return Recommendation(req, bench, d, chosen, alternatives, baseline, funnel, exchange, conf,
                          variants, lens, notes)


def stability(df: pd.DataFrame, req: Request, model: str, last_n: int = 30) -> float:
    """Part des `last_n` derniers instantanés où `model` reste le meilleur compromis."""
    dates = sorted(df["SnapshotDate"].unique())[-last_n:]
    wins = 0
    for dt in dates:
        r = Request(**{**req.__dict__, "date": dt})
        try:
            wins += recommend(df, r).chosen["Model"] == model
        except ValueError:
            pass
    return wins / len(dates) if dates else 0.0


def impact_of(row: pd.Series) -> dict:
    return row_impact(row)
