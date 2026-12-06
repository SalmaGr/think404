"""Calculs d'impact : devis, bilan net, confiance, équivalences, simulation d'hébergeur."""
from __future__ import annotations

import math

import pandas as pd

from .data import C_SD, E_SD, W_SD, C, E, W, snapshot

OLYMPIC_POOL_L = 2_500_000  # hypothèse : bassin olympique nominal de 2 500 m³


def row_impact(r: pd.Series) -> dict:
    return {
        "energy_wh": float(r[E]), "energy_sd": float(r.get(E_SD, 0) or 0),
        "carbon_g": float(r[C]), "carbon_sd": float(r.get(C_SD, 0) or 0),
        "water_ml": float(r[W]), "water_sd": float(r.get(W_SD, 0) or 0),
    }


def prob_lower(mu_a, sd_a, mu_b, sd_b) -> float:
    """P(A < B) en supposant deux lois normales indépendantes."""
    s = math.hypot(sd_a or 0.0, sd_b or 0.0)
    if s == 0:
        return 1.0 if mu_a < mu_b else 0.0
    return 0.5 * (1 + math.erf((mu_b - mu_a) / (s * math.sqrt(2))))


def router_overhead(df: pd.DataFrame, n_calls: int) -> dict:
    """Coût estimé des appels du routeur (classification, reformulation, évaluation) :
    on prend, dans le dataset, le modèle le plus sobre en requête Short comme approximation."""
    last = snapshot(df)
    short = last[last["length"] == "Short"]
    r = short.loc[short[E].idxmin()]
    imp = row_impact(r)
    return {k: v * n_calls for k, v in imp.items() if not k.endswith("_sd")} | {
        "proxy_model": r["Model"], "n_calls": n_calls}


def net_balance(baseline: dict, chosen: dict, overhead: dict) -> dict:
    out = {}
    for k in ("energy_wh", "carbon_g", "water_ml"):
        used = chosen[k] + overhead.get(k, 0.0)
        out[k] = {"baseline": baseline[k], "think404": used, "saved": baseline[k] - used,
                  "saved_pct": 100 * (baseline[k] - used) / baseline[k] if baseline[k] else 0.0}
    return out


def host_params(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["PUE", "CIF", "WUE (Site)", "WUE (Source)"] if c in df]
    return snapshot(df).groupby("Host")[cols].first()


def what_if_host(energy_wh: float, pue_from: float, pue_to: float, cif: float,
                 wue_site: float, wue_src: float) -> dict:
    """Recalcule l'empreinte d'une requête avec les paramètres d'un autre hébergeur.
    Formules vérifiées sur le dataset : carbone = E×CIF ; eau site = E×WUE_site/PUE ; eau source = E×WUE_src.
    L'énergie IT est conservée : E_new = E × PUE_to / PUE_from."""
    e = energy_wh * pue_to / pue_from
    return {"energy_wh": e, "carbon_g": e * cif, "water_ml": e * wue_site / pue_to + e * wue_src}


def equivalences(carbon_g: float, water_ml: float, energy_wh: float) -> dict:
    return {
        "Énergie (kWh)": energy_wh / 1000,
        "CO2 (kg)": carbon_g / 1000,
        "Eau (m³)": water_ml / 1e6,
        "Piscines olympiques": water_ml / 1000 / OLYMPIC_POOL_L,
    }
