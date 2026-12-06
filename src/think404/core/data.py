"""Chargement et nettoyage de master_environmental_dataset.csv."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]  # racine du dépôt (src/think404/core/data.py)


def data_dir() -> Path:
    """Dossier des données : variable THINK404_DATA_DIR, sinon <racine>/data."""
    return Path(os.getenv("THINK404_DATA_DIR", ROOT / "data"))

ID_COLS = ["SnapshotDate", "Model", "API ID", "Company", "Size", "Hardware",
           "Host", "ContextWindow", "length"]
LENGTHS = ["Short", "Medium", "Long", "Extra Long"]

# Colonnes clés
E = "Mean Combined Energy (Wh)"
E_SD = "Std Combined Energy (Wh)"
C = "Mean Combined Carbon (gCO2e)"
C_SD = "Std Combined Carbon (gCO2e)"
W = "Mean Combined Water (Site & Source, mL)"
W_SD = "Std Combined Water (Site & Source, mL)"
W_SITE = "Mean Combined Water (Site, mL)"
W_SRC = "Mean Combined Water (Source, mL)"
TTFT = "First AnswerToken (s)"
TPS = "MedianTokens/s"
QI = "Artificial Analysis Intelligence Index"


def _fix_name(s: str) -> str:
    s = str(s).strip()
    if any(ch in s for ch in "âÃð"):
        try:
            s = s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            s = s.replace("â€“", "–")
    if "Bench Telecom" in s:
        s = "tau2-Bench Telecom (Agentic Tool Use)"
    return re.sub(r"\s+", " ", s)


def _read_csv(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=enc) as f:
                head = f.readline()
            sep = max(["\t", ",", ";"], key=head.count)
            return pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Encodage non reconnu : {path}")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [_fix_name(c) for c in df.columns]
    for c in df.columns:
        if c in ID_COLS or pd.api.types.is_numeric_dtype(df[c]):
            continue
        # Valeurs manquantes écrites "--", "—", "N/A"… ; signe moins Unicode "−" → "-"
        s = df[c].astype(str).str.strip().replace(
            {"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan, "--": np.nan, "—": np.nan,
             "–": np.nan, "N/A": np.nan, "n/a": np.nan, "<NA>": np.nan})
        s = s.str.replace("−", "-", regex=False)
        is_pct = s.str.endswith("%", na=False)
        num = pd.to_numeric(s.str.replace("%", "", regex=False).str.replace(",", "", regex=False),
                            errors="coerce")
        if s.notna().sum() == 0:            # colonne entièrement vide (ex. Chatbot Arena)
            df[c] = np.nan
        elif num.notna().sum() >= 0.9 * s.notna().sum():
            df[c] = num.where(~is_pct, num / 100)
    df["SnapshotDate"] = pd.to_datetime(df["SnapshotDate"], format="%m/%d/%Y", errors="coerce")
    df = df.dropna(axis=1, how="all").drop_duplicates()
    df = df.dropna(subset=["SnapshotDate", "Model", E])
    # Base du modèle et variante de raisonnement : "GPT-5 (high)" -> ("GPT-5", "high")
    df["base_model"] = df["Model"].str.replace(r"\s*\(.*\)\s*$", "", regex=True)
    df["variant"] = df["Model"].str.extract(r"\((.*)\)\s*$")[0].fillna("standard")
    return df


def find_data_file() -> str:
    for name in ("clean_dataset.parquet", "master_environmental_dataset.csv", "demo_dataset.csv"):
        p = data_dir() / name
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        "Aucun dataset trouvé. Placez master_environmental_dataset.csv dans data/ "
        "(ou lancez scripts/make_demo_data.py pour des données de test).")


@lru_cache(maxsize=2)
def load(path: str | None = None) -> pd.DataFrame:
    path = path or find_data_file()
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
        if "base_model" not in df:
            df = clean(df)
        return df
    return clean(_read_csv(path))


def is_demo(path: str | None = None) -> bool:
    return os.path.basename(path or find_data_file()).startswith("demo")


def snapshot(df: pd.DataFrame, date=None) -> pd.DataFrame:
    date = df["SnapshotDate"].max() if date is None else pd.Timestamp(date)
    return df[df["SnapshotDate"] == date]


# ---------- Domaines -> benchmarks (premier disponible) ----------
DOMAIN_BENCH = {
    "Code": ["LiveCodeBench", "SciCode", "HumanEval", "Terminal-Bench"],
    "Mathématiques": ["AIME 2025", "Math 500", "AIME 2024"],
    "Sciences & raisonnement": ["GPQA", "MMLU-Pro", "Humanity"],
    "Rédaction & instructions": ["IFBench"],
    "Contexte long": ["AA-LCR"],
    "Questions factuelles": ["OmniscienceAccuracy", "Omniscience Accuracy", "MMLU-Pro"],
    "Agents & outils": ["tau2", "Terminal-Bench", "GDPval"],
    "Général": [QI],
}


def bench_for(df: pd.DataFrame, domain: str, min_models: int = 3) -> str:
    """Premier benchmark du domaine renseigné pour au moins `min_models` modèles."""
    last = snapshot(df)
    for key in DOMAIN_BENCH.get(domain, []) + [QI]:
        cols = [c for c in df.columns if key.lower() in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
        for c in cols:
            if last.loc[last[c].notna(), "Model"].nunique() >= min_models:
                return c
    return QI
