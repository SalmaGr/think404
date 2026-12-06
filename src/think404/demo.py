"""Génère un demo_dataset.csv : un jeu FICTIF au même format que master_environmental_dataset.csv.
Uniquement pour tester l'application sans le vrai dataset. Ne pas utiliser pour les résultats."""
import os
import zlib

import numpy as np
import pandas as pd

HOSTS = {  # PUE, CIF, WUE site, WUE source (Azure et xAI repris de l'extrait du dataset, autres fictifs)
    "Azure": (1.12, 0.3528, 0.30, 3.142), "xAI": (1.50, 0.385, 0.36, 3.142),
    "Google": (1.09, 0.231, 0.30, 1.10), "AWS": (1.14, 0.287, 0.18, 3.10),
    "Anthropic": (1.14, 0.287, 0.18, 3.10), "DeepSeek": (1.27, 0.60, 1.20, 6.02),
}
MODELS = [  # nom, fournisseur, hôte, taille, niveau de qualité, temps de réflexion (s), débit
    ("GPT-5 (high)", "OpenAI", "Azure", "Large", 67, 40, 93), ("GPT-5 (medium)", "OpenAI", "Azure", "Large", 66, 17, 202),
    ("GPT-5 (low)", "OpenAI", "Azure", "Large", 62, 6, 210), ("GPT-5 mini", "OpenAI", "Azure", "Medium", 60, 8, 170),
    ("GPT-5 nano", "OpenAI", "Azure", "Small", 49, 4, 220), ("o3", "OpenAI", "Azure", "Large", 65, 3.5, 215),
    ("Grok 4", "xAI", "xAI", "Large", 65, 9.5, 52), ("Grok 3 mini (high)", "xAI", "xAI", "Small", 52, 12, 150),
    ("Gemini 2.5 Pro", "Google", "Google", "Large", 60, 30, 150), ("Gemini 2.5 Flash", "Google", "Google", "Medium", 51, 8, 260),
    ("Gemini 2.5 Flash-Lite", "Google", "Google", "Micro", 40, 1, 400), ("Claude 4 Sonnet", "Anthropic", "Anthropic", "Large", 59, 2, 70),
    ("Claude 4.5 Haiku", "Anthropic", "Anthropic", "Small", 50, 1, 110), ("DeepSeek V3.1", "DeepSeek", "DeepSeek", "Large", 55, 3, 25),
    ("DeepSeek R1", "DeepSeek", "DeepSeek", "Large", 58, 60, 25), ("Nova Micro", "Amazon", "AWS", "Nano", 28, 0.5, 300),
]
LENS = {"Short": 300, "Medium": 1000, "Long": 1500, "Extra Long": 2000}
BENCH = ["LiveCodeBench (Coding)", "AIME 2025 (Competition Math)", "GPQA Diamond (Scientific Reasoning)",
         "IFBench (Instruction Following)", "AA-LCR (Long Context Reasoning)", "MMLU-Pro (Reasoning & Knowledge)"]

def make_demo(out: str, start: str = "2026-10-01", end: str = "2026-11-18") -> str:
    """Écrit le jeu fictif dans `out` et renvoie le chemin."""
    rng = np.random.default_rng(42)
    rows = []
    for d in pd.date_range(start, end):
        for name, co, host, size, iq, think, tps in MODELS:
            pue, cif, wsi, wso = HOSTS[host]
            gpu = {"Nano": 1.2, "Micro": 1.2, "Small": 3.2, "Medium": 3.2, "Large": 5.6}[size]
            rng_b = np.random.default_rng(zlib.crc32(name.encode()))
            bench = {b: min(0.99, max(0.05, iq / 70 * rng_b.uniform(0.6, 1.0))) for b in BENCH}
            for ln, q in LENS.items():
                t = think * rng.uniform(.9, 1.1) + q / (tps * rng.uniform(.9, 1.1))
                emax = t * (gpu * 0.075 + 0.0625 * 0.46) * 1000 / 3600 * pue * 1.08
                emin = emax * 0.84
                e, sd = (emax + emin) / 2, (emax + emin) / 2 * 0.3
                r = {"SnapshotDate": d.strftime("%m/%d/%Y"), "Model": name, "API ID": name.lower().replace(" ", "-"),
                     "Company": co, "Size": size, "Hardware": "TPU V6e" if host == "Google" else "DGX H200/H100",
                     "Host": host, "length": ln, "Query Length": q, "ContextWindow": "128k",
                     "Artificial Analysis Intelligence Index": iq, "Chatbot Arena": "",
                     "First AnswerToken (s)": round(think, 2), "MedianTokens/s": f"{tps:.1f}",
                     "PUE": pue, "CIF": cif, "WUE (Site)": wsi, "WUE (Source)": wso, "GPUs Power Draw": gpu,
                     "Mean Combined Energy (Wh)": e, "Std Combined Energy (Wh)": sd,
                     "Mean Max Energy (Wh)": emax, "Mean Min Energy (Wh)": emin,
                     "Mean Combined Carbon (gCO2e)": e * cif, "Std Combined Carbon (gCO2e)": sd * cif,
                     "Mean Combined Water (Site, mL)": e * wsi / pue, "Mean Combined Water (Source, mL)": e * wso,
                     "Mean Combined Water (Site & Source, mL)": e * wsi / pue + e * wso,
                     "Std Combined Water (Site & Source, mL)": sd * (wsi / pue + wso),
                     "Energy Consumption of 1 Billion Prompts (MWh)": e * 1e9 / 1e6,
                     "ðœÂ²-Bench Telecom (Agentic Tool Use)": f"{rng_b.integers(30, 90)}%"}
                r.update({b: f"{v * 100:.0f}%" for b, v in bench.items()})
                rows.append(r)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    return out
