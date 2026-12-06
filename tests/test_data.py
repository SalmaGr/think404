import pandas as pd

from think404.core.data import C, E, bench_for, clean


def test_clean_converts_percent_dates_and_names():
    raw = pd.DataFrame({
        "SnapshotDate": ["09/10/2025"], "Model": ["GPT-5 (high)"], "length": ["Short"],
        "LiveCodeBench (Coding)": ["85%"], "MedianTokens/s": ["92.8"], E: [10.18],
        "Atlantic Flight Equiv. â€“ 1B Prompts (TonsCO2e)": [1.0],
        "ðœÂ²-Bench Telecom (Agentic Tool Use)": ["75%"], "Chatbot Arena": [None],
    })
    raw = pd.concat([raw, raw.assign(**{"LiveCodeBench (Coding)": "--", "MedianTokens/s": "−3"})],
                    ignore_index=True)
    df = clean(raw)
    assert df.loc[0, "LiveCodeBench (Coding)"] == 0.85
    assert df.loc[0, "MedianTokens/s"] == 92.8
    assert df.loc[0, "SnapshotDate"] == pd.Timestamp("2025-09-10")   # format mois/jour
    assert "Atlantic Flight Equiv. – 1B Prompts (TonsCO2e)" in df.columns
    assert "tau2-Bench Telecom (Agentic Tool Use)" in df.columns
    assert "Chatbot Arena" not in df.columns                          # colonne vide supprimée
    assert df.loc[0, "base_model"] == "GPT-5" and df.loc[0, "variant"] == "high"
    assert pd.isna(df.loc[1, "LiveCodeBench (Coding)"])               # "--" = valeur manquante
    assert df.loc[1, "MedianTokens/s"] == -3                          # signe moins Unicode


def test_dataset_loaded(df):
    assert len(df) > 0 and df[E].gt(0).all() and df[C].gt(0).all()


def test_bench_for_domain(df):
    assert "LiveCodeBench" in bench_for(df, "Code")
    assert bench_for(df, "Domaine inconnu") == "Artificial Analysis Intelligence Index"
