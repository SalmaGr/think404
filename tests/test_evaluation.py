from think404.evaluation.run_eval import evaluate


def test_think404_beats_always_best_on_carbon(df):
    s, _ = evaluate(df)
    a = s.loc["A · Toujours le meilleur", "co2_g"]
    assert s.loc["Think 404 · complet", "co2_g"] < a
    assert s.loc["Think 404 · modèle seul", "co2_g"] < a
    assert s.loc["Think 404 · complet", "qualite_vs_A_pts"] > -15   # perte de qualité limitée
