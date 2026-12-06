from think404.agent import agent, llm, memory
from think404.core.engine import Request


def _fake_llm(monkeypatch, calls):
    monkeypatch.setattr(llm, "available", lambda: True)

    def fake(m, prompt=None, system=None, **kw):
        p = prompt
        calls.append(p)
        if "Classe" in p:
            return '{"domain": "Questions factuelles", "difficulty": "simple", "confidence": 0.9}'
        if "Évalue" in p:
            return '{"score": 9, "sufficient": true}'
        return "Paris est la capitale de la France."
    monkeypatch.setattr(llm, "_call", fake)


def test_same_question_is_served_from_cache(df, monkeypatch):
    calls = []
    _fake_llm(monkeypatch, calls)
    first = agent.run(df, "Quelle est la capitale de la France ?", Request(length="Auto"))
    n_after_first = len(calls)
    second = agent.run(df, "quelle est la capitale de la france", Request(length="Auto"))
    assert first["level"] == 1 and second["level"] == 0
    assert second["method"].startswith("réponse déjà calculée")
    assert second["answer"] == first["answer"]
    assert len(calls) == n_after_first                       # aucun nouvel appel LLM
    assert second["avoided"]["carbon_g"] > 0


def test_different_question_not_served_from_cache(df, monkeypatch):
    _fake_llm(monkeypatch, [])
    agent.run(df, "Quelle est la capitale de la France ?", Request(length="Auto"))
    assert memory.lookup("Quelle est la capitale de l'Espagne ?") is None


def test_time_sensitive_question_never_cached(df, monkeypatch):
    _fake_llm(monkeypatch, [])
    agent.run(df, "Quelle est la météo aujourd'hui à Sfax ?", Request(length="Auto"))
    assert memory.cache_size() == 0


def test_offline_answers_not_cached(df):
    agent.run(df, "Explique la photosynthèse", Request())
    assert memory.cache_size() == 0


def test_force_llm_bypasses_cache(df, monkeypatch):
    _fake_llm(monkeypatch, [])
    agent.run(df, "Quelle est la capitale de la France ?", Request(length="Auto"))
    out = agent.run(df, "Quelle est la capitale de la France ?", Request(length="Auto"), force_llm=True)
    assert out["level"] == 1


def test_every_request_is_logged(df):
    agent.run(df, "15% de 240", Request())
    agent.run(df, "Explique la photosynthèse", Request())
    agent.run(df, "Explique la photosynthèse", Request(), execute=False)   # simple devis : non journalisé
    lg = memory.read_log()
    assert len(lg) == 2
    assert list(lg["level"]) == [0, 1]
    assert (lg["carbon_g_used"] <= lg["carbon_g_baseline"]).all()
