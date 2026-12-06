from think404.agent import agent, llm
from think404.core.engine import Request


def test_level0_path(df):
    out = agent.run(df, "15% de 240", Request())
    assert out["level"] == 0 and out["avoided"]["carbon_g"] > 0


def test_level1_offline_path(df):
    out = agent.run(df, "Écris une fonction Python qui trie une liste", Request(length="Auto"))
    assert out["level"] == 1
    assert out["classification"]["domain"] == "Code"
    assert out["balance"]["carbon_g"]["saved"] >= 0
    tools = [s["outil"] for s in out["trace"]]
    assert tools[:4] == ["niveau0.solve", "memory.lookup", "llm.classify", "engine.recommend"]


def test_force_llm_skips_level0(df):
    assert agent.run(df, "15% de 240", Request(), force_llm=True, execute=False)["level"] == 1


def test_offline_classifier():
    assert llm.classify_offline("Corrige ce bug en Python")["domain"] == "Code"
    assert llm.suggest_length("simple", "Général") == "Short"


def test_prompt_optimization_flag(df):
    q = "Explique la photosynthèse"
    on = agent.run(df, q, Request(), execute=False)
    off = agent.run(df, q, Request(), execute=False, optimize_prompt=False)
    assert on["prompt"]["optimized"] and on["prompt"]["instructions"]
    assert off["prompt"]["prompt"] == q and not off["prompt"]["optimized"] and not off["prompt"]["instructions"]


def test_simple_factual_question_gets_one_sentence_rule(df):
    out = agent.run(df, "capitale de la France", Request(length="Auto"), execute=False)
    assert out["classification"]["domain"] == "Questions factuelles"
    assert out["rec"].request.length == "Short"
    assert "UNE seule phrase" in out["prompt"]["instructions"]


def test_instructions_sent_as_system_instruction(df, monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "available", lambda: True)
    def fake(m, p=None, system=None, prompt=None, **kw):
        p = p or prompt
        calls.append((p, system))
        if "Classe" in p:
            return '{"domain": "Questions factuelles", "difficulty": "simple", "confidence": 0.9}'
        if "Évalue" in p:
            return '{"score": 9, "sufficient": true}'
        return "Paris."
    monkeypatch.setattr(llm, "_call", fake)
    out = agent.run(df, "capitale de la France", Request(length="Auto"))
    answer_call = [c for c in calls if c[1]]
    assert answer_call and "UNE seule phrase" in answer_call[0][1]
    assert answer_call[0][0] == "capitale de la France"      # question courte : pas de reformulation
    assert out["answer"] == "Paris."


def test_thinking_level_follows_difficulty_and_variant():
    assert llm.thinking_level("simple") == "MINIMAL"
    assert llm.thinking_level("moyenne") == "LOW"
    assert llm.thinking_level("difficile") == "MEDIUM"
    assert llm.thinking_level("difficile", "high") == "HIGH"


def test_call_falls_back_when_setting_is_rejected(monkeypatch):
    seen = []

    class Resp:
        def __init__(self, text):
            self.text = text

    class Models:
        def generate_content(self, model, contents, config=None):
            th = getattr(getattr(config, "thinking_config", None), "thinking_level", None)
            seen.append(th)
            if th is not None:
                raise ValueError("thinking_level not supported for this model")
            return Resp("ok")

    class Client:
        models = Models()

    monkeypatch.setattr(llm, "_get_client", lambda: Client())
    assert llm._call("m", "q", thinking="MINIMAL", max_tokens=100) == "ok"
    assert seen[0] is not None and seen[-1] is None


def test_auto_tradeoff_adapts_to_the_question(df):
    simple = agent.run(df, "capitale de la France", Request(length="Auto"), execute=False, auto=True)
    assert simple["rec"].request.quality_floor == 0.75 and simple["rec"].request.priority == 0.7
    hard = agent.run(df, "Conçois l'architecture d'une API REST avec authentification, gestion des conflits, "
                         "cache distribué et tests de charge, puis optimise les requêtes SQL",
                     Request(length="Auto"), execute=False, auto=True, domain_override="Code")
    assert hard["rec"].request.quality_floor >= 0.85
    assert "auto_tradeoff" in " ".join(s["outil"] for s in hard["trace"])


def test_manual_mode_keeps_user_settings(df):
    out = agent.run(df, "capitale de la France", Request(length="Auto", quality_floor=0.9), execute=False)
    assert out["rec"].request.quality_floor == 0.9 and out["tradeoff"] is None
