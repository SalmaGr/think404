import pytest

from think404.core.data import C
from think404.core.engine import Request, pareto, recommend, stability


@pytest.mark.parametrize("domain", ["Code", "Mathématiques", "Général", "Rédaction & instructions"])
def test_recommendation_respects_quality_floor(df, domain):
    rec = recommend(df, Request(domain=domain, quality_floor=0.85))
    assert rec.chosen["quality"] >= 0.85 or rec.notes
    assert rec.baseline["quality"] == rec.candidates["quality"].max()
    assert set(rec.alternatives) == {"⚖️ Meilleur compromis", "🌱 Le plus sobre", "⚡ Le plus rapide", "🏆 Meilleure qualité"}


def test_eco_priority_never_increases_carbon(df):
    q = recommend(df, Request(domain="Code", priority=0.0)).chosen[C]
    e = recommend(df, Request(domain="Code", priority=1.0)).chosen[C]
    assert e <= q


def test_shorter_answers_cost_less(df):
    lens = recommend(df, Request(domain="Code")).length_options.set_index("length")[C]
    assert lens["Short"] < lens["Extra Long"]


def test_pareto_front_is_monotonic(df):
    fr = pareto(recommend(df, Request(domain="Code")).candidates)
    assert fr[C].is_monotonic_increasing and fr["quality"].is_monotonic_increasing


def test_allowed_hosts_governance(df):
    rec = recommend(df, Request(domain="Général", allowed_hosts=["Google"]))
    assert set(rec.candidates["Host"]) == {"Google"}


def test_stability_between_0_and_1(df):
    rec = recommend(df, Request(domain="Code"))
    assert 0 <= stability(df, Request(domain="Code"), rec.chosen["Model"], last_n=5) <= 1


def test_three_criteria_weights_sum_to_one(df):
    from think404.core.engine import weights
    w = weights(Request(priority=0.5, speed_weight=0.2))
    assert abs(sum(w.values()) - 1) < 1e-9 and w["rapidité"] == 0.2


def test_speed_weight_never_slows_down_the_choice(df):
    slow = recommend(df, Request(domain="Code", speed_weight=0.0)).chosen["latency_s"]
    fast = recommend(df, Request(domain="Code", speed_weight=1.0)).chosen["latency_s"]
    assert fast <= slow


def test_max_latency_respected_or_explained(df):
    rec = recommend(df, Request(domain="Général", max_latency=5))
    assert rec.chosen["latency_s"] <= 5 or rec.notes
