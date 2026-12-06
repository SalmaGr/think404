import pytest

from think404.core.data import C, E, W
from think404.core.impact import net_balance, prob_lower, router_overhead, what_if_host


def test_carbon_and_water_formulas_hold(df):
    """Formules vérifiées sur le dataset : CO2 = E×CIF ; eau = E×(WUE_site/PUE + WUE_source)."""
    assert (df[E] * df["CIF"]).values == pytest.approx(df[C].values, rel=1e-6)
    water = df[E] * (df["WUE (Site)"] / df["PUE"] + df["WUE (Source)"])
    assert water.values == pytest.approx(df[W].values, rel=1e-6)


def test_prob_lower():
    assert prob_lower(1, 0.1, 5, 0.1) > 0.99
    assert prob_lower(5, 0.1, 1, 0.1) < 0.01
    assert prob_lower(2, 1, 2, 1) == pytest.approx(0.5)
    assert prob_lower(1, 0, 2, 0) == 1.0


def test_net_balance_includes_router_cost(df):
    base = {"energy_wh": 10.0, "carbon_g": 4.0, "water_ml": 30.0}
    chosen = {"energy_wh": 2.0, "carbon_g": 1.0, "water_ml": 6.0}
    ovh = router_overhead(df, 2)
    bal = net_balance(base, chosen, ovh)
    assert bal["carbon_g"]["think404"] == pytest.approx(1.0 + ovh["carbon_g"])
    assert 0 < bal["carbon_g"]["saved_pct"] < 75


def test_what_if_same_host_is_identity():
    r = what_if_host(10, 1.12, 1.12, 0.3528, 0.3, 3.142)
    assert r["carbon_g"] == pytest.approx(3.528)
    assert r["water_ml"] == pytest.approx(10 * (0.3 / 1.12 + 3.142))
