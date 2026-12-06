import pytest

from think404.agent import level0


@pytest.mark.parametrize("q, expected", [
    ("15% de 240", "36"), ("calcule (3+4)*12", "84"), ("2^10", "1024"),
    ("convertir 5 km en miles", "3.107"),
    ("Convertis 10 kg en livres", "22.05"), ("100 degrés Celsius en Fahrenheit", "212"),
    ("combien de mètres dans 3 km", "3000"), ("2 heures en minutes", "120"),
    ("combien de minutes dans 2,5 heures", "150"), ("3 kWh en joules", "10 800 000"),
])
def test_solved_without_llm(q, expected):
    res = level0.solve(q)
    assert res is not None and expected in res["answer"]


def test_faq_cache_hit():
    assert level0.solve("Qu'est-ce que Think 404 ?")["method"].startswith("cache")


@pytest.mark.parametrize("q", ["Écris une fonction Python qui trie une liste", "J'ai 2 chats en Tunisie",
                               "Explique 5 km en vélo",
                               "Explique la photosynthèse", "import os; os.system('ls')"])
def test_not_solved_without_llm(q):
    assert level0.solve(q) is None
