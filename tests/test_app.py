"""Tests de fumée de l'interface Streamlit (sans navigateur)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "src" / "think404" / "app.py")
JUSTIF = "🔍 Justification"


def _app():
    return AppTest.from_file(APP, default_timeout=120).run()


def test_chat_shows_only_answer_and_badge():
    at = _app()
    at.chat_input[0].set_value("Écris une fonction Python qui trie une liste").run()
    assert not at.exception
    assert any("CO₂" in c.value for c in at.caption)                  # badge discret
    assert not at.metric                                            # aucun chiffre détaillé dans le chat
    assert [e.label for e in at.expander] == ["⚙️ Réglages"]           # seul le menu des réglages
    assert any("Voir le détail" in b.label for b in at.button)


def test_detail_button_opens_justification_page():
    at = _app()
    at.chat_input[0].set_value("Écris une fonction Python qui trie une liste").run()
    at.button(key="detail_1").click().run()
    assert not at.exception
    assert at.session_state["page"] == JUSTIF
    assert any("CO₂" in m.label for m in at.metric)
    assert any("Pourquoi ce choix" in md.value for md in at.markdown)
    assert any("Prompt optimisé" in md.value for md in at.markdown)


def test_justification_page_empty_then_level0():
    at = _app()
    at.radio(key="page").set_value(JUSTIF).run()
    assert any("Posez d'abord" in i.value for i in at.info)
    at.radio(key="page").set_value("💬 Assistant").run()
    at.chat_input[0].set_value("15% de 240").run()
    at.radio(key="page").set_value(JUSTIF).run()
    assert not at.exception
    assert any("Niveau 0" in s.value for s in at.success)


def test_chat_history():
    at = _app()
    at.chat_input[0].set_value("15% de 240").run()
    at.chat_input[0].set_value("Explique pourquoi le ciel est bleu").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 4


def test_prompt_optimization_can_be_disabled():
    at = _app()
    next(t for t in at.toggle if "Optimiser" in t.label).set_value(False).run()
    at.chat_input[0].set_value("Rédige un email pour demander un report").run()
    res = at.session_state["messages"][-1]["res"]
    assert res["prompt"]["optimized"] is False
    assert res["prompt"]["prompt"] == "Rédige un email pour demander un report"


def test_other_pages_render():
    at = _app()
    for page in ["📊 Explorer", "🧪 Évaluation", "🏢 Organisation"]:
        at.radio(key="page").set_value(page).run()
        assert not at.exception, page
