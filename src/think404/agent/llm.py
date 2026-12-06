"""Accès au LLM (Gemini) avec repli hors ligne : la démo ne doit jamais dépendre d'Internet."""
from __future__ import annotations

import json
import os
import re

# Les modèles 2.5 ne sont plus ouverts aux nouveaux comptes (déc. 2026) : modèles 3.x par défaut
LIGHT = os.getenv("GEMINI_MODEL_LIGHT", "gemini-3.5-flash-lite")
MID = os.getenv("GEMINI_MODEL_MID", "gemini-3.5-flash")
STRONG = os.getenv("GEMINI_MODEL_STRONG", "gemini-3.8-flash")

DOMAINS = ["Code", "Mathématiques", "Sciences & raisonnement", "Rédaction & instructions",
           "Contexte long", "Questions factuelles", "Agents & outils", "Général"]

_KEYWORDS = {
    "Code": ["code", "python", "java", "fonction", "bug", "sql", "script", "api", "classe", "javascript",
             "erreur", "compile", "regex", "algorithme"],
    "Mathématiques": ["équation", "intégrale", "dérivée", "théorème", "démontre", "probabilité", "matrice",
                      "calcul", "math", "résous"],
    "Sciences & raisonnement": ["physique", "chimie", "biologie", "pourquoi", "explique", "science",
                                "molécule", "énergie"],
    "Rédaction & instructions": ["rédige", "écris", "email", "mail", "lettre", "résume", "reformule",
                                 "traduis", "post", "article"],
    "Contexte long": ["document", "rapport", "pdf", "long texte", "chapitre", "contrat"],
    "Questions factuelles": ["qui", "quand", "où", "quelle est", "capitale", "date", "définition"],
    "Agents & outils": ["agent", "outil", "automatise", "workflow", "terminal", "planifie"],
}

_client = None


def available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def _get_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return _client


# Plafond de tokens généreux par longueur visée (la réflexion du modèle est comptée dedans)
MAX_TOKENS = {"Short": 2048, "Medium": 4096, "Long": 8192, "Extra Long": 8192}


def _config(system, thinking, max_tokens):
    if not (system or thinking or max_tokens):
        return None
    from google.genai import types
    kw = {}
    if system:
        kw["system_instruction"] = system
    if max_tokens:
        kw["max_output_tokens"] = max_tokens
    if thinking:
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=thinking)
    return types.GenerateContentConfig(**kw)


def _call(model: str, prompt: str, system: str | None = None, thinking: str | None = None,
          max_tokens: int | None = None) -> str:
    """Appel Gemini. Si le modèle refuse un réglage (niveau de réflexion, plafond), on réessaie sans lui ;
    si la réponse est vide (plafond atteint pendant la réflexion), on réessaie sans plafond."""
    attempts = [(thinking, max_tokens)]
    if thinking:
        attempts.append((None, max_tokens))
    if max_tokens:
        attempts.append((None, None))
    last_error = None
    for th, mt in attempts:
        try:
            resp = _get_client().models.generate_content(model=model, contents=prompt,
                                                         config=_config(system, th, mt))
            text = (resp.text or "").strip()
            if text:
                return text
        except Exception as e:  # réglage non pris en charge par ce modèle : essai suivant
            last_error = e
    if last_error:
        raise last_error
    return ""


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


# ---------------- Classification ----------------
def classify_offline(q: str) -> dict:
    ql = q.lower()
    # mots entiers uniquement (« capitale » ne doit pas contenir « api »)
    scores = {d: sum(bool(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", ql)) for k in kws)
              for d, kws in _KEYWORDS.items()}
    dom = max(scores, key=scores.get)
    if scores[dom] == 0:
        dom = "Général"
    words = len(q.split())
    diff = "difficile" if words > 60 or any(k in ql for k in ["démontre", "optimise", "architecture"]) \
        else "simple" if words < 12 else "moyenne"
    return {"domain": dom, "difficulty": diff, "confidence": 0.6 if scores.get(dom, 0) else 0.3,
            "source": "mots-clés (hors ligne)"}


def classify(q: str) -> dict:
    if not available():
        return classify_offline(q)
    prompt = (f"Classe la question dans UN domaine parmi {DOMAINS} et estime sa difficulté "
              "(simple/moyenne/difficile). Réponds uniquement en JSON : "
              '{"domain": "...", "difficulty": "...", "confidence": 0.0-1.0}\n\nQuestion : ' + q)
    try:
        out = _json(_call(LIGHT, prompt, thinking="MINIMAL"))
        if out.get("domain") in DOMAINS:
            out["source"] = f"LLM ({LIGHT})"
            return out
    except Exception:
        pass
    return classify_offline(q)


# ---------------- Adaptation du prompt ----------------
LENGTH_WORDS = {"Short": 150, "Medium": 400, "Long": 700, "Extra Long": 1000}
SHORT_DOMAINS = ("Questions factuelles", "Général", "Mathématiques", "Sciences & raisonnement")


def suggest_length(difficulty: str, domain: str) -> str:
    if difficulty == "simple":
        return "Short"
    if difficulty == "difficile" or domain in ("Contexte long", "Code"):
        return "Long" if difficulty == "difficile" else "Medium"
    return "Medium"


def answer_rules(length: str, domain: str, difficulty: str = "moyenne") -> str:
    """Consignes de réponse : la plus courte réponse qui répond vraiment à la question."""
    base = ("Réponds en français, directement, sans répéter la question, sans introduction, "
            "sans conclusion et sans proposer d'aide supplémentaire.")
    if difficulty == "simple" and domain in SHORT_DOMAINS:
        return base + " Donne uniquement la réponse, en UNE seule phrase courte (30 mots maximum)."
    if difficulty == "simple" and domain == "Code":
        return base + " Donne uniquement le code minimal nécessaire, suivi d'une seule ligne d'explication."
    if difficulty == "simple":
        return base + " Sois bref : 3 phrases maximum (60 mots maximum)."
    n = LENGTH_WORDS.get(length, 400)
    rules = base + f" Sois concis : {n} mots maximum, uniquement l'essentiel."
    if domain == "Code":
        rules += " Donne uniquement le code nécessaire avec un commentaire bref."
    return rules


def adapt_prompt(q: str, length: str, domain: str, difficulty: str = "moyenne") -> dict:
    """Clarifie la question (sans l'élargir) et fixe des consignes de réponse sobres."""
    rules = answer_rules(length, domain, difficulty)
    out = {"prompt": q.strip(), "instructions": rules, "source": "gabarit (hors ligne)"}
    if not available() or (difficulty == "simple" and len(q.split()) <= 12):
        if available():
            out["source"] = "question déjà courte : pas de reformulation (appel LLM évité)"
        return out
    try:
        p = _call(LIGHT, thinking="MINIMAL", prompt="Reformule la question pour qu'elle soit claire et précise. N'ajoute AUCUNE demande, "
                         "aucun détail et aucune consigne qui ne soit pas dans la question d'origine. Si elle est "
                         "déjà claire, renvoie-la telle quelle. Renvoie seulement la question.\n\n"
                         f"Question : {q}")
        if p and len(p) <= 2 * len(q) + 40:  # une reformulation ne doit pas gonfler la question
            out["prompt"] = p
        out["source"] = f"LLM ({LIGHT})"
    except Exception:
        pass
    return out


# ---------------- Exécution et auto-évaluation ----------------
def tier_for(size: str) -> str:
    return {"Nano": LIGHT, "Micro": LIGHT, "Small": LIGHT, "Medium": MID}.get(str(size), STRONG)


def thinking_level(difficulty: str, variant: str = "standard") -> str:
    """Niveau de réflexion transmis à Gemini, aligné sur la recommandation (variante) et la difficulté."""
    v = str(variant).lower()
    if "xhigh" in v or "high" in v or difficulty == "difficile":
        return "HIGH" if ("high" in v and difficulty == "difficile") else "MEDIUM"
    if "minimal" in v or difficulty == "simple":
        return "MINIMAL"
    return "LOW"


def answer(prompt: str, model: str, instructions: str | None = None, thinking: str | None = None,
           max_tokens: int | None = None) -> dict:
    if not available():
        return {"text": "(Mode hors ligne : ajoutez GEMINI_API_KEY pour obtenir une vraie réponse.)",
                "model": "aucun", "ok": True}
    try:
        return {"text": _call(model, prompt, system=instructions, thinking=thinking, max_tokens=max_tokens),
                "model": model, "ok": True}
    except Exception as e:
        return {"text": f"(Erreur d'appel LLM : {e})", "model": model, "ok": False}


def judge(q: str, a: str) -> dict:
    if not available() or a.startswith("("):
        return {"sufficient": True, "score": None, "reason": "évaluation non disponible hors ligne"}
    try:
        out = _json(_call(LIGHT, thinking="MINIMAL", prompt="Évalue si la réponse répond correctement à la question. Une réponse courte "
                                 "est suffisante si elle répond à ce qui est demandé ; ne pénalise pas la brièveté. "
                                 'Réponds uniquement en JSON : {"score": 0-10, "sufficient": true/false, '
                                 f'"reason": "..."}}\n\nQuestion : {q}\n\nRéponse : {a}'))
        out["sufficient"] = bool(out.get("sufficient", True))
        return out
    except Exception:
        return {"sufficient": True, "score": None, "reason": "évaluation indisponible"}


def explain(facts: dict) -> str:
    """Explication en langage simple, à partir des seuls chiffres calculés (jamais inventés)."""
    base = (f"J'ai choisi {facts['chosen']} : il atteint {facts['quality']:.0f} % du meilleur score en "
            f"{facts['domain'].lower()}, et émet {facts['ratio']:.1f}× moins de CO₂ que {facts['baseline']}.")
    if not available():
        return base
    try:
        return _call(LIGHT, thinking="MINIMAL", prompt="Réécris ce constat en 2 phrases simples et naturelles, en français, "
                            f"sans ajouter aucun chiffre : {base}")
    except Exception:
        return base
