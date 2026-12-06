"""Niveau 0 : répondre SANS LLM quand c'est possible (calcul, conversion, cache FAQ)."""
from __future__ import annotations

import json
import re

from think404.core.data import data_dir


def _faq_path():
    return data_dir() / "faq_cache.json"

_MATH_CHARS = re.compile(r"^[\d\s\.\,\+\-\*/\^\(\)%xX×÷=?]+$")


def _try_percent(q: str):
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*(?:de|of)\s*(\d+(?:[.,]\d+)?)", q, re.I)
    if m:
        a, b = (float(x.replace(",", ".")) for x in m.groups())
        return f"{a:g} % de {b:g} = {a * b / 100:g}"
    return None


def _try_math(q: str):
    expr = re.sub(r"^(calcule[rz]?|combien font|combien fait|what is|compute)\s*", "", q.strip(), flags=re.I)
    expr = expr.rstrip(" ?=")
    if not expr or not _MATH_CHARS.match(expr) or not re.search(r"\d", expr) \
            or not re.search(r"[\+\-\*/\^x×÷]", expr):
        return None
    clean = expr.replace("×", "*").replace("x", "*").replace("X", "*").replace("÷", "/") \
                .replace("^", "**").replace(",", ".")
    try:
        import sympy
        val = sympy.sympify(clean, locals={}, evaluate=True)
        if not val.is_number:
            return None
        num = float(val)
        return f"{expr} = {num:g}"
    except Exception:
        return None


# Noms d'unités en français (et quelques variantes) -> unité comprise par pint
_UNIT_WORDS = {
    "degrés celsius": "degC", "degre celsius": "degC", "degrés celcius": "degC", "celsius": "degC",
    "degrés fahrenheit": "degF", "fahrenheit": "degF", "kelvin": "kelvin", "°c": "degC", "°f": "degF",
    "kilomètres par heure": "km/hour", "km/h": "km/hour", "miles par heure": "mile/hour", "mph": "mile/hour",
    "kilomètres": "km", "kilomètre": "km", "mètres": "m", "mètre": "m", "centimètres": "cm", "centimètre": "cm",
    "millimètres": "mm", "millimètre": "mm", "miles": "mile", "mile": "mile", "pieds": "foot", "pied": "foot",
    "pouces": "inch", "pouce": "inch", "kilogrammes": "kg", "kilogramme": "kg", "kilos": "kg", "kilo": "kg",
    "grammes": "g", "gramme": "g", "livres": "pound", "livre": "pound", "onces": "ounce", "once": "ounce",
    "tonnes": "tonne", "tonne": "tonne", "litres": "liter", "litre": "liter", "millilitres": "mL",
    "millilitre": "mL", "gallons": "gallon", "gallon": "gallon", "heures": "hour", "heure": "hour",
    "minutes": "minute", "minute": "minute", "secondes": "second", "seconde": "second", "jours": "day",
    "jour": "day", "semaines": "week", "semaine": "week", "kwh": "kWh", "wh": "Wh", "joules": "J", "joule": "J",
    "hectares": "hectare", "hectare": "hectare", "octets": "byte", "go": "GB", "mo": "MB", "ko": "kB",
}
_UNIT_RE = "|".join(sorted((re.escape(k) for k in _UNIT_WORDS), key=len, reverse=True))
_SYMBOL = r"[a-zA-Z°µ/²³]+"
_NUM = r"(-?\d+(?:[.,]\d+)?)"


def _unit(u: str) -> str:
    return _UNIT_WORDS.get(u.lower().strip(), u.strip())


def _try_units(q: str):
    """Conversions d'unités : « 10 kg en livres », « combien de mètres dans 3 km », « 30 °C en °F »."""
    ql = q.lower()
    unit = rf"((?:{_UNIT_RE})(?![\w])|{_SYMBOL})"
    m = re.search(rf"{_NUM}\s*{unit}\s+(?:en|to|in|vers)\s+{unit}", ql)
    orig = (lambda i: q[m.start(i):m.end(i)]) if len(q) == len(ql) else (lambda i: m.group(i))
    if m:
        val, src, dst = m.group(1), orig(2), orig(3)
    else:
        m = re.search(rf"combien\s+(?:de|d'|d’)\s*{unit}\s+(?:dans|en|pour|font)\s+{_NUM}\s*{unit}", ql)
        if not m:
            return None
        dst, val, src = orig(1), m.group(2), orig(3)
    val = float(val.replace(",", "."))
    try:
        import pint
        ureg = pint.UnitRegistry()
        x = ureg.Quantity(val, _unit(src)).to(_unit(dst)).magnitude
        shown = f"{x:,.0f}".replace(",", " ") if abs(x) >= 1e5 else f"{x:.4g}"
        return f"{val:g} {src} = {shown} {dst}"
    except Exception:
        return None


def _load_faq():
    if _faq_path().exists():
        with open(_faq_path(), encoding="utf-8") as f:
            return json.load(f)
    return []


def _try_cache(q: str, threshold: int = 90):
    faq = _load_faq()
    if not faq:
        return None
    from rapidfuzz import fuzz, process
    best = process.extractOne(q, [x["q"] for x in faq], scorer=fuzz.token_set_ratio)
    if best and best[1] >= threshold:
        return faq[best[2]]["a"], best[1]
    return None


def solve(question: str) -> dict | None:
    """Retourne {'answer', 'method', 'detail'} si la question se résout sans LLM, sinon None."""
    for method, fn in (("calcul (%)", _try_percent), ("calcul exact (sympy)", _try_math),
                       ("conversion d'unités (pint)", _try_units)):
        ans = fn(question)
        if ans:
            return {"answer": ans, "method": method, "detail": "Résolu localement, aucun LLM appelé."}
    hit = _try_cache(question)
    if hit:
        return {"answer": hit[0], "method": "cache FAQ (rapidfuzz)",
                "detail": f"Question déjà connue (similarité {hit[1]:.0f} %), aucun LLM appelé."}
    return None


def add_to_cache(question: str, answer: str):
    faq = _load_faq()
    faq.append({"q": question, "a": answer})
    with open(_faq_path(), "w", encoding="utf-8") as f:
        json.dump(faq, f, ensure_ascii=False, indent=2)
