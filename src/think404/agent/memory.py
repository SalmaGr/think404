"""Mémoire de Think 404 : cache des réponses déjà calculées et journal des requêtes.

- Cache : une question déjà posée (même formulation, à quelques détails près) est servie au niveau 0,
  sans nouvel appel au LLM. Les questions qui dépendent du moment (« aujourd'hui », « météo »…) ne sont
  jamais mises en cache.
- Journal : chaque requête est ajoutée à data/logs/requests.jsonl (impact utilisé, impact de référence),
  ce qui permet de suivre l'empreinte réelle de l'organisation.
"""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime

import pandas as pd

from think404.core.data import data_dir

SIMILARITY_MIN = 92  # % de similarité minimale pour réutiliser une réponse
_TIME_SENSITIVE = re.compile(
    r"\b(aujourd'?hui|maintenant|actuel(le)?s?|en ce moment|cette (semaine|année)|demain|hier|"
    r"derni(er|ère)s? (news|nouvelles|version)|météo|cours de (la )?bourse|prix actuel|today|now|latest)\b",
    re.I)


def _cache_path():
    return data_dir() / "answer_cache.json"


def _log_path():
    return data_dir() / "logs" / "requests.jsonl"


def normalize(q: str) -> str:
    q = unicodedata.normalize("NFKD", q.lower())
    q = "".join(c for c in q if not unicodedata.combining(c))
    q = re.sub(r"[^\w\s%+\-*/=]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def cacheable(question: str) -> bool:
    return not _TIME_SENSITIVE.search(question)


def _load() -> list:
    p = _cache_path()
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
    return []


def lookup(question: str) -> dict | None:
    """Réponse déjà calculée pour cette question, ou None."""
    if not cacheable(question):
        return None
    entries = _load()
    if not entries:
        return None
    key = normalize(question)
    for e in entries:
        if e["key"] == key:
            return {**e, "similarity": 100.0}
    from rapidfuzz import fuzz, process
    best = process.extractOne(key, [e["key"] for e in entries], scorer=fuzz.ratio)
    if best and best[1] >= SIMILARITY_MIN:
        return {**entries[best[2]], "similarity": float(best[1])}
    return None


def store(question: str, answer: str, meta: dict) -> bool:
    """Enregistre une réponse valide. Retourne False si la question ne doit pas être mise en cache."""
    if not cacheable(question) or not answer or answer.startswith("("):
        return False
    entries = [e for e in _load() if e["key"] != normalize(question)]
    entries.append({"key": normalize(question), "question": question, "answer": answer,
                    "date": datetime.now().isoformat(timespec="seconds"), **meta})
    p = _cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    return True


def clear_cache():
    p = _cache_path()
    if p.exists():
        p.unlink()


def cache_size() -> int:
    return len(_load())


def log(entry: dict):
    p = _log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"date": datetime.now().isoformat(timespec="seconds"), **entry},
                           ensure_ascii=False) + "\n")


def read_log() -> pd.DataFrame:
    p = _log_path()
    if not p.exists():
        return pd.DataFrame()
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows)
