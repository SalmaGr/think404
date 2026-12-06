"""Agent Think 404 : cascade verte en 3 niveaux, avec outils déterministes sur le dataset.

Niveau 0 : résoudre sans LLM (calcul, conversion, cache).
Niveau 1 : routeur éco (CSV) -> modèle + niveau de réflexion + longueur + prompt adapté -> exécution.
Vérification : auto-évaluation de la réponse.
Niveau 2 : modèle supérieur uniquement si la réponse est jugée insuffisante.
Les chiffres viennent TOUJOURS du dataset, jamais du LLM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from think404.core.data import C
from think404.core.engine import Request, recommend
from think404.core.impact import net_balance, router_overhead, row_impact

from . import level0, llm, memory


@dataclass
class Trace:
    steps: list = field(default_factory=list)

    def add(self, tool: str, detail: str):
        self.steps.append({"outil": tool, "détail": detail})


# Compromis automatique : réglages choisis par Think 404 selon la difficulté et le domaine de la question
AUTO_POLICY = {
    "simple": {"priority": 0.7, "speed_weight": 0.3, "quality_floor": 0.75,
               "why": "question simple : la plupart des modèles suffisent, on privilégie sobriété et rapidité"},
    "moyenne": {"priority": 0.5, "speed_weight": 0.2, "quality_floor": 0.85,
                "why": "question moyenne : équilibre entre qualité, sobriété et rapidité"},
    "difficile": {"priority": 0.3, "speed_weight": 0.1, "quality_floor": 0.92,
                  "why": "question difficile : la qualité prime"},
}
PRECISION_DOMAINS = ("Code", "Mathématiques")


def auto_tradeoff(difficulty: str, domain: str) -> dict:
    """Réglages du compromis choisis automatiquement, avec leur justification."""
    pol = dict(AUTO_POLICY.get(difficulty, AUTO_POLICY["moyenne"]))
    if domain in PRECISION_DOMAINS:
        pol["quality_floor"] = min(pol["quality_floor"] + 0.03, 0.95)
        pol["why"] += f" ; domaine {domain.lower()} : une erreur coûte cher, seuil de qualité relevé"
    return pol


def quote(df: pd.DataFrame, req: Request) -> dict:
    """Devis environnemental AVANT envoi : modèle par défaut (meilleure qualité) vs choix Think 404."""
    rec = recommend(df, req)
    return {"rec": rec, "baseline": row_impact(rec.baseline), "chosen": row_impact(rec.chosen)}


def run(df: pd.DataFrame, question: str, req: Request, force_llm: bool = False,
        execute: bool = True, domain_override: str | None = None, optimize_prompt: bool = True,
        auto: bool = False) -> dict:
    tr = Trace()
    out = {"question": question, "trace": tr.steps}

    # ---- Niveau 0
    if not force_llm:
        hit = level0.solve(question)
        if hit:
            tr.add("niveau0.solve", f"{hit['method']} → résolu sans LLM")
            # Impact évité : ce qu'aurait coûté le modèle par défaut (meilleure qualité, Short)
            rec = recommend(df, Request(domain="Général", length="Short"))
            out.update(level=0, answer=hit["answer"], method=hit["method"],
                       avoided=row_impact(rec.baseline), avoided_model=rec.baseline["Model"])
            if execute:
                _log_level0(out)
            return out
        tr.add("niveau0.solve", "non résoluble sans LLM")
        cached = memory.lookup(question)
        if cached:
            tr.add("memory.lookup", f"réponse déjà calculée le {cached['date'][:16].replace('T', ' ')} "
                                    f"(similarité {cached['similarity']:.0f} %) → aucun LLM appelé")
            out.update(level=0, answer=cached["answer"], method="réponse déjà calculée (cache)",
                       avoided={k: cached.get(k, 0.0) for k in ("energy_wh", "carbon_g", "water_ml")},
                       avoided_model=cached.get("model", "le modèle utilisé la première fois"),
                       cache=cached)
            if execute:
                _log_level0(out)
            return out
        tr.add("memory.lookup", "question nouvelle")

    # ---- Classification
    cls = llm.classify(question)
    if domain_override:
        cls["domain"], cls["source"] = domain_override, "choix utilisateur"
    tr.add("llm.classify", f"domaine={cls['domain']}, difficulté={cls['difficulty']} ({cls['source']})")
    n_calls = 1 if "LLM" in cls["source"] else 0

    # ---- Longueur conseillée et routage
    length = req.length if req.length != "Auto" else llm.suggest_length(cls["difficulty"], cls["domain"])
    req = Request(**{**req.__dict__, "domain": cls["domain"], "length": length})
    tradeoff = None
    if auto:
        tradeoff = auto_tradeoff(cls["difficulty"], cls["domain"])
        req = Request(**{**req.__dict__, **{k: tradeoff[k] for k in ("priority", "speed_weight", "quality_floor")}})
        tr.add("agent.auto_tradeoff", f"compromis automatique : {tradeoff['why']}")
    rec = recommend(df, req)
    tr.add("engine.recommend", f"benchmark={rec.bench}, {rec.funnel['au_dessus_du_seuil']} modèles au-dessus "
                               f"du seuil → {rec.chosen['Model']}")

    # ---- Adaptation du prompt
    if optimize_prompt:
        ap = llm.adapt_prompt(question, length, cls["domain"], cls.get("difficulty", "moyenne"))
        n_calls += 1 if "LLM" in ap["source"] else 0
        tr.add("llm.adapt_prompt", f"longueur visée={length} ({ap['source']})")
    else:
        ap = {"prompt": question, "instructions": None, "source": "prompt original (optimisation désactivée)"}
        tr.add("llm.adapt_prompt", "désactivé : prompt envoyé tel quel")
    ap["original"] = question
    ap["optimized"] = optimize_prompt

    level, ans, verdict, used = 1, None, None, rec.chosen
    if execute:
        model = llm.tier_for(rec.chosen["Size"])
        think = llm.thinking_level(cls.get("difficulty", "moyenne"), rec.chosen.get("variant", "standard"))
        max_tok = llm.MAX_TOKENS.get(rec.request.length) if optimize_prompt else None
        ap.update(thinking=think, max_tokens=max_tok)
        tr.add("llm.settings", f"réflexion {think} (variante recommandée : {rec.chosen.get('variant', 'standard')}, "
                               f"difficulté {cls.get('difficulty')}) · plafond {max_tok or 'aucun'} tokens")
        ans = llm.answer(ap["prompt"], model, ap.get("instructions"), thinking=think, max_tokens=max_tok)
        tr.add("llm.answer", f"exécution démo via {ans['model']} (gamme {rec.chosen['Size']})")
        verdict = llm.judge(question, ans["text"])
        if verdict.get("score") is not None:
            n_calls += 1
        tr.add("llm.judge", f"suffisante={verdict['sufficient']} ({verdict.get('reason', '')})")

        # ---- Niveau 2 : escalade
        if not verdict["sufficient"]:
            stronger = rec.candidates[rec.candidates["quality"] > rec.chosen["quality"]]
            if len(stronger):
                used = stronger.sort_values(C).iloc[0]
                ans = llm.answer(ap["prompt"], llm.tier_for(used["Size"]), ap.get("instructions"),
                                 thinking=llm.thinking_level("difficile", used.get("variant", "standard")),
                                 max_tokens=ap.get("max_tokens"))
                level = 2
                tr.add("escalade", f"réponse insuffisante → {used['Model']}")

    # ---- Bilan net
    chosen_imp = row_impact(used)
    if level == 2:  # on a payé les deux appels
        first = row_impact(rec.chosen)
        chosen_imp = {k: chosen_imp[k] + first.get(k, 0) for k in chosen_imp}
    ovh = router_overhead(df, n_calls)
    bal = net_balance(row_impact(rec.baseline), chosen_imp, ovh)
    tr.add("impact.net_balance", f"surcoût routeur = {n_calls} appel(s) ≈ {ovh['energy_wh']:.3f} Wh "
                                 f"(approx. {ovh['proxy_model']})")

    facts = {"chosen": used["Model"], "quality": 100 * used["quality"], "domain": cls["domain"],
             "ratio": (rec.baseline[C] / used[C]) if used[C] else 1, "baseline": rec.baseline["Model"]}
    out.update(level=level, classification=cls, rec=rec, prompt=ap, answer=(ans or {}).get("text"),
               exec_model=(ans or {}).get("model"), verdict=verdict, used=used, balance=bal,
               overhead=ovh, explanation=llm.explain(facts) if execute else None, tradeoff=tradeoff)
    if execute:
        if ans and ans.get("ok") and (verdict or {}).get("sufficient", True):
            stored = memory.store(question, ans["text"], {
                "model": used["Model"], "domain": cls["domain"],
                **{k: bal[k]["think404"] for k in ("energy_wh", "carbon_g", "water_ml")}})
            tr.add("memory.store", "réponse mise en cache" if stored else "non mise en cache (question liée au moment "
                                                                           "ou réponse hors ligne)")
        memory.log({"question": question, "level": level, "domain": cls["domain"], "model": used["Model"],
                    "cached": False,
                    **{f"{k}_used": bal[k]["think404"] for k in ("energy_wh", "carbon_g", "water_ml")},
                    **{f"{k}_baseline": bal[k]["baseline"] for k in ("energy_wh", "carbon_g", "water_ml")}})
    return out


def _log_level0(out: dict):
    a = out["avoided"]
    memory.log({"question": out["question"], "level": 0, "domain": None, "model": None,
                "cached": out["method"].startswith("réponse déjà calculée"),
                "energy_wh_used": 0.0, "carbon_g_used": 0.0, "water_ml_used": 0.0,
                "energy_wh_baseline": a["energy_wh"], "carbon_g_baseline": a["carbon_g"],
                "water_ml_baseline": a["water_ml"]})
