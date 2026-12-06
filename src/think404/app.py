"""Think 404 – interface Streamlit.  Lancer : streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from think404.agent import agent, llm, memory
from think404.core import data as D
from think404.core.data import LENGTHS, C, E, W
from think404.core.engine import Request, pareto, recommend, stability
from think404.core.impact import host_params, row_impact, what_if_host
from think404.core.report import esg_pdf
from think404.evaluation.run_eval import evaluate

ASSETS = D.ROOT / "assets"
LOGO, ICON = ASSETS / "logo_think404.png", ASSETS / "icon_think404.png"
st.set_page_config(page_title="Think 404", page_icon=str(ICON) if ICON.exists() else "🌱", layout="wide")


@st.cache_data(show_spinner="Chargement du dataset…")
def get_df():
    return D.load()


@st.cache_data(show_spinner="Évaluation sur 30 questions…")
def get_eval(priority, floor, speed):
    s, d = evaluate(get_df(), priority, floor, speed)
    return s, d, s.attrs.get("niveau0", "")


df = get_df()
DOMAINS = list(D.DOMAIN_BENCH.keys())
# Icônes du chat (icônes Material, sans emoji) : à changer ici si besoin
AVATARS = {"user": ":material/person:", "assistant": ":material/person:"}
PAGES = ["💬 Assistant", "🔍 Justification", "📊 Explorer", "🧪 Évaluation", "🏢 Organisation"]


def open_detail(i):
    """Bouton « Voir le détail » : ouvre la page Justification sur ce message."""
    st.session_state["selected_msg"] = i
    st.session_state["page"] = PAGES[1]

# ---------------- Barre latérale ----------------
with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), width=110)
    else:
        st.title("Think 404")
    st.caption("Zéro réflexion inutile · juste assez d'IA pour chaque question.")
    page = st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    settings = st.expander("⚙️ Réglages", expanded=False)
with settings:
    auto = st.toggle("🤖 Compromis automatique", value=True,
                     help="Think 404 règle lui-même qualité, sobriété et rapidité selon chaque question")
    priority = st.slider("Priorité", 0.0, 1.0, 0.5, 0.05, disabled=auto,
                         help="0 = qualité maximale · 1 = sobriété maximale")
    st.caption("🏆 Qualité ←→ 🌱 Sobriété")
    speed = st.slider("Importance de la rapidité", 0.0, 1.0, 0.2, 0.05, disabled=auto,
                      help="Poids du délai de réponse dans le compromis qualité / sobriété / rapidité")
    floor = st.slider("Qualité minimale (% du meilleur modèle)", 50, 100, 85, 5, disabled=auto) / 100
    if auto:
        st.caption("Les trois réglages ci-dessus sont choisis automatiquement pour chaque question.")
    max_lat = st.number_input("Délai de réponse maximal (s, 0 = aucun)", 0, 300, 0, 5)
    length = st.selectbox("Longueur de réponse", ["Auto"] + LENGTHS, help="Auto : déduite de la difficulté")
    water_mode = st.toggle("💧 Mode stress hydrique", help="Donne plus de poids à l'eau dans la décision")
    optimize = st.toggle("✍️ Optimiser le prompt", value=True,
                         help="Reformule la question et fixe une longueur de réponse adaptée avant l'envoi")
    hosts = sorted(df["Host"].dropna().unique())
    allowed = st.multiselect("Hébergeurs autorisés (gouvernance)", hosts, default=hosts)
with st.sidebar:
    st.divider()
    st.write("LLM :", "🟢 Gemini connecté" if llm.available() else "🟠 hors ligne (repli par règles)")
    n_cache = memory.cache_size()
    st.write(f"Réponses en cache : **{n_cache}**")
    if n_cache and st.button("Vider le cache des réponses"):
        memory.clear_cache()
        st.rerun()
    snap_date = df["SnapshotDate"].max()
    st.write(f"Instantané : **{snap_date:%d/%m/%Y}** · {df['Model'].nunique()} modèles")
    if D.is_demo():
        st.warning("Données de DÉMO fictives. Placez master_environmental_dataset.csv dans data/.")

water_w = 0.6 if water_mode else 1 / 3
base_req = Request(length=length, priority=priority, speed_weight=speed, max_latency=max_lat or None,
                   quality_floor=floor, water_weight=water_w,
                   allowed_hosts=allowed or None)


def fmt(x, unit, d=2):
    return f"{x:,.{d}f} {unit}".replace(",", " ")


def pareto_figure(rec, height=380):
    """Graphique qualité ↔ CO₂ du domaine, avec le choix Think 404 (même vue que l'onglet Explorer)."""
    d = rec.candidates
    fr = pareto(d)
    fig = px.scatter(d, x=C, y="quality", color="Company", hover_name="Model", log_x=True,
                     labels={C: "CO₂ par requête (g, échelle log)", "quality": f"Qualité relative ({rec.bench})"})
    fig.add_scatter(x=fr[C], y=fr["quality"], mode="lines", name="Frontière de Pareto",
                    line=dict(dash="dash", color="gray"))
    fig.add_scatter(x=[rec.baseline[C]], y=[rec.baseline["quality"]], mode="markers", name="Référence",
                    marker=dict(size=14, symbol="x", color="#B5482F"))
    fig.add_scatter(x=[rec.chosen[C]], y=[rec.chosen["quality"]], mode="markers", name="Choix Think 404",
                    marker=dict(size=18, symbol="star", color="#1F9E68"))
    fig.add_hline(y=rec.request.quality_floor, line_dash="dot", annotation_text="seuil de qualité")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10))
    return fig


def show_why(res, key):
    rec = res["rec"]
    ch, bl = res["used"], rec.baseline
    t1, t2, t3, t4 = st.tabs(["Décision", "Compromis qualité ↔ CO₂", "Calcul de l'impact", "Étapes de l'agent"])
    with t1:
        st.markdown(f"**1. Domaine :** {res['classification']['domain']} ({res['classification']['source']}) "
                    f"→ benchmark **{rec.bench}**")
        f = rec.funnel
        st.markdown(f"**2. Filtrage :** {f['modèles_au_total']} modèles → {f['avec_score_domaine']} notés sur ce "
                    f"domaine → **{f['au_dessus_du_seuil']}** au-dessus de {rec.request.quality_floor:.0%} "
                    "du meilleur score")
        w = rec.funnel["poids"]
        st.markdown(f"**3. Compromis à trois critères :** {w['qualité']:.0%} qualité · {w['sobriété']:.0%} "
                    f"sobriété (énergie, CO₂, eau ; poids de l'eau {rec.request.water_weight:.0%}) · "
                    f"{w['rapidité']:.0%} rapidité"
                    + (f" · délai maximal {rec.request.max_latency:g} s" if rec.request.max_latency else ""))
        for n in rec.notes:
            st.warning(n)
        rows = [{"Option": lab, "Modèle": r["Model"], "Qualité": f"{r['quality']:.0%}",
                 "Énergie (Wh)": round(r[E], 3), "CO₂ (g)": round(r[C], 3), "Eau (mL)": round(r[W], 2),
                 "Latence (s)": round(r["latency_s"], 1)} for lab, r in rec.alternatives.items()]
        st.markdown("**4. Alternatives**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🧠 Niveau de réflexion**")
            if len(rec.reasoning_variants) > 1:
                st.dataframe(rec.reasoning_variants.round(3), hide_index=True, width="stretch")
            else:
                st.caption("Pas d'autre variante de réflexion pour ce modèle.")
        with c2:
            st.markdown("**📏 Longueur de réponse**")
            st.dataframe(rec.length_options.round(3), hide_index=True, width="stretch")
    with t2:
        st.plotly_chart(pareto_figure(rec), width="stretch", key=f"pareto_{key}")
        ex = rec.exchange_rate
        if ex["g_per_point"]:
            st.markdown(f"**Taux de change :** passer de {ch['Model']} à {bl['Model']} ferait gagner "
                        f"{ex['delta_quality_pts']:.1f} points de qualité pour {ex['delta_carbon_g']:.2f} g de "
                        f"CO₂ en plus, soit **{ex['g_per_point']:.2f} g par point** "
                        f"({ex['ratio']:.1f}× plus d'émissions).")
        conf = rec.confidence
        txt = f"**Confiance :** {conf['vs_baseline']:.0%} de probabilité d'être plus sobre que {bl['Model']}"
        if "vs_second" in conf:
            txt += f" · {conf['vs_second']:.0%} face au 2ᵉ choix ({conf['second_model']})"
        st.markdown(txt + " (loi normale, colonnes Std du dataset).")
        if st.button("📈 Vérifier la stabilité sur les 30 derniers instantanés", key=f"stab_{key}"):
            s = stability(df, rec.request, ch["Model"], 30)
            st.info(f"{ch['Model']} reste le meilleur compromis dans **{s:.0%}** des 30 derniers instantanés.")
    with t3:
        st.markdown("Formules vérifiées sur le dataset :")
        st.latex(rf"CO_2 = E \times CIF = {ch[E]:.3f}\,Wh \times {ch['CIF']:.4f} = {ch[C]:.3f}\,g")
        st.latex(rf"Eau = E\left(\frac{{WUE_{{site}}}}{{PUE}} + WUE_{{source}}\right) = {ch[W]:.2f}\,mL")
        bal = res["balance"]
        st.dataframe(pd.DataFrame([
            {"Grandeur": lab, "Référence": round(bal[k]["baseline"], 3), "Think 404 (net)": round(bal[k]["think404"], 3),
             "Économie": f"{bal[k]['saved_pct']:.0f} %"}
            for k, lab in [("energy_wh", "Énergie (Wh)"), ("carbon_g", "CO₂ (g)"), ("water_ml", "Eau (mL)")]]),
            hide_index=True, width="stretch")
        st.caption(f"Bilan net : inclut {res['overhead']['n_calls']} appel(s) LLM léger du routeur. Source : "
                   f"instantané du {ch['SnapshotDate']:%d/%m/%Y}, hébergeur {ch['Host']}, matériel {ch['Hardware']}, "
                   f"PUE {ch['PUE']}, longueur {ch['length']} ({int(ch['Query Length'])} tokens).")
    with t4:
        st.dataframe(pd.DataFrame(res["trace"]), hide_index=True, width="stretch")


def show_prompt(res):
    p = res["prompt"]
    st.markdown("#### ✍️ Prompt " + ("optimisé" if p.get("optimized") else "original (optimisation désactivée)"))
    c1, c2 = st.columns(2)
    c1.markdown("**Avant**")
    c1.code(p.get("original", ""), language="markdown", wrap_lines=True)
    c2.markdown("**Après (envoyé au LLM)**")
    c2.code(p["prompt"], language="markdown", wrap_lines=True)
    if p.get("instructions"):
        st.markdown("**Consignes de réponse (instruction système)**")
        st.code(p["instructions"], language="markdown", wrap_lines=True)
    st.caption(f"Longueur de réponse visée : {res['rec'].request.length} · réflexion demandée à Gemini : "
               f"{p.get('thinking', 'par défaut')} · plafond : {p.get('max_tokens') or 'aucun'} tokens · "
               f"source : {p['source']}")


def badges(res) -> str:
    if res["level"] == 0:
        how = "Déjà calculé" if res.get("cache") else "Sans LLM"
        return f"🌱 {how} · −100 % CO₂"
    b = res["balance"]["carbon_g"]
    return f"🌱 {res['used']['Model']} · −{b['saved_pct']:.0f} % CO₂"


def render_answer(res, key):
    """Bulle de réponse minimale : la réponse, deux badges, un bouton vers la justification."""
    st.markdown(f"**{res['answer']}**" if res["level"] == 0 else (res.get("answer") or ""))
    c1, c2 = st.columns([3, 2])
    c1.caption(badges(res))
    c2.button("Voir le détail et le choix Think 404 →", key=f"detail_{key}", on_click=open_detail, args=(key,),
              type="tertiary")


def render_detail(res):
    """Page Justification : tout le raisonnement de Think 404 pour un message."""
    st.markdown(f"**Question :** {res['question']}")
    if res["level"] == 0:
        a = res["avoided"]
        if res.get("cache"):
            c = res["cache"]
            st.success(f"🟢 Niveau 0 : réponse déjà calculée le {c['date'][:16].replace('T', ' ')} "
                       f"(similarité {c['similarity']:.0f} %), aucun LLM appelé.")
        else:
            st.success(f"🟢 Niveau 0 : résolu sans LLM ({res['method']}).")
        m = st.columns(3)
        m[0].metric("Énergie évitée", fmt(a["energy_wh"], "Wh", 3))
        m[1].metric("CO₂ évité", fmt(a["carbon_g"], "g", 3))
        m[2].metric("Eau évitée", fmt(a["water_ml"], "mL"))
        st.caption(f"Par rapport à {res['avoided_model']}.")
        st.markdown("#### Étapes de l'agent")
        st.dataframe(pd.DataFrame(res["trace"]), hide_index=True, width="stretch")
        return
    rec, bal = res["rec"], res["balance"]
    lvl = {1: "🟡 Niveau 1 : modèle sobre", 2: "🟠 Niveau 2 : escalade vers un modèle supérieur"}[res["level"]]
    st.info(f"{lvl} · domaine **{res['classification']['domain']}** · difficulté "
            f"**{res['classification']['difficulty']}** · modèle recommandé **{res['used']['Model']}** "
            f"({res['used']['Company']}, {res['used']['Host']})")
    m = st.columns(3)
    for col, k, unit, lab in [(m[0], "energy_wh", "Wh", "Énergie"), (m[1], "carbon_g", "g", "CO₂"),
                              (m[2], "water_ml", "mL", "Eau")]:
        b = bal[k]
        col.metric(lab, fmt(b["think404"], unit, 3), f"{-b['saved_pct']:.0f} % vs {rec.baseline['Model']}",
                   delta_color="inverse")
    if res.get("explanation"):
        st.write(res["explanation"])
    st.caption(f"Réponse de démonstration générée par {res['exec_model']} ; l'impact affiché est celui du modèle "
               "recommandé, d'après le dataset.")
    st.markdown("#### 🔍 Pourquoi ce choix ?")
    show_why(res, "detail")
    show_prompt(res)



# ================= 1. Assistant (chatbot) =================
if page == PAGES[0]:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    top = st.columns([3, 1, 1])
    dom_choice = top[0].selectbox("Domaine", ["Détection automatique"] + DOMAINS, key="chat_dom")
    force = top[1].checkbox("Forcer un LLM", help="Ignorer le niveau 0")
    if top[2].button("🗑️ Nouvelle conversation"):
        st.session_state["messages"] = []
    override = None if dom_choice == "Détection automatique" else dom_choice

    if not st.session_state["messages"]:
        st.info("Posez une question. Think 404 évite le LLM si possible et choisit le modèle le plus sobre qui "
                "suffit. Le détail de chaque choix est dans la page 🔍 Justification.")
    for i, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_answer(msg["res"], i)

    q = st.chat_input("Écrivez votre question…")
    if q:
        st.session_state["messages"].append({"role": "user", "content": q})
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(q)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            with st.spinner("L'agent choisit le modèle le plus sobre…"):
                res = agent.run(df, q, base_req, force_llm=force, execute=True, domain_override=override,
                                optimize_prompt=optimize, auto=auto)
            render_answer(res, len(st.session_state["messages"]))
        st.session_state["messages"].append({"role": "assistant", "res": res})

# ================= 2. Justification (utilisateur curieux) =================
if page == PAGES[1]:
    st.header("🔍 Justification")
    st.caption("Pour chaque réponse : pourquoi ce modèle, quel compromis, quel impact, quel prompt.")
    answers = [(i, m["res"]) for i, m in enumerate(st.session_state.get("messages", [])) if m["role"] == "assistant"]
    if not answers:
        st.info("Posez d'abord une question dans l'Assistant : sa justification apparaîtra ici.")
    else:
        ids = [i for i, _ in answers]
        sel = st.session_state.get("selected_msg", ids[-1])
        choice = st.selectbox("Réponse à expliquer", ids, index=ids.index(sel) if sel in ids else len(ids) - 1,
                              format_func=lambda i: f"{ids.index(i) + 1}. {dict(answers)[i]['question'][:90]}")
        st.session_state["selected_msg"] = choice
        render_detail(dict(answers)[choice])

# ================= 3. Explorer =================
if page == PAGES[2]:
    st.header("Compromis qualité ↔ CO₂ par domaine")
    dom = st.selectbox("Domaine", DOMAINS, key="exp_dom")
    rq = Request(domain=dom, length="Medium" if length == "Auto" else length, priority=priority,
                 speed_weight=speed, max_latency=max_lat or None,
                 quality_floor=floor, water_weight=water_w, allowed_hosts=allowed or None)
    rec = recommend(df, rq)
    d = rec.candidates.copy()
    fr = pareto(d)
    fig = px.scatter(d, x=C, y="quality", color="Company", hover_name="Model", log_x=True,
                     labels={C: "CO₂ par requête (g, échelle log)", "quality": f"Qualité relative ({rec.bench})"})
    fig.add_scatter(x=fr[C], y=fr["quality"], mode="lines", name="Frontière de Pareto",
                    line=dict(dash="dash", color="black"))
    fig.add_scatter(x=[rec.chosen[C]], y=[rec.chosen["quality"]], mode="markers", name="Choix Think 404",
                    marker=dict(size=18, symbol="star", color="green"))
    fig.add_hline(y=floor, line_dash="dot", annotation_text="seuil de qualité")
    st.plotly_chart(fig, width="stretch")
    fr2 = fr[["Model", "quality", C]].copy()
    fr2["g CO₂ par point de qualité en plus"] = (fr2[C].diff() / (fr2["quality"].diff() * 100)).round(3)
    st.markdown("**Taux de change le long de la frontière** (prix de chaque point de qualité supplémentaire)")
    st.dataframe(fr2.round(3), hide_index=True, width="stretch")

# ================= 4. Évaluation =================
if page == PAGES[3]:
    st.header("Think 404 face aux stratégies classiques (30 questions)")
    s, det, n0 = get_eval(priority, floor, speed)
    st.caption(f"{n0}. Impacts d'après le dataset ; qualité = score du benchmark du domaine rapporté au meilleur modèle.")
    show = s[["co2_g", "energie_wh", "eau_ml", "qualite_moy", "latence_moy_s", "co2_g_vs_A_%", "qualite_vs_A_pts",
              "latence_vs_A_%"]].round(2)
    show.columns = ["CO₂ total (g)", "Énergie (Wh)", "Eau (mL)", "Qualité moy.", "Latence moy. (s)", "CO₂ vs A (%)",
                    "Qualité vs A (pts)", "Latence vs A (%)"]
    st.dataframe(show, width="stretch")
    fig = px.scatter(s.reset_index(), x="co2_g", y="qualite_moy", text="stratégie", size=[20] * len(s),
                     labels={"co2_g": "CO₂ total sur 30 questions (g)", "qualite_moy": "Qualité moyenne"})
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Détail par question"):
        st.dataframe(det.round(3), hide_index=True, width="stretch")

# ================= 5. Organisation =================
if page == PAGES[4]:
    st.header("Gouvernance de l'empreinte IA")

    st.subheader("📒 Journal d'utilisation réel")
    lg = memory.read_log()
    if lg.empty:
        st.caption("Aucune requête enregistrée pour l'instant : posez des questions dans l'Assistant.")
    else:
        used, base = lg["carbon_g_used"].sum(), lg["carbon_g_baseline"].sum()
        k = st.columns(4)
        k[0].metric("Requêtes", f"{len(lg)}")
        k[1].metric("Sans LLM (niveau 0)", f"{(lg['level'] == 0).mean():.0%}")
        k[2].metric("Servies par le cache", f"{lg['cached'].mean():.0%}")
        k[3].metric("CO₂ émis / référence", f"{fmt(used, 'g', 2)} / {fmt(base, 'g', 2)}",
                    f"-{(1 - used / base):.0%}" if base else None, delta_color="inverse")
        show = lg.tail(20).iloc[::-1][["date", "question", "level", "model", "cached", "carbon_g_used",
                                       "carbon_g_baseline"]]
        show.columns = ["Date", "Question", "Niveau", "Modèle", "Cache", "CO₂ émis (g)", "CO₂ référence (g)"]
        st.dataframe(show.round(3), hide_index=True, width="stretch")
        st.caption("Référence : le modèle le plus performant du domaine. Journal : data/logs/requests.jsonl")
    st.divider()
    s, det, n0 = get_eval(priority, floor, speed)
    per_q = det.groupby("stratégie")[["energie_wh", "co2_g", "eau_ml"]].mean()
    c1, c2 = st.columns(2)
    org = c1.text_input("Organisation", "Faculté des Sciences de Sfax")
    n_month = c2.number_input("Requêtes IA par mois", 1_000, 100_000_000, 200_000, step=10_000)
    a, e = per_q.loc["A · Toujours le meilleur"], per_q.loc["Think 404 · complet"]
    m = st.columns(3)
    m[0].metric("CO₂ / an sans Think 404", fmt(a["co2_g"] * n_month * 12 / 1000, "kg", 0))
    m[1].metric("CO₂ / an avec Think 404", fmt(e["co2_g"] * n_month * 12 / 1000, "kg", 0),
                f"-{(1 - e['co2_g'] / a['co2_g']):.0%}", delta_color="inverse")
    m[2].metric("Eau économisée / an", fmt((a["eau_ml"] - e["eau_ml"]) * n_month * 12 / 1e6, "m³", 1))

    st.subheader("📈 Projection à grande échelle")
    proj = pd.DataFrame({"Requêtes": ["1 milliard", "50 milliards", "100 milliards"], "n": [1e9, 5e10, 1e11]})
    for lab, row in [("Sans Think 404", a), ("Avec Think 404", e)]:
        proj[f"{lab} – MWh"] = (row["energie_wh"] * proj["n"] / 1e6).round(0)
        proj[f"{lab} – t CO₂"] = (row["co2_g"] * proj["n"] / 1e6).round(0)
        proj[f"{lab} – piscines olympiques"] = (row["eau_ml"] * proj["n"] / 1e3 / 2.5e6).round(0)
    st.dataframe(proj.drop(columns="n"), hide_index=True, width="stretch")
    st.caption("Piscine olympique : hypothèse de 2 500 m³.")

    st.subheader("🏫 API cloud ou datacenter local ? (simulateur)")
    hp = host_params(df)
    st.caption("Paramètres par défaut à ajuster et à sourcer (données externes à déclarer).")
    c = st.columns(5)
    pue_l = c[0].number_input("PUE local", 1.0, 3.0, 1.6, 0.05)
    cif_l = c[1].number_input("CIF réseau (kgCO₂/kWh)", 0.0, 1.5, 0.50, 0.01, help="À sourcer (mix électrique tunisien)")
    wue_l = c[2].number_input("WUE site (L/kWh)", 0.0, 5.0, 0.5, 0.1)
    wsrc_l = c[3].number_input("WUE source (L/kWh)", 0.0, 10.0, 3.142, 0.1)
    idle_kw = c[4].number_input("Puissance au repos du serveur (kW)", 0.0, 20.0, 1.5, 0.1)
    ref = recommend(df, Request(domain="Général", length="Medium", priority=priority, quality_floor=floor))
    cloud = row_impact(ref.chosen)
    local = what_if_host(ref.chosen[E], ref.chosen["PUE"], pue_l, cif_l, wue_l, wsrc_l)
    vols = np.logspace(2, 6, 60)
    idle_wh_day = idle_kw * 1000 * 24 * pue_l
    curve = pd.DataFrame({"Requêtes / jour": vols,
                          "Cloud": cloud["carbon_g"],
                          "Local": local["carbon_g"] + idle_wh_day * cif_l / vols})
    be = idle_wh_day * cif_l / (cloud["carbon_g"] - local["carbon_g"]) if cloud["carbon_g"] > local["carbon_g"] else None
    fig = px.line(curve, x="Requêtes / jour", y=["Cloud", "Local"], log_x=True, log_y=True,
                  labels={"value": "g CO₂ par requête", "variable": ""},
                  title=f"Modèle de référence : {ref.chosen['Model']}")
    if be:
        fig.add_vline(x=be, line_dash="dot", annotation_text=f"seuil ≈ {be:,.0f} req/jour")
    st.plotly_chart(fig, width="stretch")
    st.info(f"Le local devient plus sobre en CO₂ au-delà de **{be:,.0f} requêtes/jour**." if be else
            "Avec ces paramètres, le local reste moins sobre que le cloud quel que soit le volume.")
    st.caption("Hypothèse simplifiée : même énergie IT par requête qu'au cloud, consommation au repos "
               "répartie sur les requêtes du jour.")

    st.subheader("📄 Rapport ESG")
    if st.button("Générer le rapport PDF"):
        table = [("Stratégie", "CO2 (g)", "Énergie (Wh)", "Eau (mL)", "Qualité")]
        for name, r in s.iterrows():
            table.append((name, f"{r['co2_g']:.1f}", f"{r['energie_wh']:.1f}", f"{r['eau_ml']:.0f}",
                          f"{r['qualite_moy']:.0%}"))
        kpis = {"Requêtes IA par mois": f"{n_month:,}".replace(",", " "),
                "CO2 évité par an": fmt((a['co2_g'] - e['co2_g']) * n_month * 12 / 1000, "kg", 0),
                "Eau économisée par an": fmt((a['eau_ml'] - e['eau_ml']) * n_month * 12 / 1e6, "m3", 1),
                "Réduction CO2 vs « toujours le meilleur »": f"{(1 - e['co2_g'] / a['co2_g']):.0%}",
                "Résolu sans LLM (jeu de test)": n0}
        notes = ["Impacts estimés à partir de master_environmental_dataset.csv (scénario combiné, moyenne).",
                 "Qualité mesurée par le benchmark du domaine, rapportée au meilleur modèle.",
                 "Estimations, pas des mesures : voir les écarts-types pour l'incertitude.",
                 "Le coût du routeur (appels LLM légers) est inclus dans le bilan de Think 404."]
        st.download_button("⬇️ Télécharger le rapport", esg_pdf(org, "annuelle (projection)", kpis, table, notes),
                           "rapport_ESG_Think404.pdf", "application/pdf")
