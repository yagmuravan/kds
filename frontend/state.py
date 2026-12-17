"""Oturum durumu: seçili veri, SWARA ayarları ve kenar çubuğu seçimlerinden bağlam üretir."""

from __future__ import annotations

from types import SimpleNamespace

import streamlit as st

from methods import allocate_export

from . import data, engine

SCOPE_ALL = "Tüm ülkeler"
SCOPE_TOP = "İlk N ülke"


def init_state() -> None:
    if "dataset" not in st.session_state:
        st.session_state["dataset"] = data.load_default()
    if "swara_specs" not in st.session_state:
        ds = st.session_state["dataset"]
        st.session_state["swara_specs"] = data.default_swara_specs(list(ds.matrix.columns))


def set_dataset(ds: data.Dataset) -> None:
    st.session_state["dataset"] = ds
    st.session_state["swara_specs"] = data.default_swara_specs(list(ds.matrix.columns))
    # Kenar çubuğu seçimleri (senaryo, top_n) sidebar_controls içinde geçerli aralığa çekilir.


def scenario_titles(specs: dict) -> dict:
    titles = {"Entropi": "Entropi", "CRITIC": "CRITIC"}
    titles.update({k: v["title"] for k, v in specs.items()})
    return titles


def sidebar_controls() -> None:
    """Tüm sayfaları etkileyen seçimler (senaryo, toplam ton, kapsam)."""
    ds = st.session_state["dataset"]
    specs = st.session_state["swara_specs"]
    titles = scenario_titles(specs)
    keys = list(titles)

    if st.session_state.get("scenario") not in keys:
        st.session_state["scenario"] = keys[0]

    st.sidebar.markdown("<div class='side-title'>Analiz ayarları</div>", unsafe_allow_html=True)
    st.sidebar.selectbox(
        "Ağırlık senaryosu",
        keys,
        format_func=lambda k: titles[k],
        key="scenario",
        help="Sıralama ve dağıtım sayfaları bu senaryonun ağırlıklarını kullanır.",
    )
    st.sidebar.number_input(
        "Toplam ihracat (ton)",
        min_value=1.0,
        max_value=1_000_000.0,
        value=1000.0,
        step=100.0,
        key="total_tons",
    )
    scope = st.sidebar.radio("Dağıtım kapsamı", [SCOPE_ALL, SCOPE_TOP], key="scope", horizontal=True)
    n = len(ds.matrix)
    if scope == SCOPE_TOP and n > 2:
        if not 2 <= st.session_state.get("top_n", 5) <= n:
            st.session_state["top_n"] = min(5, n)
        st.sidebar.slider("İlk kaç ülke?", 2, n, min(5, n), key="top_n")


def leader_summary(analysis: dict) -> tuple[str, int, int]:
    """En çok senaryoda 1. sırada olan ülke: (ülke, 1. olduğu senaryo sayısı, toplam senaryo)."""
    sens = analysis["sensitivity"]
    rank_cols = [f"{k}_Rank" for k in analysis["weights"]]
    wins = (sens[rank_cols] == 1).sum(axis=1)
    leader = wins.idxmax()
    return leader, int(wins[leader]), len(rank_cols)


def get_context() -> SimpleNamespace:
    """Aktif veri + hesaplanmış sonuçlar + kenar çubuğu seçimleri."""
    ds = st.session_state["dataset"]
    specs = st.session_state["swara_specs"]
    try:
        analysis = engine.run_analysis(ds.matrix, ds.directions, specs)
    except Exception as exc:  # kullanıcıya anlaşılır hata göster
        st.error(f"Hesaplama yapılamadı: {exc}")
        st.stop()

    titles = scenario_titles(specs)
    scenario = st.session_state.get("scenario", "Entropi")
    if scenario not in analysis["weights"]:
        scenario = "Entropi"

    total_tons = float(st.session_state.get("total_tons", 1000.0))
    top_n = None
    if st.session_state.get("scope") == SCOPE_TOP:
        top_n = min(int(st.session_state.get("top_n", 5)), len(ds.matrix))

    results = analysis["topsis"][scenario]["results"]
    alloc = allocate_export(results, total_tons=total_tons, top_n=top_n)

    return SimpleNamespace(
        ds=ds,
        specs=specs,
        analysis=analysis,
        titles=titles,
        scenario=scenario,
        title=titles[scenario],
        total_tons=total_tons,
        top_n=top_n,
        results=results,
        alloc=alloc,
        weights=analysis["weights"][scenario],
        labels=ds.labels,
    )
