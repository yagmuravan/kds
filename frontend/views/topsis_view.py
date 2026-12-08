"""TOPSIS sayfası: seçili senaryonun ülke sıralaması."""

from __future__ import annotations

import streamlit as st

from .. import charts, components as ui, state


def render() -> None:
    ctx = state.get_context()
    ui.page_header(
        "TOPSIS sıralaması",
        f"{ctx.title} ağırlıklarıyla her ülkenin ideal çözüme yakınlığı (Cᵢ). 1'e yaklaştıkça ülke daha iyidir.",
    )

    res = ctx.results
    best, worst = res.index[0], res.index[-1]
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.kpi("1. sıra", best, f"Cᵢ = {ui.tr(res.loc[best, 'C_i'], 4)}", "accent")
    with c2:
        gap = res["C_i"].iloc[0] - res["C_i"].iloc[1]
        ui.kpi("1. ile 2. arasındaki fark", ui.tr(gap, 4), f"2. sıra: {res.index[1]}", "warm")
    with c3:
        ui.kpi("Son sıra", worst, f"Cᵢ = {ui.tr(res.loc[worst, 'C_i'], 4)}", "gold")

    selected = None
    if ctx.top_n is not None:
        selected = list(res.index[: ctx.top_n])

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.section("Yakınlık katsayısına göre sıralama")
        if selected:
            st.caption(f"Yeşil: dağıtıma dahil edilen ilk {ctx.top_n} ülke.")
        ui.show_chart(charts.ranking_bar(res, selected), key="topsis_rank")
    with right:
        ui.section("Ayrıntılı tablo")
        table = res[["Rank", "S_plus", "S_minus", "C_i"]].rename(
            columns={"Rank": "Sıra", "S_plus": "S⁺", "S_minus": "S⁻", "C_i": "Cᵢ"}
        )
        ui.show_df(
            table,
            column_config={
                "Sıra": st.column_config.NumberColumn(format="%d", width="small"),
                "S⁺": st.column_config.NumberColumn(format="%.4f"),
                "S⁻": st.column_config.NumberColumn(format="%.4f"),
                "Cᵢ": st.column_config.ProgressColumn(format="%.4f", min_value=0.0, max_value=1.0),
            },
        )
        st.download_button(
            "Sıralamayı CSV olarak indir",
            res.to_csv().encode("utf-8-sig"),
            "topsis_siralama.csv",
            "text/csv",
        )

    ui.section("İdeal çözüme uzaklık haritası", "Sol üst köşeye yakın ülkeler hem ideale yakın hem negatif ideale uzaktır.")
    ui.show_chart(charts.distance_scatter(res), key="topsis_scatter")

    with st.expander("Hesap adımları (ölçekli ve ağırlıklı matris)"):
        topsis = ctx.analysis["topsis"][ctx.scenario]
        st.caption("Vektör normalizasyonu: rᵢⱼ = xᵢⱼ / √Σxᵢⱼ²")
        ui.show_df(topsis["normalized_matrix"].style.format("{:.4f}"))
        st.caption("Ağırlıklı normalize matris: vᵢⱼ = wⱼ · rᵢⱼ")
        ui.show_df(topsis["weighted_matrix"].style.format("{:.4f}"))
        st.caption("İdeal çözümler")
        ideal = topsis["ideal_positive"].to_frame("A⁺ (ideal)").join(
            topsis["ideal_negative"].to_frame("A⁻ (negatif ideal)")
        )
        ui.show_df(ideal.style.format("{:.4f}"))
