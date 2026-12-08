"""İhracat dağıtımı sayfası: toplam miktarın ülkelere bölünmesi ve senaryo karşılaştırması."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from methods import allocate_export

from .. import charts, components as ui, state


def _scenario_table(ctx) -> pd.DataFrame:
    cols = {}
    for key, topsis in ctx.analysis["topsis"].items():
        alloc = allocate_export(topsis["results"], ctx.total_tons, ctx.top_n)
        cols[ctx.titles[key]] = alloc["Allocated_Tons"]
    return pd.DataFrame(cols).reindex(ctx.results.index)


def render() -> None:
    ctx = state.get_context()
    scope = "tüm ülkelere" if ctx.top_n is None else f"ilk {ctx.top_n} ülkeye"
    ui.page_header(
        "İhracat dağıtımı",
        f"{ui.tr(ctx.total_tons, 0)} ton, {ctx.title} senaryosunda {scope} Cᵢ puanları oranında dağıtılıyor.",
    )

    alloc = ctx.alloc
    active = alloc[alloc["Allocated_Tons"] > 0].sort_values("Rank")
    top = active.index[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Toplam miktar", f"{ui.tr(ctx.total_tons, 0)} t", "Dağıtılan ihracat", "accent")
    with c2:
        ui.kpi("Hedef ülke sayısı", str(len(active)), f"{len(alloc)} ülke arasından", "warm")
    with c3:
        ui.kpi("En büyük pay", top, f"{ui.tr(active.loc[top, 'Allocated_Tons'], 1)} t · {ui.pct(active.loc[top, 'Share_Pct'])}", "gold")
    with c4:
        conc = active["Share_Pct"].head(3).sum()
        ui.kpi("İlk 3 ülkenin payı", ui.pct(conc), "Yoğunlaşma göstergesi", "accent")

    tab_main, tab_scn = st.tabs(["Dağıtım", "Senaryo karşılaştırması"])

    with tab_main:
        ui.section("Küresel akış haritası")
        fig = charts.flow_map(alloc)
        if fig is None:
            st.info("Haritayı çizmek için ülkelerin koordinat bilgisi bulunamadı.")
        else:
            ui.show_chart(fig, key="alloc_map")

        left, right = st.columns(2, gap="large")
        with left:
            ui.section("Ülkelere göre ton")
            ui.show_chart(charts.allocation_bar(alloc), key="alloc_bar")
        with right:
            ui.section("Pay dağılımı")
            ui.show_chart(charts.allocation_donut(alloc, ctx.total_tons), key="alloc_donut")

        ui.section("Dağıtım tablosu")
        table = alloc.sort_values("Rank").rename(
            columns={
                "Rank": "Sıra",
                "C_i": "Cᵢ",
                "Selected": "Dahil",
                "Share_Pct": "Pay (%)",
                "Allocated_Tons": "Tahsis (ton)",
            }
        )
        ui.show_df(
            table,
            column_config={
                "Sıra": st.column_config.NumberColumn(format="%d", width="small"),
                "Cᵢ": st.column_config.NumberColumn(format="%.4f"),
                "Dahil": st.column_config.CheckboxColumn(width="small"),
                "Pay (%)": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=100.0),
                "Tahsis (ton)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.download_button(
            "Dağıtımı CSV olarak indir",
            alloc.to_csv().encode("utf-8-sig"),
            "ihracat_dagitimi.csv",
            "text/csv",
        )

    with tab_scn:
        table = _scenario_table(ctx)
        ui.section(
            f"{len(table.columns)} senaryoda aynı miktarın dağılımı",
            "Ağırlık yöntemi değiştiğinde hangi ülkeye ne kadar ton gittiğini karşılaştırın.",
        )
        ui.show_chart(charts.scenario_allocation_bar(table), key="alloc_scn")
        show = table.copy()
        show.loc["Toplam"] = show.sum()
        ui.show_df(show.style.format("{:,.1f}"))
