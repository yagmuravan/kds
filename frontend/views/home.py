"""Özet sayfası: tek bakışta sonuç, harita ve yöntem akışı."""

from __future__ import annotations

import streamlit as st

from .. import charts, components as ui, state


def render() -> None:
    ctx = state.get_context()
    ui.hero(
        "KDS Projesi · Çok Kriterli Karar Verme",
        "Türk fındığı için en uygun ihracat pazarları",
        f"{len(ctx.ds.matrix)} ülke, {ctx.ds.matrix.shape[1]} kriter. Entropi, CRITIC ve SWARA ağırlıkları "
        f"TOPSIS ile birleştirilir; {ui.tr(ctx.total_tons, 0)} ton fındık ülkelere puanları oranında dağıtılır.",
    )

    res, alloc, sens = ctx.results, ctx.alloc, ctx.analysis["sensitivity"]
    best = res.index[0]
    top_share = alloc["Share_Pct"].max()
    top3 = alloc.sort_values("Rank").head(3)
    stable = sens["Rank_Range"].idxmin()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Seçili senaryo", ctx.title, "Kenar çubuğundan değiştirilebilir", "accent")
    with c2:
        ui.kpi("En iyi pazar", best, f"Cᵢ = {ui.tr(res.loc[best, 'C_i'], 3)}", "warm")
    with c3:
        ui.kpi(
            "En büyük pay",
            f"{ui.tr(alloc.loc[best, 'Allocated_Tons'], 1)} t",
            f"{best} · {ui.pct(top_share)}",
            "gold",
        )
    with c4:
        ui.kpi(
            "En istikrarlı sıra",
            stable,
            f"{len(ctx.analysis['weights'])} senaryoda {int(sens.loc[stable, 'Rank_Range'])} basamak oynadı",
            "accent",
        )

    names = ", ".join(top3.index)
    share3 = top3["Share_Pct"].sum()
    ui.callout(
        f"<b>{ctx.title}</b> senaryosunda ilk üç pazar <b>{names}</b>; toplam ihracatın "
        f"<b>{ui.pct(share3)}</b> kadarı bu ülkelere gidiyor. Sıralamanın yöntemlere göre ne kadar "
        f"değiştiğini <b>Duyarlılık Analizi</b> sayfasında görebilirsiniz."
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.section("İhracat akışı", "Türkiye'den ülkelere tahsis edilen miktar (çizgi kalınlığı = pay)")
        fig = charts.flow_map(alloc)
        if fig is None:
            st.info("Haritayı çizmek için ülkelerin koordinat bilgisi bulunamadı.")
        else:
            ui.show_chart(fig, key="home_map")
    with right:
        ui.section("Tonaj dağılımı", "Toplam miktar ülkeler arasında nasıl bölünüyor")
        ui.show_chart(charts.allocation_donut(alloc, ctx.total_tons), key="home_donut")

    ui.section("Nasıl çalışır?", "Dört adımda veriden karara")
    cols = st.columns(4, gap="medium")
    steps = [
        ("Karar matrisi", "Ülkeler ve kriterler: ithalat, büyüme, birim fiyat, LPI, gümrük, risk."),
        ("Kriter ağırlıkları", "Entropi ve CRITIC veriden, SWARA uzman görüşünden ağırlık üretir."),
        ("TOPSIS sıralaması", "Her ülkenin ideal çözüme yakınlığı (Cᵢ) hesaplanır ve sıralanır."),
        ("Ton dağıtımı", "Toplam miktar Cᵢ oranında ülkelere bölünür; senaryolar karşılaştırılır."),
    ]
    for col, (i, (title, text)) in zip(cols, enumerate(steps, start=1)):
        with col:
            ui.step_card(i, title, text)
