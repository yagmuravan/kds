"""Duyarlılık sayfası: senaryolar arası sıra değişimi ve canlı ağırlık laboratuvarı."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from methods import calculate_topsis

from .. import charts, components as ui, data, state


def _ranks_frame(ctx) -> pd.DataFrame:
    sens = ctx.analysis["sensitivity"]
    ranks = pd.DataFrame(
        {ctx.titles[k]: sens[f"{k}_Rank"] for k in ctx.analysis["weights"]}
    )
    return ranks


def _tab_scenarios(ctx) -> None:
    sens = ctx.analysis["sensitivity"]
    ranks = _ranks_frame(ctx)

    most_unstable = sens["Rank_Range"].idxmax()
    most_stable = sens["Rank_Range"].idxmin()
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.kpi("En istikrarlı ülke", most_stable, f"Sıra aralığı: {int(sens.loc[most_stable, 'Rank_Range'])}", "accent")
    with c2:
        ui.kpi("En değişken ülke", most_unstable, f"Sıra aralığı: {int(sens.loc[most_unstable, 'Rank_Range'])}", "warm")
    with c3:
        always_top3 = int((sens["Max_Rank"] <= 3).sum())
        ui.kpi("Her senaryoda ilk 3", str(always_top3), "ülke tüm yöntemlerde ilk üçte", "gold")

    left, right = st.columns(2, gap="large")
    with left:
        ui.section("Sıra ısı haritası", "Koyu yeşil = üst sıra")
        ui.show_chart(charts.rank_heatmap(ranks), key="sens_heat")
    with right:
        ui.section("Sıra değişim çizgisi", "Çizgi yatay ise ülke yöntemden bağımsız olarak aynı sırada")
        ui.show_chart(charts.bump_chart(ranks), key="sens_bump")

    ui.section("Sıra aralığı", "Her ülkenin en iyi ve en kötü sırası arasındaki fark (küçük = istikrarlı)")
    ui.show_chart(charts.range_bar(sens), key="sens_range")

    with st.expander("Tüm sayısal sonuçlar"):
        ui.show_df(sens.style.format("{:.4f}", subset=[c for c in sens.columns if c.endswith("_Score")]))
        st.download_button(
            "Duyarlılık tablosunu CSV olarak indir",
            sens.to_csv().encode("utf-8-sig"),
            "duyarlilik_analizi.csv",
            "text/csv",
        )


def _tab_lab(ctx) -> None:
    st.markdown(
        "Kriter ağırlıklarını kendiniz değiştirin ve sıralamanın nasıl tepki verdiğini canlı izleyin. "
        "Ağırlıklar otomatik olarak toplamı 1 olacak şekilde ölçeklenir."
    )
    ver = st.session_state.get("lab_ver", 0)
    cols = list(ctx.ds.matrix.columns)
    base_w = ctx.weights

    top = st.columns([4, 1])
    with top[1]:
        if st.button("Sıfırla", key="lab_reset"):
            st.session_state["lab_ver"] = ver + 1
            st.rerun()

    raw = {}
    grid = st.columns(3)
    for i, c in enumerate(cols):
        with grid[i % 3]:
            raw[c] = st.slider(
                f"{c} · {data.short(ctx.ds.labels.get(c, c))}",
                0,
                100,
                int(round(base_w[c] * 100)),
                key=f"lab_{ver}_{ctx.scenario}_{c}",
            )

    total = sum(raw.values())
    if total <= 0:
        st.warning("En az bir kriterin ağırlığı sıfırdan büyük olmalıdır.")
        return

    new_w = pd.Series({c: v / total for c, v in raw.items()})
    res = calculate_topsis(ctx.ds.matrix, new_w, ctx.ds.directions)["results"]
    base_res = ctx.results

    change = pd.DataFrame(
        {
            "Yeni sıra": res["Rank"],
            "Seçili senaryodaki sıra": base_res["Rank"].reindex(res.index),
            "Cᵢ (yeni)": res["C_i"],
        }
    )
    change["Değişim"] = change["Seçili senaryodaki sıra"] - change["Yeni sıra"]
    change["Durum"] = change["Değişim"].map(lambda d: "▲ %d" % d if d > 0 else ("▼ %d" % -d if d < 0 else "—"))

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.show_chart(
            charts.lab_compare_bar(base_res["C_i"], res["C_i"]), key="lab_chart"
        )
    with right:
        ui.show_df(
            change[["Yeni sıra", "Durum", "Cᵢ (yeni)"]],
            column_config={
                "Yeni sıra": st.column_config.NumberColumn(format="%d", width="small"),
                "Cᵢ (yeni)": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        if res.index[0] != base_res.index[0]:
            ui.callout(
                f"Birinci ülke değişti: <b>{base_res.index[0]}</b> → <b>{res.index[0]}</b>."
            )
        else:
            ui.callout(f"Birinci ülke aynı kaldı: <b>{res.index[0]}</b>.")


def render() -> None:
    ctx = state.get_context()
    ui.page_header(
        "Duyarlılık analizi",
        "Ağırlık yöntemi değişince sonuç ne kadar değişiyor? Sıralamanın sağlamlığını test edin.",
    )
    t1, t2 = st.tabs(["Senaryo karşılaştırması", "Ağırlık laboratuvarı"])
    with t1:
        _tab_scenarios(ctx)
    with t2:
        _tab_lab(ctx)
