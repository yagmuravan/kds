"""Ağırlıklar sayfası: Entropi, CRITIC ve SWARA sonuçları; SWARA stratejisini düzenleme."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import charts, components as ui, state
from ..components import GREEN, HAZEL, BLUE


def _weights_frame(ctx) -> pd.DataFrame:
    return pd.DataFrame(
        {ctx.titles[k]: w for k, w in ctx.analysis["weights"].items()}
    ).reindex(ctx.ds.matrix.columns)


def _named(index, labels: dict) -> list[str]:
    return [f"{k} · {labels.get(k, k)}" for k in index]


def _tab_compare(ctx) -> None:
    wf = _weights_frame(ctx)
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.section("Yöntemlere göre kriter ağırlıkları")
        ui.show_chart(charts.weights_grouped_bar(wf, ctx.ds.labels), key="w_group")
    with right:
        ui.section("Ağırlık profili", "Hangi yöntem hangi kritere yaslanıyor?")
        ui.show_chart(charts.weights_radar(wf, ctx.ds.labels), key="w_radar")

    table = (wf * 100).copy()
    table.index = _named(table.index, ctx.ds.labels)
    table.loc["Toplam"] = table.sum()
    ui.show_df(
        table.style.format("{:.2f}"),
    )
    ui.callout(
        "<b>Nesnel</b> yöntemler (Entropi, CRITIC) ağırlığı verinin kendisinden üretir; "
        "<b>öznel</b> yöntem SWARA uzman görüşünü yansıtır. Üçünün birlikte okunması sonucun "
        "sağlamlığını gösterir."
    )


def _tab_entropy(ctx) -> None:
    ent = ctx.analysis["entropy"]
    w = ent["weights"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.show_chart(charts.weight_bar(w, ctx.ds.labels, GREEN), key="w_ent")
    with right:
        st.markdown(
            "**Mantık:** Bir kriterde ülkeler birbirinden ne kadar farklıysa o kriter o kadar "
            "bilgi taşır ve ağırlığı artar. Tüm ülkelerin aynı değeri aldığı kriter ağırlık almaz."
        )
        st.latex(r"E_j=-k\sum_i p_{ij}\ln p_{ij},\quad d_j=1-E_j,\quad w_j=\frac{d_j}{\sum d_j}")
    detail = pd.DataFrame({"Entropi (Eⱼ)": ent["e_j"], "Sapma (dⱼ)": ent["d_j"], "Ağırlık (wⱼ)": w})
    detail.index = _named(detail.index, ctx.ds.labels)
    ui.show_df(detail.style.format("{:.4f}"))
    with st.expander("Ara tablolar"):
        st.caption("Min–Max ile ölçeklenmiş matris")
        ui.show_df(ent["normalized_minmax"].style.format("{:.4f}"))
        st.caption("Oran matrisi pᵢⱼ")
        ui.show_df(ent["p_matrix"].style.format("{:.4f}"))


def _tab_critic(ctx) -> None:
    cr = ctx.analysis["critic"]
    w = cr["weights"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.show_chart(charts.weight_bar(w, ctx.ds.labels, HAZEL), key="w_crit")
    with right:
        st.markdown(
            "**Mantık:** Hem değişkenliği (standart sapma) yüksek hem de diğer kriterlerle çatışan "
            "(düşük korelasyonlu) kriter daha çok ağırlık alır."
        )
        st.latex(r"C_j=\sigma_j\sum_k(1-r_{jk}),\quad w_j=\frac{C_j}{\sum C_j}")
    detail = pd.DataFrame(
        {
            "Std. sapma (σⱼ)": cr["std_dev"],
            "Çatışma Σ(1−r)": cr["conflict"],
            "Bilgi (Cⱼ)": cr["c_j"],
            "Ağırlık (wⱼ)": w,
        }
    )
    detail.index = _named(detail.index, ctx.ds.labels)
    ui.show_df(detail.style.format("{:.4f}"))
    ui.section("Kriterler arası korelasyon")
    ui.show_chart(charts.correlation_heatmap(cr["corr_matrix"], ctx.ds.labels), key="w_corr")


def _swara_editor(ctx, key: str) -> None:
    spec = ctx.specs[key]
    labels = ctx.ds.labels
    options = _named(ctx.ds.matrix.columns, labels)
    id_by_option = dict(zip(options, ctx.ds.matrix.columns))
    editor_df = pd.DataFrame(
        {
            "Sıra": range(1, len(spec["order"]) + 1),
            "Kriter": [f"{k} · {labels.get(k, k)}" for k in spec["order"]],
            "sⱼ": spec["sj"],
        }
    )
    with st.form(f"swara_form_{key}"):
        st.caption(
            "Kriterleri önem sırasına göre dizin. sⱼ, kriterin bir öncekine göre ne kadar daha az "
            "önemli olduğunu gösterir (ilk kriter için 0)."
        )
        edited = st.data_editor(
            editor_df,
            hide_index=True,
            num_rows="fixed",
            key=f"swara_editor_{key}",
            column_config={
                "Sıra": st.column_config.NumberColumn(disabled=True, width="small"),
                "Kriter": st.column_config.SelectboxColumn(options=options, required=True),
                "sⱼ": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, step=0.01, format="%.2f"),
            },
        )
        applied = st.form_submit_button("Uygula", type="primary")

    if applied:
        order = [id_by_option[o] for o in edited["Kriter"]]
        if len(set(order)) != len(order):
            st.error("Her kriter yalnızca bir kez seçilmelidir.")
            return
        sj = [0.0] + [float(v) for v in edited["sⱼ"].tolist()[1:]]
        new_specs = {k: dict(v) for k, v in ctx.specs.items()}
        new_specs[key] = {**spec, "order": order, "sj": sj}
        st.session_state["swara_specs"] = new_specs
        st.rerun()


def _tab_swara(ctx) -> None:
    keys = list(ctx.specs)
    key = keys[0]
    if len(keys) > 1:
        key = st.radio(
            "Strateji", keys, format_func=lambda k: ctx.specs[k]["title"], horizontal=True, key="swara_pick"
        )
    res = ctx.analysis["swara"][key]
    w = res["weights"].reindex(ctx.ds.matrix.columns)

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.show_chart(charts.weight_bar(w, ctx.ds.labels, BLUE), key=f"w_swara_{key}")
    with right:
        st.markdown(
            "**Mantık:** Uzman kriterleri önem sırasına dizer ve her kriterin bir öncekinden ne kadar "
            "az önemli olduğunu (sⱼ) belirtir."
        )
        st.latex(r"k_j=1+s_j,\quad q_j=\frac{q_{j-1}}{k_j},\quad w_j=\frac{q_j}{\sum q_j}")

    steps = res["steps"].copy()
    steps.index = _named(steps.index, ctx.ds.labels)
    steps.index.name = "Önem sırasıyla kriter"
    steps.columns = ["sⱼ", "kⱼ", "qⱼ", "wⱼ"]
    ui.show_df(steps.style.format("{:.4f}"))

    with st.expander("Stratejiyi düzenle"):
        _swara_editor(ctx, key)


def render() -> None:
    ctx = state.get_context()
    ui.page_header(
        "Kriter ağırlıkları",
        "Hangi kriter karar üzerinde ne kadar etkili? Üç yöntemle ve dört senaryoyla karşılaştırın.",
    )
    t1, t2, t3, t4 = st.tabs(["Karşılaştırma", "Entropi", "CRITIC", "SWARA"])
    with t1:
        _tab_compare(ctx)
    with t2:
        _tab_entropy(ctx)
    with t3:
        _tab_critic(ctx)
    with t4:
        _tab_swara(ctx)
