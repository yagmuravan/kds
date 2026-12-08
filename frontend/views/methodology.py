"""Yöntem sayfası: kullanılan yöntemlerin kısa anlatımı ve Excel ile doğrulama tablosu."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import components as ui, data, state


def _verification(ctx) -> None:
    ui.section(
        "Excel ile doğrulama",
        "Site hesapları, Asama3_KDS_Yontemler.xlsx dosyasındaki sonuçlarla karşılaştırılır (tolerans 0,0003).",
    )
    ref = data.EXCEL_REF
    cols = list(ctx.ds.matrix.columns)
    is_default = list(ctx.ds.matrix.index) == list(ref["topsis_ci"]["Entropi"]) and set(cols) == set(data.DEFAULT_LABELS)
    if not is_default:
        st.info("Doğrulama tablosu yalnızca varsayılan 10 ülkelik veriyle gösterilir.")
        return

    rows = []
    for key, expected in ref["weights"].items():
        calc = ctx.analysis["weights"][key].reindex(data.DEFAULT_LABELS)
        diff = float(np.max(np.abs(calc.to_numpy() - np.array(expected))))
        rows.append((f"{ctx.titles[key]} ağırlıkları", diff))
    for key, expected in ref["topsis_ci"].items():
        calc = ctx.analysis["topsis"][key]["results"]["C_i"].reindex(list(expected))
        diff = float(np.max(np.abs(calc.to_numpy() - np.array(list(expected.values())))))
        rows.append((f"{ctx.titles[key]} · TOPSIS Cᵢ", diff))

    table = pd.DataFrame(rows, columns=["Karşılaştırma", "En büyük fark"])
    table["Durum"] = np.where(table["En büyük fark"] <= 3e-4, "✔ Eşleşiyor", "✖ Fark var")
    ui.show_df(table, hide_index=True, column_config={"En büyük fark": st.column_config.NumberColumn(format="%.6f")})

    if (table["Durum"] == "✔ Eşleşiyor").all():
        ui.callout("Tüm hesaplar Excel ile birebir örtüşüyor; site ile tablo aynı sonucu veriyor.")
    else:
        st.warning("Bazı değerler Excel'den farklı. Normalizasyon ve standart sapma yöntemini kontrol edin.")


def render() -> None:
    ctx = state.get_context()
    ui.page_header("Yöntem", "Sitede kullanılan çok kriterli karar verme yöntemlerinin kısa özeti.")

    with st.expander("1 · Karar matrisi", expanded=True):
        st.markdown(
            "Satırlar alternatifler (ülkeler), sütunlar kriterlerdir. Her kriter **fayda** "
            "(büyük iyi: ithalat, büyüme, birim fiyat, LPI) veya **maliyet** (küçük iyi: gümrük, ülke riski) "
            "yönündedir."
        )
    with st.expander("2 · Entropi ağırlıklandırma"):
        st.markdown("Verinin bilgi içeriğine dayanan nesnel bir yöntem; ülkeleri en çok ayıran kriter en yüksek ağırlığı alır.")
        st.latex(r"p_{ij}=\frac{x_{ij}}{\sum_i x_{ij}},\quad E_j=-\frac{1}{\ln m}\sum_i p_{ij}\ln p_{ij},\quad w_j=\frac{1-E_j}{\sum_j(1-E_j)}")
    with st.expander("3 · CRITIC ağırlıklandırma"):
        st.markdown("Standart sapmayı ve kriterler arası çatışmayı birlikte değerlendiren nesnel bir yöntem.")
        st.latex(r"C_j=\sigma_j\sum_{k}(1-r_{jk}),\qquad w_j=\frac{C_j}{\sum_j C_j}")
    with st.expander("4 · SWARA ağırlıklandırma"):
        st.markdown(
            "Uzman görüşüne dayanan öznel bir yöntem. Sitede iki strateji vardır: "
            "**Düşük Risk** (ülke riski en önemli) ve **Büyüme** (talep büyümesi en önemli)."
        )
        st.latex(r"k_j=1+s_j,\qquad q_j=\frac{q_{j-1}}{k_j},\qquad w_j=\frac{q_j}{\sum_j q_j}")
    with st.expander("5 · TOPSIS sıralama"):
        st.markdown("Her alternatifin ideal çözüme yakınlığını ve negatif ideal çözümden uzaklığını ölçer.")
        st.latex(r"C_i=\frac{S_i^-}{S_i^+ + S_i^-}")
    with st.expander("6 · İhracat dağıtımı"):
        st.markdown("Toplam miktar, seçilen ülkelerin Cᵢ puanları oranında bölünür.")
        st.latex(r"\text{Ton}_i=\text{Toplam}\times\frac{C_i}{\sum_{k\in S} C_k}")
    with st.expander("7 · Duyarlılık analizi"):
        st.markdown(
            "Aynı karar matrisi dört farklı ağırlık senaryosuyla çözülür; bir ülkenin sırası senaryolar "
            "arasında az değişiyorsa sonuç **sağlamdır**."
        )

    _verification(ctx)
