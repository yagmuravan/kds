"""Veri sayfası: karar matrisi, kriter yönleri, performans ısı haritası ve dosya yükleme."""

from __future__ import annotations

import streamlit as st

from .. import charts, components as ui, data, state


def _upload_box() -> None:
    with st.expander("Kendi verinizi yükleyin (CSV / Excel)", expanded=False):
        st.caption(
            "İlk sütunda ülke adları, ilk satırda kriter adları olmalı; en alta 'Yön' satırı "
            "(Max / Min) eklenmelidir. Başlık satırının ilk hücresi 'Ülke' olmalıdır."
        )
        file = st.file_uploader("Dosya seçin", type=["csv", "xlsx", "xls"], key="uploader")
        c1, c2 = st.columns(2)
        with c1:
            if file is not None and st.button("Bu veriyi kullan", type="primary", key="use_upload"):
                try:
                    state.set_dataset(data.load_uploaded(file))
                    st.rerun()
                except Exception as exc:
                    st.error(f"Dosya okunamadı: {exc}")
        with c2:
            if st.button("Varsayılan veriye dön", key="reset_data"):
                state.set_dataset(data.load_default())
                st.rerun()


def render() -> None:
    ctx = state.get_context()
    ds = ctx.ds
    ui.page_header("Karar matrisi", "Ülkelerin kriterlere göre ham değerleri ve her kriterin yönü.")

    c1, c2, c3 = st.columns(3)
    with c1:
        ui.kpi("Alternatif (ülke)", str(len(ds.matrix)), "Karşılaştırılan pazar sayısı", "accent")
    with c2:
        ui.kpi("Kriter", str(ds.matrix.shape[1]), "Fayda ve maliyet kriterleri", "warm")
    with c3:
        ui.kpi(
            "Veri kaynağı",
            "Comtrade, World Bank LPI, OECD, WITS/MacMap",
            ds.source,
            "gold",
            small=True,
        )

    ui.section("Kriter yönleri", "Fayda kriterinde büyük değer iyidir (Maks.), maliyet kriterinde küçük değer iyidir (Min.).")
    ui.direction_chips(ds.directions, ds.labels)

    tab_table, tab_heat, tab_dist = st.tabs(["Tablo", "Performans ısı haritası", "Kriter dağılımı"])

    with tab_table:
        view = ds.matrix.rename(columns={k: f"{k} · {v}" for k, v in ds.labels.items()})
        ui.show_df(view.style.format("{:,.2f}"), hide_index=False)
        csv = ds.matrix.to_csv().encode("utf-8-sig")
        st.download_button("Matrisi CSV olarak indir", csv, "karar_matrisi.csv", "text/csv")

    with tab_heat:
        st.caption("Her kriter yöne göre 0–1 aralığına ölçeklenir; koyu yeşil = o kriterde en iyi ülke.")
        norm = ctx.analysis["entropy"]["normalized_minmax"]
        ui.show_chart(charts.performance_heatmap(norm, ds.labels), key="data_heat")

    with tab_dist:
        crit = st.selectbox(
            "Kriter",
            list(ds.matrix.columns),
            format_func=lambda k: f"{k} · {ds.labels.get(k, k)}",
            key="dist_crit",
        )
        ui.show_chart(
            charts.criterion_bar(ds.matrix[crit], ds.labels.get(crit, crit)), key="data_dist"
        )

    _upload_box()
