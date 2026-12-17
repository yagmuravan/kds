"""Türk Fındığı İhracat Pazarı Seçimi – Streamlit arayüzü.

Çalıştırma:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Fındık İhracat Pazar Seçimi · KDS",
    page_icon="🌰",
    layout="wide",
    initial_sidebar_state="expanded",
)

from frontend import components, state  # noqa: E402
from frontend.views import (  # noqa: E402
    allocation,
    data_view,
    home,
    methodology,
    sensitivity,
    topsis_view,
    weights,
)

components.inject_css()
state.init_state()

pages = [
    st.Page(home.render, title="Özet", icon=":material/dashboard:", url_path="ozet", default=True),
    st.Page(data_view.render, title="Karar Matrisi", icon=":material/table_chart:", url_path="veri"),
    st.Page(weights.render, title="Kriter Ağırlıkları", icon=":material/balance:", url_path="agirliklar"),
    st.Page(topsis_view.render, title="TOPSIS Sıralaması", icon=":material/leaderboard:", url_path="topsis"),
    st.Page(allocation.render, title="İhracat Dağıtımı", icon=":material/public:", url_path="dagitim"),
    st.Page(sensitivity.render, title="Duyarlılık Analizi", icon=":material/tune:", url_path="duyarlilik"),
    st.Page(methodology.render, title="Yöntem", icon=":material/menu_book:", url_path="yontem"),
]

nav = st.navigation(pages)
state.sidebar_controls()
nav.run()
components.footer()
