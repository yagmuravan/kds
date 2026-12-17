"""Ortak arayüz bileşenleri: stil, kartlar, Türkçe sayı biçimi ve grafik/tablo yardımcıları."""

from __future__ import annotations

import inspect

import streamlit as st

# Renk paleti (config.toml ile uyumlu)
GREEN = "#1F6F5C"
HAZEL = "#B4531A"
GOLD = "#D9A441"
BLUE = "#3E6FB0"
PLUM = "#7A5C9E"
ROSE = "#C0485A"
GRAY = "#C9C2B4"
INK = "#1F2A27"
MUTED = "#6B7570"
COLORWAY = [GREEN, HAZEL, BLUE, GOLD, PLUM, ROSE, "#4C9F9A", "#8C6D46", "#6E7F3A", "#A35D8F"]

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

section[data-testid="stSidebar"] { border-right: 1px solid #E6DECF; }
.side-title { font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
              color: #6B7570; margin: .6rem 0 .2rem; }

.hero { background: linear-gradient(135deg, #14493D 0%, #1F6F5C 55%, #B4531A 140%);
        color: #fff; border-radius: 22px; padding: 2.1rem 2.4rem; margin-bottom: 1.4rem;
        box-shadow: 0 14px 34px rgba(20,73,61,.22); }
.hero .eyebrow { font-size: .75rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
                 opacity: .8; margin-bottom: .5rem; }
.hero h1 { font-size: 2.2rem; line-height: 1.15; font-weight: 800; margin: 0 0 .6rem; color: #fff; padding: 0; }
.hero p { font-size: 1.02rem; opacity: .92; max-width: 760px; margin: 0; }

.page-head h2 { font-size: 1.75rem; font-weight: 800; margin: 0; padding: 0; color: #1F2A27; }
.page-head p { color: #6B7570; margin: .25rem 0 1.2rem; font-size: 1rem; }

.kpi { background: #fff; border: 1px solid #E6DECF; border-radius: 16px; padding: 1rem 1.15rem;
       height: 100%; box-shadow: 0 1px 2px rgba(31,42,39,.04); }
.kpi .k-label { font-size: .74rem; font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: #6B7570; }
.kpi .k-value { font-size: 1.75rem; font-weight: 800; color: #1F2A27; line-height: 1.2; margin-top: .25rem; }
.kpi .k-sub { font-size: .84rem; color: #6B7570; margin-top: .15rem; }
.kpi.accent { border-left: 5px solid #1F6F5C; }
.kpi.warm { border-left: 5px solid #B4531A; }
.kpi.gold { border-left: 5px solid #D9A441; }

.callout { background: #F3EDE0; border-left: 5px solid #B4531A; border-radius: 12px;
           padding: .95rem 1.15rem; color: #1F2A27; margin: .4rem 0 1rem; font-size: .98rem; }
.callout b { color: #8E3F10; }

.step { background: #fff; border: 1px solid #E6DECF; border-radius: 16px; padding: 1.1rem 1.15rem; height: 100%; }
.step .n { display: inline-flex; width: 30px; height: 30px; border-radius: 50%; background: #1F6F5C;
           color: #fff; font-weight: 700; align-items: center; justify-content: center; margin-bottom: .5rem; }
.step h4 { margin: 0 0 .25rem; font-size: 1rem; font-weight: 700; padding: 0; }
.step p { margin: 0; font-size: .88rem; color: #6B7570; }

.chip { display: inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .78rem;
        font-weight: 600; margin: 0 .3rem .3rem 0; }
.chip.max { background: #DDEFE8; color: #14493D; }
.chip.min { background: #F6E1D3; color: #8E3F10; }

.section-title { font-size: 1.1rem; font-weight: 700; margin: 1.4rem 0 .2rem; color: #1F2A27; }
.section-sub { color: #6B7570; font-size: .9rem; margin-bottom: .6rem; }

div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; }
div[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #E6DECF; border-radius: 16px; padding: .4rem; }
div[data-testid="stDataFrame"] { border-radius: 12px; }
.stDownloadButton button, .stButton button { border-radius: 10px; font-weight: 600; }

.footer { margin-top: 3rem; padding: 1.1rem 1.4rem; border-top: 1px solid #E6DECF; color: #6B7570;
          font-size: .88rem; text-align: center; }
.footer .f-title { font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
                   margin-bottom: .25rem; }
.footer .f-link { margin-top: .3rem; }
.footer a { color: #1F6F5C; text-decoration: none; font-weight: 600; }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Biçimlendirme
# ---------------------------------------------------------------------------

def tr(x: float, digits: int = 1) -> str:
    """1234.567 -> '1.234,6' (Türkçe sayı biçimi)."""
    s = f"{x:,.{digits}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x: float, digits: int = 1) -> str:
    return f"%{tr(x, digits)}"


# ---------------------------------------------------------------------------
# Yapı taşları
# ---------------------------------------------------------------------------

def hero(eyebrow: str, title: str, text: str) -> None:
    st.markdown(
        f"<div class='hero'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1><p>{text}</p></div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-head'><h2>{title}</h2><p>{subtitle}</p></div>", unsafe_allow_html=True
    )


def kpi(label: str, value: str, sub: str = "", tone: str = "accent", small: bool = False) -> None:
    size = " style='font-size:1.05rem;line-height:1.45'" if small else ""
    st.markdown(
        f"<div class='kpi {tone}'><div class='k-label'>{label}</div>"
        f"<div class='k-value'{size}>{value}</div><div class='k-sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def leader_kpi(leader: str, wins: int, total: int, tone: str = "accent") -> None:
    """Senaryolar arasında 1. sırada en çok yer alan ülke kartı."""
    if wins == total:
        label, sub = "Her senaryoda 1. sırada", f"{total} senaryonun tamamında 1. sıra"
    else:
        label, sub = "En çok 1. olan ülke", f"{total} senaryonun {wins}'inde 1. sırada"
    kpi(label, leader, sub, tone)


TEAM = ["Yağmur Avan", "Büşra Işıklı", "Hayrunnisa Kandaz", "Rahaf Gubran", "İclal Aca"]
GITHUB_URL = "https://github.com/yagmuravan/kds"


def footer() -> None:
    names = " · ".join(TEAM)
    st.markdown(
        f"<div class='footer'><div class='f-title'>Proje ekibi</div><div>{names}</div>"
        f"<div class='f-link'>Kodlar: <a href='{GITHUB_URL}' target='_blank'>{GITHUB_URL}</a></div></div>",
        unsafe_allow_html=True,
    )


def callout(html: str) -> None:
    st.markdown(f"<div class='callout'>{html}</div>", unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)
    if sub:
        st.markdown(f"<div class='section-sub'>{sub}</div>", unsafe_allow_html=True)


def step_card(n: int, title: str, text: str) -> None:
    st.markdown(
        f"<div class='step'><div class='n'>{n}</div><h4>{title}</h4><p>{text}</p></div>",
        unsafe_allow_html=True,
    )


def direction_chips(directions, labels: dict) -> None:
    chips = "".join(
        f"<span class='chip {d}'>{k} · {labels.get(k, k)} → {'Maks.' if d == 'max' else 'Min.'}</span>"
        for k, d in directions.items()
    )
    st.markdown(chips, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Streamlit sürüm farklarına dayanıklı çizim yardımcıları
# ---------------------------------------------------------------------------

_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DF_HAS_WIDTH = "width" in inspect.signature(st.dataframe).parameters
_PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def show_chart(fig, key: str | None = None) -> None:
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch", key=key, config=_PLOT_CONFIG)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key, config=_PLOT_CONFIG)


def show_df(df, **kwargs) -> None:
    if _DF_HAS_WIDTH:
        st.dataframe(df, width="stretch", **kwargs)
    else:
        st.dataframe(df, use_container_width=True, **kwargs)
