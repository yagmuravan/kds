"""Plotly grafikleri. Hepsi aynı tema ve Türkçe sayı ayracıyla (virgül ondalık, nokta binlik) çizilir."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from . import data
from .components import BLUE, COLORWAY, GOLD, GRAY, GREEN, HAZEL, INK, MUTED, tr

_GREEN_SCALE = [[0, "#EEF4EF"], [0.5, "#7FB8A4"], [1, "#14493D"]]
_RANK_SCALE = [[0, "#14493D"], [0.5, "#9CCBB9"], [1, "#F3EDE0"]]


def _base(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=20, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=INK),
        colorway=COLORWAY,
        separators=",.",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font_family="Inter, system-ui, sans-serif"),
    )
    fig.update_xaxes(gridcolor="#EDE6D8", zeroline=False, linecolor="#D8D0BF")
    fig.update_yaxes(gridcolor="#EDE6D8", zeroline=False, linecolor="#D8D0BF")
    return fig


# ---------------------------------------------------------------------------
# Veri
# ---------------------------------------------------------------------------

def performance_heatmap(norm: pd.DataFrame, labels: dict) -> go.Figure:
    """Yöne göre 0–1'e ölçeklenmiş performans (1 = o kriterde en iyi)."""
    x = [data.short(labels.get(c, c)) for c in norm.columns]
    fig = go.Figure(
        go.Heatmap(
            z=norm.to_numpy(),
            x=x,
            y=list(norm.index),
            colorscale=_GREEN_SCALE,
            zmin=0,
            zmax=1,
            text=[[tr(v, 2) for v in row] for row in norm.to_numpy()],
            texttemplate="%{text}",
            hovertemplate="%{y} · %{x}<br>Ölçekli puan: %{text}<extra></extra>",
            colorbar=dict(title="Puan", thickness=12),
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _base(fig, height=420, legend=False)


def criterion_bar(series: pd.Series, title: str) -> go.Figure:
    s = series.sort_values(ascending=True)
    fig = go.Figure(
        go.Bar(
            x=s.values,
            y=s.index,
            orientation="h",
            marker_color=GREEN,
            text=[tr(v, 2) for v in s.values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(title=dict(text=title, font=dict(size=14)))
    return _base(fig, height=380, legend=False)


# ---------------------------------------------------------------------------
# Ağırlıklar
# ---------------------------------------------------------------------------

def weights_grouped_bar(weights: pd.DataFrame, labels: dict) -> go.Figure:
    """weights: satır = kriter, sütun = senaryo (başlıklarıyla)."""
    x = [data.short(labels.get(c, c)) for c in weights.index]
    fig = go.Figure()
    for i, col in enumerate(weights.columns):
        fig.add_trace(
            go.Bar(
                name=col,
                x=x,
                y=weights[col].to_numpy() * 100,
                marker_color=COLORWAY[i % len(COLORWAY)],
                hovertemplate="%{x}<br>" + col + ": %{y:.1f} %<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Ağırlık (%)")
    return _base(fig, height=400)


def weight_bar(weights: pd.Series, labels: dict, color: str = GREEN) -> go.Figure:
    x = [data.short(labels.get(c, c)) for c in weights.index]
    fig = go.Figure(
        go.Bar(
            x=x,
            y=weights.to_numpy() * 100,
            marker_color=color,
            text=[f"%{tr(v * 100, 1)}" for v in weights.to_numpy()],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(yaxis_title="Ağırlık (%)")
    return _base(fig, height=340, legend=False)


def weights_radar(weights: pd.DataFrame, labels: dict) -> go.Figure:
    cats = [data.short(labels.get(c, c)) for c in weights.index]
    fig = go.Figure()
    for i, col in enumerate(weights.columns):
        vals = list(weights[col].to_numpy() * 100)
        fig.add_trace(
            go.Scatterpolar(
                r=vals + vals[:1],
                theta=cats + cats[:1],
                name=col,
                line=dict(color=COLORWAY[i % len(COLORWAY)], width=2),
                fill="toself",
                opacity=0.35,
            )
        )
    fig.update_layout(polar=dict(radialaxis=dict(ticksuffix="%", gridcolor="#EDE6D8")))
    return _base(fig, height=400)


def correlation_heatmap(corr: pd.DataFrame, labels: dict) -> go.Figure:
    names = [data.short(labels.get(c, c)) for c in corr.columns]
    fig = go.Figure(
        go.Heatmap(
            z=corr.to_numpy(),
            x=names,
            y=names,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            reversescale=True,
            text=[[tr(v, 2) for v in row] for row in corr.to_numpy()],
            texttemplate="%{text}",
            hovertemplate="%{y} × %{x}<br>Korelasyon: %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _base(fig, height=380, legend=False)


# ---------------------------------------------------------------------------
# TOPSIS
# ---------------------------------------------------------------------------

def ranking_bar(results: pd.DataFrame, selected: list | None = None) -> go.Figure:
    df = results.sort_values("C_i", ascending=True)
    colors = [GREEN if (selected is None or c in selected) else GRAY for c in df.index]
    fig = go.Figure(
        go.Bar(
            x=df["C_i"],
            y=df.index,
            orientation="h",
            marker_color=colors,
            text=[tr(v, 3) for v in df["C_i"]],
            textposition="outside",
            cliponaxis=False,
            customdata=df["Rank"],
            hovertemplate="%{y}<br>C<sub>i</sub>: %{x:.4f}<br>Sıra: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Yakınlık katsayısı (Cᵢ)")
    fig.update_xaxes(range=[0, max(1.0, float(df["C_i"].max()) * 1.12)])
    return _base(fig, height=max(340, 38 * len(df) + 80), legend=False)


def distance_scatter(results: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=results["S_plus"],
            y=results["S_minus"],
            mode="markers+text",
            text=results.index,
            textposition="top center",
            marker=dict(
                size=14 + 30 * results["C_i"],
                color=results["C_i"],
                colorscale=_GREEN_SCALE,
                line=dict(color="white", width=1.5),
                showscale=True,
                colorbar=dict(title="Cᵢ", thickness=12),
            ),
            hovertemplate="%{text}<br>S⁺: %{x:.4f}<br>S⁻: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="İdeal çözüme uzaklık (S⁺) — küçük olan iyi",
        yaxis_title="Negatif ideale uzaklık (S⁻) — büyük olan iyi",
    )
    return _base(fig, height=420, legend=False)


# ---------------------------------------------------------------------------
# Dağıtım
# ---------------------------------------------------------------------------

def allocation_bar(alloc: pd.DataFrame) -> go.Figure:
    df = alloc[alloc["Allocated_Tons"] > 0].sort_values("Allocated_Tons", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["Allocated_Tons"],
            y=df.index,
            orientation="h",
            marker_color=HAZEL,
            text=[f"{tr(t, 1)} t" for t in df["Allocated_Tons"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,.1f} ton<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Tahsis edilen miktar (ton)")
    fig.update_xaxes(range=[0, float(df["Allocated_Tons"].max()) * 1.18])
    return _base(fig, height=max(320, 38 * len(df) + 80), legend=False)


def allocation_donut(alloc: pd.DataFrame, total_tons: float) -> go.Figure:
    df = alloc[alloc["Allocated_Tons"] > 0].sort_values("Allocated_Tons", ascending=False)
    fig = go.Figure(
        go.Pie(
            labels=df.index,
            values=df["Allocated_Tons"],
            hole=0.58,
            sort=False,
            marker=dict(colors=COLORWAY, line=dict(color="white", width=2)),
            textinfo="percent",
            hovertemplate="%{label}<br>%{value:,.1f} ton (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{tr(total_tons, 0)}</b><br>ton", showarrow=False, font=dict(size=18, color=INK)
    )
    return _base(fig, height=380, legend=True)


def scenario_allocation_bar(table: pd.DataFrame) -> go.Figure:
    """table: satır = ülke, sütun = senaryo, değer = ton."""
    fig = go.Figure()
    for i, col in enumerate(table.columns):
        fig.add_trace(
            go.Bar(
                name=col,
                x=table.index,
                y=table[col],
                marker_color=COLORWAY[i % len(COLORWAY)],
                hovertemplate="%{x}<br>" + col + ": %{y:,.1f} ton<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Ton")
    return _base(fig, height=420)


def flow_map(alloc: pd.DataFrame) -> go.Figure | None:
    """Türkiye'den ülkelere ihracat akışı; yalnızca coğrafi bilgisi olan ülkeler çizilir."""
    d = alloc[(alloc["Allocated_Tons"] > 0) & (alloc.index.isin(list(data.GEO)))]
    if d.empty:
        return None

    fig = go.Figure()
    fig.add_trace(
        go.Choropleth(
            locations=[data.GEO[c][0] for c in d.index],
            z=d["Allocated_Tons"],
            colorscale=_GREEN_SCALE,
            showscale=False,
            marker_line_color="white",
            marker_line_width=0.8,
            text=[f"{c}: {tr(t, 1)} ton (%{tr(s, 1)})" for c, t, s in
                  zip(d.index, d["Allocated_Tons"], d["Share_Pct"])],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Choropleth(
            locations=[data.TURKEY[0]],
            z=[1],
            colorscale=[[0, HAZEL], [1, HAZEL]],
            showscale=False,
            marker_line_color="white",
            hovertemplate="Türkiye (ihracatçı)<extra></extra>",
        )
    )

    max_share = float(d["Share_Pct"].max()) or 1.0
    for country, row in d.iterrows():
        _, lat, lon = data.GEO[country]
        fig.add_trace(
            go.Scattergeo(
                lat=[data.TURKEY[1], lat],
                lon=[data.TURKEY[2], lon],
                mode="lines",
                line=dict(width=1 + 5 * row["Share_Pct"] / max_share, color=GOLD),
                opacity=0.85,
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scattergeo(
            lat=[data.GEO[c][1] for c in d.index],
            lon=[data.GEO[c][2] for c in d.index],
            mode="markers",
            marker=dict(
                size=8 + 22 * d["Allocated_Tons"] / d["Allocated_Tons"].max(),
                color=HAZEL,
                line=dict(color="white", width=1.5),
            ),
            text=d.index,
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_geos(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=False,
        showcountries=True,
        countrycolor="#D8D2C4",
        landcolor="#F1EBE0",
        bgcolor="rgba(0,0,0,0)",
        lataxis_range=[-35, 72],
        lonaxis_range=[-85, 125],
    )
    fig.update_layout(geo=dict(domain=dict(x=[0, 1], y=[0, 1])))
    return _base(fig, height=430, legend=False)


# ---------------------------------------------------------------------------
# Duyarlılık
# ---------------------------------------------------------------------------

def rank_heatmap(ranks: pd.DataFrame) -> go.Figure:
    """ranks: satır = ülke, sütun = senaryo adı, değer = sıra."""
    fig = go.Figure(
        go.Heatmap(
            z=ranks.to_numpy(),
            x=list(ranks.columns),
            y=list(ranks.index),
            colorscale=_RANK_SCALE,
            zmin=1,
            zmax=len(ranks),
            text=ranks.astype(int).astype(str).to_numpy(),
            texttemplate="%{text}",
            hovertemplate="%{y} · %{x}<br>Sıra: %{text}<extra></extra>",
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    return _base(fig, height=max(340, 36 * len(ranks) + 90), legend=False)


def bump_chart(ranks: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    cols = list(ranks.columns)
    for i, country in enumerate(ranks.index):
        labels = [""] * (len(cols) - 1) + [country]
        fig.add_trace(
            go.Scatter(
                x=cols,
                y=ranks.loc[country].to_numpy(),
                mode="lines+markers+text",
                name=country,
                text=labels,
                textposition="middle right",
                line=dict(width=3, color=COLORWAY[i % len(COLORWAY)]),
                marker=dict(size=9),
                hovertemplate=country + "<br>%{x}: sıra %{y}<extra></extra>",
            )
        )
    fig.update_yaxes(autorange="reversed", dtick=1, title="Sıra")
    fig.update_xaxes(range=[-0.2, len(cols) - 0.4])
    return _base(fig, height=460, legend=False)


def range_bar(sens: pd.DataFrame) -> go.Figure:
    df = sens.sort_values("Rank_Range", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["Rank_Range"],
            y=df.index,
            orientation="h",
            marker_color=[GREEN if v <= 1 else (GOLD if v <= 3 else HAZEL) for v in df["Rank_Range"]],
            text=[f"{int(v)} basamak" for v in df["Rank_Range"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Sıra aralığı: %{x}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="En iyi ve en kötü sıra arasındaki fark")
    return _base(fig, height=max(320, 36 * len(df) + 80), legend=False)


def lab_compare_bar(base: pd.Series, new: pd.Series) -> go.Figure:
    order = new.sort_values(ascending=True).index
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Seçili senaryo", y=order, x=base.reindex(order), orientation="h",
                         marker_color=GRAY))
    fig.add_trace(go.Bar(name="Yeni ağırlıklar", y=order, x=new.reindex(order), orientation="h",
                         marker_color=BLUE))
    fig.update_layout(barmode="group", xaxis_title="Cᵢ")
    return _base(fig, height=max(380, 46 * len(order) + 80))
