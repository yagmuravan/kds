"""Backend köprüsü: methods.py fonksiyonlarını tek çağrıda çalıştırır ve sonuçları önbelleğe alır."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from methods import (
    calculate_critic_weights,
    calculate_entropy_weights,
    calculate_swara_weights,
    calculate_topsis,
    sensitivity_analysis,
)


@st.cache_data(show_spinner=False)
def run_analysis(matrix: pd.DataFrame, directions: pd.Series, swara_specs: dict) -> dict:
    """Entropi + CRITIC + SWARA ağırlıkları, her senaryo için TOPSIS ve duyarlılık tablosu."""
    entropy = calculate_entropy_weights(matrix, directions)
    critic = calculate_critic_weights(matrix, directions)

    weights = {"Entropi": entropy["weights"], "CRITIC": critic["weights"]}
    swara = {}
    for key, spec in swara_specs.items():
        order = list(spec["order"])
        if set(order) != set(matrix.columns) or len(order) != len(matrix.columns):
            raise ValueError(
                f"{spec['title']}: sıralama tüm kriterleri tam olarak bir kez içermelidir."
            )
        res = calculate_swara_weights(order, list(spec["sj"]))
        swara[key] = res
        weights[key] = res["weights"].reindex(matrix.columns)

    topsis = {name: calculate_topsis(matrix, w, directions) for name, w in weights.items()}
    sensitivity = sensitivity_analysis(matrix, directions, weights)

    return {
        "weights": weights,
        "entropy": entropy,
        "critic": critic,
        "swara": swara,
        "topsis": topsis,
        "sensitivity": sensitivity,
    }
