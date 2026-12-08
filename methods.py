"""
Türk Fındığı İhracat Pazarı Seçimi - ÇKKV / MCDM Hesaplama Modülü (methods.py)

İçerdiği Yöntemler:
1. Karar Matrisi Yükleme ve Doğrulama (load_decision_matrix)
2. Entropi Ağırlıklandırma Yöntemi (calculate_entropy_weights)
3. CRITIC Ağırlıklandırma Yöntemi (calculate_critic_weights)
4. SWARA Ağırlıklandırma Yöntemi (calculate_swara_weights)
5. TOPSIS Sıralama Yöntemi (calculate_topsis)
6. İhracat Miktarı Dağıtımı (allocate_export)
7. Duyarlılık ve Senaryo Karşılaştırma Analizi (sensitivity_analysis)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

DirectionsLike = Union[Mapping[str, str], pd.Series, Sequence[str]]
WeightsLike = Union[Mapping[str, float], pd.Series, Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Yardımcı Doğrulama ve Dönüşüm Fonksiyonları
# ---------------------------------------------------------------------------

def _normalize_directions(
    directions: DirectionsLike,
    columns: pd.Index,
) -> pd.Series:
    """Kriter yönlerini ('max' / 'min') doğrular ve sütunlara hizalar."""
    if isinstance(directions, (Mapping, pd.Series)):
        dir_series = pd.Series(directions)
        missing = [col for col in columns if col not in dir_series.index]
        if missing:
            raise ValueError(f"Şu kriterler için yön bilgisi eksik: {missing}")
        dir_series = dir_series.loc[columns]
    elif isinstance(directions, Sequence) and not isinstance(directions, (str, bytes)):
        if len(directions) != len(columns):
            raise ValueError(
                f"Yön sayısı ({len(directions)}) kriter sayısıyla ({len(columns)}) eşleşmiyor."
            )
        dir_series = pd.Series(list(directions), index=columns)
    else:
        raise TypeError("directions parametresi dict, Series veya liste/tuple olmalıdır.")

    cleaned = dir_series.astype(str).str.strip().str.lower()
    valid_map = {
        "max": "max",
        "maks": "max",
        "fayda": "max",
        "benefit": "max",
        "min": "min",
        "maliyet": "min",
        "cost": "min",
    }

    normalized = cleaned.map(valid_map)
    if normalized.isna().any():
        invalid_vals = dir_series[normalized.isna()].tolist()
        raise ValueError(
            f"Geçersiz kriter yönü tespit edildi: {invalid_vals}. Yalnızca 'max' veya 'min' kullanın."
        )
    return normalized


def _validate_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Karar matrisinin sayısal, boşluksuz, benzersiz etiketli ve >=2 alternatifli olduğunu doğrular."""
    if not isinstance(matrix, pd.DataFrame):
        raise TypeError("matrix parametresi bir pandas.DataFrame olmalıdır.")
    if matrix.empty:
        raise ValueError("Karar matrisi boş olamaz.")
    if matrix.shape[0] < 2:
        raise ValueError("ÇKKV analizleri için en az 2 alternatif (ülke) gereklidir.")
    if not matrix.index.is_unique:
        raise ValueError("Alternatif (satır) adları benzersiz olmalıdır.")
    if not matrix.columns.is_unique:
        raise ValueError("Kriter (sütun) adları benzersiz olmalıdır.")

    df = matrix.copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df = df.astype(float)
    if df.isna().any().any():
        raise ValueError("Karar matrisinde eksik (NaN) değerler bulunuyor.")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Karar matrisinde sonsuz (inf) değerler bulunuyor.")
    return df


def _normalize_weights(
    weights: Union[WeightsLike, Mapping[str, Any]],
    columns: pd.Index,
) -> pd.Series:
    """Ağırlıkları doğrular, sütunlara hizalar ve toplamı 1.0 olacak şekilde normalize eder."""
    if isinstance(weights, Mapping) and "weights" in weights and isinstance(
        weights["weights"], (pd.Series, Mapping, Sequence, np.ndarray)
    ):
        weights = weights["weights"]

    if isinstance(weights, (Mapping, pd.Series)):
        w_series = pd.Series(weights, dtype=float)
        missing = [col for col in columns if col not in w_series.index]
        if missing:
            raise ValueError(f"Şu kriterler için ağırlık eksik: {missing}")
        w_series = w_series.loc[columns].astype(float)
    elif isinstance(weights, (Sequence, np.ndarray)) and not isinstance(weights, (str, bytes)):
        if len(weights) != len(columns):
            raise ValueError(
                f"Ağırlık sayısı ({len(weights)}) kriter sayısıyla ({len(columns)}) eşleşmiyor."
            )
        w_series = pd.Series(np.asarray(weights, dtype=float), index=columns)
    else:
        raise TypeError("weights parametresi Series, dict, liste veya ndarray olmalıdır.")

    if w_series.isna().any() or not np.isfinite(w_series.to_numpy()).all():
        raise ValueError("Ağırlıklarda NaN veya sonsuz değer olamaz.")
    if (w_series < 0).any():
        raise ValueError("Kriter ağırlıkları negatif olamaz.")

    total = float(w_series.sum())
    if total <= 0:
        raise ValueError("Kriter ağırlıklarının toplamı sıfırdan büyük olmalıdır.")

    return w_series / total


def _minmax_normalize(
    df: pd.DataFrame,
    directions: pd.Series,
    epsilon: float = 1e-12,
) -> pd.DataFrame:
    """
    Kriter yönüne göre Min-Max normalizasyonu uygular:
      - max: (x - min) / (max - min)
      - min: (max - x) / (max - min)
    """
    norm_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        col_min = df[col].min()
        col_max = df[col].max()
        span = col_max - col_min
        if abs(span) <= epsilon:
            norm_df[col] = 0.0
        elif directions[col] == "max":
            norm_df[col] = (df[col] - col_min) / span
        else:
            norm_df[col] = (col_max - df[col]) / span
    return norm_df


def _parse_numeric_columns(df: pd.DataFrame, turkish_numbers: bool = False) -> pd.DataFrame:
    """String sayı sütunlarını float'a çevirir; turkish_numbers=True ise binlik '.' ve ondalık ',' dönüşümü yapar."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            s = out[col].astype(str).str.strip()
            if turkish_numbers:
                s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            else:
                # Ondalık virgüllü tekil stringler (ör. "-3,06") için güvenli dönüşüm
                s = s.str.replace(",", ".", regex=False)
            out[col] = pd.to_numeric(s, errors="raise")
    return out


# ---------------------------------------------------------------------------
# 1. Karar Matrisi Yükleme ve Doğrulama
# ---------------------------------------------------------------------------

def load_decision_matrix(
    source: Union[str, Path, pd.DataFrame, Mapping[str, Any]],
    directions: Optional[DirectionsLike] = None,
    index_col: Optional[Union[str, int]] = 0,
    sheet_name: Union[str, int] = 0,
    turkish_numbers: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    CSV, Excel, DataFrame veya dict kaynağından karar matrisini ve kriter yönlerini yükler.
    `turkish_numbers=True` verildiğinde CSV okurken binlik '.' ve ondalık ',' formatını uygular.
    """
    extracted_directions = directions

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dosya bulunamadı: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            if turkish_numbers:
                raw_df = pd.read_csv(path, index_col=index_col, decimal=",", thousands=".")
            else:
                raw_df = pd.read_csv(path, index_col=index_col)
        elif suffix in {".xlsx", ".xls"}:
            raw_df = pd.read_excel(path, sheet_name=sheet_name, index_col=index_col)
        else:
            raise ValueError(f"Desteklenmeyen dosya uzantısı: {suffix}. (.csv, .xlsx, .xls)")

    elif isinstance(source, pd.DataFrame):
        raw_df = source.copy()

    elif isinstance(source, Mapping):
        if "matrix" in source:
            raw_df = pd.DataFrame(source["matrix"])
            if extracted_directions is None and "directions" in source:
                extracted_directions = source["directions"]
        else:
            raw_df = pd.DataFrame(source)
    else:
        raise TypeError("source parametresi dosya yolu, DataFrame veya dict olmalıdır.")

    raw_df = raw_df.dropna(how="all").dropna(axis=1, how="all")
    raw_df.index = raw_df.index.astype(str).str.strip()
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    direction_row_labels = {"yön", "yon", "direction", "dir"}
    mask_dir = raw_df.index.str.lower().isin(direction_row_labels)
    if mask_dir.any():
        dir_row = raw_df.loc[mask_dir].iloc[0]
        if extracted_directions is None:
            extracted_directions = dir_row
        raw_df = raw_df.loc[~mask_dir]

    raw_df = _parse_numeric_columns(raw_df, turkish_numbers=turkish_numbers)
    matrix_df = _validate_matrix(raw_df)

    if extracted_directions is None:
        raise ValueError(
            "Kriter yönleri (min/max) bulunamadı. `directions` parametresini verin veya "
            "tabloya 'Yön' satırı ekleyin."
        )

    dir_series = _normalize_directions(extracted_directions, matrix_df.columns)
    return matrix_df, dir_series


# ---------------------------------------------------------------------------
# 2. Entropi Yöntemi
# ---------------------------------------------------------------------------

def calculate_entropy_weights(
    matrix: pd.DataFrame,
    directions: DirectionsLike,
    normalization: str = "minmax",
    epsilon: float = 1e-12,
    use_epsilon_shift: bool = False,
) -> dict[str, Any]:
    """Shannon Entropi yöntemiyle nesnel kriter ağırlıklarını hesaplar."""
    df = _validate_matrix(matrix)
    dir_series = _normalize_directions(directions, df.columns)
    m = len(df)
    k = 1.0 / np.log(m)

    if normalization == "minmax":
        step2_df = _minmax_normalize(df, dir_series, epsilon=epsilon)
    elif normalization == "sum":
        if (df < 0).any().any():
            raise ValueError(
                "Matriste negatif değerler varken normalization='sum' kullanılamaz; "
                "normalization='minmax' kullanın."
            )
        step2_df = df.copy()
    else:
        raise ValueError("normalization yalnızca 'minmax' veya 'sum' olabilir.")

    col_sums = step2_df.sum(axis=0)
    p_matrix = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        if col_sums[col] <= epsilon:
            p_matrix[col] = 1.0 / m
        else:
            p_matrix[col] = step2_df[col] / col_sums[col]

    if use_epsilon_shift:
        p_matrix = p_matrix + epsilon
        p_matrix = p_matrix.div(p_matrix.sum(axis=0), axis=1)

    p_vals = p_matrix.to_numpy(dtype=float)
    entropy_vals = np.where(p_vals > epsilon, p_vals * np.log(np.maximum(p_vals, epsilon)), 0.0)
    entropy_terms = pd.DataFrame(entropy_vals, index=df.index, columns=df.columns)

    e_j = (-k * entropy_terms.sum(axis=0)).clip(lower=0.0, upper=1.0)
    d_j = 1.0 - e_j

    d_sum = float(d_j.sum())
    if d_sum <= epsilon:
        weights = pd.Series(1.0 / len(df.columns), index=df.columns, dtype=float)
    else:
        weights = d_j / d_sum

    return {
        "weights": weights,
        "normalized_minmax": step2_df,
        "p_matrix": p_matrix,
        "entropy_terms": entropy_terms,
        "e_j": e_j,
        "d_j": d_j,
        "k": k,
    }


# ---------------------------------------------------------------------------
# 3. CRITIC Yöntemi
# ---------------------------------------------------------------------------

def calculate_critic_weights(
    matrix: pd.DataFrame,
    directions: DirectionsLike,
    ddof: int = 1,
    epsilon: float = 1e-12,
) -> dict[str, Any]:
    """CRITIC yöntemiyle standart sapma ve kriterler arası korelasyona dayalı ağırlıkları hesaplar."""
    df = _validate_matrix(matrix)
    dir_series = _normalize_directions(directions, df.columns)

    norm_df = _minmax_normalize(df, dir_series, epsilon=epsilon)
    std_dev = norm_df.std(axis=0, ddof=ddof).fillna(0.0)

    # Pandas >= 2.0 Copy-on-Write ile uyumlu güvenli köşegen güncellemesi
    corr_raw = norm_df.corr(method="pearson").fillna(0.0)
    corr_arr = corr_raw.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr_arr, 1.0)
    corr_matrix = pd.DataFrame(corr_arr, index=corr_raw.index, columns=corr_raw.columns)

    conflict = (1.0 - corr_matrix).sum(axis=1)
    c_j = std_dev * conflict

    c_sum = float(c_j.sum())
    if c_sum <= epsilon:
        weights = pd.Series(1.0 / len(df.columns), index=df.columns, dtype=float)
    else:
        weights = c_j / c_sum

    return {
        "weights": weights,
        "normalized_matrix": norm_df,
        "std_dev": std_dev,
        "corr_matrix": corr_matrix,
        "conflict": conflict,
        "c_j": c_j,
    }


# ---------------------------------------------------------------------------
# 4. SWARA Yöntemi
# ---------------------------------------------------------------------------

def calculate_swara_weights(
    criteria_order: Sequence[str],
    sj_values: Union[Sequence[float], Mapping[str, float]],
) -> dict[str, Any]:
    """SWARA yöntemiyle uzman önem sırasına göre kriter ağırlıklarını hesaplar."""
    if not criteria_order:
        raise ValueError("criteria_order boş olamaz.")
    order = [str(c) for c in criteria_order]
    if len(set(order)) != len(order):
        raise ValueError("criteria_order içinde tekrarlayan kriter adları olmamalıdır.")

    n = len(order)

    if isinstance(sj_values, Mapping):
        s_list = []
        for idx, crit in enumerate(order):
            if crit not in sj_values:
                if idx == 0:
                    s_list.append(0.0)
                else:
                    raise ValueError(f"sj_values içinde '{crit}' kriteri eksik.")
            else:
                s_list.append(float(sj_values[crit]))
    elif isinstance(sj_values, (Sequence, np.ndarray)) and not isinstance(sj_values, (str, bytes)):
        raw_s = [float(v) for v in sj_values]
        if len(raw_s) == n:
            s_list = raw_s
        elif len(raw_s) == n - 1:
            s_list = [0.0] + raw_s
        else:
            raise ValueError(
                f"sj_values uzunluğu kriter sayısı ({n}) veya ({n - 1}) olmalıdır; "
                f"verilen uzunluk: {len(raw_s)}."
            )
    else:
        raise TypeError("sj_values liste/tuple veya dict olmalıdır.")

    if abs(s_list[0]) > 1e-12:
        raise ValueError("En önemli ilk kriterin göreceli önem farkı (s_1) 0 olmalıdır.")
    if any(val < 0 for val in s_list):
        raise ValueError("s_j değerleri negatif olamaz.")

    k_list = [1.0] + [1.0 + s for s in s_list[1:]]
    q_list = [1.0]
    for k_val in k_list[1:]:
        q_list.append(q_list[-1] / k_val)

    q_sum = sum(q_list)
    w_list = [q / q_sum for q in q_list]

    steps_df = pd.DataFrame(
        {
            "s_j": s_list,
            "k_j": k_list,
            "q_j": q_list,
            "w_j": w_list,
        },
        index=pd.Index(order, name="Kriter"),
    )
    weights = pd.Series(w_list, index=order, name="weights", dtype=float)

    return {
        "weights": weights,
        "steps": steps_df,
    }


# ---------------------------------------------------------------------------
# 5. TOPSIS Yöntemi
# ---------------------------------------------------------------------------

def calculate_topsis(
    matrix: pd.DataFrame,
    weights: Union[WeightsLike, Mapping[str, Any]],
    directions: DirectionsLike,
    epsilon: float = 1e-12,
) -> dict[str, Any]:
    """TOPSIS yöntemiyle alternatifleri ideal pozitif çözüme yakınlığına göre sıralar."""
    df = _validate_matrix(matrix)
    dir_series = _normalize_directions(directions, df.columns)
    w_series = _normalize_weights(weights, df.columns)

    norms = np.sqrt((df ** 2).sum(axis=0))
    norm_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        if norms[col] <= epsilon:
            norm_df[col] = 0.0
        else:
            norm_df[col] = df[col] / norms[col]

    weighted_df = norm_df.mul(w_series, axis=1)

    ideal_pos = pd.Series(index=df.columns, dtype=float)
    ideal_neg = pd.Series(index=df.columns, dtype=float)
    for col in df.columns:
        if dir_series[col] == "max":
            ideal_pos[col] = weighted_df[col].max()
            ideal_neg[col] = weighted_df[col].min()
        else:
            ideal_pos[col] = weighted_df[col].min()
            ideal_neg[col] = weighted_df[col].max()

    s_plus = np.sqrt(((weighted_df - ideal_pos) ** 2).sum(axis=1))
    s_minus = np.sqrt(((weighted_df - ideal_neg) ** 2).sum(axis=1))

    denom = s_plus + s_minus
    c_i = np.where(denom > epsilon, s_minus / np.maximum(denom, epsilon), 0.0)

    results_df = pd.DataFrame(
        {
            "S_plus": s_plus,
            "S_minus": s_minus,
            "C_i": c_i,
        },
        index=df.index,
    )
    results_df = results_df.sort_values(by=["C_i", "S_minus"], ascending=[False, False])
    results_df["Rank"] = np.arange(1, len(results_df) + 1)

    return {
        "results": results_df,
        "normalized_matrix": norm_df,
        "weighted_matrix": weighted_df,
        "ideal_positive": ideal_pos,
        "ideal_negative": ideal_neg,
    }


# ---------------------------------------------------------------------------
# 6. İhracat Dağıtımı
# ---------------------------------------------------------------------------

def allocate_export(
    topsis_df: Union[pd.DataFrame, Mapping[str, Any]],
    total_tons: float = 1000.0,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Toplam ihracat miktarını TOPSIS yakınlık katsayısı (C_i) oranında ülkelere dağıtır."""
    if isinstance(topsis_df, Mapping) and "results" in topsis_df:
        df = topsis_df["results"].copy()
    elif isinstance(topsis_df, pd.DataFrame):
        df = topsis_df.copy()
    else:
        raise TypeError("topsis_df bir DataFrame veya calculate_topsis çıktı sözlüğü olmalıdır.")

    if "C_i" not in df.columns:
        raise ValueError("topsis_df içinde 'C_i' sütunu bulunmalıdır.")
    if total_tons < 0:
        raise ValueError("total_tons negatif olamaz.")
    if top_n is not None and top_n < 1:
        raise ValueError("top_n en az 1 olmalıdır.")

    if "Rank" in df.columns:
        df = df.sort_values(by="Rank", ascending=True)
    else:
        df = df.sort_values(by="C_i", ascending=False)
        df["Rank"] = np.arange(1, len(df) + 1)

    selected_mask = pd.Series(True, index=df.index)
    if top_n is not None:
        cutoff = min(top_n, len(df))
        selected_mask.iloc[cutoff:] = False

    selected_scores = df.loc[selected_mask, "C_i"].clip(lower=0.0)
    score_sum = float(selected_scores.sum())

    shares = pd.Series(0.0, index=df.index, dtype=float)
    if score_sum > 0:
        shares.loc[selected_mask] = selected_scores / score_sum
    elif selected_mask.any():
        shares.loc[selected_mask] = 1.0 / int(selected_mask.sum())

    return pd.DataFrame(
        {
            "Rank": df["Rank"].astype(int),
            "C_i": df["C_i"].astype(float),
            "Selected": selected_mask,
            "Share_Pct": shares * 100.0,
            "Allocated_Tons": shares * float(total_tons),
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# 7. Duyarlılık ve Senaryo Karşılaştırma Analizi
# ---------------------------------------------------------------------------

def sensitivity_analysis(
    matrix: pd.DataFrame,
    directions: DirectionsLike,
    weight_scenarios: Mapping[str, Union[WeightsLike, Mapping[str, Any]]],
) -> pd.DataFrame:
    """Birden fazla ağırlık senaryosu için ülkelerin TOPSIS skor ve sıralama değişimlerini karşılaştırır."""
    if not weight_scenarios:
        raise ValueError("weight_scenarios en az bir ağırlık senaryosu içermelidir.")

    df = _validate_matrix(matrix)
    dir_series = _normalize_directions(directions, df.columns)

    scenario_names = list(weight_scenarios.keys())
    baseline_name = scenario_names[0]

    comparison = pd.DataFrame(index=df.index)
    rank_cols = []

    for name, w_input in weight_scenarios.items():
        topsis_res = calculate_topsis(df, w_input, dir_series)["results"]
        topsis_aligned = topsis_res.loc[df.index]
        score_col = f"{name}_Score"
        rank_col = f"{name}_Rank"
        comparison[score_col] = topsis_aligned["C_i"]
        comparison[rank_col] = topsis_aligned["Rank"].astype(int)
        rank_cols.append(rank_col)

        if name != baseline_name:
            comparison[f"{name}_vs_{baseline_name}_Diff"] = (
                comparison[f"{baseline_name}_Rank"] - comparison[rank_col]
            )

    ranks_matrix = comparison[rank_cols]
    comparison["Min_Rank"] = ranks_matrix.min(axis=1)
    comparison["Max_Rank"] = ranks_matrix.max(axis=1)
    comparison["Rank_Range"] = comparison["Max_Rank"] - comparison["Min_Rank"]
    comparison["Mean_Rank"] = ranks_matrix.mean(axis=1)

    return comparison.sort_values(
        by=[f"{baseline_name}_Rank", "Mean_Rank"], ascending=[True, True]
    )