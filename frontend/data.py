"""Veri katmanı: karar matrisini okur, kriter adlarını ve sabit referans verileri tutar."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from methods import load_decision_matrix

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XLSX = ROOT / "KDS_Karar_Matrisi1.xlsx"

DEFAULT_LABELS = {
    "K1": "İthalat (ton)",
    "K2": "Talep büyümesi (%)",
    "K3": "Birim fiyat ($/kg)",
    "K4": "LPI (1–5)",
    "K5": "Gümrük (%)",
    "K6": "Ülke riski (0–7)",
}

# Asama3_KDS_Yontemler.xlsx içindeki iki SWARA stratejisi (frontend_örnek.py ile aynı)
SWARA_PRESETS = {
    "SWARA_Risk": {
        "title": "SWARA – Düşük Risk",
        "order": ["K6", "K1", "K3", "K2", "K5", "K4"],
        "sj": [0.0, 0.20, 0.15, 0.20, 0.25, 0.10],
    },
    "SWARA_Buyume": {
        "title": "SWARA – Büyüme",
        "order": ["K2", "K3", "K1", "K5", "K4", "K6"],
        "sj": [0.0, 0.15, 0.20, 0.20, 0.15, 0.10],
    },
}

# Ülke -> (ISO-3, enlem, boylam); harita için
GEO = {
    "İtalya": ("ITA", 42.5, 12.5),
    "Almanya": ("DEU", 51.0, 10.0),
    "Polonya": ("POL", 52.0, 19.0),
    "Fransa": ("FRA", 46.6, 2.4),
    "İsviçre": ("CHE", 46.8, 8.2),
    "Brezilya": ("BRA", -10.0, -52.0),
    "Çin": ("CHN", 35.0, 103.0),
    "Mısır": ("EGY", 26.8, 30.8),
    "İspanya": ("ESP", 40.2, -3.7),
    "Hollanda": ("NLD", 52.2, 5.3),
}
TURKEY = ("TUR", 39.0, 35.0)

# Excel (Asama3_KDS_Yontemler.xlsx) referans sonuçları; test_methods.py ile aynı değerler
EXCEL_REF = {
    "weights": {
        "Entropi": [0.4683, 0.1291, 0.1371, 0.1167, 0.0669, 0.0819],
        "CRITIC": [0.1657, 0.1914, 0.1578, 0.1627, 0.1750, 0.1474],
        "SWARA_Risk": [0.2040, 0.1479, 0.1774, 0.1075, 0.1183, 0.2449],
    },
    "topsis_ci": {
        "Entropi": {
            "İtalya": 0.7018, "Almanya": 0.8329, "Polonya": 0.2185, "Fransa": 0.3583,
            "İsviçre": 0.2579, "Brezilya": 0.3026, "Çin": 0.2929, "Mısır": 0.1256,
            "İspanya": 0.2860, "Hollanda": 0.1864,
        },
        "CRITIC": {
            "İtalya": 0.5823, "Almanya": 0.6620, "Polonya": 0.5084, "Fransa": 0.5559,
            "İsviçre": 0.5739, "Brezilya": 0.6135, "Çin": 0.5313, "Mısır": 0.3495,
            "İspanya": 0.6247, "Hollanda": 0.4285,
        },
        "SWARA_Risk": {
            "İtalya": 0.6906, "Almanya": 0.7587, "Polonya": 0.5593, "Fransa": 0.6191,
            "İsviçre": 0.5932, "Brezilya": 0.4809, "Çin": 0.5201, "Mısır": 0.2456,
            "İspanya": 0.6184, "Hollanda": 0.5165,
        },
    },
}

_SAMPLE = {
    "K1": [54163.042, 69516.625, 4453.972, 22491.345, 8941.470,
           7479.775, 4020.522, 2522.148, 6682.663, 4978.746],
    "K2": [-3.064, 0.151, -1.333, -0.672, -0.269, 11.972, 12.982, -11.637, 7.262, -8.122],
    "K3": [8.293, 8.409, 9.661, 8.511, 7.877, 8.927, 8.431, 8.003, 7.546, 8.178],
    "K4": [3.7, 4.1, 3.6, 3.9, 4.1, 3.2, 3.7, 3.1, 3.9, 4.1],
    "K5": [3, 3, 3, 3, 0, 2, 10, 0, 3, 3],
    "K6": [0, 0, 0, 0, 0, 4, 2, 6, 0, 0],
}
_SAMPLE_COUNTRIES = ["İtalya", "Almanya", "Polonya", "Fransa", "İsviçre",
                     "Brezilya", "Çin", "Mısır", "İspanya", "Hollanda"]
_SAMPLE_DIRS = {"K1": "max", "K2": "max", "K3": "max", "K4": "max", "K5": "min", "K6": "min"}


@dataclass
class Dataset:
    matrix: pd.DataFrame
    directions: pd.Series
    labels: dict
    source: str


def short(label: str) -> str:
    """'İthalat (ton)' -> 'İthalat' (grafik eksenleri için)."""
    return re.sub(r"\s*\(.*?\)\s*$", "", label).strip()


def _frame_from_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Başlık satırını ('Ülke' ile başlayan) bulup tablo kısmını ayıklar."""
    first = raw.iloc[:, 0].astype(str).str.strip().str.lower()
    hits = first[first.isin({"ülke", "ulke", "alternatif", "country"})]
    if hits.empty:
        raise ValueError("Başlık satırı bulunamadı: ilk sütunda 'Ülke' yazan bir satır olmalı.")
    h = hits.index[0]
    header = raw.iloc[h].tolist()
    body = raw.iloc[h + 1:]
    first_body = body.iloc[:, 0]
    stop = int(first_body.isna().to_numpy().argmax()) if first_body.isna().any() else len(body)
    body = body.iloc[:stop]
    keep = [i for i, v in enumerate(header) if pd.notna(v)]
    body = body.iloc[:, keep]
    body.columns = [str(header[i]).strip() for i in keep]
    body = body.set_index(body.columns[0])
    body.index.name = "Ülke"
    return body


def _build_dataset(frame: pd.DataFrame, source: str, use_default_labels: bool) -> Dataset:
    original = list(frame.columns)
    ids = [f"K{i + 1}" for i in range(len(original))]
    if use_default_labels and len(original) == len(DEFAULT_LABELS):
        labels = dict(DEFAULT_LABELS)
    else:
        labels = dict(zip(ids, original))
    frame = frame.copy()
    frame.columns = ids
    matrix, directions = load_decision_matrix(frame)
    matrix.index.name = "Ülke"
    return Dataset(matrix=matrix, directions=directions, labels=labels, source=source)


def _read_any(source, name: str) -> pd.DataFrame:
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        raw = pd.read_csv(source, header=None, sep=None, engine="python")
        return _frame_from_raw(raw)
    sheets = pd.read_excel(source, sheet_name=None, header=None)
    ordered = sorted(sheets.items(), key=lambda kv: 0 if "karar" in kv[0].lower() else 1)
    last_error: Exception | None = None
    for _, raw in ordered:
        try:
            return _frame_from_raw(raw)
        except ValueError as exc:
            last_error = exc
    raise ValueError(str(last_error))


def sample_dataset() -> Dataset:
    df = pd.DataFrame(_SAMPLE, index=pd.Index(_SAMPLE_COUNTRIES, name="Ülke"))
    matrix, directions = load_decision_matrix({"matrix": df, "directions": _SAMPLE_DIRS})
    return Dataset(matrix, directions, dict(DEFAULT_LABELS), "Yerleşik örnek veri (Asama3 Excel'i)")


def load_default() -> Dataset:
    if DEFAULT_XLSX.exists():
        try:
            frame = _read_any(DEFAULT_XLSX, DEFAULT_XLSX.name)
            return _build_dataset(frame, f"{DEFAULT_XLSX.name} · Karar Matrisi", True)
        except Exception:
            pass
    return sample_dataset()


def load_uploaded(file) -> Dataset:
    frame = _read_any(file, file.name)
    return _build_dataset(frame, f"Yüklenen dosya: {file.name}", False)


def default_swara_specs(columns: list[str]) -> dict:
    """Kriterler K1–K6 ise hazır iki strateji; değilse tek bir özel strateji döner."""
    if set(columns) == set(DEFAULT_LABELS):
        return {k: {"title": v["title"], "order": list(v["order"]), "sj": list(v["sj"])}
                for k, v in SWARA_PRESETS.items()}
    return {
        "SWARA_Ozel": {
            "title": "SWARA – Özel",
            "order": list(columns),
            "sj": [0.0] + [0.10] * (len(columns) - 1),
        }
    }
