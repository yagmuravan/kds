"""
methods.py Modülü Test ve Excel Doğrulama Betiği (test_methods.py)

Asama3_KDS_Yontemler.xlsx dosyasındaki 4 sayfanın (Entropi, CRITIC, SWARA, TOPSIS)
tamamıyla birebir sayısal doğrulama yapar.
"""

import numpy as np
import pandas as pd

from methods import (
    allocate_export,
    calculate_critic_weights,
    calculate_entropy_weights,
    calculate_swara_weights,
    calculate_topsis,
    load_decision_matrix,
    sensitivity_analysis,
)


def build_sample_dataset() -> tuple[pd.DataFrame, dict[str, str]]:
    """Asama3_KDS_Yontemler.xlsx içindeki 10 ülke x 6 kriter karar matrisi."""
    data = {
        "K1": [54163.042, 69516.625, 4453.972, 22491.345, 8941.470,
               7479.775, 4020.522, 2522.148, 6682.663, 4978.746],
        "K2": [-3.064, 0.151, -1.333, -0.672, -0.269,
               11.972, 12.982, -11.637, 7.262, -8.122],
        "K3": [8.293, 8.409, 9.661, 8.511, 7.877,
               8.927, 8.431, 8.003, 7.546, 8.178],
        "K4": [3.700, 4.100, 3.600, 3.900, 4.100,
               3.200, 3.700, 3.100, 3.900, 4.100],
        "K5": [3.000, 3.000, 3.000, 3.000, 0.000,
               2.000, 10.000, 0.000, 3.000, 3.000],
        "K6": [0.000, 0.000, 0.000, 0.000, 0.000,
               4.000, 2.000, 6.000, 0.000, 0.000],
    }
    countries = [
        "İtalya", "Almanya", "Polonya", "Fransa", "İsviçre",
        "Brezilya", "Çin", "Mısır", "İspanya", "Hollanda",
    ]
    directions = {
        "K1": "max",
        "K2": "max",
        "K3": "max",
        "K4": "max",
        "K5": "min",
        "K6": "min",
    }
    df = pd.DataFrame(data, index=pd.Index(countries, name="Ülke"))
    return df, directions


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

    # 1. Karar Matrisi Yükleme ve Doğrulama
    raw_df, raw_dirs = build_sample_dataset()
    matrix, directions = load_decision_matrix({"matrix": raw_df, "directions": raw_dirs})

    # 2. Entropi Ağırlıkları ve Excel Doğrulaması
    w_entropy = calculate_entropy_weights(matrix, directions)["weights"]
    assert np.isclose(w_entropy.sum(), 1.0)
    assert np.allclose(
        w_entropy.to_numpy(),
        [0.4683, 0.1291, 0.1371, 0.1167, 0.0669, 0.0819],
        atol=2e-4,
    ), f"Entropi ağırlık farkı: {w_entropy.to_numpy()}"

    # 3. CRITIC Ağırlıkları (ddof=1 / STDEV.S) ve Excel Doğrulaması
    critic_res = calculate_critic_weights(matrix, directions, ddof=1)
    w_critic = critic_res["weights"]
    assert np.isclose(w_critic.sum(), 1.0)
    assert np.allclose(
        critic_res["std_dev"].to_numpy(),
        [0.3549, 0.3239, 0.2775, 0.3596, 0.2749, 0.3583],
        atol=2e-4,
    )
    assert np.allclose(
        w_critic.to_numpy(),
        [0.1657, 0.1914, 0.1578, 0.1627, 0.1750, 0.1474],
        atol=2e-4,
    ), f"CRITIC ağırlık farkı: {w_critic.to_numpy()}"

    # 4. SWARA Ağırlıkları (Düşük Risk Stratejisi - SWARA.csv ile birebir)
    w_swara = calculate_swara_weights(
        criteria_order=["K6", "K1", "K3", "K2", "K5", "K4"],
        sj_values=[0.00, 0.20, 0.15, 0.20, 0.25, 0.10],
    )["weights"].reindex(matrix.columns)
    assert np.isclose(w_swara.sum(), 1.0)
    assert np.allclose(
        w_swara.to_numpy(),
        [0.2040, 0.1479, 0.1774, 0.1075, 0.1183, 0.2449],
        atol=2e-4,
    ), f"SWARA ağırlık farkı: {w_swara.to_numpy()}"

    print("=" * 80)
    print("1. KRİTER AĞIRLIKLARI (EXCEL İLE DOĞRULANMIŞ)")
    print("=" * 80)
    weights_table = pd.DataFrame(
        {"Entropi": w_entropy, "CRITIC": w_critic, "SWARA": w_swara}
    )
    print(weights_table)

    # 5. TOPSIS Skorları ve Excel Kıyaslaması
    topsis_ent = calculate_topsis(matrix, w_entropy, directions)["results"]
    topsis_crit = calculate_topsis(matrix, w_critic, directions)["results"]
    topsis_swara = calculate_topsis(matrix, w_swara, directions)["results"]

    expected_ent_ci = pd.Series(
        {
            "İtalya": 0.7018, "Almanya": 0.8329, "Polonya": 0.2185, "Fransa": 0.3583,
            "İsviçre": 0.2579, "Brezilya": 0.3026, "Çin": 0.2929, "Mısır": 0.1256,
            "İspanya": 0.2860, "Hollanda": 0.1864,
        }
    )
    expected_crit_ci = pd.Series(
        {
            "İtalya": 0.5823, "Almanya": 0.6620, "Polonya": 0.5084, "Fransa": 0.5559,
            "İsviçre": 0.5739, "Brezilya": 0.6135, "Çin": 0.5313, "Mısır": 0.3495,
            "İspanya": 0.6247, "Hollanda": 0.4285,
        }
    )
    expected_swara_ci = pd.Series(
        {
            "İtalya": 0.6906, "Almanya": 0.7587, "Polonya": 0.5593, "Fransa": 0.6191,
            "İsviçre": 0.5932, "Brezilya": 0.4809, "Çin": 0.5201, "Mısır": 0.2456,
            "İspanya": 0.6184, "Hollanda": 0.5165,
        }
    )

    assert np.allclose(topsis_ent.loc[matrix.index, "C_i"], expected_ent_ci, atol=3e-4)
    assert np.allclose(topsis_crit.loc[matrix.index, "C_i"], expected_crit_ci, atol=3e-4)
    assert np.allclose(topsis_swara.loc[matrix.index, "C_i"], expected_swara_ci, atol=3e-4)

    # 6. 1.000 Tonluk İhracat Dağıtımı ve Excel Kıyaslaması
    alloc_ent = allocate_export(topsis_ent, total_tons=1000.0)
    alloc_crit = allocate_export(topsis_crit, total_tons=1000.0)
    alloc_swara = allocate_export(topsis_swara, total_tons=1000.0)
    alloc_top5 = allocate_export(topsis_ent, total_tons=1000.0, top_n=5)

    expected_ent_tons = pd.Series(
        {
            "İtalya": 197.0, "Almanya": 233.8, "Polonya": 61.3, "Fransa": 100.6,
            "İsviçre": 72.4, "Brezilya": 84.9, "Çin": 82.2, "Mısır": 35.2,
            "İspanya": 80.3, "Hollanda": 52.3,
        }
    )
    assert np.isclose(alloc_ent["Allocated_Tons"].sum(), 1000.0)
    assert np.isclose(alloc_top5["Allocated_Tons"].sum(), 1000.0)
    assert np.allclose(alloc_ent.loc[matrix.index, "Allocated_Tons"], expected_ent_tons, atol=0.2)

    print("\n" + "=" * 80)
    print("2. 1.000 TON İHRACAT DAĞITIMI (ENTROPİ + TOPSIS)")
    print("=" * 80)
    print(alloc_ent)

    print("\n" + "=" * 80)
    print("3. İLK 5 ÜLKEYE 1.000 TON DAĞITIM")
    print("=" * 80)
    print(alloc_top5)

    # 7. Duyarlılık / Senaryo Karşılaştırma Analizi
    sens_df = sensitivity_analysis(
        matrix,
        directions,
        {"Entropi": w_entropy, "CRITIC": w_critic, "SWARA": w_swara},
    )
    print("\n" + "=" * 80)
    print("4. ÜÇ YÖNTEM KARŞILAŞTIRMASI VE DUYARLILIK ANALİZİ")
    print("=" * 80)
    print(sens_df)
    print("\n[OK] Entropi, CRITIC, SWARA, TOPSIS ve 1000 ton dağıtım doğrulamaları başarıyla geçti.")


if __name__ == "__main__":
    main()