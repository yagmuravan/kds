from methods import (
    load_decision_matrix,
    calculate_entropy_weights,
    calculate_critic_weights,
    calculate_swara_weights,
    calculate_topsis,
    allocate_export,
    sensitivity_analysis,
)

# 1) Veri yükleme (DataFrame, dict, CSV veya Excel yolu verilebilir)
matrix, directions = load_decision_matrix("karar_matrisi.csv")
# Çıktı: matrix -> 10x6 float DataFrame | directions -> Series({"K1": "max", ..., "K6": "min"})

# 2) Ağırlık hesaplama (seçilen yönteme göre)
w_ent = calculate_entropy_weights(matrix, directions)["weights"]
w_crit = calculate_critic_weights(matrix, directions)["weights"]

# SWARA: Hazır strateji veya kullanıcının UI'dan seçtiği sıra + sj değerleri
w_swara_risk = calculate_swara_weights(
    criteria_order=["K6", "K1", "K3", "K2", "K5", "K4"],
    sj_values=[0.0, 0.20, 0.15, 0.20, 0.25, 0.10],
)["weights"]

w_swara_growth = calculate_swara_weights(
    criteria_order=["K2", "K3", "K1", "K5", "K4", "K6"],
    sj_values=[0.0, 0.15, 0.20, 0.20, 0.15, 0.10],
)["weights"]
# Çıktı: w_* -> index'i kriter adları olan, toplamı 1.0 olan pd.Series

# 3) TOPSIS sıralaması
topsis_out = calculate_topsis(matrix, w_ent, directions)
topsis_df = topsis_out["results"]
# topsis_df sütunları: ["S_plus", "S_minus", "C_i", "Rank"] (C_i'ye göre azalan sıralı)

# 4) İhracat dağıtımı (ör. 1000 ton, tüm ülkeler veya top_n=5)
alloc_df = allocate_export(topsis_df, total_tons=1000.0, top_n=None)
# alloc_df sütunları: ["Rank", "C_i", "Selected", "Share_Pct", "Allocated_Tons"]

# 5) Senaryo / Duyarlılık karşılaştırması (tek tabloda tüm yöntemler)
sens_df = sensitivity_analysis(
    matrix,
    directions,
    {
        "Entropi": w_ent,
        "CRITIC": w_crit,
        "SWARA_Risk": w_swara_risk,
        "SWARA_Buyume": w_swara_growth,
    },
)
# sens_df sütunları: {Senaryo}_Score, {Senaryo}_Rank, *_Diff, Min_Rank, Max_Rank, Rank_Range, Mean_Rank