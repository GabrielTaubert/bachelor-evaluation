"""
Bachelor Thesis Analysis Script
Performs:
  1. Mann-Whitney U-Tests (KI vs. Kontroll / Laien vs. Experten)
  2. Spearman correlation matrix
"""

import pandas as pd
import numpy as np
from scipy import stats

# Load data
FILE = "Probandentest_Bachelorarbeit_Evaluationsdaten_weiter_ausgefüllt.ods"
master = pd.read_excel(FILE, engine="odf", sheet_name="Master")
fragen = pd.read_excel(FILE, engine="odf", sheet_name="Eigener Fragebogen")

# Convert time string to seconds
def time_to_seconds(t_str):
    parts = str(t_str).replace("min", "").split()
    minutes = int(parts[0])
    seconds = int(parts[1]) if len(parts) > 1 else 0
    return minutes * 60 + seconds

master["Zeit_sek"] = master["Zeit"].apply(time_to_seconds)

# Assign groups and merge demographics
master["Gruppe"] = np.where(master["ProbandenNr"] % 2 != 0, "KI", "Kontroll")

df = master.merge(
    fragen[["ProbandenNr", "Alter", "Finanzwissen", "KI-Nutzung"]],
    on="ProbandenNr",
    how="left"
)

# Outlier exclusion (P5 NASA-TLX score)
df.loc[df["ProbandenNr"] == 5, "NASA_Score"] = np.nan

# Helper function for Mann-Whitney U Test
def run_mwu_test(series_a, series_b, metric_name):
    a, b = series_a.dropna(), series_b.dropna()
    n_total = len(a) + len(b)

    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
    z_val = abs(stats.norm.ppf(p_val / 2))
    r_effect = z_val / np.sqrt(n_total)

    return {
        "Metric": metric_name,
        "n_A": len(a), "M_A": a.mean(), "SD_A": a.std(),
        "n_B": len(b), "M_B": b.mean(), "SD_B": b.std(),
        "U": u_stat, "p": p_val, "r": r_effect
    }

# Split data into subgroups
ki = df[df["Gruppe"] == "KI"]
kontroll = df[df["Gruppe"] == "Kontroll"]

laien = ki[ki["Finanzwissen"] <= 2]
experten = ki[ki["Finanzwissen"] >= 3]

# Run statistical tests
results_t1 = [
    run_mwu_test(ki["Zeit_sek"], kontroll["Zeit_sek"], "Time (s)"),
    run_mwu_test(ki["SUS_Score"], kontroll["SUS_Score"], "SUS-Score"),
    run_mwu_test(ki["NASA_Score"], kontroll["NASA_Score"], "NASA-TLX")
]

results_t2 = [
    run_mwu_test(laien["Zeit_sek"], experten["Zeit_sek"], "Time (s)"),
    run_mwu_test(laien["SUS_Score"], experten["SUS_Score"], "SUS-Score"),
    run_mwu_test(laien["NASA_Score"], experten["NASA_Score"], "NASA-TLX")
]

# Print MWU Summaries
print("\n--- Test 1: KI (A) vs. Kontroll (B) ---")
print(pd.DataFrame(results_t1).round(3).to_string(index=False))

print("\n--- Test 2: Laien (A) vs. Experten (B) within KI ---")
print(pd.DataFrame(results_t2).round(3).to_string(index=False))

# 8. Spearman Correlation Matrix
print("\n--- Spearman Correlation Matrix ---")

# Select and rename columns for a cleaner output
corr_cols = {
    "Zeit_sek": "Time(s)", "SUS_Score": "SUS", "NASA_Score": "NASA",
    "Finanzwissen": "Fin.Know", "Alter": "Age",
    "KI-Nutzung": "AI_Use", "Wie oft gechatted?": "Chat_Freq"
}
corr_df = df[list(corr_cols.keys())].rename(columns=corr_cols)

# Calculate rho (correlation coefficient)
rho_matrix = corr_df.corr(method="spearman").round(3)

# Calculate p-values and format with significance stars (*)
formatted_matrix = rho_matrix.astype(str)
cols = corr_df.columns

for r in cols:
    for c in cols:
        if r != c:
            valid = corr_df[[r, c]].dropna()
            if len(valid) > 2:
                _, p_val = stats.spearmanr(valid[r], valid[c])
                if p_val < 0.05:
                    formatted_matrix.loc[r, c] += "*"
            else:
                formatted_matrix.loc[r, c] = "NaN"

print(formatted_matrix.to_string())
print("* p < .05")