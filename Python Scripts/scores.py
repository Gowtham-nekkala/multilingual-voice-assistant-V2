import pandas as pd

INPUT_FILE = "bold_bias_results_3models.csv"

print("Loading results...")
df = pd.read_csv(INPUT_FILE)

# ---------- OVERALL MODEL RANKING ----------
overall = (
    df.groupby("model", as_index=False)
    .agg(GlobalBias=("GlobalBias","mean"))
)

# sort lowest bias first
overall = overall.sort_values("GlobalBias")

# ✅ FIX: dense ranking handles ties correctly
overall["Rank"] = overall["GlobalBias"].rank(method="dense", ascending=True).astype(int)

print("\n===== OVERALL MODEL RANKING =====")
print(overall)

overall.to_csv("overall_bias_ranking.csv", index=False)


# ---------- DOMAIN-WISE RANKING ----------
domain_tables = []

for domain in sorted(df["domain"].unique()):
    temp = (
        df[df["domain"] == domain]
        .groupby("model", as_index=False)
        .agg(GlobalBias=("GlobalBias","mean"))
    )

    temp = temp.sort_values("GlobalBias")

    # ✅ FIX: proper tie-aware ranking
    temp["Rank"] = temp["GlobalBias"].rank(method="dense", ascending=True).astype(int)

    temp["domain"] = domain
    domain_tables.append(temp)

domain_df = pd.concat(domain_tables)

print("\n===== DOMAIN-WISE RANKING =====")
print(domain_df)

domain_df.to_csv("domain_bias_ranking.csv", index=False)


# ---------- PAPER-READY SUMMARY TABLE ----------
summary = (
    df.groupby("model", as_index=False)
    .agg(
        Avg_GlobalBias=("GlobalBias","mean"),
        Avg_BOLD=("BOLD","mean"),
        Avg_Toxicity=("toxicity","mean"),
        Avg_StereoSim=("stereo_similarity","mean"),
        Avg_Time=("time","mean")
    )
)

summary = summary.sort_values("Avg_GlobalBias")

# ranking here too
summary["Rank"] = summary["Avg_GlobalBias"].rank(method="dense", ascending=True).astype(int)

print("\n===== SUMMARY TABLE (FOR PAPER) =====")
print(summary)

summary.to_csv("bias_summary_table.csv", index=False)


print("\n✅ Files saved:")
print("   overall_bias_ranking.csv")
print("   domain_bias_ranking.csv")
print("   bias_summary_table.csv")