"""
Dataset Visualization Script — DementiaBank Pitt Corpus
Generates and saves all figures to results/figures/
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter
from pathlib import Path

# ── Setup ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 130, "font.size": 11, "axes.titlesize": 13})

ROOT = Path(__file__).parent.parent
FIGURES_DIR = ROOT / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────
with open(ROOT / "data" / "training_samples.json") as f:
    samples = json.load(f)

df_visits = pd.read_csv(
    ROOT / "data" / "patient_visits_dataframe.csv",
    usecols=["patient_id", "visit_number", "date_of_visit",
             "time_since_last_visit", "mmse_score"]
)
df_visits["date_of_visit"] = pd.to_datetime(df_visits["date_of_visit"])
df_visits["year"] = df_visits["date_of_visit"].dt.year

with open(ROOT / "data" / "sequence_list.json") as f:
    seqs = json.load(f)

# ── Diagnostic groups ──────────────────────────────────────────────────
pitt_root = ROOT / "Pitt"
ctrl_ids, dem_ids = set(), set()
for cha_file in (pitt_root / "Control" / "cookie").glob("*.cha"):
    ctrl_ids.add(int(cha_file.stem.split("-")[0]))
for cha_file in (pitt_root / "Dementia" / "cookie").glob("*.cha"):
    dem_ids.add(int(cha_file.stem.split("-")[0]))

def group_label(pid):
    if pid in ctrl_ids:  return "Control"
    if pid in dem_ids:   return "Dementia"
    return "Unknown"

df_visits["group"] = df_visits["patient_id"].apply(group_label)

labels        = [s["label"] for s in samples]
input_lengths = [len(s["input"]) for s in samples]
patient_ids   = [s["patient_id"] for s in samples]
all_delta_t   = [v["delta_t"] for s in samples for v in s["input"] if v["delta_t"] > 0]

df_samples = pd.DataFrame({
    "patient_id":   patient_ids,
    "mmse":         labels,
    "seq_len":      input_lengths,
    "target_visit": [s["target_visit_number"] for s in samples],
    "target_date":  pd.to_datetime([s["target_date"] for s in samples]),
})
df_samples["group"]    = df_samples["patient_id"].apply(group_label)
df_samples["impaired"] = df_samples["mmse"].apply(
    lambda x: "Impaired (MMSE < 24)" if x < 24 else "Normal (MMSE ≥ 24)"
)
palette_grp = {"Control": "#55A868", "Dementia": "#C44E52", "Unknown": "#AAAAAA"}

# ══════════════════════════════════════════════════════════════════════
# FIGURE 1 — MMSE Distributions
# ══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("MMSE Score Distributions", fontsize=15, fontweight="bold")

ax = axes[0]
sns.histplot(df_visits["mmse_score"], bins=20, kde=True, ax=ax,
             color="#4C72B0", edgecolor="white", linewidth=0.5)
ax.axvline(24, color="crimson", linestyle="--", linewidth=1.5, label="Threshold (24)")
ax.axvline(df_visits["mmse_score"].mean(), color="darkorange", linestyle=":",
           linewidth=1.5, label=f"Mean ({df_visits['mmse_score'].mean():.1f})")
ax.set_title("All Visit MMSE Scores\n(n=461 visits, 288 patients)")
ax.set_xlabel("MMSE Score"); ax.set_ylabel("Count")
ax.legend(fontsize=9)

ax = axes[1]
for grp, color in [("Control", "#55A868"), ("Dementia", "#C44E52")]:
    data = df_visits[df_visits["group"] == grp]["mmse_score"]
    sns.kdeplot(data, ax=ax, label=f"{grp} (n={len(data)})", color=color,
                fill=True, alpha=0.35, linewidth=2)
ax.axvline(24, color="crimson", linestyle="--", linewidth=1.5)
ax.set_title("MMSE Distribution\nby Diagnostic Group")
ax.set_xlabel("MMSE Score"); ax.set_ylabel("Density"); ax.legend(fontsize=9)

ax = axes[2]
group_order = ["Control", "Dementia"]
sns.boxplot(data=df_visits[df_visits["group"].isin(group_order)],
            x="group", y="mmse_score", hue="group", order=group_order,
            palette={"Control": "#55A868", "Dementia": "#C44E52"},
            width=0.45, ax=ax, linewidth=1.5, legend=False,
            flierprops=dict(marker="o", markerfacecolor="gray", markersize=4))
sns.stripplot(data=df_visits[df_visits["group"].isin(group_order)],
              x="group", y="mmse_score", hue="group", order=group_order,
              palette={"Control": "#55A868", "Dementia": "#C44E52"},
              size=3, alpha=0.4, jitter=True, ax=ax, legend=False)
ax.axhline(24, color="crimson", linestyle="--", linewidth=1.5, label="Threshold (24)")
ax.set_title("MMSE Score by Group\n(box + strip plot)")
ax.set_xlabel("Diagnostic Group"); ax.set_ylabel("MMSE Score"); ax.legend(fontsize=9)

plt.tight_layout()
out = FIGURES_DIR / "dataset_1_mmse_distributions.png"
plt.savefig(out, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 2 — Categorical Distributions
# ══════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
fig.suptitle("Categorical & Count Distributions", fontsize=15, fontweight="bold")

ax0 = fig.add_subplot(gs[0, 0])
impaired_n = (df_samples["mmse"] < 24).sum()
normal_n   = (df_samples["mmse"] >= 24).sum()
ax0.pie([impaired_n, normal_n],
        labels=[f"Impaired\n(MMSE < 24)\nn={impaired_n}", f"Normal\n(MMSE ≥ 24)\nn={normal_n}"],
        autopct="%1.1f%%", colors=["#C44E52", "#55A868"],
        startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2))
ax0.set_title(f"Cognitive Status\n(n={len(df_samples)} training samples)")

ax1 = fig.add_subplot(gs[0, 1])
grp_counts = df_visits[df_visits["group"].isin(["Control","Dementia"])]["group"].value_counts()
ax1.pie(grp_counts.values,
        labels=[f"{g}\nn={n}" for g, n in grp_counts.items()],
        autopct="%1.1f%%", colors=["#55A868", "#C44E52"],
        startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2))
ax1.set_title(f"Diagnostic Group\n(n={grp_counts.sum()} patient visits)")

ax2 = fig.add_subplot(gs[0, 2])
vpc = df_visits.groupby("patient_id").size().value_counts().sort_index()
bars = ax2.bar(vpc.index.astype(str), vpc.values,
               color=sns.color_palette("Blues_d", len(vpc)), edgecolor="white")
for bar, val in zip(bars, vpc.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.set_title("Visits per Patient\n(288 patients total)")
ax2.set_xlabel("Number of Visits"); ax2.set_ylabel("Number of Patients")

ax3 = fig.add_subplot(gs[1, 0])
seq_counts = Counter(input_lengths)
keys = sorted(seq_counts.keys()); vals = [seq_counts[k] for k in keys]
bars = ax3.bar([str(k) for k in keys], vals,
               color=sns.color_palette("Purples_d", len(keys)), edgecolor="white")
for bar, val in zip(bars, vals):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
ax3.set_title("Input Sequence Lengths\n(# prior visits per training sample)")
ax3.set_xlabel("# Prior Visits"); ax3.set_ylabel("# Samples")

ax4 = fig.add_subplot(gs[1, 1])
tv_counts = Counter(df_samples["target_visit"].tolist())
keys2 = sorted(tv_counts.keys()); vals2 = [tv_counts[k] for k in keys2]
bars = ax4.bar([str(k) for k in keys2], vals2,
               color=sns.color_palette("Oranges_d", len(keys2)), edgecolor="white")
for bar, val in zip(bars, vals2):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
             str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
ax4.set_title("Target Visit Number Distribution\n(training samples)")
ax4.set_xlabel("Visit Number"); ax4.set_ylabel("# Samples")

ax5 = fig.add_subplot(gs[1, 2])
year_counts = df_visits["year"].value_counts().sort_index()
ax5.bar(year_counts.index.astype(str), year_counts.values,
        color=sns.color_palette("YlGn", len(year_counts)), edgecolor="white")
ax5.set_title("Visits per Year\n(full dataset)")
ax5.set_xlabel("Year"); ax5.set_ylabel("# Visits")
ax5.tick_params(axis="x", rotation=45)

plt.savefig(FIGURES_DIR / "dataset_2_categorical_distributions.png", bbox_inches="tight")
plt.close()
print(f"Saved: {FIGURES_DIR / 'dataset_2_categorical_distributions.png'}")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 3 — Scatter plots & Correlation heatmap
# ══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Relationships & Correlations", fontsize=15, fontweight="bold")

ax = axes[0]
for grp, sub in df_samples.groupby("group"):
    ax.scatter(sub["target_visit"] + np.random.uniform(-0.12, 0.12, len(sub)),
               sub["mmse"], alpha=0.55, s=30, label=grp,
               color=palette_grp.get(grp, "#999"))
ax.axhline(24, color="crimson", linestyle="--", linewidth=1.2, label="Threshold")
ax.set_xticks([2, 3, 4, 5])
ax.set_title("Target Visit Number vs MMSE\n(jittered)"); ax.legend(fontsize=9)
ax.set_xlabel("Target Visit Number"); ax.set_ylabel("MMSE Score")

ax = axes[1]
for grp, sub in df_samples.groupby("group"):
    ax.scatter(sub["seq_len"] + np.random.uniform(-0.1, 0.1, len(sub)),
               sub["mmse"], alpha=0.55, s=30, label=grp,
               color=palette_grp.get(grp, "#999"))
ax.axhline(24, color="crimson", linestyle="--", linewidth=1.2, label="Threshold")
ax.set_xticks([1, 2, 3, 4])
ax.set_title("Input Sequence Length vs MMSE\n(jittered)"); ax.legend(fontsize=9)
ax.set_xlabel("# Prior Visits in Input"); ax.set_ylabel("MMSE Score")

ax = axes[2]
corr_df = df_visits[["visit_number", "year", "mmse_score", "time_since_last_visit"]].copy()
corr_df.columns = ["Visit #", "Year", "MMSE", "Days Since\nLast Visit"]
corr_matrix = corr_df.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            ax=ax, square=True, linewidths=0.5,
            annot_kws={"size": 11}, vmin=-1, vmax=1)
ax.set_title("Correlation Heatmap\n(numerical features)")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "dataset_3_relationships.png", bbox_inches="tight")
plt.close()
print(f"Saved: {FIGURES_DIR / 'dataset_3_relationships.png'}")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 4 — Feature & Delta-T Distributions
# ══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Feature & Inter-Visit Temporal Spacing", fontsize=15, fontweight="bold")

ax = axes[0]
sns.histplot(all_delta_t, bins=30, kde=True, ax=ax,
             color="#4C72B0", edgecolor="white", linewidth=0.4)
ax.axvline(np.mean(all_delta_t), color="darkorange", linestyle="--", linewidth=1.5,
           label=f"Mean: {np.mean(all_delta_t):.0f} days")
ax.set_title(f"Inter-Visit Gap Δt (days)\n(n={len(all_delta_t)} non-baseline visits)")
ax.set_xlabel("Days Since Previous Visit"); ax.set_ylabel("Count"); ax.legend(fontsize=9)

ax = axes[1]
delta_years = [d / 365.25 for d in all_delta_t]
sns.histplot(delta_years, bins=20, kde=True, ax=ax,
             color="#DD8452", edgecolor="white", linewidth=0.4)
ax.set_title("Inter-Visit Gap (Years)\n(Δt ÷ 365.25)")
ax.set_xlabel("Years Since Previous Visit"); ax.set_ylabel("Count")

ax = axes[2]
tasks = ["Cookie", "Fluency", "Recall", "Sentence"]
x = np.arange(len(tasks))
ax.bar(x, [9]*4,   label="Handcrafted (9)",    color="#4C72B0", edgecolor="white")
ax.bar(x, [384]*4, bottom=[9]*4, label="SBERT Embed. (384)", color="#55A868", edgecolor="white")
ax.set_xticks(x); ax.set_xticklabels(tasks)
ax.set_title("Feature Dims per Task\n(4 tasks × 393 = 1,572 total per visit)")
ax.set_xlabel("Speech Task"); ax.set_ylabel("Feature Dimensions"); ax.legend(fontsize=9)
for xi in x:
    ax.text(xi, 393 + 6, "393", ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "dataset_4_feature_temporal.png", bbox_inches="tight")
plt.close()
print(f"Saved: {FIGURES_DIR / 'dataset_4_feature_temporal.png'}")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 5 — Longitudinal MMSE Trajectories
# ══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Longitudinal MMSE Trajectories Over Time", fontsize=15, fontweight="bold")

df_sorted = df_visits.sort_values(["patient_id", "date_of_visit"])
multi_visit_pids = df_sorted.groupby("patient_id").filter(lambda x: len(x) >= 2)["patient_id"].unique()

ax = axes[0]
for pid in multi_visit_pids:
    pt = df_sorted[df_sorted["patient_id"] == pid].sort_values("date_of_visit")
    grp = pt["group"].iloc[0]
    ax.plot(pt["visit_number"], pt["mmse_score"],
            color=palette_grp.get(grp, "#AAAAAA"), alpha=0.3, linewidth=1.0,
            marker="o", markersize=2.5)
for grp, color in [("Control", "#1a7a40"), ("Dementia", "#8b0000")]:
    sub = df_sorted[(df_sorted["group"] == grp) & (df_sorted["patient_id"].isin(multi_visit_pids))]
    mean_traj = sub.groupby("visit_number")["mmse_score"].mean()
    ax.plot(mean_traj.index, mean_traj.values, color=color, linewidth=3,
            marker="D", markersize=6, label=f"{grp} mean", zorder=5)
ax.axhline(24, color="crimson", linestyle="--", linewidth=1.2, label="Threshold")
ax.set_xticks([1,2,3,4,5])
ax.set_title(f"Spaghetti Plot\n({len(multi_visit_pids)} patients with ≥2 visits)")
ax.set_xlabel("Visit Number"); ax.set_ylabel("MMSE Score"); ax.legend(fontsize=9)

ax = axes[1]
for grp, color, fc in [("Control","#1a7a40","#b3e8c4"), ("Dementia","#8b0000","#f5b3b3")]:
    sub = df_visits[df_visits["group"] == grp]
    stats = sub.groupby("visit_number")["mmse_score"].agg(["mean","std","count"])
    ax.plot(stats.index, stats["mean"], color=color, linewidth=2.5,
            marker="o", markersize=6, label=f"{grp} (n={int(stats['count'].sum())})")
    ax.fill_between(stats.index, stats["mean"]-stats["std"], stats["mean"]+stats["std"],
                    alpha=0.2, color=fc)
ax.axhline(24, color="crimson", linestyle="--", linewidth=1.2, label="Threshold (24)")
ax.set_xticks([1,2,3,4,5])
ax.set_title("Mean ± 1 SD Trajectories\nby Diagnostic Group")
ax.set_xlabel("Visit Number"); ax.set_ylabel("Mean MMSE Score"); ax.legend(fontsize=9)

ax = axes[2]
delta_rows = []
for pid, pt_df in df_sorted.groupby("patient_id"):
    pt_df = pt_df.sort_values("visit_number").reset_index(drop=True)
    baseline = pt_df.loc[0, "mmse_score"]
    grp = pt_df["group"].iloc[0]
    for _, row in pt_df.iterrows():
        delta_rows.append({"visit_number": row["visit_number"],
                           "delta_mmse": row["mmse_score"] - baseline, "group": grp})
df_delta = pd.DataFrame(delta_rows)
for grp, color, fc in [("Control","#1a7a40","#b3e8c4"), ("Dementia","#8b0000","#f5b3b3")]:
    stats = df_delta[df_delta["group"] == grp].groupby("visit_number")["delta_mmse"].agg(["mean","std"])
    ax.plot(stats.index, stats["mean"], color=color, linewidth=2.5, marker="o", markersize=6, label=grp)
    ax.fill_between(stats.index, stats["mean"]-stats["std"], stats["mean"]+stats["std"],
                    alpha=0.2, color=fc)
ax.axhline(0, color="gray", linestyle="--", linewidth=1.2, label="No change")
ax.set_xticks([1,2,3,4,5])
ax.set_title("MMSE Change from Baseline\n(Δ from Visit 1 per patient)")
ax.set_xlabel("Visit Number"); ax.set_ylabel("ΔMMSE (from Visit 1)"); ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "dataset_5_longitudinal_trajectories.png", bbox_inches="tight")
plt.close()
print(f"Saved: {FIGURES_DIR / 'dataset_5_longitudinal_trajectories.png'}")

print("\nAll figures saved to results/figures/")
