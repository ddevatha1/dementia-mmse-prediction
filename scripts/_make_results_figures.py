"""
Generate results figures (CV-only evaluation — no held-out test set):
  1. Metrics summary table (OOF + per-fold CV)
  2. OOF Predicted vs Actual scatter
  3. Feature importance (permutation, OOF-based)
  4. OOF Residual distribution
  5. Per-fold CV R² — single vs ensemble comparison
  6. Feature-source ablation bar chart
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import json, os

OUT_DIR = "results/figures"
os.makedirs(OUT_DIR, exist_ok=True)

with open("models/optimal_lgb/metrics_summary.json") as f:
    m = json.load(f)

oof_df   = pd.read_csv("models/optimal_lgb/oof_predictions.csv")
perm_df  = pd.read_csv("models/optimal_lgb/permutation_importance.csv")
feat_df  = pd.read_csv("models/optimal_lgb/feature_importance.csv")

BLUE   = '#2980b9'
GREEN  = '#27ae60'
RED    = '#e74c3c'
ORANGE = '#e67e22'
DARK   = '#2c3e50'
LGRAY  = '#ecf0f1'

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE A  — Main results composite (2×2)
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 11))
fig.patch.set_facecolor('white')
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

# ── (0,0)  OOF Predicted vs Actual ───────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
y_true = oof_df['Actual_MMSE'].values
y_pred = oof_df['OOF_Predicted_MMSE'].values
lo, hi = min(y_true.min(), y_pred.min()) - 1, max(y_true.max(), y_pred.max()) + 1

ax1.scatter(y_true, y_pred, c=BLUE, alpha=0.72, s=55,
            edgecolors='white', lw=0.5, zorder=3)
ax1.plot([lo, hi], [lo, hi], 'k--', lw=1.4, alpha=0.5, label='Perfect prediction')
ax1.fill_between([lo, hi],
                 [lo - 3, hi - 3],
                 [lo + 3, hi + 3],
                 alpha=0.08, color=BLUE, label='±3 MMSE points')
ax1.set_xlabel('Actual MMSE', fontsize=11, fontweight='bold')
ax1.set_ylabel('Predicted MMSE (OOF)', fontsize=11, fontweight='bold')
ax1.set_title(
    f'OOF Predicted vs. Actual MMSE\n(5-Fold CV, n={len(y_true)})',
    fontsize=11.5, fontweight='bold', color=DARK
)
ax1.legend(fontsize=8.5, loc='upper left')
ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi)
ax1.set_facecolor(LGRAY)
ax1.grid(True, color='white', lw=0.8)

oof_stats = m['oof_metrics']
stats_text = (
    f"R² = {oof_stats['R2']:.3f}\n"
    f"RMSE = {oof_stats['RMSE']:.2f}\n"
    f"MAE  = {oof_stats['MAE']:.2f}\n"
    f"r    = {oof_stats['Correlation']:.3f}"
)
ax1.text(0.97, 0.05, stats_text, transform=ax1.transAxes,
         fontsize=8.5, va='bottom', ha='right',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                   alpha=0.85, edgecolor='#aaa'))

# ── (0,1)  Per-Fold CV R² — single vs ensemble ───────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
folds         = [f'Fold {i+1}' for i in range(5)]
r2s_single    = m['cv_r2_folds']
r2s_ensemble  = m.get('cv_r2_ensemble_folds', r2s_single)

x  = np.arange(len(folds))
w  = 0.35
b1 = ax2.bar(x - w/2, r2s_single,   width=w, label='Single model',
             color=BLUE, edgecolor='white', lw=0.8, zorder=3)
b2 = ax2.bar(x + w/2, r2s_ensemble, width=w, label='5-model ensemble',
             color=ORANGE, edgecolor='white', lw=0.8, zorder=3)

ax2.axhline(m['cv_r2_mean'], color=BLUE, lw=1.6, ls='--',
            label=f"Single mean={m['cv_r2_mean']:.3f}")
ax2.axhline(m['cv_r2_ensemble_mean'], color=ORANGE, lw=1.6, ls='--',
            label=f"Ensemble mean={m['cv_r2_ensemble_mean']:.3f}")

for b, v in zip(b1, r2s_single):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.003,
             f'{v:.3f}', ha='center', va='bottom', fontsize=8, color=DARK)
for b, v in zip(b2, r2s_ensemble):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.003,
             f'{v:.3f}', ha='center', va='bottom', fontsize=8, color=DARK)

ax2.set_xticks(x); ax2.set_xticklabels(folds)
ax2.set_ylabel('R²', fontsize=11, fontweight='bold')
ax2.set_title('5-Fold CV: Single vs Ensemble\n(GroupKFold, patient-grouped)',
              fontsize=11.5, fontweight='bold', color=DARK)
ax2.legend(fontsize=7.5, ncol=2)
ax2.set_facecolor(LGRAY)
ax2.grid(True, axis='y', color='white', lw=0.8)

# ── (1,0)  Permutation Importance (top 12) ───────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
top_perm = perm_df.head(12).sort_values('perm_imp')
feat_labels = [
    f.replace('demo_', '').replace('_last', '')
     .replace('_bin', ' (bin)').replace('sbert_pca', 'SBERT PC')
    for f in top_perm['feature']
]
bar_colors = []
for f in top_perm['feature']:
    if 'demo_' in f:    bar_colors.append(RED)
    elif 'sbert' in f:  bar_colors.append(GREEN)
    else:               bar_colors.append(ORANGE)

ax3.barh(feat_labels, top_perm['perm_imp'], xerr=top_perm['perm_std'],
         color=bar_colors, edgecolor='white', height=0.65,
         error_kw=dict(ecolor='#555', capsize=3, lw=1.0), zorder=3)
ax3.set_xlabel('Permutation Importance (ΔR²)', fontsize=10.5, fontweight='bold')
ax3.set_title('Feature Importance\n(Permutation, OOF avg across 5 folds, Top 12)',
              fontsize=11.5, fontweight='bold', color=DARK)
ax3.set_facecolor(LGRAY)
ax3.grid(True, axis='x', color='white', lw=0.8)

from matplotlib.patches import Patch
legend_handles = [
    Patch(facecolor=RED,    label='Clinical / Demographic'),
    Patch(facecolor=GREEN,  label='SBERT (Neural)'),
    Patch(facecolor=ORANGE, label='Linguistic'),
]
ax3.legend(handles=legend_handles, fontsize=8, loc='lower right')

# ── (1,1)  OOF Residual distribution ─────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
residuals = oof_df['Residual'].values
ax4.hist(residuals, bins=14, color=BLUE, edgecolor='white', alpha=0.85, zorder=3)
ax4.axvline(0, color=RED, lw=2.0, ls='--', label='Zero error')
ax4.axvline(residuals.mean(), color=ORANGE, lw=1.8, ls='-',
            label=f'Mean = {residuals.mean():.2f}')
ax4.set_xlabel('Residual (Actual − Predicted MMSE)', fontsize=10.5, fontweight='bold')
ax4.set_ylabel('Count', fontsize=10.5, fontweight='bold')
ax4.set_title('OOF Residual Distribution\n(5-Fold CV, all samples)',
              fontsize=11.5, fontweight='bold', color=DARK)
ax4.legend(fontsize=8.5)
ax4.set_facecolor(LGRAY)
ax4.grid(True, axis='y', color='white', lw=0.8)
ax4.text(0.97, 0.97,
         f"Std = {residuals.std():.2f}\nRMSE = {oof_stats['RMSE']:.2f}",
         transform=ax4.transAxes, fontsize=8.5, va='top', ha='right',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                   alpha=0.85, edgecolor='#aaa'))

fig.suptitle('Figure 3. Model Performance — Optimal LightGBM Ensemble (5-Fold CV)',
             fontsize=14, fontweight='bold', color=DARK, y=1.01)
plt.savefig(f"{OUT_DIR}/results_composite.png", dpi=180,
            bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: results_composite.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE B  — Metrics summary table (CV-only, no test set column)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.set_axis_off()
fig.patch.set_facecolor('white')

col_labels = [
    "Metric",
    "OOF (all samples, 5-fold CV)",
    "Single Model (per-fold avg)",
    "Ensemble (per-fold avg)",
]
rows = [
    ["R²",
     f"{oof_stats['R2']:.3f}",
     f"{m['cv_r2_mean']:.3f} ± {m['cv_r2_std']:.3f}",
     f"{m['cv_r2_ensemble_mean']:.3f} ± {m['cv_r2_ensemble_std']:.3f}"],
    ["RMSE",
     f"{oof_stats['RMSE']:.3f}", "—", "—"],
    ["MAE",
     f"{oof_stats['MAE']:.3f}", "—", "—"],
    ["Pearson r",
     f"{oof_stats['Correlation']:.3f}", "—", "—"],
    ["N samples",
     f"{m['n_total']} (all)",
     f"~{m['n_total']//5} val / fold",
     f"~{m['n_total']//5} val / fold"],
]

table = ax.table(cellText=rows, colLabels=col_labels, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.8)

header_color = '#2c3e50'
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor('#cccccc')
    if r == 0:
        cell.set_facecolor(header_color)
        cell.set_text_props(color='white', fontweight='bold')
    elif c == 0:
        cell.set_facecolor('#f0f3f4')
        cell.set_text_props(fontweight='bold', color=DARK)
    elif c == 1:
        cell.set_facecolor('#eafaf1')
        cell.set_text_props(fontweight='bold')
    elif c == 2:
        cell.set_facecolor('#eaf4fb')
    else:
        cell.set_facecolor('#fef9e7')

ax.set_title("Table 2. Summary of Cross-Validation Performance Metrics",
             fontsize=12.5, fontweight='bold', color=DARK, pad=12)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/results_metrics_table.png", dpi=180,
            bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: results_metrics_table.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE C  — Feature-source ablation (CV R² by feature group)
# ─────────────────────────────────────────────────────────────────────────────
ablation = m.get('ablation_cv_r2', {})
if ablation:
    labels = list(ablation.keys())
    means  = [ablation[l]['mean'] for l in labels]
    stds   = [ablation[l]['std']  for l in labels]
    colors = ['#3498db', '#27ae60', '#e74c3c', '#e67e22', '#8e44ad', '#2c3e50']

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(range(len(labels)), means, yerr=stds,
                  color=colors[:len(labels)], edgecolor='black', alpha=0.85,
                  capsize=5, error_kw=dict(ecolor='#555', lw=1.5), zorder=3)
    for b, v, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width()/2., b.get_height() + s + 0.005,
                f'{v:.3f}', ha='center', fontsize=9.5, fontweight='bold', color=DARK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(' (', '\n(') for l in labels], fontsize=9)
    ax.set_ylabel('CV R² (5-fold GroupKFold)', fontsize=11, fontweight='bold')
    ax.set_title('Feature Source Ablation — CV R² by Feature Group\n'
                 '(Error bars = ± 1 std across folds)',
                 fontsize=12, fontweight='bold', color=DARK)
    ax.set_facecolor(LGRAY)
    ax.grid(True, axis='y', color='white', lw=0.8)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/feature_source_ablation.png", dpi=180,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("Saved: feature_source_ablation.png")

print("\nAll results figures generated.")
