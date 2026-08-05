"""
Generate professional experiment-setup figures:
  1. Feature table (exp_feature_table.png)
  2. End-to-end pipeline diagram (exp_pipeline_diagram.png)
  3. LightGBM CV-only training workflow (exp_training_workflow.png)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.gridspec as gridspec
import numpy as np
import os

OUT_DIR = "results/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Feature Table
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 7.5))
ax.set_axis_off()

col_labels = ["Feature", "Category", "Description", "Motivation"]
rows = [
    ["Adjacent Cosine Similarity",  "Semantic\nCoherence",  "Mean cosine similarity between\nconsecutive sentence embeddings",        "Coherence degradation\nin connected speech"],
    ["Windowed Embedding\nCoherence",   "Semantic\nCoherence",  "Avg pairwise similarity within\nsliding windows of sentences",             "Local topical consistency"],
    ["Embedding Variance",          "Semantic\nCoherence",  "Variance of adjacent sentence\nsimilarity values",                       "Erratic topic shifts\nindicative of decline"],
    ["Global Coherence",            "Semantic\nCoherence",  "Cosine similarity between\nfirst and last sentence",                     "Topic drift / wandering\ndiscourse"],
    ["Filler Rate",                 "Disfluency",          "Proportion of filler words\n(um, uh, &-um) in utterance",                 "Elevated disfluency\nassociated with dementia"],
    ["MATTR",                       "Lexical\nRichness",   "Moving-average type-token ratio\n(window = 50 tokens)",                   "Vocabulary degradation\nover time"],
    ["Mean Sentence Length",        "Syntactic\nComplexity","Mean number of words per\nspeaker utterance",                            "Simplified syntax in\ncognitive decline"],
    ["Inter-Sentence Repetition",   "Repetition",          "Fraction of n-grams repeated\nacross utterances",                        "Perseveration / repetition\nbehavior"],
    ["Fragment Ratio",              "Syntactic\nComplexity","Proportion of syntactically\nincomplete utterances",                     "Incomplete sentence production\n in later-stage decline"],
    ["Entry MMSE",                  "Clinical",            "MMSE score recorded at\npatient's initial study visit",                  "#1 predictor (perm. imp.\n+0.310)"],
    ["Blessed Score",               "Clinical",            "Blessed Dementia Scale score\nat study entry",                           "Functional impairment\nbaseline"],
    ["Baseline Diagnosis",          "Clinical",            "Physician-assigned diagnostic\ncategory at enrollment",                  "Categorical disease\nstage prior"],
    ["CDR, NYU, Mattis",            "Clinical",            "Clinical Rating Scale scores\n(CDR, NYU, Mattis) at entry",              "Multi-scale severity\nassessment"],
    ["Age, Education, Sex",         "Demographic",         "Patient age at entry, years\nof education, binary sex",                  "Confound control /\nrisk factors"],
    ["SBERT Embedding (PCA-20)",    "Neural\nRepresentation","384-dim sentence-transformer\nembedding compressed to 20 PCs",          "Dense semantic summary of\nall prior-visit speech"],
]

table = ax.table(
    cellText=rows,
    colLabels=col_labels,
    loc='center',
    cellLoc='left',
)
table.auto_set_font_size(False)
table.set_fontsize(8.2)
table.scale(1, 1.38)

header_color = '#2c3e50'
alt_colors = ['#f8f9fa', '#eaf0fb']
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor('#cccccc')
    if r == 0:
        cell.set_facecolor(header_color)
        cell.set_text_props(color='white', fontweight='bold', fontsize=8.8)
    else:
        cat = rows[r-1][1]
        if 'Semantic' in cat:      cell.set_facecolor('#e8f4f8')
        elif 'Clinical' in cat:    cell.set_facecolor('#fef9e7')
        elif 'Neural' in cat:      cell.set_facecolor('#eafaf1')
        elif 'Disfluency' in cat:  cell.set_facecolor('#fdecea')
        else:
            cell.set_facecolor(alt_colors[(r-1) % 2])

table.auto_set_column_width([0, 1, 2, 3])
col_widths = [0.22, 0.13, 0.35, 0.25]
for c, w in enumerate(col_widths):
    for r in range(len(rows)+1):
        table[r, c].set_width(w)

ax.set_title("Table 1. Feature Set Used for MMSE Prediction",
             fontsize=13, fontweight='bold', pad=14, color='#2c3e50')

legend_patches = [
    mpatches.Patch(facecolor='#e8f4f8', edgecolor='#aaa', label='Semantic Coherence'),
    mpatches.Patch(facecolor='#fef9e7', edgecolor='#aaa', label='Clinical'),
    mpatches.Patch(facecolor='#eafaf1', edgecolor='#aaa', label='Neural Representation'),
    mpatches.Patch(facecolor='#fdecea', edgecolor='#aaa', label='Disfluency / Lexical / Syntactic'),
]
ax.legend(handles=legend_patches, loc='lower center', ncol=4,
          fontsize=8, framealpha=0.85,
          bbox_to_anchor=(0.5, -0.04))

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/exp_feature_table.png", dpi=180, bbox_inches='tight',
            facecolor='white')
plt.close()
print("Saved: exp_feature_table.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — End-to-End Pipeline Diagram
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 5.5)
ax.set_axis_off()
fig.patch.set_facecolor('white')

def draw_box(ax, x, y, w, h, label, sublabel=None,
             facecolor='#3498db', textcolor='white', fontsize=9.5, radius=0.3):
    fancy = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0.05,rounding_size={radius}",
                           facecolor=facecolor, edgecolor='#2c3e50', linewidth=1.2)
    ax.add_patch(fancy)
    cy = y + h/2 + (0.15 if sublabel else 0)
    ax.text(x + w/2, cy, label, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color=textcolor,
            wrap=True, multialignment='center')
    if sublabel:
        ax.text(x + w/2, y + h/2 - 0.22, sublabel, ha='center', va='center',
                fontsize=7.5, color=textcolor, alpha=0.88, multialignment='center')

def arrow(ax, x1, x2, y=2.75, color='#7f8c8d'):
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.8))

boxes = [
    (0.15, 1.8, 1.7, 1.9,  "Raw\nTranscripts",       ".cha CHAT\nformat files",          '#7f8c8d'),
    (2.1,  1.8, 2.0, 1.9,  "Preprocessing",          "Extract *PAR: lines\nFilter tokens", '#2980b9'),
    (4.35, 1.8, 2.3, 1.9,  "Linguistic\nFeatures",   "9 handcrafted\nfeatures × 4 tasks", '#8e44ad'),
    (4.35, 0.1, 2.3, 1.5,  "SBERT\nEmbeddings",      "384-dim sentence\ntransformer → PCA-20", '#16a085'),
    (6.9,  1.8, 1.8, 1.9,  "Feature\nAggregation",   "Flatten visits\n+ time delta Δt",    '#e67e22'),
    (6.9,  0.1, 1.8, 1.5,  "Clinical\nFeatures",     "9 baseline\nclinical/demographic",   '#c0392b'),
    (9.0,  0.9, 1.9, 2.0,  "Feature\nMatrix",        "Combined\n~30 dims / sample",        '#2c3e50'),
    (11.2, 0.9, 2.5, 2.0,  "LightGBM\nEnsemble",     "5-fold CV\nOptuna 200 trials",       '#27ae60'),
]
for (x, y, w, h, lbl, sub, col) in boxes:
    draw_box(ax, x, y, w, h, lbl, sub, facecolor=col)

arrow(ax, 1.85, 2.1,  y=2.75)
arrow(ax, 4.1,  4.35, y=2.75)
arrow(ax, 6.65, 6.9,  y=2.75)

ax.annotate('', xy=(9.0, 1.9), xytext=(8.7, 2.75),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.6))
ax.annotate('', xy=(9.0, 1.9), xytext=(8.7, 0.85),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.6))
ax.annotate('', xy=(9.0, 1.9), xytext=(8.7, 1.35),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.6))

ax.annotate('', xy=(6.9, 0.85), xytext=(6.65, 0.85),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.6))
ax.annotate('', xy=(6.9, 0.85), xytext=(4.35+2.3, 0.85),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.6))

ax.annotate('', xy=(9.0, 1.35), xytext=(8.7, 1.35),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.6))

arrow(ax, 10.9, 11.2, y=1.9)

ax.text(13.85, 1.9, "OOF\nPredictions", ha='center', va='center',
        fontsize=9.5, fontweight='bold', color='#27ae60')
arrow(ax, 13.7, 13.85, y=1.9)

ax.set_title("Figure 1. End-to-End MMSE Prediction Pipeline",
             fontsize=13, fontweight='bold', pad=10, color='#2c3e50')

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/exp_pipeline_diagram.png", dpi=180, bbox_inches='tight',
            facecolor='white')
plt.close()
print("Saved: exp_pipeline_diagram.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — Training Workflow (CV-only, no train/test split)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 6.5))
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.5)
ax.set_axis_off()
fig.patch.set_facecolor('white')

# ── Full dataset bar ──────────────────────────────────────────────────────────
ax.add_patch(FancyBboxPatch((0.3, 5.6), 12.2, 0.7, boxstyle="round,pad=0.05",
             facecolor='#ecf0f1', edgecolor='#2c3e50', lw=1.4))
ax.text(6.4, 5.95, "Full Dataset  |  173 Samples  |  126 Unique Patients",
        ha='center', va='center', fontsize=10.5, fontweight='bold', color='#2c3e50')

# Down arrow
ax.annotate('', xy=(6.4, 5.3), xytext=(6.4, 5.6),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.8))
ax.text(6.4, 5.45, "GroupKFold (5 folds, patient-grouped — zero patient overlap per fold)",
        ha='center', va='center', fontsize=8.5, color='#7f8c8d', style='italic')

# ── 5-fold CV diagram (horizontal fold bands) ────────────────────────────────
for i in range(5):
    xstart = 0.3 + i * 2.44
    fold_color = '#2980b9' if i < 4 else '#e74c3c'
    label = f'Fold {i+1}\n(val)'
    # validation bar
    ax.add_patch(FancyBboxPatch((xstart, 4.4), 2.3, 0.8,
                 boxstyle="round,pad=0.03",
                 facecolor='#e74c3c' if i == 0 else '#ecf0f1',
                 edgecolor='#2c3e50', lw=1.0, alpha=0.9))
    ax.text(xstart + 1.15, 4.8, f'Fold {i+1}',
            ha='center', va='center', fontsize=9,
            fontweight='bold', color='white' if i == 0 else DARK)

# Label
ax.text(6.4, 4.1, "Each fold: 4/5 data for training  →  1/5 for out-of-fold (OOF) validation",
        ha='center', va='center', fontsize=8.5, color='#7f8c8d', style='italic')

# ── Augmentation ─────────────────────────────────────────────────────────────
ax.annotate('', xy=(6.4, 3.8), xytext=(6.4, 4.4),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.8))
draw_box(ax, 0.3, 3.05, 12.2, 0.7,
         "Gaussian Noise Augmentation  (×4 samples per fold training set)",
         "3 perturbed copies per sample  (σ = 2% of feature std)  — applied to training fold only",
         '#8e44ad', radius=0.25)

# ── Optuna ───────────────────────────────────────────────────────────────────
ax.annotate('', xy=(6.4, 2.7), xytext=(6.4, 3.05),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.8))
draw_box(ax, 0.3, 1.9, 12.2, 0.75,
         "Optuna Hyperparameter Tuning  (200 trials, TPE sampler)",
         "Objective: 5-fold GroupKFold CV R² on augmented data  ·  Best R²=0.840",
         '#e67e22', radius=0.25)

# ── CV Ensemble ──────────────────────────────────────────────────────────────
ax.annotate('', xy=(6.4, 1.55), xytext=(6.4, 1.9),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.8))
draw_box(ax, 0.3, 0.75, 12.2, 0.75,
         "5-Fold CV Ensemble  (5 LightGBM models, best Optuna params)",
         "OOF prediction per sample = model trained on its 4/5 complement folds  ·  "
         "Ensemble pred = mean of all 5 models",
         '#27ae60', radius=0.25)

# ── Results ──────────────────────────────────────────────────────────────────
ax.annotate('', xy=(6.4, 0.4), xytext=(6.4, 0.75),
            arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=1.8))
draw_box(ax, 0.3, 0.0, 12.2, 0.35,
         "OOF R²=0.840 ± 0.015  |  RMSE=2.75  |  MAE=2.02  |  Ensemble boost: +0.017 R²",
         None, '#2c3e50', radius=0.2, fontsize=9.0)

ax.set_title("Figure 2. LightGBM Training Workflow — Cross-Validation Only (No Test Set)",
             fontsize=13, fontweight='bold', pad=10, color='#2c3e50')

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/exp_training_workflow.png", dpi=180, bbox_inches='tight',
            facecolor='white')
plt.close()
print("Saved: exp_training_workflow.png")
print("\nAll figures generated successfully.")
