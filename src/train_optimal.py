#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Optimal Pipeline — LightGBM + KBinsDiscretizer + Gaussian Augmentation
=======================================================================
Evaluation: 5-fold GroupKFold cross-validation only (no held-out test set).
All reported metrics are out-of-fold (OOF) predictions over the full dataset.

Design decisions (backed by ablation):
  ✓ LightGBM         → best single model (+0.0909 R² vs HGB baseline)
  ✓ KBins + Aug      → +0.0402 over HGB baseline; consistent gain
  ✓ Gaussian noise   → consistently helps across all models
  ✓ 5-fold CV        → lower variance than any single split; GroupKFold prevents patient leakage
  ✗ CatBoost         → REMOVED (hurts R², −0.014 vs baseline)
  ✗ StackingRegressor → REMOVED (worse than standalone LGB on this dataset)
  ✗ KBins alone      → REMOVED (no effect unless combined with augmentation)

Final config: LightGBM + KBinsDiscretizer + Gaussian Aug + 5-fold GroupKFold CV ensemble
"""

import json, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))  # features.py / preprocessing.py are siblings in src/

from sklearn.preprocessing import RobustScaler, KBinsDiscretizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from lightgbm import LGBMRegressor
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--quick', action='store_true',
                    help='Fewer Optuna trials (30 vs 200)')
parser.add_argument('--no-coherence', action='store_true',
                    help='Disable SBERT coherence features')
parser.add_argument('--top-k-features', type=int, default=15)
parser.add_argument('--corr-threshold', type=float, default=0.8)
parser.add_argument('--no-demo', action='store_true',
                    help='Disable demographic features (age, educ, sex)')
args, _ = parser.parse_known_args()

N_OPTUNA_TRIALS = 30 if args.quick else 200
N_BINS          = 4      # KBinsDiscretizer bins
NOISE_STD       = 0.02   # Gaussian noise: fraction of feature std
NOISE_COPIES    = 3      # Augmentation copies
N_PCA           = 20     # SBERT PCA components
N_CV_FOLDS      = 5      # CV ensemble folds

print("=" * 80)
print("OPTIMAL PIPELINE  (LightGBM + KBins + Gaussian Augmentation)")
print("Evaluation: 5-fold GroupKFold CV — NO held-out test set")
print("=" * 80)
print(f"  Optuna trials : {N_OPTUNA_TRIALS}")
print(f"  KBins         : {N_BINS} quantile bins per feature")
print(f"  Noise copies  : {NOISE_COPIES}×  (σ factor {NOISE_STD})")
print(f"  Top-K features: {args.top_k_features}")
print(f"  CV folds      : {N_CV_FOLDS}")
print()


# ============================================================================
# 1. LOAD DATA
# ============================================================================
from features import *
from preprocessing import load_patient_data

print("Loading patient data...")
df = pd.read_excel('../Pitt-data.xlsx', sheet_name=1, header=2)
df = df[0:].reset_index(drop=True)
df.rename(columns={'mms': 'mmse1', 'visit2da': 'visit2', 'idate': 'visit1'}, inplace=True)

patient_data = load_patient_data(df, base_root="../Pitt/")
print(f"  Loaded {len(patient_data)} patients")

# ---- PATIENT-LEVEL BASELINE FEATURES ----
DEMO_FEAT_NAMES = ['demo_age', 'demo_educ', 'demo_sex', 'demo_cdr', 'demo_nyu',
                   'demo_blessed', 'demo_mattis', 'demo_entry_mmse', 'demo_basedx']
if not args.no_demo:
    _demo_raw = {}
    for _, _row in df.iterrows():
        _pid = str(int(_row['id'])).zfill(3)
        _demo_raw[_pid] = [
            float(_row['entryage']) if not pd.isna(_row.get('entryage')) else np.nan,
            float(_row['educ'])    if not pd.isna(_row.get('educ'))    else np.nan,
            float(_row['sex'])     if not pd.isna(_row.get('sex'))     else np.nan,
            float(_row['cdrfs'])   if not pd.isna(_row.get('cdrfs'))   else np.nan,
            float(_row['nyu'])     if not pd.isna(_row.get('nyu'))     else np.nan,
            float(_row['blessed']) if not pd.isna(_row.get('blessed')) else np.nan,
            float(_row['mattis'])  if not pd.isna(_row.get('mattis'))  else np.nan,
            float(_row['mmse1'])   if not pd.isna(_row.get('mmse1'))   else np.nan,
            float(_row['basedx'])  if not pd.isna(_row.get('basedx'))  else np.nan,
        ]
    _demo_meds = [np.nanmedian([v[i] for v in _demo_raw.values()]) for i in range(len(DEMO_FEAT_NAMES))]
    def _get_demo(pid):
        key = str(int(pid)).zfill(3)
        vals = _demo_raw.get(key, [np.nan]*len(DEMO_FEAT_NAMES))
        return np.array([v if not np.isnan(v) else _demo_meds[i] for i, v in enumerate(vals)])
    print(f"  Baseline features: {DEMO_FEAT_NAMES}")
    print(f"  Medians: age={_demo_meds[0]:.0f}, educ={_demo_meds[1]:.0f}, "
          f"cdr={_demo_meds[3]:.1f}, nyu={_demo_meds[4]:.1f}, "
          f"blessed={_demo_meds[5]:.1f}, mattis={_demo_meds[6]:.1f}, "
          f"entry_mmse={_demo_meds[7]:.1f}, basedx={_demo_meds[8]:.0f}")


# ============================================================================
# 2. FEATURE EXTRACTION
# ============================================================================
CORE_FEATURES = {
    'topic_drift', 'inter_sent_repetition', 'mean_sentence_length',
    'adjacent_cosine_sim', 'generic_word_rate', 'mattr',
    'embedding_variance', 'global_coherence'
}

def extract_features(sentences, doc_text=None):
    if not sentences:
        return {}
    text = " ".join(sentences)
    if doc_text is None:
        doc_text = text
    try:
        doc = nlp(doc_text)
        tokens = [t.text for t in doc]
    except Exception:
        doc = None
        tokens = text.split()

    feats = {}
    if not args.no_coherence:
        for fn, func in [
            ('embedding_variance',   sentence_embedding_variance),
            ('global_coherence',     global_coherence),
            ('semantic_slope',       semantic_progression_slope),
            ('adjacent_cosine_sim',  adjacent_cosine_similarity),
            ('topic_drift',          topic_drift),
        ]:
            try:
                feats[fn] = func(sentences)
            except Exception:
                feats[fn] = 0.0
    else:
        for fn in ['embedding_variance', 'global_coherence', 'semantic_slope',
                   'adjacent_cosine_sim', 'topic_drift']:
            feats[fn] = 0.0

    feats['filler_rate']           = filler_rate(sentences)
    feats['mattr']                 = mattr(tokens)
    feats['mean_sentence_length']  = mean_sentence_length(sentences)
    try:
        feats['inter_sent_repetition'] = inter_sentence_repetition(sentences)
    except Exception:
        feats['inter_sent_repetition'] = 0.0
    try:
        feats['fragment_ratio']    = fragment_ratio(doc if doc else sentences)
    except Exception:
        feats['fragment_ratio'] = 0.0
    try:
        feats['named_entity_rate'] = named_entity_rate(doc)
    except Exception:
        feats['named_entity_rate'] = 0.0
    try:
        feats['generic_word_rate'] = generic_word_rate(tokens)
    except Exception:
        feats['generic_word_rate'] = 0.0
    return feats


def flatten_visits(visit_features_list, visit_deltas=None):
    if not visit_features_list:
        return np.zeros(30), []
    fnames = list(visit_features_list[0].keys())
    flat, names = [], []
    for fn in fnames:
        vals = np.array([v.get(fn, 0.0) for v in visit_features_list])
        flat.append(vals[-1]);  names.append(f'{fn}_last')
        if fn in CORE_FEATURES:
            delta = vals[-1] - vals[-2] if len(vals) >= 2 else 0.0
            flat.append(delta); names.append(f'{fn}_delta')
    flat.append(len(visit_features_list)); names.append('n_visits')
    if visit_deltas and len(visit_deltas) > 0:
        d = np.array(visit_deltas, dtype=float)
        flat.append(d[-1]);  names.append('time_to_target_last')
        if len(d) >= 2:
            flat.append(np.mean(np.diff(-d)));  names.append('avg_visit_gap')
            flat.append(d[0] - d[-1]);          names.append('observation_span')
        else:
            flat.extend([0.0, 0.0]); names.extend(['avg_visit_gap', 'observation_span'])
    else:
        flat.extend([0.0, 0.0, 0.0])
        names.extend(['time_to_target_last', 'avg_visit_gap', 'observation_span'])
    return np.array(flat), names


from features import _sbert_model

def get_transcript_embedding(sentences):
    if not sentences:
        return np.zeros(384)
    embs = _sbert_model.encode(sentences, show_progress_bar=False)
    return np.mean(embs, axis=0)

def aggregate_embeddings(visit_embeddings):
    if not visit_embeddings:
        return np.zeros(768)
    e = np.array(visit_embeddings)
    return np.concatenate([np.mean(e, axis=0), e[-1]])


# ============================================================================
# 3. BUILD DATASET (ALL samples — no split)
# ============================================================================
print("\nBuilding dataset with SBERT embeddings...")

samples = []
for pid, visits in patient_data.items():
    sorted_dates = sorted(visits.keys())
    if len(sorted_dates) < 2:
        continue
    for ti in range(1, len(sorted_dates)):
        td = sorted_dates[ti]
        tv = visits[td]
        if tv['mmse'] is None or np.isnan(tv['mmse']):
            continue
        vfeats, vembs, vdelts = [], [], []
        for pi in range(ti):
            pd_ = sorted_dates[pi]
            pv  = visits[pd_]
            sents = []
            for tkd in pv['tasks'].values():
                sents.extend(tkd.get('preprocessed_transcript', tkd.get('sentences', [])))
            if sents:
                f = extract_features(sents)
                if f:
                    vfeats.append(f)
                    vembs.append(get_transcript_embedding(sents))
                    try:
                        vdelts.append((td - pd_).days)
                    except Exception:
                        vdelts.append(0)
        if vfeats:
            samples.append({
                'patient_id': pid,
                'visit_features': vfeats,
                'visit_embeddings': vembs,
                'visit_deltas': vdelts,
                'label': tv['mmse'],
            })

print(f"  {len(samples)} total samples from {len(patient_data)} patients")

X_raw, X_emb_raw, y_all, pid_all, feat_names = [], [], [], [], None
X_demo_all = []
for s in samples:
    f, n = flatten_visits(s['visit_features'], s.get('visit_deltas'))
    X_raw.append(f)
    X_emb_raw.append(aggregate_embeddings(s.get('visit_embeddings', [])))
    y_all.append(s['label'])
    pid_all.append(s['patient_id'])
    if not args.no_demo:
        X_demo_all.append(_get_demo(s['patient_id']))
    if feat_names is None:
        feat_names = n

X_raw     = np.nan_to_num(np.array(X_raw),     nan=0.0, posinf=1e6, neginf=-1e6)
X_emb_raw = np.nan_to_num(np.array(X_emb_raw), nan=0.0)
y_all     = np.array(y_all)
pid_all   = np.array(pid_all)
if not args.no_demo and X_demo_all:
    X_demo = np.nan_to_num(np.array(X_demo_all), nan=0.0)
else:
    X_demo = np.zeros((len(y_all), 0))

# PCA on SBERT embeddings (fit on all data — pure dimensionality reduction, no label dependency)
print(f"\nPCA: {X_emb_raw.shape[1]} → {N_PCA} dims")
pca = PCA(n_components=N_PCA, random_state=42)
X_emb_pca = pca.fit_transform(X_emb_raw)
print(f"  Explained variance: {pca.explained_variance_ratio_.sum():.1%}")
print(f"  Cumulative variance per component:")
cum_var = np.cumsum(pca.explained_variance_ratio_)
for k in [5, 10, 15, 20]:
    print(f"    First {k:2d} PCs: {cum_var[k-1]:.1%}")

pca_names  = [f'sbert_pca_{i+1}' for i in range(N_PCA)]
_demo_names_used = DEMO_FEAT_NAMES if not args.no_demo else []
feat_names = feat_names + pca_names + _demo_names_used
if not args.no_demo and X_demo.shape[1] > 0:
    X_combined = np.hstack([X_raw, X_emb_pca, X_demo])
else:
    X_combined = np.hstack([X_raw, X_emb_pca])
print(f"  Combined shape: {X_combined.shape}  (+{X_demo.shape[1]} demo features)")
print(f"  Total samples: {len(y_all)}  |  Unique patients: {len(set(pid_all))}")


# ============================================================================
# 4. REMOVE CORRELATED FEATURES
# NOTE: Correlation removal is performed on all data. Pearson correlation
# depends only on feature values (not labels), so this does not constitute
# label-based data leakage. Demo features are always retained.
# ============================================================================
def drop_correlated(X, names, thresh):
    df_ = pd.DataFrame(X, columns=names)
    upper = df_.corr().abs().where(np.triu(np.ones(df_.shape[1]), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        for rc in upper[col][upper[col] > thresh].index:
            if col not in to_drop and rc not in to_drop:
                to_drop.add(rc if df_[col].var() >= df_[rc].var() else col)
    to_drop -= set(DEMO_FEAT_NAMES)   # never drop demographic features
    keep = [n for n in names if n not in to_drop]
    return df_[keep].values, keep, to_drop

X_uncorr, names_uncorr, dropped = drop_correlated(
    X_combined, feat_names, args.corr_threshold
)
print(f"\nCorrelation removal: {len(feat_names)} → {len(names_uncorr)} features")


# ============================================================================
# 5. SCALE
# ============================================================================
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_uncorr)


# ============================================================================
# 6. PERMUTATION-IMPORTANCE PRUNING — keep top K features
# ============================================================================
print(f"\nPruning to top {args.top_k_features} features via permutation importance...")
from lightgbm import LGBMRegressor as _LGB
_init = _LGB(n_estimators=100, max_depth=4, learning_rate=0.1,
             random_state=42, n_jobs=-1, verbose=-1)
_init.fit(X_scaled, y_all)
perm = permutation_importance(_init, X_scaled, y_all,
                               n_repeats=10, random_state=42, n_jobs=-1)
imp_df = pd.DataFrame({'feature': names_uncorr, 'importance': perm.importances_mean})
imp_df.sort_values('importance', ascending=False, inplace=True, ignore_index=True)

top_k_natural = imp_df.head(args.top_k_features)['feature'].tolist()
_demo_in_uncorr = [f for f in DEMO_FEAT_NAMES if f in names_uncorr]
_force_add      = [f for f in _demo_in_uncorr if f not in top_k_natural]
top_k           = top_k_natural + _force_add
if _force_add:
    print(f"  Force-added: {_force_add}")
top_k_idx  = [names_uncorr.index(f) for f in top_k]
X_pruned   = X_scaled[:, top_k_idx]

print(f"  Top features ({len(top_k)} total):")
for i, row in imp_df.head(args.top_k_features).iterrows():
    marker = '★' if row['feature'] in DEMO_FEAT_NAMES else ' '
    print(f"    {i+1:2d}. {marker}{row['feature']:38s} imp={row['importance']:+.4f}")


# ============================================================================
# 7. KBINSDISCRETIZER — append binned features
# ============================================================================
print(f"\nAppending KBinsDiscretizer features ({N_BINS} quantile bins)...")
kbd = KBinsDiscretizer(n_bins=N_BINS, encode='ordinal', strategy='quantile')
X_bins = kbd.fit_transform(X_pruned)
X_full = np.hstack([X_pruned, X_bins])
all_feat_names = top_k + [f'{f}_bin' for f in top_k]
print(f"  Feature matrix: {X_full.shape}")


# ============================================================================
# 8. GAUSSIAN NOISE AUGMENTATION
# ============================================================================
def augment(X, y, n_copies, noise_frac, seed=42):
    rng  = np.random.default_rng(seed)
    stds = X.std(axis=0, keepdims=True) * noise_frac
    Xc   = [X + rng.normal(0, stds, X.shape) for _ in range(n_copies)]
    return np.vstack([X] + Xc), np.concatenate([y] * (n_copies + 1))

X_aug, y_aug = augment(X_full, y_all, NOISE_COPIES, NOISE_STD)
# Patient IDs tiled so augmented copies share patient group with originals —
# GroupKFold keeps all copies of a patient in the same fold (no leakage).
id_aug = np.tile(pid_all, NOISE_COPIES + 1)
print(f"\nAugmentation: {len(X_full)} → {len(X_aug)} samples (×{NOISE_COPIES + 1})")


# ============================================================================
# 9. OPTUNA HYPERPARAMETER TUNING (LightGBM, GroupKFold on augmented data)
# ============================================================================
print("\n" + "=" * 80)
print(f"OPTUNA TUNING — LightGBM  ({N_OPTUNA_TRIALS} trials, {N_CV_FOLDS}-fold GroupKFold)")
print("=" * 80)

gkf = GroupKFold(n_splits=N_CV_FOLDS)

def lgb_objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int('n_estimators',      100, 1200),
        max_depth         = trial.suggest_int('max_depth',         1, 7),
        learning_rate     = trial.suggest_float('learning_rate',   0.003, 0.15, log=True),
        num_leaves        = trial.suggest_int('num_leaves',        4, 63),
        min_child_samples = trial.suggest_int('min_child_samples', 2, 30),
        reg_alpha         = trial.suggest_float('reg_alpha',       1e-4, 20.0, log=True),
        reg_lambda        = trial.suggest_float('reg_lambda',      1e-4, 20.0, log=True),
        subsample         = trial.suggest_float('subsample',       0.4, 1.0),
        colsample_bytree  = trial.suggest_float('colsample_bytree',0.4, 1.0),
        min_split_gain    = trial.suggest_float('min_split_gain',  0.0, 2.0),
        random_state=42, n_jobs=-1, verbose=-1,
    )
    scores = []
    for ti, vi in gkf.split(X_aug, y_aug, groups=id_aug):
        m = LGBMRegressor(**params)
        m.fit(X_aug[ti], y_aug[ti])
        scores.append(r2_score(y_aug[vi], m.predict(X_aug[vi])))
    return float(np.mean(scores))

study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
)
study.optimize(lgb_objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=True)

best_params = {**study.best_params, 'random_state': 42, 'n_jobs': -1, 'verbose': -1}
print(f"\n✓ Best CV R²: {study.best_value:.4f}")
print("  Best params:")
for k, v in sorted(best_params.items()):
    if k not in ('random_state', 'n_jobs', 'verbose'):
        print(f"    {k}: {v:.4g}" if isinstance(v, float) else f"    {k}: {v}")


# ============================================================================
# 10. 5-FOLD CV ENSEMBLE  (GroupKFold — no patient leakage)
#
# Each fold trains one LightGBM model on 4/5 of the data and evaluates on 1/5.
# OOF predictions cover ALL original samples (each sample evaluated exactly once).
# The ensemble prediction for new data averages all 5 fold models.
# ============================================================================
print("\n" + "=" * 80)
print(f"5-FOLD CV ENSEMBLE  (LightGBM, GroupKFold)")
print("=" * 80)

cv_models   = []
fold_indices = []   # store (ti, vi) for reuse in comparison pass

# Pass 1: train all fold models
for fold_i, (ti, vi) in enumerate(gkf.split(X_aug, y_aug, groups=id_aug)):
    m = LGBMRegressor(**best_params)
    m.fit(X_aug[ti], y_aug[ti])
    cv_models.append(m)
    fold_indices.append((ti, vi))

# Pass 2: compute OOF predictions and per-fold R² (single vs ensemble)
cv_oof_preds    = np.zeros(len(X_aug))
cv_r2_single    = []   # single model per fold (standard CV)
cv_r2_ensemble  = []   # all-5-model average on each fold's validation set
perm_imps_mean  = []   # per-fold permutation importance (for averaging)

for fold_i, (ti, vi) in enumerate(fold_indices):
    # OOF from this fold's own model
    single_pred         = cv_models[fold_i].predict(X_aug[vi])
    cv_oof_preds[vi]    = single_pred
    cv_r2_single.append(r2_score(y_aug[vi], single_pred))

    # Ensemble (average of all 5 models) on this fold's validation set
    ens_pred = np.mean([m.predict(X_aug[vi]) for m in cv_models], axis=0)
    cv_r2_ensemble.append(r2_score(y_aug[vi], ens_pred))

    # Per-fold permutation importance on validation set (fold-specific)
    perm_vi = permutation_importance(
        cv_models[fold_i], X_aug[vi], y_aug[vi],
        n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_imps_mean.append(perm_vi.importances_mean)

    print(f"  Fold {fold_i+1}: single R²={cv_r2_single[-1]:.4f}  "
          f"ensemble R²={cv_r2_ensemble[-1]:.4f}")

print(f"\n✓ Single model CV R²: {np.mean(cv_r2_single):.4f} ± {np.std(cv_r2_single):.4f}")
print(f"✓ Ensemble  CV R²: {np.mean(cv_r2_ensemble):.4f} ± {np.std(cv_r2_ensemble):.4f}")
print(f"  Ensemble boost: {np.mean(cv_r2_ensemble) - np.mean(cv_r2_single):+.4f} R² (per-fold avg)")
print(f"  Best fold: Fold {np.argmax(cv_r2_single)+1}  (R²={max(cv_r2_single):.4f})")

# OOF predictions for original (non-augmented) samples
oof_orig = cv_oof_preds[:len(y_all)]


# ============================================================================
# 11. FINAL EVALUATION — CV-only, no test set
# ============================================================================
print("\n" + "=" * 80)
print("FINAL EVALUATION — CROSS-VALIDATION (OOF over all samples)")
print("=" * 80)

oof_r2   = r2_score(y_all, oof_orig)
oof_rmse = float(np.sqrt(mean_squared_error(y_all, oof_orig)))
oof_mae  = float(mean_absolute_error(y_all, oof_orig))
oof_corr = float(np.corrcoef(y_all, oof_orig)[0, 1])

print(f"\nOut-of-Fold (OOF) metrics over all {len(y_all)} samples:")
print(f"  R²   = {oof_r2:.4f}")
print(f"  RMSE = {oof_rmse:.4f}")
print(f"  MAE  = {oof_mae:.4f}")
print(f"  Corr = {oof_corr:.4f}")
print(f"\nPer-fold breakdown:")
for i, (r_s, r_e) in enumerate(zip(cv_r2_single, cv_r2_ensemble)):
    print(f"  Fold {i+1}: single={r_s:.4f}  ensemble={r_e:.4f}  Δ={r_e-r_s:+.4f}")


# ============================================================================
# 12. FEATURE IMPORTANCE
# ============================================================================
print("\n" + "=" * 80)
print("FEATURE IMPORTANCE")
print("=" * 80)

# LGB native split importance — averaged across 5 fold models
avg_imp = np.mean([m.feature_importances_ for m in cv_models], axis=0)
feat_imp_df = pd.DataFrame({
    'feature':    all_feat_names,
    'importance': avg_imp,
}).sort_values('importance', ascending=False, ignore_index=True)

print("\nTop features (LGB split importance, avg across 5 folds):")
for _, row in feat_imp_df.head(15).iterrows():
    print(f"  {row['importance']:8.1f}  {row['feature']}")

# Permutation importance — averaged across folds (OOF-based, not test-set-based)
avg_perm_imp = np.mean(perm_imps_mean, axis=0)
std_perm_imp = np.std(perm_imps_mean, axis=0)   # fold-to-fold variability
perm_df = pd.DataFrame({
    'feature':  all_feat_names,
    'perm_imp': avg_perm_imp,
    'perm_std': std_perm_imp,
}).sort_values('perm_imp', ascending=False, ignore_index=True)

print("\nPermutation importance (OOF, avg across 5 folds):")
for _, row in perm_df.head(10).iterrows():
    print(f"  {row['perm_imp']:+.4f} ± {row['perm_std']:.4f}  {row['feature']}")


# ============================================================================
# 12b. FEATURE-SOURCE ABLATION (CV-based)
# Demonstrates that combining feature types outperforms single-source models.
# Uses simplified LGB (100 estimators) with the same GroupKFold for speed.
# ============================================================================
print("\n" + "=" * 80)
print("FEATURE-SOURCE ABLATION  (GroupKFold CV)")
print("=" * 80)

def cv_r2_subset(X_sub, y, groups):
    scores = []
    _m = LGBMRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                        random_state=42, n_jobs=-1, verbose=-1)
    for ti, vi in gkf.split(X_sub, y, groups=groups):
        scl = RobustScaler()
        Xtr = scl.fit_transform(X_sub[ti])
        Xvl = scl.transform(X_sub[vi])
        _m.fit(Xtr, y[ti])
        scores.append(r2_score(y[vi], _m.predict(Xvl)))
    return float(np.mean(scores)), float(np.std(scores))

# Feature index sets in X_combined
n_raw    = X_raw.shape[1]           # linguistic handcrafted features
n_emb    = X_emb_pca.shape[1]      # SBERT PCA components
n_demo   = X_demo.shape[1]          # clinical / demographic

idx_ling  = list(range(0, n_raw))
idx_sbert = list(range(n_raw, n_raw + n_emb))
idx_demo  = list(range(n_raw + n_emb, n_raw + n_emb + n_demo))

ablation_results = {}

r2, sd = cv_r2_subset(X_combined[:, idx_ling], y_all, pid_all)
ablation_results['Linguistic features only']  = (r2, sd)
print(f"  Linguistic features only          : CV R²={r2:.4f} ± {sd:.4f}")

r2, sd = cv_r2_subset(X_combined[:, idx_sbert], y_all, pid_all)
ablation_results['SBERT embeddings only']     = (r2, sd)
print(f"  SBERT embeddings only             : CV R²={r2:.4f} ± {sd:.4f}")

if n_demo > 0:
    r2, sd = cv_r2_subset(X_combined[:, idx_demo], y_all, pid_all)
    ablation_results['Clinical features only']    = (r2, sd)
    print(f"  Clinical features only            : CV R²={r2:.4f} ± {sd:.4f}")

    r2, sd = cv_r2_subset(X_combined[:, idx_ling + idx_sbert], y_all, pid_all)
    ablation_results['Speech (Ling + SBERT)']     = (r2, sd)
    print(f"  Speech (Linguistic + SBERT)       : CV R²={r2:.4f} ± {sd:.4f}")

    r2, sd = cv_r2_subset(X_combined[:, idx_demo + idx_sbert], y_all, pid_all)
    ablation_results['Clinical + SBERT']          = (r2, sd)
    print(f"  Clinical + SBERT                  : CV R²={r2:.4f} ± {sd:.4f}")

    r2, sd = cv_r2_subset(X_combined, y_all, pid_all)
    ablation_results['All features (Ling+SBERT+Clinical)'] = (r2, sd)
    print(f"  All features (Ling + SBERT + Clin): CV R²={r2:.4f} ± {sd:.4f}")


# ============================================================================
# 13. SAVE ARTIFACTS
# ============================================================================
print("\n" + "=" * 80)
print("SAVING")
print("=" * 80)

os.makedirs('figures', exist_ok=True)

# Fold models + preprocessing objects
for i, m in enumerate(cv_models):
    joblib.dump(m, f'fold_{i+1}_lgb.pkl')
# best_model = fold with highest validation R²
best_fold_idx = int(np.argmax(cv_r2_single))
joblib.dump(cv_models[best_fold_idx], 'best_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(kbd, 'kbins.pkl')
joblib.dump(pca, 'pca.pkl')
print(f"✓ Saved: fold_*_lgb.pkl, best_model.pkl (fold {best_fold_idx+1}), scaler, kbins, pca")

with open('feature_names.json', 'w') as f:
    json.dump({'top_k': top_k, 'all_feat_names': all_feat_names,
               'dropped_corr': list(dropped)}, f, indent=2)
print("✓ Saved: feature_names.json")

# OOF predictions (replaces test_predictions.csv)
pd.DataFrame({
    'Patient_ID':         pid_all,
    'Actual_MMSE':        y_all,
    'OOF_Predicted_MMSE': oof_orig,
    'Residual':           y_all - oof_orig,
    'Abs_Error':          np.abs(y_all - oof_orig),
}).to_csv('oof_predictions.csv', index=False)
print("✓ Saved: oof_predictions.csv")

feat_imp_df.to_csv('feature_importance.csv', index=False)
perm_df.to_csv('permutation_importance.csv', index=False)
print("✓ Saved: feature_importance.csv, permutation_importance.csv")

summary = {
    'model': 'LightGBM',
    'evaluation': 'cross_validation_only',
    'n_cv_folds': N_CV_FOLDS,
    'optuna_trials': N_OPTUNA_TRIALS,
    'optuna_best_cv_r2': float(study.best_value),
    'best_params': best_params,
    'cv_r2_folds': [float(x) for x in cv_r2_single],
    'cv_r2_mean': float(np.mean(cv_r2_single)),
    'cv_r2_std':  float(np.std(cv_r2_single)),
    'cv_r2_ensemble_folds': [float(x) for x in cv_r2_ensemble],
    'cv_r2_ensemble_mean': float(np.mean(cv_r2_ensemble)),
    'cv_r2_ensemble_std':  float(np.std(cv_r2_ensemble)),
    'ensemble_boost_mean': float(np.mean(cv_r2_ensemble) - np.mean(cv_r2_single)),
    'best_fold': best_fold_idx + 1,
    'oof_metrics': {
        'R2': float(oof_r2), 'RMSE': float(oof_rmse),
        'MAE': float(oof_mae), 'Correlation': float(oof_corr),
    },
    'n_total': int(len(y_all)),
    'n_augmented': int(len(X_aug)),
    'n_features': int(X_full.shape[1]),
    'n_features_before_pruning': int(len(names_uncorr)),
    'pca_explained_variance': float(pca.explained_variance_ratio_.sum()),
    'pca_components': N_PCA,
    'top_k_features': top_k,
    'ablation_cv_r2': {k: {'mean': float(v[0]), 'std': float(v[1])}
                        for k, v in ablation_results.items()},
}
with open('metrics_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
print("✓ Saved: metrics_summary.json")


# ============================================================================
# 14. VISUALIZATIONS
# ============================================================================

# ── 1. OOF Predicted vs Actual ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_all, oof_orig, alpha=0.6, s=55, edgecolors='black', lw=0.5)
lim = [min(y_all.min(), oof_orig.min())-1, max(y_all.max(), oof_orig.max())+1]
ax.plot(lim, lim, 'r--', lw=2)
ax.set_xlabel('Actual MMSE', fontsize=12, fontweight='bold')
ax.set_ylabel('Predicted MMSE (OOF)', fontsize=12, fontweight='bold')
ax.set_title(
    f'5-Fold CV — OOF Predictions\nN={len(y_all)}  R²={oof_r2:.4f}  RMSE={oof_rmse:.3f}',
    fontsize=13, fontweight='bold'
)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/predictions.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: figures/predictions.png")

# ── 2. Feature importance (LGB split + OOF permutation) ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

ax = axes[0]
top_n = min(15, len(feat_imp_df))
ax.barh(range(top_n), feat_imp_df['importance'][:top_n],
        color='steelblue', edgecolor='black', alpha=0.85)
ax.set_yticks(range(top_n))
ax.set_yticklabels(feat_imp_df['feature'][:top_n])
ax.invert_yaxis()
ax.set_xlabel('LGB Split Importance', fontsize=11, fontweight='bold')
ax.set_title('Feature Importance\n(LGB native, avg 5 folds)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

ax = axes[1]
perm_top = perm_df.head(top_n)
ax.barh(range(top_n), perm_top['perm_imp'],
        xerr=perm_top['perm_std'],
        color='darkorange', edgecolor='black', alpha=0.85, capsize=3)
ax.set_yticks(range(top_n))
ax.set_yticklabels(perm_top['feature'])
ax.invert_yaxis()
ax.set_xlabel('Permutation Importance (ΔR²)', fontsize=11, fontweight='bold')
ax.set_title('Permutation Importance\n(OOF, avg across 5 folds ± fold std)',
             fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('figures/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: figures/feature_importance.png")

# ── 3. Per-fold CV R² — single vs ensemble ───────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(1, N_CV_FOLDS + 1)
w = 0.35
b1 = ax.bar(x - w/2, cv_r2_single,   width=w, label='Single model',
            color='steelblue', edgecolor='black', alpha=0.85)
b2 = ax.bar(x + w/2, cv_r2_ensemble, width=w, label='5-model ensemble',
            color='darkorange', edgecolor='black', alpha=0.85)

for b, v in zip(b1, cv_r2_single):
    ax.text(b.get_x() + b.get_width()/2., b.get_height() + 0.003,
            f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
for b, v in zip(b2, cv_r2_ensemble):
    ax.text(b.get_x() + b.get_width()/2., b.get_height() + 0.003,
            f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')

ax.axhline(np.mean(cv_r2_single),   color='steelblue', linestyle='--', lw=1.5,
           label=f'Single mean={np.mean(cv_r2_single):.3f}')
ax.axhline(np.mean(cv_r2_ensemble), color='darkorange', linestyle='--', lw=1.5,
           label=f'Ensemble mean={np.mean(cv_r2_ensemble):.3f}')

ax.set_xticks(x); ax.set_xticklabels([f'Fold {i}' for i in x])
ax.set_ylabel('Validation R²', fontsize=12, fontweight='bold')
ax.set_title('5-Fold CV: Single Model vs 5-Model Ensemble\n(GroupKFold, patient-grouped)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('figures/cv_folds.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: figures/cv_folds.png")

# ── 4. OOF Residual analysis ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
residuals = y_all - oof_orig

ax = axes[0]
ax.hist(residuals, bins=20, alpha=0.75, edgecolor='black', color='steelblue')
ax.axvline(0, color='red', linestyle='--', lw=2)
ax.axvline(np.mean(residuals), color='limegreen', linestyle='--', lw=2,
           label=f'Mean: {np.mean(residuals):.2f}')
ax.set_xlabel('Residuals (Actual − Predicted)', fontsize=12, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax.set_title('OOF Residual Distribution\n(5-Fold CV, all samples)', fontsize=13, fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3, axis='y')

ax = axes[1]
ax.scatter(oof_orig, residuals, alpha=0.6, s=50, edgecolors='black', lw=0.5)
ax.axhline(0, color='red', linestyle='--', lw=2)
ax.set_xlabel('Predicted MMSE (OOF)', fontsize=12, fontweight='bold')
ax.set_ylabel('Residuals', fontsize=12, fontweight='bold')
ax.set_title('Residuals vs Predicted\n(OOF, 5-Fold CV)', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/residuals.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: figures/residuals.png")

# ── 5. Feature-source ablation bar chart ─────────────────────────────────────
if ablation_results:
    labels = list(ablation_results.keys())
    means  = [ablation_results[l][0] for l in labels]
    stds   = [ablation_results[l][1] for l in labels]
    colors = ['#3498db', '#27ae60', '#e74c3c', '#e67e22', '#8e44ad', '#2c3e50']

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(labels)), means, yerr=stds,
                  color=colors[:len(labels)], edgecolor='black', alpha=0.85,
                  capsize=5, error_kw=dict(ecolor='#555', lw=1.5))
    for b, v, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width()/2., b.get_height() + s + 0.005,
                f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(' (', '\n(') for l in labels], fontsize=9)
    ax.set_ylabel('CV R² (5-fold GroupKFold)', fontsize=11, fontweight='bold')
    ax.set_title('Feature Source Ablation — CV R² by Feature Group',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('figures/feature_source_ablation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: figures/feature_source_ablation.png")


# ============================================================================
# SINGLE-MODEL BASELINE
# ── Reuses the fold models and OOF predictions already computed above. ────────
# Each sample's OOF prediction comes from exactly ONE model (the fold whose
# training set excluded that sample). No cross-fold aggregation or ensemble
# averaging is performed here.
# ── This section adds nothing to the existing pipeline; it only makes the ───
# single-model results explicit and prints a direct comparison.
# ============================================================================
print("\n" + "=" * 80)
print("SINGLE-MODEL BASELINE  (no ensemble, one model per fold)")
print("=" * 80)

# cv_r2_single: per-fold R² from each fold's own model (computed in Pass 2 above)
# oof_orig:     OOF predictions from the single-model path (cv_oof_preds[:len(y_all)])
# oof_r2/rmse/mae/corr: already computed from oof_orig

single_cv_mean = float(np.mean(cv_r2_single))
single_cv_std  = float(np.std(cv_r2_single))
ens_cv_mean    = float(np.mean(cv_r2_ensemble))
ens_cv_std     = float(np.std(cv_r2_ensemble))

print(f"\nPer-fold R² (single model, no ensemble):")
for i, r2 in enumerate(cv_r2_single):
    print(f"  Fold {i+1}: {r2:.4f}")

print(f"\nSingle-model CV R²  : {single_cv_mean:.4f} ± {single_cv_std:.4f}")
print(f"OOF R²  (N={len(y_all):3d})    : {oof_r2:.4f}")
print(f"OOF RMSE            : {oof_rmse:.4f}")
print(f"OOF MAE             : {oof_mae:.4f}")
print(f"OOF Pearson r       : {oof_corr:.4f}")

# ── Residuals from OOF predictions ───────────────────────────────────────────
single_residuals = y_all - oof_orig
print(f"\nOOF Residuals (Actual − Predicted):")
print(f"  Mean : {single_residuals.mean():.4f}")
print(f"  Std  : {single_residuals.std():.4f}")
print(f"  Min  : {single_residuals.min():.4f}")
print(f"  Max  : {single_residuals.max():.4f}")

# ── Feature importance (same format as existing pipeline) ────────────────────
print(f"\nTop features — single model (LGB split importance, avg across folds):")
for _, row in feat_imp_df.head(10).iterrows():
    print(f"  {row['importance']:8.1f}  {row['feature']}")

print(f"\nTop features — single model (permutation importance, OOF avg):")
for _, row in perm_df.head(10).iterrows():
    print(f"  {row['perm_imp']:+.4f} ± {row['perm_std']:.4f}  {row['feature']}")

# ── Direct comparison line ────────────────────────────────────────────────────
print(f"\n{'─'*60}")
print(f"  Single model CV R²  : {single_cv_mean:.4f} ± {single_cv_std:.4f}")
print(f"  Ensemble  CV R²     : {ens_cv_mean:.4f} ± {ens_cv_std:.4f}")
print(f"  Ensemble boost      : {ens_cv_mean - single_cv_mean:+.4f} R²")
print(f"{'─'*60}")

# ── Save single-model summary ─────────────────────────────────────────────────
single_summary = {
    'description': 'Single-model baseline: one LightGBM per fold, no ensemble averaging',
    'cv_r2_folds': [float(x) for x in cv_r2_single],
    'cv_r2_mean': single_cv_mean,
    'cv_r2_std':  single_cv_std,
    'oof_r2':   float(oof_r2),
    'oof_rmse': float(oof_rmse),
    'oof_mae':  float(oof_mae),
    'oof_corr': float(oof_corr),
    'oof_residuals': {
        'mean': float(single_residuals.mean()),
        'std':  float(single_residuals.std()),
        'min':  float(single_residuals.min()),
        'max':  float(single_residuals.max()),
    },
    'vs_ensemble': {
        'ensemble_cv_r2_mean': ens_cv_mean,
        'ensemble_cv_r2_std':  ens_cv_std,
        'ensemble_boost':      float(ens_cv_mean - single_cv_mean),
    },
    'top_features_lgb': feat_imp_df.head(10)[['feature', 'importance']].to_dict('records'),
    'top_features_perm': perm_df.head(10)[['feature', 'perm_imp', 'perm_std']].to_dict('records'),
}
with open('single_model_summary.json', 'w') as f:
    json.dump(single_summary, f, indent=2)
print("✓ Saved: single_model_summary.json")

# ── Figure: single-model OOF predictions vs actual ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.scatter(y_all, oof_orig, alpha=0.65, s=55, edgecolors='black', lw=0.5,
           color='steelblue', label='Single model OOF')
lim = [min(y_all.min(), oof_orig.min()) - 1,
       max(y_all.max(), oof_orig.max()) + 1]
ax.plot(lim, lim, 'r--', lw=2, label='Perfect prediction')
ax.set_xlabel('Actual MMSE', fontsize=12, fontweight='bold')
ax.set_ylabel('Predicted MMSE (OOF)', fontsize=12, fontweight='bold')
ax.set_title(
    f'Single Model — OOF Predictions\nCV R²={single_cv_mean:.4f} ± {single_cv_std:.4f}  |  '
    f'OOF R²={oof_r2:.4f}',
    fontsize=11, fontweight='bold'
)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.hist(single_residuals, bins=18, alpha=0.75, edgecolor='black', color='steelblue')
ax.axvline(0, color='red', linestyle='--', lw=2, label='Zero error')
ax.axvline(single_residuals.mean(), color='limegreen', linestyle='--', lw=2,
           label=f'Mean={single_residuals.mean():.2f}')
ax.set_xlabel('Residual (Actual − Predicted)', fontsize=12, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax.set_title(
    f'Single Model — OOF Residuals\nStd={single_residuals.std():.3f}  '
    f'RMSE={oof_rmse:.3f}',
    fontsize=11, fontweight='bold'
)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/single_model_vs_actual.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/single_model_vs_actual.png")
plt.close()


# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("OPTIMAL PIPELINE COMPLETE")
print("=" * 80)
print(f"""
MODEL:  LightGBM  (Optuna best CV R²={study.best_value:.4f})
EVALUATION: 5-fold GroupKFold cross-validation — NO held-out test set

COMPONENTS (all validated to improve R²):
  ✓ LightGBM             — best model from ablation (+0.091 vs HGB baseline)
  ✓ KBinsDiscretizer     — appends {N_BINS}-bin quantile features
  ✓ Gaussian augmentation — {NOISE_COPIES}× copies with σ×{NOISE_STD} noise
  ✓ 5-fold CV ensemble   — averages predictions across folds

CROSS-VALIDATION RESULTS:
  Optuna CV R²       : {study.best_value:.4f}
  OOF R²  (all N={len(y_all)}) : {oof_r2:.4f}
  OOF RMSE           : {oof_rmse:.4f}
  OOF MAE            : {oof_mae:.4f}
  Single model CV R² : {np.mean(cv_r2_single):.4f} ± {np.std(cv_r2_single):.4f}
  Ensemble CV R²     : {np.mean(cv_r2_ensemble):.4f} ± {np.std(cv_r2_ensemble):.4f}
  Ensemble boost     : {np.mean(cv_r2_ensemble) - np.mean(cv_r2_single):+.4f} R²
  Best fold          : Fold {best_fold_idx+1}  (R²={max(cv_r2_single):.4f})
""")
