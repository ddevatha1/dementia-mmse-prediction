#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ablation Study — component and feature-group contribution analysis
====================================================================
Reuses the exact data-loading and feature-construction code from
train_optimal.py so that every ablation arm is built from the identical
173-sample dataset and identical feature definitions as the main model.

Two families of ablations are run, both using patient-grouped 5-fold
GroupKFold CV (no patient ever appears in both train and validation):

  GROUP A — feature-source ablations (controlled model capacity)
    A fixed, untuned LightGBM (n_estimators=300, max_depth=3, lr=0.05,
    seed=42) is trained on each feature subset below, with a fresh
    RobustScaler fit per fold. Using the same fixed model across subsets
    isolates the effect of the feature subset itself, independent of
    hyperparameter tuning.
      - Linguistic features only
      - SBERT embeddings only
      - Clinical/demographic features only
      - Speech (Linguistic + SBERT)
      - Clinical + SBERT
      - All features combined
      - All features, longitudinal-history features removed
        (drops n_visits, time_to_target_last, avg_visit_gap,
        observation_span, and all *_delta change-over-time features,
        keeping only last-visit snapshot + SBERT + clinical features)

  GROUP B — full-pipeline ablations (matches the paper's main protocol)
    Two complete runs of the actual reported pipeline (RobustScaler ->
    [top-K permutation-importance pruning] -> KBinsDiscretizer ->
    Gaussian augmentation -> Optuna-tuned LightGBM -> 5-fold GroupKFold
    CV ensemble), differing only in whether the pruning step is applied:
      - Full pipeline (top-K pruning enabled)      = main reported model
      - Full pipeline, pruning disabled (all uncorrelated features kept)
    Each run also reports single-fold-model vs 5-model-ensemble OOF
    metrics, isolating the contribution of ensembling.

    NOTE: to keep total runtime tractable for an ablation study (as
    opposed to the final headline result), Optuna trials are reduced
    from 200 to 40 for both Group B runs. This is a documented
    compute/time tradeoff, not a change to the reported main-model
    numbers (those come from the original 200-trial run already in the
    paper).
"""

import json, os, sys, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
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

N_QUICK_TRIALS = 40   # reduced from 200 for ablation runtime
N_BINS         = 4
NOISE_STD      = 0.02
NOISE_COPIES   = 3
N_PCA          = 20
N_CV_FOLDS     = 5
TOP_K          = 15
CORR_THRESH    = 0.8

print("=" * 80)
print("ABLATION STUDY")
print("=" * 80)

# ============================================================================
# 1. LOAD DATA  (identical to train_optimal.py)
# ============================================================================
from features import *
from preprocessing import load_patient_data

t0 = time.time()
print("Loading patient data...")
df = pd.read_excel('../Pitt-data.xlsx', sheet_name=1, header=2)
df = df[0:].reset_index(drop=True)
df.rename(columns={'mms': 'mmse1', 'visit2da': 'visit2', 'idate': 'visit1'}, inplace=True)

patient_data = load_patient_data(df, base_root="../Pitt/")
print(f"  Loaded {len(patient_data)} patients  ({time.time()-t0:.1f}s)")

DEMO_FEAT_NAMES = ['demo_age', 'demo_educ', 'demo_sex', 'demo_cdr', 'demo_nyu',
                   'demo_blessed', 'demo_mattis', 'demo_entry_mmse', 'demo_basedx']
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


# ============================================================================
# 2. FEATURE EXTRACTION  (identical to train_optimal.py)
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
# 3. BUILD DATASET  (identical to train_optimal.py)
# ============================================================================
print("\nBuilding dataset with SBERT embeddings...")
t0 = time.time()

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

print(f"  {len(samples)} total samples from {len(patient_data)} patients  ({time.time()-t0:.1f}s)")

X_raw, X_emb_raw, y_all, pid_all, feat_names = [], [], [], [], None
X_demo_all = []
for s in samples:
    f, n = flatten_visits(s['visit_features'], s.get('visit_deltas'))
    X_raw.append(f)
    X_emb_raw.append(aggregate_embeddings(s.get('visit_embeddings', [])))
    y_all.append(s['label'])
    pid_all.append(s['patient_id'])
    X_demo_all.append(_get_demo(s['patient_id']))
    if feat_names is None:
        feat_names = n

X_raw     = np.nan_to_num(np.array(X_raw),     nan=0.0, posinf=1e6, neginf=-1e6)
X_emb_raw = np.nan_to_num(np.array(X_emb_raw), nan=0.0)
y_all     = np.array(y_all)
pid_all   = np.array(pid_all)
X_demo    = np.nan_to_num(np.array(X_demo_all), nan=0.0)

print(f"\nPCA: {X_emb_raw.shape[1]} -> {N_PCA} dims")
pca = PCA(n_components=N_PCA, random_state=42)
X_emb_pca = pca.fit_transform(X_emb_raw)

pca_names  = [f'sbert_pca_{i+1}' for i in range(N_PCA)]
feat_names_full = feat_names + pca_names + DEMO_FEAT_NAMES
X_combined = np.hstack([X_raw, X_emb_pca, X_demo])
print(f"  Combined shape: {X_combined.shape}")
print(f"  Total samples: {len(y_all)}  |  Unique patients: {len(set(pid_all))}")

n_raw  = X_raw.shape[1]
n_emb  = X_emb_pca.shape[1]
n_demo = X_demo.shape[1]
idx_ling  = list(range(0, n_raw))
idx_sbert = list(range(n_raw, n_raw + n_emb))
idx_demo  = list(range(n_raw + n_emb, n_raw + n_emb + n_demo))

# Longitudinal-history feature indices within idx_ling: anything that
# encodes change-over-time or visit count/spacing rather than a static
# last-visit snapshot.
LONGITUDINAL_NAMES = {'n_visits', 'time_to_target_last', 'avg_visit_gap', 'observation_span'}
idx_longitudinal = [i for i, n in enumerate(feat_names)
                     if n in LONGITUDINAL_NAMES or n.endswith('_delta')]
idx_ling_static   = [i for i in idx_ling if i not in idx_longitudinal]
print(f"\nLongitudinal-history features ({len(idx_longitudinal)}): "
      f"{[feat_names[i] for i in idx_longitudinal]}")


# ============================================================================
# 4. REMOVE CORRELATED FEATURES  (identical to train_optimal.py)
# ============================================================================
def drop_correlated(X, names, thresh):
    df_ = pd.DataFrame(X, columns=names)
    upper = df_.corr().abs().where(np.triu(np.ones(df_.shape[1]), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        for rc in upper[col][upper[col] > thresh].index:
            if col not in to_drop and rc not in to_drop:
                to_drop.add(rc if df_[col].var() >= df_[rc].var() else col)
    to_drop -= set(DEMO_FEAT_NAMES)
    keep = [n for n in names if n not in to_drop]
    return df_[keep].values, keep, to_drop

X_uncorr, names_uncorr, dropped = drop_correlated(X_combined, feat_names_full, CORR_THRESH)
print(f"\nCorrelation removal: {len(feat_names_full)} -> {len(names_uncorr)} features")


# ============================================================================
# GROUP A — feature-source ablations (fixed, untuned model)
# ============================================================================
print("\n" + "=" * 80)
print("GROUP A: FEATURE-SOURCE ABLATIONS (fixed LightGBM, 5-fold GroupKFold)")
print("=" * 80)

gkf = GroupKFold(n_splits=N_CV_FOLDS)

def cv_metrics_subset(X_sub, y, groups):
    """Fixed, untuned LGB. Returns OOF-pooled R²/RMSE/MAE/Pearson r
    (mean ± SD computed across the 5 per-fold R² values, matching the
    main pipeline's reporting convention) plus the OOF predictions."""
    oof = np.zeros(len(y))
    fold_r2 = []
    for ti, vi in gkf.split(X_sub, y, groups=groups):
        scl = RobustScaler()
        Xtr = scl.fit_transform(X_sub[ti])
        Xvl = scl.transform(X_sub[vi])
        m = LGBMRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                           random_state=42, n_jobs=-1, verbose=-1)
        m.fit(Xtr, y[ti])
        pred = m.predict(Xvl)
        oof[vi] = pred
        fold_r2.append(r2_score(y[vi], pred))
    r2_mean, r2_sd = float(np.mean(fold_r2)), float(np.std(fold_r2))
    rmse = float(np.sqrt(mean_squared_error(y, oof)))
    mae  = float(mean_absolute_error(y, oof))
    corr = float(np.corrcoef(y, oof)[0, 1])
    return {'R2_mean': r2_mean, 'R2_sd': r2_sd, 'RMSE': rmse, 'MAE': mae, 'Pearson_r': corr}

group_a = {}

def run_a(name, idx):
    res = cv_metrics_subset(X_combined[:, idx], y_all, pid_all)
    group_a[name] = res
    print(f"  {name:42s}: R2={res['R2_mean']:.4f}+-{res['R2_sd']:.4f}  "
          f"RMSE={res['RMSE']:.3f}  MAE={res['MAE']:.3f}  r={res['Pearson_r']:.3f}")

run_a('Linguistic features only',            idx_ling)
run_a('SBERT embeddings only',                idx_sbert)
run_a('Clinical/demographic features only',   idx_demo)
run_a('Speech (Linguistic + SBERT)',          idx_ling + idx_sbert)
run_a('Clinical + SBERT',                     idx_demo + idx_sbert)
run_a('All features combined',                list(range(X_combined.shape[1])))
run_a('All features, no longitudinal history', idx_ling_static + idx_sbert + idx_demo)


# ============================================================================
# GROUP B — full-pipeline ablations (pruning on/off), each with Optuna
# tuning + KBins + augmentation + 5-fold ensemble, matching the main
# pipeline's protocol exactly except for the pruning step and trial count.
# ============================================================================
def run_full_pipeline(X_uncorr, names_uncorr, use_pruning, label):
    print("\n" + "=" * 80)
    print(f"GROUP B: {label}")
    print("=" * 80)
    t0 = time.time()

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_uncorr)

    if use_pruning:
        _init = LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                               random_state=42, n_jobs=-1, verbose=-1)
        _init.fit(X_scaled, y_all)
        perm = permutation_importance(_init, X_scaled, y_all,
                                       n_repeats=10, random_state=42, n_jobs=-1)
        imp_df = pd.DataFrame({'feature': names_uncorr, 'importance': perm.importances_mean})
        imp_df.sort_values('importance', ascending=False, inplace=True, ignore_index=True)
        top_k_natural = imp_df.head(TOP_K)['feature'].tolist()
        _demo_in = [f for f in DEMO_FEAT_NAMES if f in names_uncorr]
        _force = [f for f in _demo_in if f not in top_k_natural]
        top_k = top_k_natural + _force
        top_k_idx = [names_uncorr.index(f) for f in top_k]
        X_pruned = X_scaled[:, top_k_idx]
        kept_names = top_k
    else:
        X_pruned = X_scaled
        kept_names = names_uncorr

    print(f"  Feature count going into KBins: {X_pruned.shape[1]}")

    kbd = KBinsDiscretizer(n_bins=N_BINS, encode='ordinal', strategy='quantile')
    X_bins = kbd.fit_transform(X_pruned)
    X_full = np.hstack([X_pruned, X_bins])

    def augment(X, y, n_copies, noise_frac, seed=42):
        rng  = np.random.default_rng(seed)
        stds = X.std(axis=0, keepdims=True) * noise_frac
        Xc   = [X + rng.normal(0, stds, X.shape) for _ in range(n_copies)]
        return np.vstack([X] + Xc), np.concatenate([y] * (n_copies + 1))

    X_aug, y_aug = augment(X_full, y_all, NOISE_COPIES, NOISE_STD)
    id_aug = np.tile(pid_all, NOISE_COPIES + 1)

    def objective(trial):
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

    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=42),
                                 pruner=optuna.pruners.MedianPruner(n_startup_trials=10))
    study.optimize(objective, n_trials=N_QUICK_TRIALS, show_progress_bar=False)
    best_params = {**study.best_params, 'random_state': 42, 'n_jobs': -1, 'verbose': -1}

    cv_models, fold_indices = [], []
    for ti, vi in gkf.split(X_aug, y_aug, groups=id_aug):
        m = LGBMRegressor(**best_params)
        m.fit(X_aug[ti], y_aug[ti])
        cv_models.append(m)
        fold_indices.append((ti, vi))

    oof = np.zeros(len(X_aug))
    r2_single, r2_ensemble = [], []
    for fi, (ti, vi) in enumerate(fold_indices):
        single_pred = cv_models[fi].predict(X_aug[vi])
        oof[vi] = single_pred
        r2_single.append(r2_score(y_aug[vi], single_pred))
        ens_pred = np.mean([m.predict(X_aug[vi]) for m in cv_models], axis=0)
        r2_ensemble.append(r2_score(y_aug[vi], ens_pred))

    oof_orig = oof[:len(y_all)]
    result = {
        'label': label,
        'use_pruning': use_pruning,
        'n_features': int(X_pruned.shape[1]),
        'n_features_with_bins': int(X_full.shape[1]),
        'optuna_trials': N_QUICK_TRIALS,
        'optuna_best_cv_r2': float(study.best_value),
        'single_model': {
            'R2_mean': float(np.mean(r2_single)), 'R2_sd': float(np.std(r2_single)),
        },
        'ensemble': {
            'R2_mean': float(np.mean(r2_ensemble)), 'R2_sd': float(np.std(r2_ensemble)),
        },
        'oof_metrics': {
            'R2':   float(r2_score(y_all, oof_orig)),
            'RMSE': float(np.sqrt(mean_squared_error(y_all, oof_orig))),
            'MAE':  float(mean_absolute_error(y_all, oof_orig)),
            'Pearson_r': float(np.corrcoef(y_all, oof_orig)[0, 1]),
        },
        'runtime_sec': time.time() - t0,
    }
    print(f"  Features used        : {result['n_features']} (+{N_BINS}-bin discretized copies)")
    print(f"  Optuna best CV R2     : {result['optuna_best_cv_r2']:.4f}")
    print(f"  Single-model CV R2    : {result['single_model']['R2_mean']:.4f} +- {result['single_model']['R2_sd']:.4f}")
    print(f"  Ensemble CV R2        : {result['ensemble']['R2_mean']:.4f} +- {result['ensemble']['R2_sd']:.4f}")
    print(f"  OOF R2/RMSE/MAE/r     : {result['oof_metrics']['R2']:.4f} / "
          f"{result['oof_metrics']['RMSE']:.3f} / {result['oof_metrics']['MAE']:.3f} / "
          f"{result['oof_metrics']['Pearson_r']:.3f}")
    print(f"  Runtime               : {result['runtime_sec']:.1f}s")
    return result

group_b = {}
group_b['with_pruning']    = run_full_pipeline(X_uncorr, names_uncorr, True,  "Full pipeline WITH top-K pruning")
group_b['without_pruning'] = run_full_pipeline(X_uncorr, names_uncorr, False, "Full pipeline WITHOUT pruning (all uncorrelated features)")


# ============================================================================
# SAVE RESULTS
# ============================================================================
out = {
    'n_samples': int(len(y_all)),
    'n_patients': int(len(set(pid_all))),
    'group_a_feature_source_ablations': group_a,
    'group_b_full_pipeline_ablations': group_b,
    'longitudinal_feature_names_removed': [feat_names[i] for i in idx_longitudinal],
}
with open('ablation_results.json', 'w') as f:
    json.dump(out, f, indent=2)
print("\n" + "=" * 80)
print("DONE. Saved ablation_results.json")
print("=" * 80)
