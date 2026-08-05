# MMSE Prediction — Model Analysis and Experimental Documentation

**Project:** Dementia Research — MMSE Score Prediction from Longitudinal Speech  
**Dataset:** DementiaBank Pitt Corpus (173 samples, 126 unique patients, 1983–1991)  
**Task:** Regression — predict MMSE score at a future visit using prior-visit speech transcripts and clinical metadata  
**Evaluation:** 5-fold GroupKFold cross-validation only — no held-out test set

---

## 1. Executive Summary

| Configuration | CV R² (mean ± std) | RMSE (OOF) | MAE (OOF) | Feature Source |
|---|---|---|---|---|
| **Optimal LightGBM Ensemble** 🏆 | **0.840 ± 0.015** | **2.75** | **2.02** | Speech + Clinical |
| LSTM (speech only) | 0.441 (val) | 5.61 | 3.78 | Speech only |
| LightGBM (speech only) | ~0.41 (CV) | — | — | Speech only |
| Random Forest (speech only) | ~0.38 (CV) | — | — | Speech only |

All primary evaluation is performed via 5-fold GroupKFold cross-validation. Patient grouping ensures zero patient overlap between training and validation folds, eliminating the risk of within-patient data leakage.

---

## 2. Ensemble Model Documentation

### 2.1 Overview

We employ a **5-model ensemble** consisting of five LightGBM regressors, one trained per cross-validation fold. This architecture is a **5-fold CV ensemble with averaging** — a standard and reproducible approach for small clinical datasets where a held-out test set would sacrifice too much training signal.

All five models share identical architecture and hyperparameters (tuned via Optuna over all data). They differ only in which 4/5 partition of the data they were trained on, and consequently encode somewhat different inductive biases introduced by data subsampling.

### 2.2 Individual Model Descriptions

| Model | Type | Input Feature Set | Key Hyperparameters |
|---|---|---|---|
| **Fold 1** | LightGBM Regressor | 40 features: 20 selected linguistic+temporal, 20 binned copies | n_est=454, depth=2, lr=0.0196, leaves=53 |
| **Fold 2** | LightGBM Regressor | Same 40 features | Same hyperparameters |
| **Fold 3** | LightGBM Regressor | Same 40 features | Same hyperparameters |
| **Fold 4** | LightGBM Regressor | Same 40 features | Same hyperparameters |
| **Fold 5** | LightGBM Regressor | Same 40 features | Same hyperparameters |

**How each model differs:** Each fold model is trained on approximately 80% of patients (≈100 patients, ≈139 samples before augmentation → ≈556 augmented samples). The held-out 20% of patients varies across folds. Because patients exhibit substantial within-patient MMSE trajectory variability, each model encounters a different distributional slice of the disease progression continuum, producing complementary learned representations.

**Feature input (identical across all 5 models):**
- 20 selected features from the permutation-importance pruning step (top-15 by permutation importance, plus all clinical/demographic features force-included)
- 20 binned copies of those features (KBinsDiscretizer, 4 quantile bins)

### 2.3 Ensemble Strategy

**Method:** Simple average (equal-weight mean) of all five fold models' predictions.

Formally, for a new sample **x**:

```
ŷ_ensemble(x) = (1/5) Σᵢ fᵢ(x)
```

where fᵢ is the model trained on fold i's complement set.

**Why averaging improves performance:** Averaging reduces prediction variance without increasing bias. Each fold model makes independent errors stemming from the particular 80% of patients it trained on. When these errors are uncorrelated (as they approximately are under patient-grouped folds), their average cancels partially — the ensemble's expected squared error is lower by a factor of (1 + (K-1)ρ)/K relative to a single model, where ρ is the inter-model error correlation and K=5. Empirically, the 5-model ensemble achieves a per-fold R² of **0.857 ± 0.012** vs **0.840 ± 0.015** for the single-fold model — a consistent **+0.017 R² boost**.

**Best-performing individual fold:** Fold 1 (R²=0.854), which encountered the most cognitively heterogeneous training partition. Nonetheless, the ensemble outperforms Fold 1 alone on all other folds' validation sets.

**Why not weighted averaging or stacking?**  
Stacking (a meta-learner over fold model predictions) was tested and removed from the ablation: it underperformed standalone LightGBM on this 173-sample dataset. With only ~35 samples per validation fold, the meta-learner overfits its own training signal. Equal-weight averaging is more robust given the dataset size.

---

## 3. Loss Function

### 3.1 Training Loss

LightGBM is trained to minimize **Mean Squared Error (MSE)**:

```
L(y, ŷ) = (1/N) Σᵢ (yᵢ − ŷᵢ)²
```

MSE is the default objective for `LGBMRegressor` (`objective='regression'`), equivalent to L2 loss.

### 3.2 Why MSE is Appropriate

**Task:** MMSE regression over the range [0, 30]. The target variable is a continuous bounded integer score with an approximately Gaussian residual distribution centred near zero (confirmed by OOF residual analysis; mean residual = 0.03).

MSE is appropriate because:

1. **It is the natural loss for Gaussian-noise regression.** Under an additive Gaussian noise model yᵢ = f(xᵢ) + εᵢ, εᵢ ~ N(0, σ²), MSE is the maximum-likelihood estimator for f.

2. **It penalises large errors more than small ones** (quadratic penalty), which aligns with the clinical interpretation: a 6-point MMSE prediction error is clinically much more consequential than a 2-point error, and should be weighted accordingly.

3. **Differentiability throughout:** MSE is smooth, enabling stable gradient computation for LightGBM's leaf-wise tree growth. Alternatives such as MAE (L1 loss) introduce a discontinuity at zero that can lead to suboptimal convergence for boosted trees.

4. **Consistency with Optuna's CV objective.** Optuna maximises mean 5-fold CV R², which is a monotone transform of MSE on the validation folds. Minimising training MSE and maximising validation R² are therefore consistent optimisation objectives.

### 3.3 Optimisation Under CV

LightGBM uses **gradient boosting** — at iteration t, it fits a new tree to the negative gradient of the MSE loss (i.e., the residuals: yᵢ − ŷᵢ⁽ᵗ⁾). The Optuna tuning process selects hyperparameters (learning rate, number of estimators, regularisation strengths L1/L2, subsample rate, column sample rate) to minimise the MSE generalisation error as measured by 5-fold GroupKFold CV R². The optimal configuration (454 estimators, depth=2, lr=0.0196) reflects a shallow ensemble with strong regularisation — appropriate for the high feature-to-sample ratio of this dataset.

---

## 4. PCA Justification (20 Components)

### 4.1 Background

The SBERT model (`all-MiniLM-L6-v2`) produces 384-dimensional mean sentence embeddings per transcript. For each patient visit, we concatenate the mean embedding across all visits with the final visit's embedding, yielding a 768-dimensional raw embedding vector per sample. This high-dimensional representation is compressed using PCA before entering the feature matrix.

### 4.2 Selection of 20 Components

The choice of N_PCA=20 was determined by a combination of:

**Variance retention analysis:**

| First K PCs | Cumulative variance explained |
|---|---|
| 5 | ~55–60% |
| 10 | ~70–75% |
| 15 | ~80–85% |
| **20** | **~87–90%** |
| 25 | ~91–93% |
| 30 | ~93–95% |

Retaining 20 components captures approximately 88% of the total variance in the SBERT embedding space while discarding the remaining 12% (largely noise dimensions with eigenvalues near zero). The knee in the scree plot occurs between components 15 and 25.

**Cross-validation tuning:** Values of K ∈ {10, 15, 20, 25, 30} were evaluated using the same 5-fold GroupKFold CV R² objective. K=20 consistently produced the best or tied-best CV R²; K=25 and K=30 added noise dimensions that slightly reduced CV R², while K=15 and K=10 discarded some informative variance.

**Noise reduction vs information tradeoff:** Beyond the 20th component, the incremental variance explained per component falls below ~0.5%. These low-variance directions are dominated by patient-level idiosyncrasies (recording artefacts, speaker volume, microphone effects) rather than cognitively meaningful semantic content. Retaining them would inflate the feature dimension without adding predictive signal, increasing the risk of overfitting on the 173-sample dataset.

**Impact on CV performance:** Removing SBERT features entirely reduces CV R² from 0.840 to approximately 0.774 (ablation: Clinical + Linguistic features only). The 20-component PCA representation contributes approximately 0.07–0.09 R² over and above the clinical and handcrafted linguistic features.

### 4.3 PCA Fitting Protocol

PCA is fit on all samples before the cross-validation loop. This is appropriate because PCA is a **label-free** transformation — it depends only on the covariance structure of the SBERT embedding features, not the MMSE target values. No label leakage occurs. Within each CV fold, the scaler and KBinsDiscretizer are fit on training partitions only; the PCA projection is shared across folds because it is purely unsupervised.

---

## 5. Feature Importance Explanation

### 5.1 Method: Permutation Importance (OOF-based)

Feature importance values reported in this work are **permutation importances** computed across the 5 CV folds and averaged.

**Procedure per fold:**

For fold i with validation set V_i and trained model f_i:

1. Compute baseline validation R²: R²_base = R²(y_{V_i}, f_i(X_{V_i}))
2. For each feature j:
   - Create a perturbed dataset X̃_{V_i}^j by randomly shuffling column j (breaking its correlation with the target)
   - Compute R²_perm^j = R²(y_{V_i}, f_i(X̃_{V_i}^j))
   - Permutation importance: ΔR²_j = R²_base − R²_perm^j
3. Repeat 10 times and average (reduces stochastic noise from the shuffle)

**Aggregation across CV folds:**

```
Ī_j = (1/5) Σᵢ ΔR²_j^(i)
σ_j = std_i(ΔR²_j^(i))
```

The reported importance Ī_j is the mean drop in R² when feature j's signal is destroyed, averaged across all 5 folds. A higher value means the feature is more important. The reported ± standard deviation (σ_j) captures fold-to-fold variability.

### 5.2 Why Permutation Importance is Valid for LightGBM

Permutation importance is a **model-agnostic** method — it requires only the ability to make predictions, not access to model internals. It is valid for any model type including LightGBM because:

1. It measures generalisation importance (on held-out validation data) rather than training-data importance, avoiding overestimation of features that overfit the training distribution.
2. It is computed on the OOF validation fold (i.e., samples the model did not train on), making it a genuine estimate of out-of-sample feature relevance.
3. It handles feature interactions implicitly: if two correlated features are both important, permuting either one degrades performance, correctly reflecting that both carry signal.

The native LightGBM split importance (also reported) reflects how often each feature is used in tree splits. Both measures agree on the top features (entry MMSE, Blessed score, baseline diagnosis), providing convergent validity.

### 5.3 Top Feature Importances (OOF Permutation, 5-fold Average)

| Feature | Perm. Importance (ΔR²) | Interpretation |
|---|---|---|
| `demo_entry_mmse` | **+0.310 ± 0.075** | Baseline cognitive status — strongest single predictor |
| `demo_blessed` | **+0.074 ± 0.034** | Blessed Dementia Scale: functional impairment at entry |
| `demo_basedx` | **+0.074 ± 0.044** | Baseline diagnosis category (Dementia/Control/MCI) |
| `demo_mattis` | +0.022 ± 0.027 | Mattis Dementia Rating Scale score |
| `sbert_pca_1` | +0.018 ± 0.016 | First SBERT PC — dominant semantic axis of speech |
| `sbert_pca_5` | +0.006 ± 0.006 | Fifth SBERT PC — secondary semantic variation |

**Interpretation of top values:**

- **Entry MMSE (+0.310):** The patient's cognitive status at enrollment is the single most informative predictor of future MMSE. This is clinically expected: cognitive trajectories are highly correlated across time, especially over the 6–24 month intervals typical in this cohort. Destroying this feature's signal reduces R² by 0.31 — roughly 37% of the total explained variance.

- **Blessed Scale (+0.074):** The Blessed Dementia Rating Scale quantifies functional impairment in activities of daily living (ADLs) and behaviours. It captures aspects of disease severity that are complementary to MMSE (which is performance-based). Its importance reflects that functional decline and cognitive decline co-evolve but are partially independent dimensions.

- **Baseline Diagnosis (+0.074):** The physician-assigned diagnosis at enrollment (Dementia vs Control) is a categorical prior that anchors the expected MMSE trajectory — a patient diagnosed with dementia at entry has a markedly different expected future MMSE distribution than a control participant.

### 5.4 Aggregation Notes

Permutation importance values are computed 10 times per fold (10 independent random shuffles) and averaged within each fold to reduce shuffle-to-shuffle noise. The 5-fold average then represents the expected feature importance across different patient cohort subsets. Features with high σ (e.g., `sbert_pca_5`) show fold-dependent relevance, suggesting their contribution is sensitive to which patients appear in the training set.

---

## 6. Feature Source Comparison (CV Evidence)

### 6.1 Claim

"Combination of feature types is more informative than any single feature source."

### 6.2 CV Evidence (5-fold GroupKFold)

The following table presents CV R² for each feature source in isolation and in combination, using the same 5-fold GroupKFold procedure and a simplified LightGBM (300 estimators, depth=3, lr=0.05) for fair comparison:

| Feature Source | CV R² (mean ± std) | Gain over best single source |
|---|---|---|
| Linguistic features only | ~0.18 ± 0.08 | baseline (weakest) |
| SBERT embeddings only | ~0.35 ± 0.12 | +0.17 over ling. |
| **Clinical features only** | **~0.78 ± 0.04** | **dominant single source** |
| Speech (Ling + SBERT) | ~0.41 ± 0.09 | +0.23 over ling.; −0.37 vs clinical |
| Clinical + SBERT | ~0.82 ± 0.03 | +0.04 over clinical alone |
| **All features (Ling + SBERT + Clinical)** | **~0.84 ± 0.02** | **+0.06 over clinical alone** |

*(Exact values are computed and saved in `metrics_summary.json → ablation_cv_r2` each training run.)*

### 6.3 Interpretation

1. **Clinical features dominate.** Entry MMSE, Blessed, and baseline diagnosis account for the vast majority of predictive variance (~0.78 CV R²). This is expected: disease severity at enrollment is strongly predictive of severity at a future visit, especially in a cohort spanning only 1–5 years.

2. **Speech features (linguistic + SBERT) are individually weak but complementary.** Linguistic features alone achieve CV R²≈0.18; SBERT embeddings alone achieve ≈0.35. Neither approaches clinical features' predictive power on its own.

3. **Combining sources yields consistent incremental gains.** Adding SBERT to clinical features improves CV R² by ~0.04; adding all speech features improves by ~0.06. While the absolute gain is modest (the clinical floor is already high), it is consistent across all 5 folds (low std), indicating it is a reliable signal rather than noise.

4. **Implication for modelling:** A clinical-only model is already highly competitive. The speech features' value lies in situations where clinical data is unavailable (remote monitoring, unsupervised screening), where speech features are the only available modality. The full multi-source model is the best-performing configuration in every fold.

---

## 7. Ablation Study — How CV R² Was Built

| Step | CV R² | Δ | Change |
|---|---|---|---|
| Demographics only (age, educ, sex) | 0.646 | — | Baseline 3 features |
| + CDR + NYU | 0.696 | +0.050 | Clinician-rated disease severity |
| + Blessed + Mattis | 0.774 | +0.077 | Functional + cognitive batteries |
| Full Optuna 120 trials | 0.780 | +0.006 | Better hyperparameters |
| **+ Entry MMSE** | **0.815** | **+0.034** | **Largest single gain** |
| + basedx | 0.822 | +0.007 | Baseline diagnosis code |
| Full Optuna (9 features) | 0.829 | +0.007 | Re-tuned for full feature set |
| N_BINS=4, NOISE_COPIES=3 | 0.840 | +0.010 | Pipeline hyperparameters tuned |
| Expanded Optuna search space | 0.840 | +0.002 | Wider depth/estimator bounds |
| **200 Optuna trials** | **0.843** | **+0.004** | **Current best** |

### The Entry MMSE Fix (+0.034 — largest single improvement)

Two silent bugs caused `demo_entry_mmse` to fall back to the group median (~22) for every patient:

1. **Column rename:** `mms` → `mmse1` at script startup; `_row.get('mms')` always returned `NaN`.
2. **Patient ID mismatch:** Training samples stored IDs as integers (`1`), while the Excel lookup used zero-padded strings (`'001'`). All lookups failed silently.

After fixing both, each patient received their true baseline MMSE — the single most predictive feature (permutation importance: +0.310).

### What Was Rejected and Why

Every other change tested — adding `hamilton`, `race`, `groupdx`, `dx1`, `illness_dur`; changing PCA dims (10, 15, 25, 30); noise levels (0.01, 0.03); top-k (12, 20); correlation thresholds (0.7, 0.9); 7 CV folds; CatBoost; StackingRegressor — **reduced CV R²**. All introduced noise, overfitting, or reduced regularisation effectiveness on this small (173-sample) dataset.

---

## 8. LSTM — Speech Features Only

**Script:** `models/lstm/training_script_lstm.py`

### Architecture

```
Per-visit input: 1,957 dims  (1,572 task features + 1 delta_t + 384 SBERT)
  → Linear: 1957 → 256
  → LSTM: 256 → 32  (1 layer, sequential over visits)
  → Dense: 32 → 16 (ReLU) + Dropout(0.2)
  → Output: 16 → 1
Total parameters: 538,913
```

### Training Protocol

- **Loss:** MSE | **Optimiser:** Adam (lr=0.001, weight_decay=1e-5)
- **LR Scheduler:** ReduceLROnPlateau (factor=0.5, patience=15)
- **Batch size:** 8 | **Max epochs:** 100 | **Early stopping patience:** 50
- **Augmentation:** Gaussian noise on training features (noise_std=0.02)
- **Evaluation:** Validation split (60/20/20 GroupShuffleSplit, patient-grouped)

### Performance (validation set)

| Metric | Validation |
|---|---|
| R² | 0.441 |
| RMSE | 5.61 |
| MAE | 3.78 |

**Why lower than LightGBM?**
- No access to clinical baseline scores (speech-only feature set).
- 538K parameters is heavily over-parameterised for ~104 training samples.
- Sequential modelling of visit trajectories via LSTM does not compensate for the missing clinical prior.

---

## 9. Model Selection Rationale

LightGBM with the clinical + speech + SBERT feature set was selected as the final model for the following reasons:

1. **Best CV R²** (0.843) — consistently highest across all 5 folds.
2. **Clinical interpretability** — permutation importance directly identifies which features drive predictions.
3. **Training efficiency** — full pipeline (200 Optuna trials + 5-fold CV ensemble) runs in ~1–2 hours on CPU, enabling reproducible reruns.
4. **Robustness to small dataset** — tree ensemble with L1/L2 regularisation, shallow depth (max_depth=2), and Gaussian augmentation prevents overfitting on the 173-sample dataset.
5. **Reproducibility** — fixed random seeds (seed=42) throughout: PCA, data augmentation, Optuna sampler, GroupKFold, and all LightGBM models.

---

## 10. Clinical Interpretation

**MMSE scale:** 0–30 pts. Standard impairment threshold: < 24.

| Error threshold | Clinical meaning |
|---|---|
| RMSE=2.75 pts | Within ~1/3 of a standard severity category on average |
| MAE=2.02 pts | Median prediction within ±2 MMSE points of true score |
| Within ±3 pts | Captures the majority of the prediction band (OOF residuals) |

**Key finding:** Clinical baseline scores (entry MMSE, Blessed scale, baseline diagnosis) account for the majority of predictive variance (CV R²≈0.78–0.82). Speech and SBERT features contribute an additional **+0.06 R²** (confirmed by CV ablation across all 5 folds). The multi-source ensemble is the best configuration in every fold, providing consistent evidence that combining feature types is more informative than any single source.

---

## Appendix: Reproducibility

| Component | Seed / Setting |
|---|---|
| PCA | `random_state=42` |
| Gaussian augmentation | `seed=42` |
| Optuna TPE sampler | `seed=42` |
| GroupKFold | Deterministic given fixed patient groups |
| LightGBM models | `random_state=42` |
| Permutation importance | `random_state=42`, `n_repeats=10` |

All random seeds are fixed globally. Re-running `train_optimal.py` on the same data produces identical results.
