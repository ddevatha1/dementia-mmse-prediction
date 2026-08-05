# Reproducibility Notes

## Random seeds

`random_state=42` is used consistently for LightGBM, PCA, the Optuna
TPE sampler, and the Gaussian-noise augmentation RNG. Given the same code,
same package versions, and the same locally-obtained DementiaBank data,
results should be deterministic.

## Patient-grouped cross-validation

Both `train_optimal.py` and `ablation_study.py` use `sklearn.GroupKFold`
with patient ID as the group key, ensuring all samples (including
augmented copies) from a given patient stay in a single fold. This
prevents patient-identity leakage between training and validation splits.

## Known methodological limitations (disclosed in the manuscript)

For full transparency, the following are carried over from the
manuscript's own Methods section and should be understood by anyone
re-implementing or extending this pipeline:

- **Non-nested preprocessing/tuning.** Correlation-based pruning,
  permutation-importance feature selection, PCA dimensionality reduction,
  and the Optuna hyperparameter search are each performed once on the
  full dataset rather than independently refit within nested inner folds.
  Because feature selection and hyperparameter tuning are label-dependent,
  this may introduce a modest optimistic bias in the reported
  cross-validation metrics. A fully nested CV (or a held-out test
  partition untouched by any preprocessing/tuning decision) would be
  needed to rule this out definitively.
- **Augmentation ordering.** Gaussian-noise augmentation is applied to the
  full dataset before the GroupKFold split, so validation folds during
  cross-validation and hyperparameter scoring contain both original and
  augmented copies of held-out patients. The headline metrics reported in
  the manuscript are computed from out-of-fold predictions on the
  original, unaugmented samples only — but intermediate CV scores used
  during Optuna's search are not filtered this way.
- **No simple baseline is included in this repository.** A linear/ridge
  regression on clinical features alone would help quantify how much of
  the full pipeline's performance is attributable to model sophistication
  versus the strong autocorrelation of entry MMSE with future MMSE. This
  is noted as future work in the manuscript.
- **SBERT checkpoint**: `all-MiniLM-L6-v2` (via `sentence-transformers`),
  producing 384-dimensional sentence embeddings later reduced to 20
  dimensions via PCA.

## LightGBM "ensemble" metric — do not report

`train_optimal.py` computes a 5-model "ensemble" R² by averaging all five
fold-models' predictions on each fold's own validation set. **This number
is invalid** — for any given fold, several of the other fold-models were
trained on data that includes that fold's own validation patients (since
GroupKFold's other folds only exclude their own held-out group). The
manuscript correctly reports only the single-model-per-fold, properly
out-of-fold metric (`cv_r2_single` / `oof_r2` in the code). Do not
substitute the "ensemble" number for this in any downstream use of this
code.

## Why `predictions.png` and `results_composite.png` are not included

Two figures that existed in the original working directory were
deliberately excluded from `results/figures/` in this release. Both were
traced to an earlier, superseded evaluation protocol that split the 173
samples into a held-out train/test split (n_train=139, n_test=34,
$R^2_{\text{test}}=0.732$) rather than the pure 5-fold cross-validation
protocol the manuscript actually reports ($R^2=0.840$, no held-out test
set — see `train_optimal.py`'s own docstring). Publishing them alongside
the current results risked misleading anyone attempting to reproduce the
manuscript's numbers. If you regenerate figures by re-running
`scripts/_make_results_figures.py` against a fresh pipeline run, the
output will be consistent with the current, reported protocol.

## `results/aggregate_metrics.json` — how it was built

This file is a hand-curated summary, not a raw copy of any single script
output. The original `metrics_summary.json` artifact mixes valid,
manuscript-consistent numbers (its `train_oof` block, which matches
Table 2 of the manuscript exactly) with stale numbers from the same
deprecated held-out-test protocol described above (`test_ensemble`,
`test_single`, `n_test=34`). Rather than publish that mixed file,
`aggregate_metrics.json` was built using only the values that are
independently verifiable against the manuscript. Raw execution logs
(`training_log.txt`, `ablation_run.log`) were also left out of this
release — `training_log.txt` documents a `--quick` (30-trial) smoke-test
run, not the reported 200-trial configuration, and neither log adds
information beyond what `aggregate_metrics.json` and
`ablation_results.json` already summarize cleanly. Re-running the
pipeline locally will regenerate all of these artifacts, including a
correct `metrics_summary.json`, if you want the full raw output.

## What is *not* included, and why

See the top-level README's Dataset Access Statement. In brief: no raw
transcripts, no patient-level derived files (per-patient feature matrices,
prediction files with patient IDs), and no trained model weights (all
fit on the restricted cohort) are included. To reproduce numeric results
exactly, obtain the corpus through DementiaBank and run the pipeline
locally — the scripts in `src/` will regenerate all of these artifacts.
