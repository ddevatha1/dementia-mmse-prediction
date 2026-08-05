# dementia-mmse-prediction

Longitudinal MMSE Forecasting from Speech and Clinical History — code
accompanying "Predicting Cognitive Function Using Transformer-Derived
Speech Representations and Longitudinal Coherence Features."

This repository contains the computational framework only: preprocessing,
feature extraction, SBERT embedding generation, coherence feature
calculation, model training, hyperparameter optimization, ablation, and
evaluation code, so that approved researchers can reproduce the
methodology on their own licensed copy of the data. **It does not contain
any DementiaBank Pitt Corpus data, patient identifiers, or trained model
weights.**

## Project Overview

Dementia is typically monitored through infrequent, in-person cognitive
assessments (e.g., the Mini-Mental State Examination, MMSE), which can
miss subtle change between visits. This project investigates whether
speech collected during those same visits — analyzed with a combination
of handcrafted linguistic/coherence features and transformer-derived
(SBERT) semantic embeddings, together with baseline clinical history —
can forecast a patient's **future** MMSE score from their prior visit
history.

The framework combines:

1. Handcrafted linguistic/discourse-coherence features computed per visit
   (topic continuity, coherence, lexical diversity, disfluency, syntactic
   complexity — `src/features.py`).
2. Transformer-derived semantic speech representations: Sentence-BERT
   (`all-MiniLM-L6-v2`) embeddings, dimensionality-reduced via PCA.
3. Short-term (visit-to-visit) change features and visit-timing metadata.
4. Baseline clinical and demographic variables (entry MMSE, Blessed
   Dementia Rating, CDR, NYU staging, Mattis DRS, diagnosis, age,
   education, sex).

A gradient-boosted regression model (LightGBM), tuned via Optuna and
evaluated with 5-fold patient-grouped cross-validation, predicts a
patient's MMSE score at a future visit.

## Model Pipeline Summary

```
Raw DementiaBank transcripts (.cha)         [obtained separately — see Dataset Access]
        │
        ▼
  preprocessing.py       strip interviewer speech, clean tokens
        │
        ▼
  features.py             12 handcrafted coherence/linguistic features
                           + SBERT embedding generation
        │
        ▼
  train_optimal.py        feature engineering (24-dim longitudinal +
                           20-dim SBERT-PCA + 9-dim clinical = 53-dim),
                           RobustScaler, correlation pruning,
                           permutation-importance feature selection,
                           KBinsDiscretizer, Gaussian augmentation,
                           Optuna hyperparameter search (LightGBM),
                           5-fold patient-grouped cross-validation
        │
        ├── ablation_study.py            feature-source and pipeline ablations
        └── training_script_lstm.py /
            evaluate_lstm.py              LSTM baseline
```

Reported result (`results/aggregate_metrics.json`, matching the
manuscript): $R^2 = 0.840 \pm 0.015$, RMSE $= 2.75$, MAE $= 2.02$,
Pearson $r = 0.917$ (5-fold patient-grouped cross-validation, no
held-out test set).

## Dataset Access

This project uses the DementiaBank Pitt Corpus, which is available
through controlled access. Due to data use restrictions, raw transcripts
and participant-level data are not included in this repository.
Researchers with approved access can apply the provided pipeline to
reproduce the analysis.

Access is requested through [DementiaBank](https://dementia.talkbank.org/)
(TalkBank), which requires agreeing to their data-use terms.

## Repository Structure

```
dementia-mmse-prediction/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/                    Core pipeline code
│   ├── preprocessing.py            transcript loading/cleaning
│   ├── features.py                 coherence + linguistic features, SBERT embedding generation
│   ├── pipeline_script.py          end-to-end feature-matrix construction
│   ├── evaluate_pipeline.py        evaluation utilities
│   ├── train_optimal.py            main LightGBM training pipeline
│   ├── ablation_study.py           feature-source and pipeline ablation experiments
│   ├── training_script_lstm.py     LSTM baseline model training
│   └── evaluate_lstm.py            LSTM baseline evaluation
├── scripts/                Dataset/experiment visualization utilities
├── docs/                    Methodology and reproducibility documentation
├── notebooks/
│   └── dataset_visualization.ipynb   aggregate dataset exploration (verified: no
│                                      embedded outputs, no cached patient data)
└── results/                 Aggregate, cohort-level metrics and figures only
    ├── aggregate_metrics.json        manuscript-level metrics (MAE, RMSE, R²,
    │                                  Pearson r, CV summary) — no per-patient data
    ├── ablation_results.json         full feature-source/pipeline ablation results
    ├── feature_importance.csv        feature-level (not patient-level) summaries
    ├── permutation_importance.csv
    ├── feature_names.json
    └── figures/                       aggregate/cohort-level visualizations
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Usage

1. Obtain the DementiaBank Pitt Corpus through the legal access process
   above. Place the transcript directory and metadata file at the
   repository root, matching the layout the scripts expect:
   ```
   .
   ├── Pitt/            (from DementiaBank; not included in this repo)
   ├── Pitt-data.xlsx   (from DementiaBank; not included in this repo)
   └── src/
   ```
2. Run the main pipeline from within `src/`:
   ```bash
   cd src
   python train_optimal.py                 # full pipeline (200 Optuna trials)
   python train_optimal.py --quick          # faster run (30 trials), for smoke-testing
   python ablation_study.py                 # feature-source / pipeline ablations
   ```
3. LSTM baseline:
   ```bash
   python training_script_lstm.py
   python evaluate_lstm.py
   ```
4. Dataset visualization notebook (`notebooks/dataset_visualization.ipynb`)
   expects the same `Pitt/` / `Pitt-data.xlsx` placement at the repo root,
   plus derived files the pipeline scripts produce as they run.

## Reproducibility Workflow

`random_state=42` is fixed throughout (LightGBM, PCA, the Optuna sampler,
augmentation noise), and cross-validation uses patient-grouped
`GroupKFold` so no participant's data crosses the train/validation
boundary. See **`docs/REPRODUCIBILITY.md`** for full details, including
disclosed methodological limitations (non-nested preprocessing/tuning,
augmentation ordering) and an explicit note on a known-invalid metric in
the training code that should never be reported.

## Citation

If you use this code, please cite:

```
[Citation placeholder — to be updated upon publication]
Devatha, D. & Xiao, J. "Predicting Cognitive Function Using
Transformer-Derived Speech Representations and Longitudinal Coherence
Features." [Journal/venue, year, DOI].
```

## License

Source code is released under the MIT License (see `LICENSE`). This does
not extend to the DementiaBank Pitt Corpus itself, which remains subject
to its own data-use agreement.
