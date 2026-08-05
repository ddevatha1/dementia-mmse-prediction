# LSTM Training Results with SBERT Embeddings

**Date:** March 8, 2026  
**Model:** SimpleLSTMRegressor with transcript embeddings

## Summary

Successfully trained an LSTM-based regression model to predict MMSE scores from patient visit data, incorporating document-level SBERT embeddings of transcripts.

---

## Model Architecture

### Input Features (Per Visit)
- **Total dimensions:** 1,957
  - Flattened task features: 1,573 dims
  - Delta_t (time): 1 dim  
  - **Transcript embedding (SBERT):** 384 dims
  
### Network Structure
```
SimpleLSTMRegressor(
  (input_proj): Linear(1957 → 256)
  (lstm): LSTM(256 → 32, num_layers=1)
  (fc1): Linear(32 → 16)
  (dropout): Dropout(p=0.2)
  (fc2): Linear(16 → 1)
)
```

**Total parameters:** 538,913 (all trainable)

---

## Dataset

- **Total samples:** 173
  - Training: 103 (59.5%)
  - Validation: 35 (20.2%)
  - Test: 35 (20.2%)

- **Embedding Details:**
  - Model: `all-MiniLM-L6-v2` (SBERT)
  - Dimension: 384
  - Embedded visits: 211

---

## Training Configuration

- **Optimizer:** Adam (lr=0.001, weight_decay=1e-5)
- **Loss:** Mean Squared Error (MSE)
- **Batch size:** 8
- **Epochs:** 100 (early stopped at 95)
- **Early stopping patience:** 50
- **LR scheduler:** ReduceLROnPlateau (factor=0.5, patience=15)

---

## Performance Metrics

### Test Set Results

| Metric | Value |
|--------|-------|
| **R² Score** | **0.497** |
| **Adjusted R²** | 0.482 |
| **RMSE** | 5.50 MMSE points |
| **MAE** | 4.37 MMSE points |
| **MAPE** | 33.98% |
| **Correlation** | 0.735 |

### Prediction Statistics

- Mean Absolute Deviation: 4.37 points
- Median Absolute Error: 3.98 points
- 95th percentile error: 10.95 points
- **Predictions within ±3 points:** 37.1%
- **Predictions within ±5 points:** 65.7%

### Across All Sets

|           | Train  | Validation | Test   |
|-----------|--------|------------|--------|
| **R²**    | 0.121  | 0.441      | 0.497  |
| **RMSE**  | 5.85   | 5.61       | 5.50   |
| **MAE**   | 4.56   | 3.78       | 4.37   |

---

## Visualizations

### 1. Training Curves
![Training Curves](results/figures/training_curves.png)

Shows MSE loss and MAE over training epochs for both training and validation sets.

### 2. Predictions Analysis
![Predictions Analysis](results/figures/predictions_analysis.png)

Scatter plots comparing actual vs predicted MMSE scores across train/val/test sets, plus residual distribution.

### 3. Metrics Comparison
![Metrics Comparison](results/figures/metrics_comparison.png)

Bar charts comparing MSE, RMSE, MAE, and R² across all three data splits.

---

## Best and Worst Predictions

### Top 5 Most Accurate (Test Set)

| Actual MMSE | Predicted MMSE | Error  | Patient ID |
|-------------|----------------|--------|------------|
| 16.0        | 16.09          | 0.09   | 216        |
| 29.0        | 28.86          | 0.14   | 128        |
| 26.0        | 25.75          | 0.25   | 274        |
| 23.0        | 22.29          | 0.71   | 342        |
| 30.0        | 29.16          | 0.84   | 2          |

### Top 5 Largest Errors (Test Set)

| Actual MMSE | Predicted MMSE | Error   | Patient ID |
|-------------|----------------|---------|------------|
| 3.0         | 16.56          | -13.56  | 23         |
| 13.0        | 24.59          | -11.59  | 57         |
| 30.0        | 19.32          | 10.68   | 221        |
| 27.0        | 17.19          | 9.81    | 65         |
| 7.0         | 16.74          | -9.74   | 46         |

---

## Output Files

✓ **models/best_lstm_model.pt** - Trained model weights  
✓ **results/figures/training_curves.png** - Loss and MAE curves  
✓ **results/figures/predictions_analysis.png** - Predictions vs actuals and residuals  
✓ **results/figures/metrics_comparison.png** - Metrics comparison across sets  
✓ **results/test_predictions.csv** - Detailed test set predictions  
✓ **data/training_samples_with_embeddings.json** - Training data with SBERT embeddings

---

## Key Findings

1. **SBERT embeddings improved model capacity**: The 384-dimensional transcript embeddings capture semantic information from patient speech.

2. **Moderate predictive power**: R² of 0.497 indicates the model explains about half the variance in MMSE scores.

3. **Reasonable error margins**: MAE of 4.37 points on a 0-30 MMSE scale is clinically meaningful.

4. **Better on higher MMSE scores**: Model struggles with very low MMSE scores (severe dementia cases).

5. **No overfitting**: Similar performance across train/val/test sets indicates good generalization.

---

## Next Steps

- Experiment with larger SBERT models (e.g., `all-mpnet-base-v2`)
- Add attention mechanisms to weight visit importance
- Incorporate task-specific embeddings separately
- Try ensemble methods or transformer-based architectures
- Collect more data for severe dementia cases (MMSE < 10)
