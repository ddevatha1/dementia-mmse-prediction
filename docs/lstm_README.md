# LSTM Model for MMSE Prediction

This folder contains the LSTM (Long Short-Term Memory) deep learning model for predicting MMSE scores from sequential patient visit data.

## 📋 Overview

The LSTM model treats patient data as **sequential time series**, where each patient has multiple visits over time. Unlike traditional models that aggregate visit data, the LSTM learns temporal patterns and dependencies between visits.

### Key Features
- ✅ **Sequential modeling** - Captures temporal dependencies between visits
- ✅ **SBERT embeddings** - Uses semantic embeddings (384-dim) of visit transcripts
- ✅ **Variable-length sequences** - Handles different numbers of visits per patient
- ✅ **Best performance** - Highest R² score among all models (0.497)

---

## 📁 Files

### Main Files

- **`training_script_lstm.py`** - Main LSTM training script (1,011 lines)
  - Loads patient visit sequences
  - Computes or loads SBERT embeddings
  - Trains LSTM model with early stopping
  - Generates visualizations and results

- **`best_lstm_model.pt`** - Trained LSTM model weights
  - 538,913 trainable parameters
  - Best model from training (epoch 95)

- **`evaluate_lstm.py`** - Model evaluation script
  - Loads trained model
  - Computes metrics on test set
  - Compares to baseline predictors

- **`TRAINING_RESULTS.md`** - Comprehensive results documentation
  - Training metrics and curves
  - Test set performance
  - Visualizations
  - Architecture details

### Archive Files

- **`archive/training_script_old.py`** - Earlier version of training script
- **`archive/dry_run_check.py`** - Quick dry-run testing script

---

## 🏗️ Model Architecture

### SimpleLSTMRegressor

```
Input (per visit): 1,957 dimensions
  ├─ Flattened task features: 1,573 dims
  ├─ Time delta: 1 dim
  └─ SBERT transcript embedding: 384 dims

Network:
  ├─ Linear projection: 1,957 → 256
  ├─ LSTM layer: 256 → 32 (1 layer)
  ├─ Dense layer 1: 32 → 16
  ├─ Dropout: p=0.2
  └─ Output layer: 16 → 1 (MMSE score)
```

**Total parameters:** 538,913

---

## 📊 Performance Metrics

### Test Set Results

| Metric | Value |
|--------|-------|
| **R² Score** | **0.497** |
| **Adjusted R²** | 0.482 |
| **RMSE** | 5.50 MMSE points |
| **MAE** | 4.37 MMSE points |
| **MAPE** | 33.98% |
| **Correlation** | 0.735 |

### Prediction Accuracy

- Predictions within ±3 points: **37.1%**
- Predictions within ±5 points: **65.7%**
- Median absolute error: 3.98 points
- 95th percentile error: 10.95 points

---

## 🚀 Usage

### Training the Model

```bash
# Full training (100 epochs with early stopping)
python training_script_lstm.py

# Quick training (10 epochs)
python training_script_lstm.py --quick

# Custom configuration
python training_script_lstm.py --epochs 50

# Compute SBERT embeddings first (one-time)
python training_script_lstm.py --compute-embeddings

# Use custom training data
python training_script_lstm.py --training-file path/to/samples.json
```

### Evaluating the Model

```bash
# Run evaluation script
python evaluate_lstm.py
```

### Loading the Trained Model

```python
import torch
import torch.nn as nn

# Define model architecture (must match training)
class SimpleLSTMRegressor(nn.Module):
    def __init__(self, input_size=1957, hidden_size=32):
        super().__init__()
        self.input_proj = nn.Linear(input_size, 256)
        self.lstm = nn.LSTM(256, hidden_size, num_layers=1, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 16)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(16, 1)
    
    def forward(self, x):
        b, t, f = x.shape
        x_proj = self.input_proj(x.view(-1, f)).view(b, t, 256)
        lstm_out, (h_n, c_n) = self.lstm(x_proj)
        x = self.fc1(h_n[-1])
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x.squeeze(-1)

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleLSTMRegressor()
model.load_state_dict(torch.load('best_lstm_model.pt', map_location=device))
model.eval()

# Make predictions
with torch.no_grad():
    predictions = model(input_sequences)
```

---

## 📦 Dependencies

- Python 3.11+
- PyTorch
- sentence-transformers (for SBERT embeddings)
- scikit-learn
- numpy
- pandas
- matplotlib
- seaborn

Install with:
```bash
pip install torch sentence-transformers scikit-learn numpy pandas matplotlib seaborn
```

---

## 🔧 Training Configuration

### Data Split
- Training: 103 samples (59.5%)
- Validation: 35 samples (20.2%)
- Test: 35 samples (20.2%)
- Total: 173 samples

### Hyperparameters
- **Optimizer:** Adam (lr=0.001, weight_decay=1e-5)
- **Loss:** Mean Squared Error (MSE)
- **Batch size:** 8
- **Max epochs:** 100
- **Early stopping patience:** 50
- **LR scheduler:** ReduceLROnPlateau (factor=0.5, patience=15)

### SBERT Embeddings
- **Model:** `all-MiniLM-L6-v2`
- **Dimension:** 384
- **Input:** Full visit transcript (all tasks concatenated)
- **Embedded visits:** 211

---

## 📈 Visualizations

Training generates several visualizations in `results/figures/`:
- Training curves (loss and MAE over epochs)
- Predictions vs actual scatter plot
- Residual analysis
- Distribution plots

---

## 💡 Key Insights

### Advantages
1. **Best predictive accuracy** - Highest R² among all models
2. **Temporal modeling** - Captures patterns across visit sequences
3. **Rich representations** - Uses semantic embeddings of transcripts
4. **Handles variability** - Works with different sequence lengths

### Trade-offs
1. **Complexity** - 538K parameters requires more data
2. **Training time** - Takes longer than Random Forest
3. **Interpretability** - Less explainable than tree-based models
4. **Resource intensive** - Needs GPU for efficient training

---

## 📚 Related Documentation

- See [`../../data/`](../../data/) for data preparation
- See [`../../src/features.py`](../../src/features.py) for feature extraction
- See [`../README.md`](../README.md) for model comparisons
- See [`TRAINING_RESULTS.md`](TRAINING_RESULTS.md) for full results

---

## 🎯 Future Improvements

- [ ] Experiment with deeper LSTM architectures
- [ ] Try bidirectional LSTM
- [ ] Add attention mechanisms
- [ ] Ensemble with Random Forest predictions
- [ ] Fine-tune SBERT embeddings
- [ ] Hyperparameter optimization
