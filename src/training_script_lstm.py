#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Load training samples from pipeline.ipynb
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib
matplotlib.use('Agg')
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# CLI args: allow quick runs and epoch override
import argparse
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--quick', action='store_true', help='Run a quick training (small epochs, skip heavy plotting)')
parser.add_argument('--epochs', type=int, default=None, help='Override number of training epochs')
parser.add_argument('--use-regenerated', action='store_true', help='Use training_samples_regenerated.json instead of training_samples.json')
parser.add_argument('--training-file', type=str, default=None, help='Path to a training samples JSON file to use')
parser.add_argument('--noise-std', type=float, default=0.02,
                    help='Gaussian noise std as fraction of feature std dev for training augmentation (0 = disabled)')
parser.add_argument('--compute-embeddings', action='store_true', help='Compute per-visit transcript embeddings using SBERT and save updated samples')
args, _ = parser.parse_known_args()
OVERRIDE_EPOCHS = 10 if args.quick else args.epochs

# Load training samples (allow using regenerated per-patient file)
if args.training_file:
    training_file = args.training_file
elif args.use_regenerated and os.path.exists('data/training_samples_regenerated.json'):
    training_file = 'data/training_samples_regenerated.json'
else:
    training_file = 'data/training_samples.json'

print(f"Using training samples file: {training_file}")
with open(training_file, 'r') as f:
    training_samples_serializable = json.load(f)

print(f"✓ Loaded {len(training_samples_serializable)} training samples")
print(f"Sample keys: {training_samples_serializable[0].keys()}")
print(f"First sample input shape: {len(training_samples_serializable[0]['input'])} visits")

# SBERT embedding generation for transcripts
if args.compute_embeddings:
    print("\n" + "="*70)
    print("Computing SBERT embeddings for visit transcripts...")
    print("="*70)
    
    import re
    from pathlib import Path
    try:
        from sentence_transformers import SentenceTransformer
        print("Loading SBERT model (all-MiniLM-L6-v2)...")
        sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("✓ Model loaded (384-dim embeddings)")
    except ImportError:
        print("ERROR: sentence-transformers package not installed. Run: pip install sentence-transformers")
        exit(1)
    
    def preprocess_transcript_simple(raw_text: str) -> str:
        """Extract and clean participant speech from .cha transcript."""
        sentences = []
        for line in raw_text.splitlines():
            if line.startswith("*PAR:"):
                line = line[len("*PAR:"):].strip()
                sentences.append(line)
        
        # Clean control chars and timestamps
        sentences = [re.sub(r'[\x00-\x1F\x7F]', '', s) for s in sentences]
        sentences = [s.replace("\\t", "") for s in sentences]
        sentences = [re.sub(r'\[\+ exc\] [0-9]+_[0-9]+', '', s) for s in sentences]
        
        cleaned = []
        for sentence in sentences:
            tokens = sentence.split()
            filtered = [t for t in tokens if re.match(r"[A-Za-z]+(?:'[A-Za-z]+)?|[&+-].*", t)]
            cleaned.append(" ".join(filtered))
        
        return " ".join(cleaned)
    
    def load_visit_transcript(patient_id: str, visit_idx: int, pitt_root: str = "./Pitt/") -> str:
        """Load all task transcripts for a visit and concatenate."""
        patient_id_str = str(patient_id).zfill(3)
        tasks = ["cookie", "fluency", "recall", "sentence"]
        cohorts = ["Dementia", "Control"]
        
        all_text = []
        for task in tasks:
            for cohort in cohorts:
                cha_path = Path(pitt_root) / cohort / task / f"{patient_id_str}-{visit_idx}.cha"
                if cha_path.exists():
                    with open(cha_path, 'r', encoding='utf-8') as f:
                        raw = f.read()
                    clean = preprocess_transcript_simple(raw)
                    if clean.strip():
                        all_text.append(clean)
                    break  # found in this cohort, skip to next task
        
        return " ".join(all_text)
    
    def get_sbert_embedding(text: str) -> list:
        """Get embedding from SBERT model."""
        if not text.strip():
            # Return zero vector for empty text (will use actual dim after first call)
            return None
        
        embedding = sbert_model.encode(text, show_progress_bar=False)
        return embedding.tolist()
    
    # Load sequence list to get visit indices
    with open('data/sequence_list.json', 'r') as f:
        sequence_list = json.load(f)
    
    # Build mapping: (patient_id, sample_global_idx) -> visit_indices
    patient_sample_mapping = {}
    sample_counter = {}
    
    for seq_entry in sequence_list:
        pid = seq_entry['patient_id']
        if pid not in sample_counter:
            sample_counter[pid] = 0
        
        global_idx = sample_counter[pid]
        past_indices = seq_entry['past_indices']
        
        patient_sample_mapping[(pid, global_idx)] = past_indices
        sample_counter[pid] += 1
    
    # Process each sample and add embeddings
    embedding_dim = None
    samples_with_embeddings = 0
    total_visits = 0
    
    for sample_idx, sample in enumerate(training_samples_serializable):
        patient_id = sample['patient_id']
        
        # Get visit indices for this sample
        visit_indices = patient_sample_mapping.get((patient_id, sample_idx % sample_counter.get(patient_id, 1)))
        
        if visit_indices is None:
            # Fallback: assume sequential 0-indexed visits
            visit_indices = list(range(len(sample['input'])))
        
        for visit_pos, visit in enumerate(sample['input']):
            visit_idx = visit_indices[visit_pos] if visit_pos < len(visit_indices) else visit_pos
            
            # Load transcript text
            transcript_text = load_visit_transcript(patient_id, visit_idx)
            
            # Generate embedding
            if transcript_text.strip():
                embedding = get_sbert_embedding(transcript_text)
                if embedding:
                    visit['transcript_embedding'] = embedding
                    if embedding_dim is None:
                        embedding_dim = len(embedding)
                    samples_with_embeddings += 1
            else:
                # No transcript available - use zeros
                if embedding_dim is not None:
                    visit['transcript_embedding'] = [0.0] * embedding_dim
            
            total_visits += 1
        
        if (sample_idx + 1) % 10 == 0:
            print(f"  Processed {sample_idx + 1}/{len(training_samples_serializable)} samples ({total_visits} visits)...")
    
    # Save updated training samples
    output_file = training_file.replace('.json', '_with_embeddings.json')
    with open(output_file, 'w') as f:
        json.dump(training_samples_serializable, f, indent=2)
    
    print(f"\n✓ Added embeddings to {samples_with_embeddings} visits")
    print(f"✓ Embedding dimension: {embedding_dim}")
    print(f"✓ Saved to: {output_file}")
    print(f"\nTo use these embeddings for training, run:")
    print(f"  python training_script.py.py --training-file {output_file}")
    print(f"\nOr copy to data folder:")
    print(f"  mv {output_file} data/")
    print("\n" + "="*70)
    exit(0)

# In[2]:


# Custom Dataset class for PyTorch
class MMSESequenceDataset(Dataset):
    def __init__(self, samples, feature_scaler=None, delta_scaler=None, embedding_dim=None,
                 noise_std=0.0, training=False):
        """
        Args:
            noise_std: Gaussian noise level as a fraction of each feature's std dev.
                       Applied only when training=True. 0.02 is a good default.
            training:  Set True for the training split to enable noise augmentation.
        """
        self.samples = samples
        self.feature_scaler = feature_scaler
        self.delta_scaler = delta_scaler
        self.noise_std = noise_std
        self.training = training
        # Pre-compute per-feature std dev across all training visits for noise scaling
        if noise_std > 0 and training:
            all_feats = []
            for s in samples:
                for v in s['input']:
                    all_feats.append(np.array(v['features'], dtype=np.float32).flatten())
            if all_feats:
                feat_arr = np.vstack(all_feats)
                self._feat_std = feat_arr.std(axis=0).clip(min=1e-6)
            else:
                self._feat_std = None
        else:
            self._feat_std = None
        # Determine transcript embedding dimensionality (if provided in samples)
        if embedding_dim is not None:
            self.embedding_dim = embedding_dim
        else:
            # Try to infer from first sample; default to 0 if missing
            try:
                first_visit = samples[0]['input'][0]
                emb = first_visit.get('transcript_embedding')
                self.embedding_dim = len(emb) if emb is not None else 0
            except Exception:
                self.embedding_dim = 0
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Extract features and delta_t for each visit
        sequence = []
        for visit in sample['input']:
            features = np.array(visit['features'], dtype=np.float32)
            delta_t = np.array([visit['delta_t']], dtype=np.float32)
            # transcript_embedding is expected to be a dense vector per visit
            if 'transcript_embedding' in visit and visit['transcript_embedding'] is not None:
                transcript_embedding = np.array(visit['transcript_embedding'], dtype=np.float32).reshape(-1)
            else:
                # If not provided, fall back to zeros of inferred embedding_dim
                transcript_embedding = np.zeros(self.embedding_dim, dtype=np.float32)

            # Gaussian noise augmentation (training only)
            if self.training and self.noise_std > 0 and self._feat_std is not None:
                feat_flat = features.flatten()
                noise = np.random.randn(*feat_flat.shape).astype(np.float32) * (self._feat_std * self.noise_std)
                features = (feat_flat + noise).reshape(features.shape)

            # Apply scaling if provided
            if self.feature_scaler is not None:
                feat_shape = features.shape
                features_flat = features.reshape(-1)
                features_flat = self.feature_scaler.transform(features_flat.reshape(1, -1)).reshape(-1)
                features = features_flat.reshape(feat_shape)
            
            if self.delta_scaler is not None:
                delta_t = self.delta_scaler.transform(delta_t.reshape(1, -1))
            
            sequence.append({
                'features': torch.tensor(features),
                'delta_t': torch.tensor(delta_t),
                'transcript_embedding': torch.tensor(transcript_embedding)
            })
        
        # Concatenate features, delta_t and transcript embedding for each visit
        # Each visit: flattened task features + (1,) delta_t + (embedding_dim,) -> dynamic per-visit length
        visit_tensors = []
        for visit in sequence:
            features_flat = visit['features'].reshape(-1)  # (36,)
            delta_t = visit['delta_t'].squeeze()  # scalar
            # include transcript embedding if present
            emb = visit.get('transcript_embedding')
            if emb is not None and emb.numel() > 0:
                emb_flat = emb.reshape(-1)
                combined = torch.cat([features_flat, delta_t.unsqueeze(0), emb_flat])
            else:
                combined = torch.cat([features_flat, delta_t.unsqueeze(0)])
            visit_tensors.append(combined)
        
        # Stack all visits into a sequence: (num_visits, 37)
        sequence_tensor = torch.stack(visit_tensors)
        
        # Target label
        label = torch.tensor(sample['label'], dtype=torch.float32)
        
        return sequence_tensor, label, sample['patient_id']

print("✓ Custom Dataset class defined")

# In[3]:


# Split data into train/validation/test sets (60/20/20) — grouped by patient
from sklearn.model_selection import GroupShuffleSplit

# Extract patient IDs for group-aware splitting
all_patient_ids = np.array([s['patient_id'] for s in training_samples_serializable])

# First split: 60% train, 40% temp (grouped by patient)
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
train_idx, temp_idx = next(gss1.split(training_samples_serializable, groups=all_patient_ids))

train_samples = [training_samples_serializable[i] for i in train_idx]
temp_samples = [training_samples_serializable[i] for i in temp_idx]
temp_patient_ids = all_patient_ids[temp_idx]

# Split temp into 50% validation, 50% test (grouped by patient)
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
val_idx, test_idx = next(gss2.split(temp_samples, groups=temp_patient_ids))

val_samples = [temp_samples[i] for i in val_idx]
test_samples = [temp_samples[i] for i in test_idx]

# Verify zero patient overlap
train_pids = set(s['patient_id'] for s in train_samples)
val_pids = set(s['patient_id'] for s in val_samples)
test_pids = set(s['patient_id'] for s in test_samples)
assert len(train_pids & val_pids) == 0, "Patient leakage: train ∩ val"
assert len(train_pids & test_pids) == 0, "Patient leakage: train ∩ test"
assert len(val_pids & test_pids) == 0, "Patient leakage: val ∩ test"

print(f"Data split (patient-grouped, no leakage):")
print(f"  Train: {len(train_samples)} samples ({100*len(train_samples)/len(training_samples_serializable):.1f}%) — {len(train_pids)} patients")
print(f"  Validation: {len(val_samples)} samples ({100*len(val_samples)/len(training_samples_serializable):.1f}%) — {len(val_pids)} patients")
print(f"  Test: {len(test_samples)} samples ({100*len(test_samples)/len(training_samples_serializable):.1f}%) — {len(test_pids)} patients")
print(f"  ✓ Zero patient overlap across splits")

# Collect all features for scaling (fit ONLY on the training split to avoid leakage)
all_features = []
all_deltas = []
for sample in train_samples:
    for visit in sample['input']:
        features = np.array(visit['features'], dtype=np.float32).flatten()
        all_features.append(features)
        all_deltas.append([visit['delta_t']])

all_features = np.array(all_features)
all_deltas = np.array(all_deltas)

# Fit scalers on training visits only
feature_scaler = StandardScaler()
feature_scaler.fit(all_features)

delta_scaler = StandardScaler()
delta_scaler.fit(all_deltas)

print(f"\n✓ Scalers fitted on {len(all_features)} training visit features")

# In[4]:


# Custom collate function to handle variable-length sequences
def collate_fn_variable_length(batch):
    """
    Collate function for variable-length sequences.
    Pads sequences to the maximum length in the batch.
    """
    sequences, labels, patient_ids = zip(*batch)
    
    # Find max sequence length in batch
    max_len = max(seq.shape[0] for seq in sequences)
    
    # Pad all sequences to max_len
    padded_sequences = []
    for seq in sequences:
        if seq.shape[0] < max_len:
            # Pad with zeros: (num_visits, 37) -> (max_len, 37)
            padding = torch.zeros(max_len - seq.shape[0], seq.shape[1])
            padded_seq = torch.cat([seq, padding], dim=0)
        else:
            padded_seq = seq
        padded_sequences.append(padded_seq)
    
    # Stack into batch
    sequences_batch = torch.stack(padded_sequences)  # (batch_size, max_len, 37)
    labels_batch = torch.stack([torch.tensor(l) for l in labels])  # (batch_size,)
    
    return sequences_batch, labels_batch, list(patient_ids)

# Create datasets and dataloaders
# noise_std > 0 enables Gaussian noise augmentation on training features (per-feature std-scaled)
train_dataset = MMSESequenceDataset(train_samples, feature_scaler, delta_scaler,
                                     noise_std=args.noise_std, training=True)
val_dataset = MMSESequenceDataset(val_samples, feature_scaler, delta_scaler)
test_dataset = MMSESequenceDataset(test_samples, feature_scaler, delta_scaler)
print(f"✓ Training dataset noise augmentation: noise_std={args.noise_std} ({'enabled' if args.noise_std > 0 else 'disabled'})")

batch_size = 8

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_variable_length)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_variable_length)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_variable_length)

print(f"✓ DataLoaders created with batch_size={batch_size}")
print(f"✓ Custom collate function handles variable-length sequences")
print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches: {len(val_loader)}")
print(f"  Test batches: {len(test_loader)}")

# Test a batch shape
# Determine per-visit input size (flattened features + delta)
input_size_per_visit = train_dataset[0][0].shape[1]

sample_batch = next(iter(train_loader))
print(f"\nSample batch shapes:")
print(f"  Sequence input: {sample_batch[0].shape} (batch_size, max_visits, input_size_per_visit)")
print(f"  Labels: {sample_batch[1].shape}")
print(f"  Note: Padded sequences in batch have variable original lengths")

# In[5]:


# LSTM Regression Model
class MMSELSTMRegressor(nn.Module):
    def __init__(self, input_size=37, hidden_size=64, num_layers=2, dropout=0.3, output_size=1):
        super(MMSELSTMRegressor, self).__init__()
        # Project high-dim per-visit inputs to lower dimension before LSTM
        self.proj_dim = 256
        self.input_proj = nn.Linear(input_size, self.proj_dim)
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=self.proj_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Dense layers for regression
        self.dense1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.dense2 = nn.Linear(32, 16)
        self.output = nn.Linear(16, output_size)
        
    def forward(self, x):
        # x shape: (batch_size, num_visits, input_size)
        # project per-visit inputs
        b, t, f = x.shape
        x_proj = self.input_proj(x.view(-1, f)).view(b, t, self.proj_dim)
        lstm_out, (h_n, c_n) = self.lstm(x_proj)
        
        # Use the last hidden state
        last_hidden = h_n[-1]  # (batch_size, hidden_size)
        
        # Pass through dense layers
        x = self.dense1(last_hidden)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.dense2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        
        return x.squeeze(-1)  # Return shape: (batch_size,)

# Check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ Device: {device}")

# Initialize model
model = MMSELSTMRegressor(
    input_size=input_size_per_visit,
    hidden_size=64,
    num_layers=2,
    dropout=0.3,
    output_size=1
)

model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\nModel Architecture:")
print(model)
print(f"\nTotal parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# In[11]:


# Training configuration (improved)
learning_rate = 0.01  # Increased from 0.001
num_epochs = OVERRIDE_EPOCHS if OVERRIDE_EPOCHS is not None else 500
patience = 60  # Increased from 30 (allow more epochs before early stopping)

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
try:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20
    )
except TypeError:
    # Fallback for torch versions with different signature
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)

# Training history
history = {
    'train_loss': [],
    'val_loss': [],
    'train_mae': [],
    'val_mae': []
}

best_val_loss = float('inf')
patience_counter = 0
best_epoch = 0

print(f"Training configuration:")
print(f"  Learning rate: {learning_rate}")
print(f"  Epochs: {num_epochs}")
print(f"  Early stopping patience: {patience}")
print(f"  Optimizer: Adam (weight_decay=1e-5)")
print(f"  LR Scheduler: ReduceLROnPlateau (factor=0.5, patience=20)")
print(f"\n{'='*70}")
print(f"Training started...")
print(f"{'='*70}")
print(f"\n{'='*70}")
print(f"Training started...")
print(f"{'='*70}")

# In[12]:


# Reinitialize model before retraining
model = MMSELSTMRegressor(
    input_size=input_size_per_visit,
    hidden_size=64,
    num_layers=2,
    dropout=0.3,
    output_size=1
)
model.to(device)

print("✓ Model reinitialized for retraining")

# In[14]:


# Simpler model architecture - more appropriate for small dataset
class SimpleLSTMRegressor(nn.Module):
    def __init__(self, input_size=37, hidden_size=32, dropout=0.2, output_size=1):
        super(SimpleLSTMRegressor, self).__init__()
        # Project high-dim per-visit inputs to lower dimension before LSTM
        self.proj_dim = 256
        self.input_proj = nn.Linear(input_size, self.proj_dim)

        self.lstm = nn.LSTM(
            input_size=self.proj_dim,
            hidden_size=hidden_size,
            num_layers=1,  # Single layer
            batch_first=True
        )
        
        # Simpler dense layers
        self.fc1 = nn.Linear(hidden_size, 16)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(16, output_size)
        
    def forward(self, x):
        # project per-visit inputs
        b, t, f = x.shape
        x_proj = self.input_proj(x.view(-1, f)).view(b, t, self.proj_dim)
        lstm_out, (h_n, c_n) = self.lstm(x_proj)
        last_hidden = h_n[-1]  # (batch_size, hidden_size)
        
        x = torch.relu(self.fc1(last_hidden))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x.squeeze(-1)

# Reinitialize with simpler model
model = SimpleLSTMRegressor(
    input_size=input_size_per_visit,
    hidden_size=32,
    dropout=0.2,
    output_size=1
)
model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("✓ Simpler LSTM model initialized")
print(f"\nModel Architecture:")
print(model)
print(f"\nTotal parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Update training config for simpler model (more stable lr for full training)
learning_rate = 0.001
num_epochs = OVERRIDE_EPOCHS if OVERRIDE_EPOCHS is not None else 300
patience = 50

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
try:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=15
    )
except TypeError:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)

history = {
    'train_loss': [],
    'val_loss': [],
    'train_mae': [],
    'val_mae': []
}

best_val_loss = float('inf')
patience_counter = 0
best_epoch = 0

print(f"\n{'='*70}")
print(f"Retraining with simpler model...")
print(f"Learning rate: {learning_rate}, Epochs: {num_epochs}, Patience: {patience}")
print(f"{'='*70}")


# In[15]:


# Training loop with early stopping
for epoch in range(num_epochs):
    # Training phase
    model.train()
    train_loss = 0.0
    train_mae = 0.0
    train_predictions = []
    train_actuals = []
    
    for sequences, labels, patient_ids in train_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)
        
        # Forward pass
        predictions = model(sequences)
        loss = criterion(predictions, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item() * sequences.size(0)
        train_mae += torch.nn.functional.l1_loss(predictions, labels).item() * sequences.size(0)
        
        train_predictions.extend(predictions.detach().cpu().numpy())
        train_actuals.extend(labels.detach().cpu().numpy())
    
    train_loss /= len(train_dataset)
    train_mae /= len(train_dataset)
    history['train_loss'].append(train_loss)
    history['train_mae'].append(train_mae)
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    val_mae = 0.0
    val_predictions = []
    val_actuals = []
    
    with torch.no_grad():
        for sequences, labels, patient_ids in val_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)
            
            predictions = model(sequences)
            loss = criterion(predictions, labels)
            
            val_loss += loss.item() * sequences.size(0)
            val_mae += torch.nn.functional.l1_loss(predictions, labels).item() * sequences.size(0)
            
            val_predictions.extend(predictions.detach().cpu().numpy())
            val_actuals.extend(labels.detach().cpu().numpy())
    
    val_loss /= len(val_dataset)
    val_mae /= len(val_dataset)
    history['val_loss'].append(val_loss)
    history['val_mae'].append(val_mae)
    
    # Learning rate scheduling (guard for scheduler fallback)
    if scheduler is not None:
        try:
            scheduler.step(val_loss)
        except Exception:
            try:
                scheduler.step()
            except Exception:
                pass
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_epoch = epoch
        # Save best model
        torch.save(model.state_dict(), 'models/best_lstm_model.pt')
    else:
        patience_counter += 1
    
    # Print progress
    if (epoch + 1) % 10 == 0 or patience_counter >= patience:
        print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Train MAE: {train_mae:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.4f} | "
              f"Best: {best_epoch+1} | Patience: {patience_counter}/{patience}")
    
    # Early stopping check
    if patience_counter >= patience:
        print(f"\n✓ Early stopping at epoch {epoch+1} (best epoch: {best_epoch+1})")
        break

print(f"\n{'='*70}")
print(f"Training completed!")
print(f"{'='*70}")

# In[16]:


# Load best model for evaluation
model.load_state_dict(torch.load('models/best_lstm_model.pt'))
model.eval()

# Test phase
test_predictions = []
test_actuals = []
test_patient_ids = []

with torch.no_grad():
    for sequences, labels, patient_ids in test_loader:
        sequences = sequences.to(device)
        predictions = model(sequences)
        
        test_predictions.extend(predictions.detach().cpu().numpy())
        test_actuals.extend(labels.detach().cpu().numpy())
        test_patient_ids.extend(patient_ids)

test_predictions = np.array(test_predictions)
test_actuals = np.array(test_actuals)

print(f"✓ Test predictions generated")
print(f"  Predictions shape: {test_predictions.shape}")
print(f"  Actuals shape: {test_actuals.shape}")

# In[17]:


# Comprehensive evaluation metrics
def calculate_metrics(y_true, y_pred):
    """Calculate comprehensive regression metrics."""
    # Convert to numpy arrays if they're lists
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Adjusted R²
    n = len(y_true)
    p = 1  # number of predictors (for regression output)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else r2
    
    # MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    
    # Correlation coefficient
    correlation = np.corrcoef(y_true, y_pred)[0, 1]
    
    # Bias and Variance
    bias = np.mean(y_pred - y_true)
    variance_pred = np.var(y_pred)
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'Adjusted R²': adj_r2,
        'MAPE': mape,
        'Correlation': correlation,
        'Bias': bias,
        'Variance': variance_pred
    }

# Convert lists to numpy arrays and calculate metrics for all sets
train_actuals = np.array(train_actuals)
train_predictions = np.array(train_predictions)
val_actuals = np.array(val_actuals)
val_predictions = np.array(val_predictions)

train_metrics = calculate_metrics(train_actuals, train_predictions)
val_metrics = calculate_metrics(val_actuals, val_predictions)
test_metrics = calculate_metrics(test_actuals, test_predictions)

print(f"\n{'='*80}")
print(f"{'COMPREHENSIVE EVALUATION METRICS':^80}")
print(f"{'='*80}")

# Create metrics dataframe
metrics_df = pd.DataFrame({
    'Train': train_metrics,
    'Validation': val_metrics,
    'Test': test_metrics
})

print(f"\n{metrics_df.to_string()}")

# Additional statistics
print(f"\n{'='*80}")
print(f"{'PREDICTION STATISTICS':^80}")
print(f"{'='*80}")

print(f"\nTest Set:")
print(f"  Actual MMSE - Mean: {test_actuals.mean():.2f}, Std: {test_actuals.std():.2f}, "
      f"Min: {test_actuals.min():.2f}, Max: {test_actuals.max():.2f}")
print(f"  Predicted MMSE - Mean: {test_predictions.mean():.2f}, Std: {test_predictions.std():.2f}, "
      f"Min: {test_predictions.min():.2f}, Max: {test_predictions.max():.2f}")
print(f"  Prediction Error - Mean: {(test_predictions - test_actuals).mean():.2f}, "
      f"Std: {(test_predictions - test_actuals).std():.2f}")

# In[18]:


# Visualization: Loss curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# MSE Loss curve
axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2, marker='o', markersize=4)
axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2, marker='s', markersize=4)
axes[0].axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
axes[0].set_ylabel('MSE Loss', fontsize=12, fontweight='bold')
axes[0].set_title('Training and Validation MSE Loss', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)
axes[0].set_yscale('log')

# MAE curve
axes[1].plot(history['train_mae'], label='Train MAE', linewidth=2, marker='o', markersize=4)
axes[1].plot(history['val_mae'], label='Validation MAE', linewidth=2, marker='s', markersize=4)
axes[1].axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
axes[1].set_ylabel('MAE (MMSE points)', fontsize=12, fontweight='bold')
axes[1].set_title('Training and Validation MAE', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/training_curves.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"✓ Training curves saved to 'results/figures/training_curves.png'")

# In[19]:


# Visualization: Predictions vs Actuals
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Train set
axes[0, 0].scatter(train_actuals, train_predictions, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[0, 0].plot([train_actuals.min(), train_actuals.max()], 
                 [train_actuals.min(), train_actuals.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0, 0].set_xlabel('Actual MMSE Score', fontsize=11, fontweight='bold')
axes[0, 0].set_ylabel('Predicted MMSE Score', fontsize=11, fontweight='bold')
axes[0, 0].set_title(f'Train Set (n={len(train_actuals)}, R²={train_metrics["R²"]:.3f})', 
                      fontsize=12, fontweight='bold')
axes[0, 0].legend(fontsize=10)
axes[0, 0].grid(True, alpha=0.3)

# Validation set
axes[0, 1].scatter(val_actuals, val_predictions, alpha=0.6, s=50, color='orange', edgecolors='black', linewidth=0.5)
axes[0, 1].plot([val_actuals.min(), val_actuals.max()], 
                 [val_actuals.min(), val_actuals.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0, 1].set_xlabel('Actual MMSE Score', fontsize=11, fontweight='bold')
axes[0, 1].set_ylabel('Predicted MMSE Score', fontsize=11, fontweight='bold')
axes[0, 1].set_title(f'Validation Set (n={len(val_actuals)}, R²={val_metrics["R²"]:.3f})', 
                      fontsize=12, fontweight='bold')
axes[0, 1].legend(fontsize=10)
axes[0, 1].grid(True, alpha=0.3)

# Test set
axes[1, 0].scatter(test_actuals, test_predictions, alpha=0.6, s=50, color='green', edgecolors='black', linewidth=0.5)
axes[1, 0].plot([test_actuals.min(), test_actuals.max()], 
                 [test_actuals.min(), test_actuals.max()], 'r--', lw=2, label='Perfect Prediction')
axes[1, 0].set_xlabel('Actual MMSE Score', fontsize=11, fontweight='bold')
axes[1, 0].set_ylabel('Predicted MMSE Score', fontsize=11, fontweight='bold')
axes[1, 0].set_title(f'Test Set (n={len(test_actuals)}, R²={test_metrics["R²"]:.3f})', 
                      fontsize=12, fontweight='bold')
axes[1, 0].legend(fontsize=10)
axes[1, 0].grid(True, alpha=0.3)

# Residuals
train_residuals = train_actuals - train_predictions
val_residuals = val_actuals - val_predictions
test_residuals = test_actuals - test_predictions

axes[1, 1].hist(train_residuals, bins=15, alpha=0.5, label='Train', edgecolor='black')
axes[1, 1].hist(val_residuals, bins=15, alpha=0.5, label='Validation', edgecolor='black')
axes[1, 1].hist(test_residuals, bins=15, alpha=0.5, label='Test', edgecolor='black')
axes[1, 1].axvline(0, color='red', linestyle='--', lw=2, label='Zero Error')
axes[1, 1].set_xlabel('Residuals (Actual - Predicted)', fontsize=11, fontweight='bold')
axes[1, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
axes[1, 1].set_title('Residual Distribution Across Sets', fontsize=12, fontweight='bold')
axes[1, 1].legend(fontsize=10)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/predictions_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"✓ Predictions analysis saved to 'results/figures/predictions_analysis.png'")

# In[20]:


# Visualization: Metrics comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics_to_plot = ['MSE', 'RMSE', 'MAE', 'R²']
sets = ['Train', 'Validation', 'Test']

for idx, metric in enumerate(metrics_to_plot):
    ax = axes[idx // 2, idx % 2]
    values = [train_metrics[metric], val_metrics[metric], test_metrics[metric]]
    colors = ['blue', 'orange', 'green']
    bars = ax.bar(sets, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
    ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/figures/metrics_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"✓ Metrics comparison saved to 'results/figures/metrics_comparison.png'")

# In[21]:


# Export results to CSV for further analysis
results_df = pd.DataFrame({
    'Actual_MMSE': test_actuals,
    'Predicted_MMSE': test_predictions,
    'Residual': test_residuals,
    'Absolute_Error': np.abs(test_residuals),
    'Percent_Error': np.abs(test_residuals) / (test_actuals + 1e-8) * 100,
    'Patient_ID': test_patient_ids
})

results_df.to_csv('results/test_predictions.csv', index=False)

print(f"✓ Test predictions exported to 'results/test_predictions.csv'")
print(f"\nTop 10 predictions (by absolute error):")
print(results_df.sort_values('Absolute_Error', ascending=False).head(10).to_string(index=False))

print(f"\nTop 10 best predictions:")
print(results_df.sort_values('Absolute_Error', ascending=True).head(10).to_string(index=False))

# In[22]:


# Final Summary Report
print(f"\n\n{'='*80}")
print(f"{'LSTM REGRESSION MODEL - FINAL SUMMARY REPORT':^80}")
print(f"{'='*80}")

print(f"\n{'DATASET INFORMATION':^80}")
print(f"{'-'*80}")
print(f"Total samples: {len(training_samples_serializable)}")
print(f"  Train: {len(train_samples)} ({100*len(train_samples)/len(training_samples_serializable):.1f}%)")
print(f"  Validation: {len(val_samples)} ({100*len(val_samples)/len(training_samples_serializable):.1f}%)")
print(f"  Test: {len(test_samples)} ({100*len(test_samples)/len(training_samples_serializable):.1f}%)")

print(f"\n{'MODEL ARCHITECTURE':^80}")
print(f"{'-'*80}")
embedding_dim = getattr(train_dataset, 'embedding_dim', 0)
print(f"Input features: {input_size_per_visit} per visit (36 flattened features + 1 delta_t{' + ' + str(embedding_dim) + ' transcript embedding' if embedding_dim>0 else ''})")
print(f"LSTM layers: 2 (hidden_size=64, dropout=0.3)")
print(f"Dense layers: 2 (64→32→16→1)")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

print(f"\n{'TRAINING CONFIGURATION':^80}")
print(f"{'-'*80}")
print(f"Optimizer: Adam (lr=0.001, weight_decay=1e-5)")
print(f"Loss function: Mean Squared Error (MSE)")
print(f"Batch size: {batch_size}")
print(f"Epochs trained: {best_epoch + 1}")
print(f"Early stopping patience: {patience}")
print(f"LR scheduling: ReduceLROnPlateau (factor=0.5, patience=10)")

print(f"\n{'TEST SET PERFORMANCE':^80}")
print(f"{'-'*80}")
print(f"R² Score: {test_metrics['R²']:.4f}")
print(f"Adjusted R²: {test_metrics['Adjusted R²']:.4f}")
print(f"RMSE: {test_metrics['RMSE']:.4f} MMSE points")
print(f"MAE: {test_metrics['MAE']:.4f} MMSE points")
print(f"MAPE: {test_metrics['MAPE']:.2f}%")
print(f"Correlation: {test_metrics['Correlation']:.4f}")

print(f"\n{'PREDICTION ANALYSIS':^80}")
print(f"{'-'*80}")
print(f"Mean Absolute Deviation: {np.mean(np.abs(test_residuals)):.2f} points")
print(f"Median Absolute Error: {np.median(np.abs(test_residuals)):.2f} points")
print(f"95th percentile error: {np.percentile(np.abs(test_residuals), 95):.2f} points")
print(f"Predictions within ±3 points: {np.sum(np.abs(test_residuals) <= 3) / len(test_residuals) * 100:.1f}%")
print(f"Predictions within ±5 points: {np.sum(np.abs(test_residuals) <= 5) / len(test_residuals) * 100:.1f}%")

print(f"\n{'OUTPUT FILES':^80}")
print(f"{'-'*80}")
print(f"✓ models/best_lstm_model.pt - Trained model weights")
print(f"✓ results/figures/training_curves.png - Loss and MAE curves")
print(f"✓ results/figures/predictions_analysis.png - Predictions vs actuals and residuals")
print(f"✓ results/figures/metrics_comparison.png - Metrics comparison across sets")
print(f"✓ results/test_predictions.csv - Detailed test set predictions")

print(f"\n{'='*80}")
print(f"{'TRAINING COMPLETED SUCCESSFULLY':^80}")
print(f"{'='*80}\n")
