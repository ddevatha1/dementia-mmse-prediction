#!/usr/bin/env python
# coding: utf-8

# In[1]:


from transformers import logging
logging.set_verbosity_error()   # or logging.set_verbosity_warning()


# In[2]:


import pandas as pd
import json

df = pd.read_excel('Pitt-data.xlsx', sheet_name=1, header=2)
df = df[0:].reset_index(drop=True)
df.rename(columns={'mms': 'mmse1'}, inplace=True)
df.rename(columns={'visit2da': 'visit2'}, inplace=True)
df.rename(columns={'idate': 'visit1'}, inplace=True)

# In[3]:


from features import *
from preprocessing import load_patient_data

patient_data = load_patient_data(df)

def coherence_features(s: list): # s = sent-tokenized transcript
    feature_vector = list()

    feature_vector.append(adjacent_cosine_similarity(s))
    feature_vector.append(windowed_embedding_coherence(s))
    feature_vector.append(intra_sentence_repetition(s))
    feature_vector.append(lexical_overlap(s))
    feature_vector.append(filler_rate(s))

    # coref metrics
    feature_vector.append(avg_chain_len(s))
    feature_vector.append(coref_density(s))
    feature_vector.append(singleton_ratio(s))
    feature_vector.append(entity_transition_entropy(s))

    return feature_vector

# In[4]:


from sentence_transformers import SentenceTransformer
_sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

# In[5]:


def single_feature_extraction(task_meta: dict, fallback_mmse=None):
    # text data
    sent_list = task_meta.get("preprocessed_transcript", [])
    text = " ".join(sent_list)

    embeddings = _sbert_model.encode(text, show_progress_bar=False)

    # --- MMSE fallback logic ---
    label = (
        task_meta.get("mmse") or
        task_meta.get("MMSE") or     # tolerate alt casing
        fallback_mmse
    )

    features = [coherence_features(sent_list), embeddings]
    return features, label


# In[6]:


from datetime import datetime

def time_delta(date1, date2):
    d1 = datetime.strptime(date1, "%Y-%m-%d")
    d2 = datetime.strptime(date2, "%Y-%m-%d")

    delta = d2 - d1
    return delta.days

# In[7]:




import copy  # for deep copy

data = []

for patient_id, visits in patient_data.items():
    combined_data = {}

    # --- build visit-level records ---
    for ts, visit_entry in visits.items():
        visit_label = visit_entry["mmse"]  # one label per visit
        task_samples = []

        for task_name, task_meta in visit_entry["tasks"].items():
            try:
                feat, _ = single_feature_extraction(task_meta)
            except Exception:
                continue

            task_samples.append({
                "task": task_name,
                "features": feat
            })

        if task_samples:
            combined_data[ts] = {
                "samples": task_samples,
                "label": visit_label
            }

    if not combined_data:
        continue

    ts_list = sorted(combined_data.keys())

    # -------- Case 1: only one visit --------
    if len(ts_list) == 1:
        ts = ts_list[0]
        label = combined_data[ts]["label"]

        for sample in combined_data[ts]["samples"]:
            data.append((copy.deepcopy(sample["features"]), label))
        continue

    # -------- Case 2: longitudinal (use history to predict next MMSE) --------
    for j in range(1, len(ts_list)):
        target_ts = ts_list[j]
        target_label = combined_data[target_ts]["label"]

        # build features from all prior visits
        features = []
        for k in range(j):
            prev_ts = ts_list[k]
            delta = time_delta(prev_ts, target_ts)
            prev_mmse = combined_data[prev_ts]["label"]  # include past MMSE

            for sample in combined_data[prev_ts]["samples"]:
                # sample['features'] is [handcrafted_features_list, embedding_vector]
                feat_obj = sample["features"]
                handcrafted = feat_obj[0] if len(feat_obj) > 0 else [0.0] * 9
                embedding_vec = feat_obj[1] if len(feat_obj) > 1 else None

                # convert embedding to numeric list (handle list/ndarray/string)
                emb_list = []
                try:
                    if embedding_vec is None:
                        emb_list = [0.0] * _sbert_model.get_sentence_embedding_dimension()
                    elif isinstance(embedding_vec, (list, tuple, np.ndarray)):
                        emb_list = list(np.array(embedding_vec, dtype=float))
                    elif isinstance(embedding_vec, str):
                        nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", embedding_vec)
                        emb_list = [float(x) for x in nums] if nums else [0.0] * _sbert_model.get_sentence_embedding_dimension()
                    else:
                        emb_list = [float(embedding_vec)]
                except Exception:
                    emb_list = [0.0] * _sbert_model.get_sentence_embedding_dimension()

                # ensure handcrafted length is 9
                handcrafted = list(handcrafted)
                if len(handcrafted) < 9:
                    handcrafted = handcrafted + [0.0] * (9 - len(handcrafted))

                # combine handcrafted + full embedding vector
                combined_feat = list(handcrafted) + emb_list
                # append both delta and past MMSE
                features.append(combined_feat + [delta, prev_mmse])

        # one data sample per TASK at target visit
        for sample in combined_data[target_ts]["samples"]:
            # use a deep copy so each sample is independent
            data.append((copy.deepcopy(features), target_label))

# In[8]:


def patient_data_to_dataframe(patient_data: dict) -> pd.DataFrame:
    """
    Convert patient data dictionary to a pandas DataFrame.
    
    Each row represents one visit with the feature matrix, MMSE score, and metadata.
    
    Args:
        patient_data: Dictionary with structure {patient_id: {date: {mmse, visit_index, tasks: {...}}}}
    
    Returns:
        DataFrame with columns: patient_id, visit_number, date_of_visit, time_since_last_visit, 
                               feature_matrix, mmse_score
    """
    rows = []
    
    for patient_id, visits in patient_data.items():
        # Sort visits by date
        sorted_visit_dates = sorted(visits.keys())
        
        for visit_idx, visit_date in enumerate(sorted_visit_dates):
            visit_entry = visits[visit_date]
            mmse_score = visit_entry["mmse"]
            visit_number = visit_entry["visit_index"] + 1  # 1-indexed
            
            # Calculate time since last visit
            time_since_last_visit = None
            if visit_idx > 0:
                prev_date = sorted_visit_dates[visit_idx - 1]
                time_since_last_visit = time_delta(prev_date, visit_date)
            
            # Collect all features from all tasks for this visit
            feature_list = []
            for task_name, task_meta in visit_entry["tasks"].items():
                try:
                    feat, _ = single_feature_extraction(task_meta)
                    feature_list.append({
                        "task": task_name,
                        "features": feat
                    })
                except Exception:
                    continue
            
            # Create a row for this visit
            row = {
                "patient_id": patient_id,
                "visit_number": visit_number,
                "date_of_visit": visit_date,
                "time_since_last_visit": time_since_last_visit,
                "feature_matrix": feature_list,
                "mmse_score": mmse_score
            }
            rows.append(row)
    
    # Convert to DataFrame
    df_patients = pd.DataFrame(rows)
    return df_patients

# Create the DataFrame
df_patients = patient_data_to_dataframe(patient_data)
print(df_patients.head())
print(f"\nDataFrame shape: {df_patients.shape}")
print(f"\nColumns: {df_patients.columns.tolist()}")

# In[9]:


# Save the DataFrame to file
df_patients.to_csv('patient_visits_dataframe.csv', index=False)
df_patients.to_pickle('patient_visits_dataframe.pkl')

print("DataFrame saved to:")
print("  - patient_visits_dataframe.csv")
print("  - patient_visits_dataframe.pkl")

# In[10]:


import pandas as pd

df = pd.read_csv('patient_visits_dataframe.csv')
df


# In[11]:


import ast
import json

# Load patient visits data
df_visits = pd.read_csv('patient_visits_dataframe.csv')

print(f"Total records: {len(df_visits)}")
print(f"Unique patients: {df_visits['patient_id'].nunique()}")
print(f"\nDataFrame shape: {df_visits.shape}")
print(f"Columns: {df_visits.columns.tolist()}")


# In[6]:


# Build sequences for time-series prediction
# For each patient: use all past visits to predict the current visit's MMSE score

# Build one sequence per patient: use all previous visits to predict the last visit's MMSE
list_seq = []
grouped = df_visits.groupby('patient_id', sort=False)

for patient_id, patient_group in grouped:
    # Sort by visit_number to ensure chronological order
    patient_group = patient_group.sort_values('visit_number').reset_index(drop=True)
    num_visits = len(patient_group)
    if num_visits == 0:
        continue

    # Use the last visit as the target and all previous visits as past_visits
    past_visits = patient_group.iloc[:num_visits-1].copy()
    target_visit = patient_group.iloc[num_visits-1]

    sample = {
        'patient_id': patient_id,
        'past_visits': len(past_visits),
        'target_visit_number': int(target_visit['visit_number']),
        'target_mmse': float(target_visit['mmse_score']) if pd.notna(target_visit['mmse_score']) else None,
        'target_date': str(target_visit['date_of_visit']),
        'past_mmse_scores': past_visits['mmse_score'].tolist(),
        'past_dates': past_visits['date_of_visit'].tolist(),
        'past_indices': past_visits.index.tolist(),
        'target_index': target_visit.name
    }

    list_seq.append(sample)

print(f"Total sequences created: {len(list_seq)}")
print(f"\nSequences per patient:")
seq_per_patient = {}
for seq in list_seq:
    pid = seq['patient_id']
    seq_per_patient[pid] = seq_per_patient.get(pid, 0) + 1

for pid in sorted(seq_per_patient.keys()):
    print(f"  Patient {pid}: {seq_per_patient[pid]} sequences")

print(f"\nFirst 3 sequence samples:")
for i, seq in enumerate(list_seq[:3]):
    print(f"\nSequence {i+1}:")
    print(f"  Patient: {seq['patient_id']}")
    print(f"  Predicting visit {seq['target_visit_number']} using {seq['past_visits']} past visit(s)")
    print(f"  Target MMSE: {seq['target_mmse']}")
    print(f"  Target date: {seq['target_date']}")
    print(f"  Past MMSE scores: {seq['past_mmse_scores']}")


# In[7]:


# Save sequences to JSON and analyze coverage
import json

# Save to JSON file
with open('sequence_list.json', 'w') as f:
    json.dump(list_seq, f, indent=2, default=str)

print(f"✓ Sequences saved to 'sequence_list.json'")

# Statistics
print(f"\n=== SEQUENCE STATISTICS ===")
print(f"Total sequences: {len(list_seq)}")
print(f"Patients with sequences: {len(seq_per_patient)}")
print(f"Max sequences per patient: {max(seq_per_patient.values())}")
print(f"Min sequences per patient: {min(seq_per_patient.values())}")
print(f"Avg sequences per patient: {len(list_seq) / len(seq_per_patient):.2f}")

# Count sequences by number of past visits
from collections import Counter
past_visit_counts = Counter([seq['past_visits'] for seq in list_seq])
print(f"\n=== SEQUENCE TYPES ===")
for num_past_visits in sorted(past_visit_counts.keys()):
    count = past_visit_counts[num_past_visits]
    pct = 100 * count / len(list_seq)
    print(f"Using {num_past_visits} past visit(s) to predict next: {count} sequences ({pct:.1f}%)")

# MMSE coverage
mmse_available = sum(1 for seq in list_seq if seq['target_mmse'] is not None)
print(f"\n=== TARGET MMSE COVERAGE ===")
print(f"Sequences with MMSE score: {mmse_available} ({100*mmse_available/len(list_seq):.1f}%)")
print(f"Sequences without MMSE score: {len(list_seq) - mmse_available}")

# Show example of a multi-visit sequence
print(f"\n=== EXAMPLE: Multi-visit sequence ===")
for seq in list_seq:
    if seq['past_visits'] > 1:
        print(f"Patient {seq['patient_id']}: using {seq['past_visits']} visits to predict visit {seq['target_visit_number']}")
        print(f"  Past MMSE progression: {seq['past_mmse_scores']}")
        print(f"  → Target MMSE: {seq['target_mmse']}")
        break


# In[19]:


import pprint

pprint.pprint(list_seq[0])

# In[20]:


# Reformat training samples to proper format:
# Input: sequence of visits, each visit = [features (4x9 array), delta_t]
# Output/Label: MMSE score of the latest visit

import numpy as np

training_samples = []

for seq in list_seq:
    patient_id = seq['patient_id']
    past_indices = seq['past_indices']
    target_index = seq['target_index']
    target_mmse = seq['target_mmse']
    
    if target_mmse is None:
        continue  # Skip if no target MMSE
    
    # Extract features and delta_t for each past visit
    visit_sequence = []
    
    for idx, past_idx in enumerate(past_indices):
        row = df_visits.iloc[past_idx]
        
        # Parse feature matrix. `row['feature_matrix']` may be a Python object (if created
        # earlier in this script) or a string (if read from CSV). We attempt to handle both.
        raw_feature = row['feature_matrix']
        try:
            if isinstance(raw_feature, str):
                feature_data = ast.literal_eval(raw_feature)
            else:
                feature_data = raw_feature
        except Exception:
            feature_data = raw_feature

        # Build per-task handcrafted features (9) + embedding scalar (mean of embedding vector)
        task_rows = []
        for task_dict in (feature_data or []):
            feat = task_dict.get('features') if isinstance(task_dict, dict) else None
            if not feat:
                handcrafted = [0.0] * 9
                emb_scalar = 0.0
            else:
                handcrafted = feat[0] if len(feat) > 0 else [0.0] * 9
                embedding = feat[1] if len(feat) > 1 else None
                # convert embedding to numeric list (handle list/ndarray/string)
                emb_list = []
                try:
                    if embedding is None:
                        emb_list = [0.0] * _sbert_model.get_sentence_embedding_dimension()
                    elif isinstance(embedding, (list, tuple, np.ndarray)):
                        emb_list = list(np.array(embedding, dtype=float))
                    elif isinstance(embedding, str):
                        nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", embedding)
                        emb_list = [float(x) for x in nums] if nums else [0.0] * _sbert_model.get_sentence_embedding_dimension()
                    else:
                        emb_list = [float(embedding)]
                except Exception:
                    emb_list = [0.0] * _sbert_model.get_sentence_embedding_dimension()

            # ensure handcrafted length is 9
            handcrafted = list(handcrafted)
            if len(handcrafted) < 9:
                handcrafted = handcrafted + [0.0] * (9 - len(handcrafted))

            task_rows.append(list(handcrafted) + emb_list)

        # Stack into a matrix (4 tasks × N features), pad if needed
        if task_rows:
            features_matrix = np.array(task_rows, dtype=float)
            feat_dim = features_matrix.shape[1]
            if features_matrix.shape[0] < 4:
                padding = np.zeros((4 - features_matrix.shape[0], feat_dim), dtype=float)
                features_matrix = np.vstack([features_matrix, padding])
            elif features_matrix.shape[0] > 4:
                features_matrix = features_matrix[:4, :]
        else:
            # default feature dim: 9 + embedding_dim
            emb_dim = _sbert_model.get_sentence_embedding_dimension()
            features_matrix = np.zeros((4, 9 + emb_dim), dtype=float)
        
        # Get delta_t (time since last visit)
        delta_t = row['time_since_last_visit']
        if pd.isna(delta_t):
            delta_t = 0.0  # First visit has no prior visit
        else:
            delta_t = float(delta_t)
        
        visit_sequence.append({
            'features': features_matrix,
            'delta_t': delta_t
        })
    
    # Create training sample: input is the sequence, output is target MMSE
    training_sample = {
        'patient_id': patient_id,
        'input': visit_sequence,  # List of {features: array, delta_t: float}
        'label': float(target_mmse),
        'target_visit_number': seq['target_visit_number'],
        'target_date': seq['target_date']
    }
    
    training_samples.append(training_sample)

print(f"✓ Reformatted {len(training_samples)} training samples")
print(f"\n=== TRAINING SAMPLE FORMAT ===")
sample_ex = training_samples[0]
print(f"Patient: {sample_ex['patient_id']}")
print(f"Number of visits in sequence: {len(sample_ex['input'])}")
print(f"First visit features shape: {sample_ex['input'][0]['features'].shape}")
print(f"First visit delta_t: {sample_ex['input'][0]['delta_t']}")
print(f"Target MMSE (label): {sample_ex['label']}")


# (Removed duplicate reformat-to-4x9 block — embeddings are preserved in the
# reformatted `training_samples` written above as 4 x (9+embedding_dim) matrices.)


# In[9]:


# Save training samples (convert numpy arrays to lists for JSON)
import json

# Create serializable version
training_samples_serializable = []
for sample in training_samples:
    serializable_sample = {
        'patient_id': sample['patient_id'],
        'input': [
            {
                'features': visit['features'].tolist(),  # Convert numpy array to list
                'delta_t': float(visit['delta_t'])
            }
            for visit in sample['input']
        ],
        'label': float(sample['label']),
        'target_visit_number': int(sample['target_visit_number']),
        'target_date': sample['target_date']
    }
    training_samples_serializable.append(serializable_sample)

# Save to JSON
with open('training_samples.json', 'w') as f:
    json.dump(training_samples_serializable, f, indent=2)

print(f"✓ Training samples saved to 'training_samples.json'")

# Detailed examples
print(f"\n=== EXAMPLE 1: Single Visit Sequence ===")
sample1 = training_samples[0]
print(f"Patient: {sample1['patient_id']}")
print(f"Input visits: {len(sample1['input'])}")
print(f"  Visit 1 features shape: {sample1['input'][0]['features'].shape}")
print(f"  Visit 1 delta_t: {sample1['input'][0]['delta_t']}")
print(f"  Features (4x9 matrix):")
print(sample1['input'][0]['features'])
print(f"Output label (MMSE): {sample1['label']}")

# Find a multi-visit example
print(f"\n=== EXAMPLE 2: Multi-Visit Sequence ===")
for sample in training_samples:
    if len(sample['input']) > 1:
        print(f"Patient: {sample['patient_id']}")
        print(f"Input visits: {len(sample['input'])}")
        for i, visit in enumerate(sample['input']):
            print(f"  Visit {i+1}: features shape {visit['features'].shape}, delta_t={visit['delta_t']}")
        print(f"Output label (MMSE of visit {sample['target_visit_number']}): {sample['label']}")
        break

# Summary statistics
print(f"\n=== TRAINING DATA SUMMARY ===")
print(f"Total training samples: {len(training_samples)}")
print(f"Feature matrix per visit: 4x9 (4 tasks × 9 handcrafted features)")

seq_lengths = [len(sample['input']) for sample in training_samples]
print(f"\nSequence lengths:")
from collections import Counter
seq_length_dist = Counter(seq_lengths)
for length in sorted(seq_length_dist.keys()):
    count = seq_length_dist[length]
    print(f"  {length} visit(s): {count} samples")

mmse_scores = [sample['label'] for sample in training_samples]
print(f"\nMMSE label statistics:")
print(f"  Min: {np.min(mmse_scores):.1f}")
print(f"  Max: {np.max(mmse_scores):.1f}")
print(f"  Mean: {np.mean(mmse_scores):.1f}")
print(f"  Std: {np.std(mmse_scores):.1f}")


# In[10]:


# Display JSON structure of a sample
import json

print("=== JSON STRUCTURE OF A TRAINING SAMPLE ===\n")
# Show structure with actual feature values
sample_display = {
    'patient_id': training_samples_serializable[0]['patient_id'],
    'input': [
        {
            'features': f"4x9 matrix with real values (shape: [4, 9])",
            'features_example': training_samples_serializable[0]['input'][0]['features'][:2],
            'delta_t': training_samples_serializable[0]['input'][0]['delta_t']
        }
    ],
    'label': training_samples_serializable[0]['label'],
    'target_visit_number': training_samples_serializable[0]['target_visit_number'],
    'target_date': training_samples_serializable[0]['target_date']
}

print(json.dumps(sample_display, indent=2, default=str))

print("\n=== FULL MULTI-VISIT EXAMPLE ===")
# Find a good multi-visit example
for sample in training_samples_serializable:
    if len(sample['input']) == 2:
        sample_display = {
            'patient_id': sample['patient_id'],
            'num_visits': len(sample['input']),
            'visits': [
                {
                    'visit_number': i+1,
                    'features_shape': '4x9',
                    'features_first_row': v['features'][0],
                    'delta_t': v['delta_t']
                }
                for i, v in enumerate(sample['input'])
            ],
            'label': sample['label'],
            'target_visit_number': sample['target_visit_number'],
            'target_date': sample['target_date']
        }
        print(json.dumps(sample_display, indent=2, default=str))
        break

print("\n✓ Ready for model training!")
print(f"✓ Features are now 4x9 matrices (4 tasks × 9 handcrafted features)")
print(f"Load samples: training_samples or training_samples_serializable (JSON-friendly)")

