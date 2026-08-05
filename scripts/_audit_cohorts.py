import pandas as pd
import json
import os

# 1. Excel metadata
df = pd.read_excel('Pitt-data.xlsx', sheet_name=1, header=2)
df = df[0:].reset_index(drop=True)
print('=== Pitt-data.xlsx ===')
print(f'Total rows: {len(df)}')
for col in ['dx1', 'basedx', 'cohort', 'group']:
    if col in df.columns:
        print(f'{col} distribution:')
        print(df[col].value_counts(dropna=False).to_string())
        print()

# 2. Pitt folder structure
print('=== Pitt/ folder ===')
pitt_root = 'Pitt'
dementia_pids = set()
control_pids = set()
for cohort in os.listdir(pitt_root):
    cohort_path = os.path.join(pitt_root, cohort)
    if not os.path.isdir(cohort_path) or cohort.startswith('.'):
        continue
    patients = set()
    for task in os.listdir(cohort_path):
        task_path = os.path.join(cohort_path, task)
        if os.path.isdir(task_path):
            for f in os.listdir(task_path):
                if f.endswith('.cha'):
                    pid = f.split('-')[0]
                    patients.add(pid)
    print(f'  {cohort}: {len(patients)} unique patients')
    if cohort == 'Dementia':
        dementia_pids = patients
    elif cohort == 'Control':
        control_pids = patients

# 3. Training samples
print()
print('=== Training samples ===')
with open('data/training_samples.json') as f:
    samples = json.load(f)
pids = set(s['patient_id'] for s in samples)
print(f'Total samples: {len(samples)}')
print(f'Unique patients: {len(pids)}')

training_dementia = [p for p in pids if p in dementia_pids]
training_control  = [p for p in pids if p in control_pids]
training_unknown  = [p for p in pids if p not in dementia_pids and p not in control_pids]
print(f'  From Dementia cohort: {len(training_dementia)}')
print(f'  From Control cohort:  {len(training_control)}')
print(f'  Not found in either:  {len(training_unknown)} {training_unknown}')

# 4. Why are patients excluded?
print()
print('=== Why patients are excluded from training ===')
# Patients in corpus but not in training
corpus_all = dementia_pids | control_pids
in_corpus_not_training = corpus_all - pids
print(f'In corpus but not in training samples: {len(in_corpus_not_training)}')

# Check Excel for these patients - do they have MMSE and at least 2 visits?
df['pid_str'] = df['id'].apply(lambda x: str(int(x)).zfill(3) if not pd.isna(x) else None)
excel_pids = set(df['pid_str'].dropna())
print(f'Patients in Excel: {len(excel_pids)}')
print(f'In corpus but not in Excel: {len(corpus_all - excel_pids)}')
print(f'In Excel but not in corpus: {len(excel_pids - corpus_all)}')

# Check visit counts per patient in training samples
from collections import Counter
visit_counts = Counter()
for s in samples:
    visit_counts[s['patient_id']] += 1
print()
print('Training samples per patient:')
print(Counter(visit_counts.values()))
