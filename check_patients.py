import pandas as pd
import numpy as np

train = pd.read_csv('nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset/train.csv')
test = pd.read_csv('nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset/test.csv')

train_groups = np.round(train["pre_rr"] / (train["rr_ratio"] + 1e-9), 5)
test_groups = np.round(test["pre_rr"] / (test["rr_ratio"] + 1e-9), 5)

train_unique = set(train_groups.unique())
test_unique = set(test_groups.unique())

intersection = train_unique.intersection(test_unique)
print(f"Train unique patients: {len(train_unique)}")
print(f"Test unique patients: {len(test_unique)}")
print(f"Patients in BOTH Train and Test: {len(intersection)}")

