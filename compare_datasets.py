import pandas as pd
import numpy as np

train = pd.read_csv('nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset/train.csv')
test = pd.read_csv('nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset/test.csv')

sig_cols = [f'sig_{i}' for i in range(250)]
print("Train Mean signal:", train[sig_cols].mean().mean())
print("Test Mean signal:", test[sig_cols].mean().mean())
print("Train Std signal:", train[sig_cols].std().mean())
print("Test Std signal:", test[sig_cols].std().mean())

print("Train pre_rr mean:", train['pre_rr'].mean())
print("Test pre_rr mean:", test['pre_rr'].mean())

print("Train rr_ratio mean:", train['rr_ratio'].mean())
print("Test rr_ratio mean:", test['rr_ratio'].mean())

train_max = train[sig_cols].max(axis=1).mean()
test_max = test[sig_cols].max(axis=1).mean()
print("Train max amp:", train_max)
print("Test max amp:", test_max)

train_min = train[sig_cols].min(axis=1).mean()
test_min = test[sig_cols].min(axis=1).mean()
print("Train min amp:", train_min)
print("Test min amp:", test_min)

