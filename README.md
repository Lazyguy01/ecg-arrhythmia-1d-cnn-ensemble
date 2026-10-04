# ECG Heartbeat Arrhythmia 1D CNN & Ensemble (NPPE2)

Time-series deep learning and gradient-boosted ensemble solution for 4-class ECG heartbeat arrhythmia classification.

## Key Scripts
- `check_patients.py` & `compare_datasets.py` — Patient-level split integrity and distribution diagnostics
- `nppe2_scratch_cnn_gpu.py` & `nppe2_ultimate_cnn.py` — Custom 1D CNN architectures trained from scratch on GPU
- `nppe2_final_random_split.py` & `nppe2_strong_submission.py` — Validation and probability calibration experiments
- `nppe2_ultimate_ensemble.py` — Out-of-fold probability blending of 1D CNN + LightGBM

*(Note: Raw ECG `.csv` datasets and cached `.npy` tensors are excluded due to size limits.)*
