"""Models directory for pre-trained CNN steganalysis weights.

Place srnet_weights.npz here to enable neural-mode steganalysis in YeNetDetector.

File format (numpy .npz):
  W : float64 array of shape (150,) — linear classifier weights
  b : float64 scalar — bias term

Training procedure (offline):
  1. Collect a balanced dataset of cover/stego image pairs.
  2. For each image: apply SRM filters → compute 150-dim features.
  3. Train a logistic regression classifier on (features, label).
  4. Save weights: np.savez('srnet_weights.npz', W=lr.coef_[0], b=lr.intercept_[0])

Without this file, YeNetDetector falls back to the built-in heuristic scorer.
"""
