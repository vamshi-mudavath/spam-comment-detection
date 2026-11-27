"""Classify YouTube comments from the command line with the saved models.

Usage (from the project root, after running the notebook once):
    python src/predict.py "Check out my channel for free gift cards!" "Great song"
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from data import clean_text  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "spam_models.joblib"


def predict(comments):
    """Priority system: LR and NB decide when they agree, otherwise the SVM decides."""
    models = joblib.load(MODEL_PATH)
    texts = pd.Series(comments).apply(clean_text)
    lr, nb = models["lr"].predict(texts), models["nb"].predict(texts)
    return np.where(lr == nb, lr, models["svm"].predict(texts))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    comments = sys.argv[1:]
    for comment, label in zip(comments, predict(comments)):
        print(f"{'SPAM' if label == 1 else 'HAM ':<4} | {comment}")
