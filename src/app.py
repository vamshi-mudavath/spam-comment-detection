"""Small desktop app: paste a YouTube comment and see whether it is spam.

Run from the project folder (after running the notebook once to train the models):
    python src/app.py
"""
import tkinter as tk
from tkinter import messagebox

import pandas as pd

from predict import MODEL_PATH, predict
from data import clean_text
import joblib


def check_comment():
    text = entry.get("1.0", "end").strip()
    if not text:
        messagebox.showinfo("Spam detector", "Please type or paste a comment first.")
        return
    label = predict([text])[0]
    prob = MODELS["lr"].predict_proba(pd.Series([text]).apply(clean_text))[0, 1]
    if label == 1:
        result.config(text=f"SPAM  (spam probability {prob:.0%})", fg="white", bg="#d1495b")
    else:
        result.config(text=f"NOT SPAM  (spam probability {prob:.0%})", fg="white", bg="#2e8b57")


if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Run notebooks/spam_comment_detection.ipynb once to train and save it.")
MODELS = joblib.load(MODEL_PATH)

root = tk.Tk()
root.title("YouTube Spam Comment Detector")
root.geometry("560x330")

tk.Label(root, text="Paste a YouTube comment:", font=("Segoe UI", 12, "bold")).pack(pady=(16, 6))
entry = tk.Text(root, height=6, width=62, font=("Segoe UI", 11), wrap="word")
entry.pack(padx=16)
tk.Button(root, text="Check comment", font=("Segoe UI", 11, "bold"), command=check_comment,
          bg="#2e86ab", fg="white", padx=14, pady=4).pack(pady=12)
result = tk.Label(root, text="", font=("Segoe UI", 14, "bold"), width=36, pady=8)
result.pack()

root.mainloop()
