# YouTube Spam Comment Detection

**Python · scikit-learn · NLP (TF-IDF) · Pandas · Matplotlib · Seaborn**

### ▶ [Live demo](https://vamshi-mudavath.github.io/spam-comment-detection/): post a comment on a sample video page and watch spam get filtered in real time

A machine-learning system that classifies YouTube comments as **spam** or **ham** (legitimate). It compares Logistic Regression, Multinomial Naive Bayes and a linear SVM, and combines them in a **priority-based system** where the SVM settles cases the other two disagree on.

![Model comparison](images/model_comparison.png)

## Problem statement
Popular YouTube videos attract thousands of comments, and a large share of them are spam: "check out my channel" self-promotion, fake giveaways and scam links. Spam hurts viewers, buries real discussion and damages creators' communities, and manual moderation does not scale. The goal is an accurate, fast and explainable classifier that flags spam comments automatically.

## Objectives
1. Collect a real, labelled set of YouTube comments.
2. Clean and normalise the text (links, numbers, HTML, symbols).
3. Explore what makes spam different from normal comments.
4. Train and compare three classic text classifiers with cross-validation.
5. Implement the priority-based system: LR + NB decide when they agree, and the SVM decides when they don't.
6. Evaluate on a held-out test set and on brand-new, unseen scam comments.
7. Save the model and provide a command-line predictor.

## Dataset
[YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection) from the UCI Machine Learning Repository (CC BY 4.0): **1,956 hand-labelled comments** from five of the most-viewed music videos (Psy, Katy Perry, LMFAO, Eminem, Shakira). The notebook downloads it automatically. See [`data/README.md`](data/README.md).

## Tech stack
| Area | Tools |
|---|---|
| Language | Python 3 |
| Data handling | Pandas, NumPy |
| NLP and ML | scikit-learn (TfidfVectorizer, LogisticRegression, MultinomialNB, LinearSVC, Pipeline, cross-validation) |
| Visualisation | Matplotlib, Seaborn |
| Model persistence | joblib |
| Environment | Jupyter Notebook |

## Methodology
| Step | What happens |
|---|---|
| 1. Data collection | Download the five CSVs and combine them, keeping the video name. |
| 2. Exploration | Class balance, comment length, links, spam share per video, most frequent words. |
| 3. Pre-processing | Lower-case; links → `urltoken`, numbers → `numtoken`; strip HTML and symbols; remove duplicate comments so none leak between train and test. |
| 4. Split | 80 % train / 20 % test, stratified, `random_state=42`. |
| 5. Features | TF-IDF on words and word pairs (1–2 grams), `min_df=2`, sub-linear term frequency. |
| 6. Models | Logistic Regression, Multinomial Naive Bayes, linear SVM, each as a scikit-learn `Pipeline`, compared with 5-fold cross-validation. |
| 7. Priority system | LR and NB predict; if they agree that is final, otherwise the SVM decides. |
| 8. Evaluation | Accuracy, precision, recall, F1 and confusion matrices on the test set; most influential words; error analysis. |
| 9. Generalisation test | 14 brand-new comments (crypto-recovery scams and normal comments) not in the dataset. |
| 10. Deployment | Models saved with joblib for `src/predict.py` (terminal) and `src/app.py` (desktop window). The models are also exported to JSON and built into a web page (`docs/index.html`) that runs entirely in the browser and is hosted on GitHub Pages. |

## Results
Test set: 321 comments (20%) held out from training. All numbers are from the executed notebook and are also saved in `models/test_metrics.csv`.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 94.7% | 97.2% | 91.4% | 0.942 |
| Multinomial Naive Bayes | 92.2% | 93.2% | 90.1% | 0.916 |
| **SVM (linear)** | **95.0%** | 96.6% | **92.7%** | **0.946** |
| Priority system (LR + NB, SVM tie-break) | 94.7% | 96.5% | 92.1% | 0.942 |

5-fold cross-validation F1 on the training set: LR 0.940 ± 0.013, NB 0.918 ± 0.012, SVM 0.945 ± 0.011.

![Confusion matrices](images/confusion_matrices.png)

**What the data showed**
- 1,956 comments, of which 1,602 were unique after cleaning (47.1% spam). Duplicates were removed before splitting so the test set is truly unseen.
- 23.2% of spam comments contain a link, compared with 1.2% of normal comments. Spam is also about twice as long (median 83 vs 38 characters).
- The strongest spam signals are links (`urltoken`), *subscribe*, *please*, *check out*, *share* and *channel*. The strongest normal signals are *song*, *views*, *billion* and *love you*.
- In the priority system, Logistic Regression and Naive Bayes agreed on 303 of 321 test comments. The SVM only had to decide the other 18.
- **New, unseen comments:** 7 of 9 modern scam comments (crypto-recovery and trading scams) were flagged, and 4 of 5 normal comments were kept. The misses show the main limitation: this 2015 dataset has almost no crypto-scam examples.

![Top features](images/top_features.png)

## Repository structure
```
spam-comment-detection/
├── notebooks/
│   └── spam_comment_detection.ipynb   # full workflow with outputs
├── src/
│   ├── data.py                        # download, load and clean_text helpers
│   ├── predict.py                     # command-line spam classifier
│   ├── app.py                         # desktop app (Tkinter)
│   └── demo_template.html             # web demo template (the notebook fills in the model)
├── docs/
│   └── index.html                     # live web demo (GitHub Pages), model built in
├── data/
│   ├── README.md                      # dataset source, columns, licence
│   └── raw/                           # 5 CSV files (downloaded by the notebook)
├── models/                            # test metrics + web model (trained .joblib is created when you run the notebook)
├── images/                            # charts used in this README
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## How to run
```bash
git clone https://github.com/vamshi-mudavath/spam-comment-detection.git
cd spam-comment-detection
pip install -r requirements.txt

# run the full analysis (downloads the data on first run)
jupyter notebook notebooks/spam_comment_detection.ipynb

# classify your own comments from the terminal
python src/predict.py "Check out my channel for free gift cards!" "This song is a masterpiece"

# or open the desktop app (type a comment, click "Check comment")
python src/app.py

# or open the web demo: double-click docs/index.html (works offline)
```

## Web demo
The demo page re-implements the TF-IDF features and the three linear models in JavaScript, using the exact vocabulary, IDF weights and coefficients exported from scikit-learn. Its predictions match the Python models. Nothing is sent to a server: each comment is classified in the visitor's browser. The comments already on the page are sample text written for the demo.

## Limitations and next steps
- The data comes from five music videos collected around 2015, so newer scam styles (for example crypto "recovery expert" scams) are under-represented. In the new-comment test, 2 of 9 such scams were missed.
- Next steps: gather recent comments from more categories (especially crypto scams), and try transformer embeddings (for example DistilBERT).

## Background
This is a rebuilt and extended version of my B.Tech mini project *Spam Comment Detection* (CMR College of Engineering & Technology, 2023), which I originally built with **Jinka Neha** and **K Vaishnavi** under the guidance of **Mr. B. Amrutha Raj**. This version uses a public benchmark dataset and implements the priority-based LR / NB / SVM design proposed in that project.

**Dataset citation:** Alberto, T.C., Lochter, J.V. & Almeida, T.A. (2015). *TubeSpam: Comment Spam Filtering on YouTube.* ICMLA'15.

---
**Vamshi Mudavath** · [LinkedIn](https://www.linkedin.com/in/vamshi-mudavath-225277447) · [GitHub](https://github.com/vamshi-mudavath)
