# Credit Card Fraud Detection — Major Project

A complete, ready-to-submit ML project: detects fraudulent credit card
transactions in a highly imbalanced dataset using Logistic Regression and
Random Forest, with full EDA, preprocessing, imbalance handling, and evaluation.

---

## 1. Problem Statement
Credit card fraud is rare (usually <1% of transactions) but costly. The goal
is to build a classifier that flags fraudulent transactions while keeping
false alarms manageable — a classic **imbalanced classification** problem.

## 2. Dataset
Use the real Kaggle dataset for your final report/demo:
- **Name:** Credit Card Fraud Detection
- **Link:** https://www.kaggle.com/mlg-ulb/creditcardfraud
- **Details:** 284,807 transactions, 492 frauds (~0.17%). Features `V1`–`V28`
  are PCA-anonymized; `Time`, `Amount`, `Class` (0=legit, 1=fraud) are raw.

Download `creditcard.csv` and place it in the same folder as
`fraud_detection.py`. **If the file isn't found, the script auto-generates a
realistic synthetic dataset** with the same structure and imbalance ratio, so
you can run and demo the entire pipeline immediately without downloading
anything.

## 3. Project Pipeline (what the script does)

| Step | What happens | Function |
|---|---|---|
| 1 | Load real or synthetic data | `load_data()` |
| 2 | EDA — class balance, amount distribution, correlation heatmap | `explore_data()` |
| 3 | Scale `Amount`/`Time` with `StandardScaler` | `preprocess()` |
| 4 | Train/test split (stratified 80/20) | `train_test_split()` |
| 5 | Fix class imbalance (oversampling minority class) | `balance_classes()` |
| 6 | Train Logistic Regression + Random Forest | `train_models()` |
| 7 | Evaluate: confusion matrix, ROC-AUC, PR-AUC, classification report | `evaluate_models()` |
| 8 | Save the best model (`.pkl`) | `save_best_model()` |
| 9 | Predict fraud probability on new transactions | `predict_new_transaction()` |

## 4. How to Run

```bash
pip install -r requirements.txt
python fraud_detection.py
```

All plots (class distribution, correlation heatmap, confusion matrices, ROC
curve) and the trained model (`best_fraud_model.pkl`) are saved to the
`outputs/` folder.

## 5. Why These Techniques

- **Class imbalance handling:** Fraud is rare, so a model that predicts
  "legit" every time would still be 99%+ "accurate" but useless. We
  oversample the minority (fraud) class in the training set and also use
  `class_weight="balanced"` in both models as a second layer of protection.
- **Metrics used:** Accuracy is misleading here. We report **Precision,
  Recall, F1, ROC-AUC, and PR-AUC** — PR-AUC especially, since it's more
  informative than ROC-AUC on heavily imbalanced data.
- **Models chosen:** Logistic Regression (interpretable baseline) and
  Random Forest (handles non-linear patterns, generally stronger on this
  type of tabular data). You can extend this with XGBoost/LightGBM if
  your environment has internet access to install them (see Section 7).

## 6. Results (on synthetic demo data)
Random Forest generally gets the best PR-AUC and is saved as the final model.
Exact numbers will differ (and be far better/more meaningful) on the real
Kaggle dataset with ~285K rows instead of the small synthetic demo set.

## 7. Extending This Project (great for a "major project" report)
- Swap manual oversampling for **SMOTE** (`pip install imbalanced-learn`)
  for smarter synthetic minority samples.
- Add **XGBoost / LightGBM** for stronger performance.
- Add **threshold tuning** (instead of default 0.5) using the
  precision-recall curve to optimize for your business cost of
  false positives vs false negatives.
- Wrap the saved model in a **Flask/FastAPI** endpoint for real-time
  transaction scoring (ask me and I'll build this next).
- Add **cross-validation** (`StratifiedKFold`) for more robust evaluation.
- Try **anomaly detection** models (Isolation Forest, Autoencoders) as an
  alternative unsupervised approach — useful in your report as a comparison.

## 9. Frontend Dashboard (`index.html`)

A single-file HTML dashboard — **FraudGuard** — for demoing the project:
open `index.html` directly in any browser, no build step needed.

**Features:**
- Transaction scan form (amount, time of day, merchant category, velocity,
  location mismatch, new device)
- Animated risk gauge with LOW / MEDIUM / HIGH verdict
- Explainable "contributing signals" list
- Live transaction feed + stats strip pulling from the project's real
  training metrics

**Two scoring modes:**
1. **Demo mode (default, works instantly):** a rule-based scoring engine
   runs entirely in the browser — no server needed. Great for presentations.
2. **Live model mode:** run `app.py` (`pip install flask && python app.py`)
   and the dashboard automatically detects it and calls your *actual*
   trained `best_fraud_model.pkl` for predictions instead.

**Important limitation to know for your report:** the real model expects
28 PCA-anonymized features (`V1`–`V28`) that come from the card network's
own transformation of raw transaction data — they can't be meaningfully
reconstructed from a simple form. `app.py` approximates this by nudging a
placeholder feature vector based on the dashboard's risk signals, so the
live-mode predictions are illustrative, not production-accurate. For a
real deployment, the backend would need the actual transaction feature
pipeline from the payment processor. This is a good talking point for a
viva: it shows you understand the gap between a demo UI and a production
fraud system.

1. Introduction & Problem Statement
2. Literature Survey (imbalanced learning, prior fraud detection work)
3. Dataset Description
4. Methodology (this pipeline, step by step)
5. Results & Evaluation (paste in the generated plots)
6. Comparison of Models
7. Conclusion & Future Scope (Section 7 above)
8. References (Kaggle dataset, scikit-learn docs)
