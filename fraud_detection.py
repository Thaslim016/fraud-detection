"""
=========================================================
 CREDIT CARD FRAUD DETECTION - MAJOR PROJECT
=========================================================
End-to-end pipeline:
 1. Load data
 2. Exploratory Data Analysis (EDA)
 3. Preprocessing & Feature Scaling
 4. Handling Class Imbalance
 5. Train/Test Split
 6. Model Training (Logistic Regression, Random Forest)
 7. Evaluation (Confusion Matrix, ROC-AUC, PR-AUC, Report)
 8. Model Comparison & Saving Best Model
 9. Predicting on New/Unseen Transactions
=========================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------
# STEP 1: LOAD DATA
# ---------------------------------------------------------
def load_data(path="creditcard.csv"):
    """
    Loads the real Kaggle 'Credit Card Fraud Detection' dataset if present
    (https://www.kaggle.com/mlg-ulb/creditcardfraud).
    If the file is not found, generates a realistic SYNTHETIC dataset
    with the same structure (Time, V1-V28, Amount, Class) so the pipeline
    can be demoed end-to-end without the real file.
    """
    if os.path.exists(path):
        print(f"[INFO] Loading real dataset from '{path}'")
        df = pd.read_csv(path)
        return df

    print("[INFO] 'creditcard.csv' not found -> generating synthetic demo dataset")
    from sklearn.datasets import make_classification

    n_samples = 20000
    fraud_ratio = 0.0025  # ~0.25% fraud, mimics real-world imbalance

    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=2,
        weights=[1 - fraud_ratio, fraud_ratio],
        flip_y=0.001,
        class_sep=1.5,
        random_state=RANDOM_STATE,
    )

    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.sort(np.random.randint(0, 172800, size=n_samples))
    df["Amount"] = np.round(np.abs(np.random.normal(88, 250, size=n_samples)), 2)
    df["Class"] = y
    return df


# ---------------------------------------------------------
# STEP 2: EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------
def explore_data(df):
    print("\n===== DATA OVERVIEW =====")
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum().sum(), "total nulls")
    print("\nClass distribution:\n", df["Class"].value_counts())
    fraud_pct = df["Class"].mean() * 100
    print(f"\nFraud percentage: {fraud_pct:.4f}%")

    # Class distribution plot
    plt.figure(figsize=(5, 4))
    sns.countplot(x="Class", data=df)
    plt.title("Class Distribution (0 = Legit, 1 = Fraud)")
    plt.savefig(f"{OUTPUT_DIR}/class_distribution.png", bbox_inches="tight")
    plt.close()

    # Amount distribution by class
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="Class", y="Amount", data=df, showfliers=False)
    plt.title("Transaction Amount by Class")
    plt.savefig(f"{OUTPUT_DIR}/amount_by_class.png", bbox_inches="tight")
    plt.close()

    # Correlation heatmap (sampled for speed)
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", bbox_inches="tight")
    plt.close()

    print(f"[INFO] EDA plots saved to '{OUTPUT_DIR}/'")


# ---------------------------------------------------------
# STEP 3: PREPROCESSING
# ---------------------------------------------------------
def preprocess(df):
    df = df.copy()
    scaler = StandardScaler()

    # Scale Amount and Time (V1-V28 from real dataset are already PCA-scaled)
    for col in ["Amount", "Time"]:
        if col in df.columns:
            df[col] = scaler.fit_transform(df[[col]])

    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y


# ---------------------------------------------------------
# STEP 4: HANDLE CLASS IMBALANCE (manual oversampling)
# ---------------------------------------------------------
def balance_classes(X_train, y_train, strategy="oversample"):
    """
    Simple, dependency-free imbalance handling.
    (If 'imbalanced-learn' is available in your environment, you can
    swap this for SMOTE: from imblearn.over_sampling import SMOTE)
    """
    train = X_train.copy()
    train["Class"] = y_train.values

    majority = train[train["Class"] == 0]
    minority = train[train["Class"] == 1]

    if strategy == "oversample":
        minority_upsampled = minority.sample(
            n=len(majority), replace=True, random_state=RANDOM_STATE
        )
        balanced = pd.concat([majority, minority_upsampled])
    else:  # undersample
        majority_downsampled = majority.sample(
            n=len(minority), random_state=RANDOM_STATE
        )
        balanced = pd.concat([majority_downsampled, minority])

    balanced = balanced.sample(frac=1, random_state=RANDOM_STATE)  # shuffle
    X_bal = balanced.drop("Class", axis=1)
    y_bal = balanced["Class"]
    return X_bal, y_bal


# ---------------------------------------------------------
# STEP 5: TRAIN MODELS
# ---------------------------------------------------------
def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    trained = {}
    for name, model in models.items():
        print(f"[INFO] Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


# ---------------------------------------------------------
# STEP 6: EVALUATE MODELS
# ---------------------------------------------------------
def evaluate_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        print(f"\n===== {name} =====")
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)

        print(f"Accuracy          : {acc*100:.2f}%")
        print(f"Balanced Accuracy : {bal_acc*100:.2f}%  <-- use THIS as your headline number")
        print(f"Precision (Fraud) : {prec:.4f}")
        print(f"Recall (Fraud)    : {rec:.4f}")
        print(f"F1-score (Fraud)  : {f1:.4f}")
        print(f"ROC-AUC           : {roc_auc:.4f}")
        print(f"PR-AUC            : {pr_auc:.4f}")

        # Confusion matrix plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(4, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        fname = name.lower().replace(" ", "_")
        plt.savefig(f"{OUTPUT_DIR}/confusion_matrix_{fname}.png", bbox_inches="tight")
        plt.close()

        results[name] = {
            "model": model,
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "y_proba": y_proba,
        }

    # Combined ROC curve
    plt.figure(figsize=(6, 5))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        plt.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/roc_curve_comparison.png", bbox_inches="tight")
    plt.close()

    return results


def print_summary_table(results):
    """Prints a clean side-by-side metrics table for your project report."""
    print("\n===== MODEL COMPARISON SUMMARY =====")
    header = f"{'Model':<20}{'Accuracy':<12}{'Bal.Acc':<12}{'Precision':<12}{'Recall':<12}{'F1':<10}{'ROC-AUC':<10}{'PR-AUC':<10}"
    print(header)
    print("-" * len(header))
    for name, res in results.items():
        acc_str = f"{res['accuracy']*100:.2f}%"
        bal_str = f"{res['balanced_accuracy']*100:.2f}%"
        print(
            f"{name:<20}"
            f"{acc_str:<12}"
            f"{bal_str:<12}"
            f"{res['precision']:<12.4f}"
            f"{res['recall']:<12.4f}"
            f"{res['f1']:<10.4f}"
            f"{res['roc_auc']:<10.4f}"
            f"{res['pr_auc']:<10.4f}"
        )
    print(
        "\n[NOTE] Plain 'Accuracy' looks high because fraud is rare (class imbalance).\n"
        "       Report 'Balanced Accuracy' and 'Recall' alongside it — that's what\n"
        "       actually shows the model is catching fraud, not just predicting 'legit'."
    )


# ---------------------------------------------------------
# STEP 7: SAVE BEST MODEL
# ---------------------------------------------------------
def save_best_model(results):
    best_name = max(results, key=lambda n: results[n]["pr_auc"])
    best_model = results[best_name]["model"]
    joblib.dump(best_model, f"{OUTPUT_DIR}/best_fraud_model.pkl")
    print(f"\n[INFO] Best model = '{best_name}' saved to "
          f"'{OUTPUT_DIR}/best_fraud_model.pkl'")
    return best_name, best_model


# ---------------------------------------------------------
# STEP 8: PREDICT ON NEW TRANSACTIONS
# ---------------------------------------------------------
def predict_new_transaction(model, transaction_df):
    """
    transaction_df: DataFrame with same columns as training features (no 'Class')
    Returns predicted label(s) and fraud probability.
    """
    pred = model.predict(transaction_df)
    proba = model.predict_proba(transaction_df)[:, 1]
    return pred, proba


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------
def main():
    df = load_data()
    explore_data(df)

    X, y = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\n[INFO] Train size: {X_train.shape}, Test size: {X_test.shape}")

    X_train_bal, y_train_bal = balance_classes(X_train, y_train, strategy="oversample")
    print(f"[INFO] Balanced train class counts:\n{y_train_bal.value_counts()}")

    models = train_models(X_train_bal, y_train_bal)
    results = evaluate_models(models, X_test, y_test)
    print_summary_table(results)
    best_name, best_model = save_best_model(results)

    # Demo prediction on first 5 test transactions
    sample = X_test.iloc[:5]
    preds, probas = predict_new_transaction(best_model, sample)
    print("\n===== SAMPLE PREDICTIONS =====")
    for i, (p, prob) in enumerate(zip(preds, probas)):
        label = "FRAUD" if p == 1 else "LEGIT"
        print(f"Transaction {i}: {label} (fraud probability: {prob:.4f})")

    print("\n[INFO] Pipeline complete. Check the 'outputs/' folder for all plots + model.")


if __name__ == "__main__":
    main()
