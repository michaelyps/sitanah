"""
Master Training Pipeline
========================
Jalankan file ini untuk melatih semua model:
    python train_pipeline.py

Output:
    data/raw/data_pertanahan.csv  — dataset sintetis
    models/*.pkl                  — model terlatih + preprocessor + shap
    models/evaluation_results.json
"""

import sys
import time
import json
import joblib
import numpy as np
from pathlib import Path

# Tambahkan src ke path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_generator import generate_data
from labeling import apply_labeling
from preprocessing import (
    prepare_data, get_feature_names, save_preprocessor,
    ALL_FEATURES, LABEL_ORDER
)
from train import train_all
from evaluate import evaluate_all, print_summary, compute_learning_curves

DATA_DIR = Path("data/raw")
MODELS_DIR = Path("models")


def main():
    start = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Generate & Label Data ───────────────────────────────────────────
    print("\n[1/5] Generating synthetic data...")
    df = generate_data(n_samples=2000, random_state=42)
    df = apply_labeling(df, noise_rate=0.04, random_state=42)
    df.to_csv(DATA_DIR / "data_pertanahan.csv", index=False)
    print(f"      Saved {len(df)} records → data/raw/data_pertanahan.csv")
    print(f"      Label distribution:\n{df['risk_label'].value_counts().to_string()}")

    # ── 2. Preprocessing & Split ───────────────────────────────────────────
    print("\n[2/5] Preprocessing data...")
    X_train, X_test, y_train, y_test, preprocessor, X_test_raw = prepare_data(
        df, test_size=0.2, random_state=42, apply_smote=True
    )
    save_preprocessor(preprocessor, MODELS_DIR / "preprocessor.pkl")
    joblib.dump({"X_test": X_test, "y_test": y_test, "X_test_raw": X_test_raw},
                MODELS_DIR / "test_data.pkl")
    joblib.dump({"X_train": X_train, "y_train": y_train},
                MODELS_DIR / "train_data.pkl")

    feature_names = get_feature_names(preprocessor)
    print(f"      Train size (after SMOTE): {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    print(f"      Features: {len(feature_names)}")

    # ── 3. Train Models ────────────────────────────────────────────────────
    print("\n[3/5] Training models (Optuna tuning, 40 trials each)...")
    trained_results = train_all(X_train, y_train, n_trials=40)

    # ── 4. Evaluate ────────────────────────────────────────────────────────
    print("\n[4/5] Evaluating models + computing SHAP...")
    all_metrics = evaluate_all(
        trained_results, X_train, X_test, y_test, feature_names
    )

    # ── 5. Learning Curves ────────────────────────────────────────────────
    print("\n[5/6] Computing learning curves...")
    compute_learning_curves(trained_results, X_train, y_train, X_test, y_test)

    # ── 6. Summary ────────────────────────────────────────────────────────
    print("\n[6/6] Summary:")
    print_summary(all_metrics)

    best_model = max(all_metrics, key=lambda k: all_metrics[k]["f1_macro"])
    print(f"\n  Best model: {best_model} (F1-macro = {all_metrics[best_model]['f1_macro']:.4f})")

    elapsed = time.time() - start
    print(f"\n  Total time: {elapsed/60:.1f} menit")
    print("  Siap! Jalankan: streamlit run app.py\n")


if __name__ == "__main__":
    main()
