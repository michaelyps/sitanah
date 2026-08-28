# -*- coding: utf-8 -*-
"""
Eksperimen pendukung H2 dan H3.

H2: SMOTE vs TANPA SMOTE          -> apakah SMOTE meningkatkan F1-macro?
H3: hyperparameter DEFAULT vs OPTUNA -> apakah tuning meningkatkan F1-macro?

Semua dievaluasi pada TEST SET yang sama (400 sampel, tidak pernah di-SMOTE).
Output: tabel angka siap tempel ke BAB 4.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import sys
sys.path.insert(0, "/Users/evansurbakti/skripsi-sengketa-tanah")
from src.preprocessing import prepare_data

RS = 42
BASE = "/Users/evansurbakti/skripsi-sengketa-tanah"

# ---------------------------------------------------------------
# 1) Data
# ---------------------------------------------------------------
tr = joblib.load(f"{BASE}/models/train_data.pkl")   # sudah di-SMOTE
te = joblib.load(f"{BASE}/models/test_data.pkl")
X_train_smote, y_train_smote = tr["X_train"], tr["y_train"]
X_test, y_test = te["X_test"], te["y_test"]

# data tanpa SMOTE (untuk H2) — dibangkitkan ulang dari CSV
df = pd.read_csv(f"{BASE}/data/raw/data_pertanahan.csv")
Xtr_ns, Xte_ns, ytr_ns, yte_ns, _, _ = prepare_data(df, apply_smote=False)

print("=" * 74)
print("DIMENSI DATA")
print("=" * 74)
print(f"Train setelah SMOTE : {X_train_smote.shape}   (n={X_train_smote.shape[0]})")
print(f"Train tanpa SMOTE   : {Xtr_ns.shape}   (n={Xtr_ns.shape[0]})")
print(f"Test                : {X_test.shape}   (n={X_test.shape[0]})")
print(f"JUMLAH KOLOM FITUR  : {X_test.shape[1]}")
print()

# ---------------------------------------------------------------
# 2) Hyperparameter hasil Optuna (sesuai Tabel 23 skripsi)
# ---------------------------------------------------------------
OPTUNA_PARAMS = {
    "Decision Tree": dict(max_depth=7, min_samples_split=10, random_state=RS),
    "Random Forest": dict(n_estimators=300, max_depth=18, min_samples_split=3,
                          max_features="log2", random_state=RS, n_jobs=-1),
    "XGBoost": dict(n_estimators=250, max_depth=8, learning_rate=0.0647,
                    subsample=0.7487, colsample_bytree=0.8188,
                    random_state=RS, verbosity=0),
    "LightGBM": dict(n_estimators=250, max_depth=7, learning_rate=0.2082,
                     num_leaves=129, min_child_samples=12,
                     random_state=RS, verbose=-1),
}

def make_model(name, params=None):
    p = params or {}
    if name == "Decision Tree":
        return DecisionTreeClassifier(**({"random_state": RS} | p))
    if name == "Random Forest":
        return RandomForestClassifier(**({"random_state": RS, "n_jobs": -1} | p))
    if name == "XGBoost":
        return XGBClassifier(**({"random_state": RS, "verbosity": 0} | p))
    if name == "LightGBM":
        return LGBMClassifier(**({"random_state": RS, "verbose": -1} | p))
    raise ValueError(name)


def run(name, params, Xtr, ytr):
    m = make_model(name, params)
    m.fit(Xtr, ytr)
    yp = m.predict(X_test)
    return f1_score(y_test, yp, average="macro"), accuracy_score(y_test, yp)


MODELS = ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]

# ---------------------------------------------------------------
# 3) H3 — DEFAULT vs OPTUNA (keduanya pakai training set ber-SMOTE)
# ---------------------------------------------------------------
print("=" * 74)
print("H3 — HYPERPARAMETER DEFAULT vs OPTUNA  (training set sama-sama di-SMOTE)")
print("=" * 74)
print(f"{'Model':<16}{'F1 Default':>12}{'F1 Optuna':>12}{'Selisih (poin)':>16}")
print("-" * 74)
h3 = []
for name in MODELS:
    f1_def, acc_def = run(name, None, X_train_smote, y_train_smote)
    f1_opt, acc_opt = run(name, OPTUNA_PARAMS[name], X_train_smote, y_train_smote)
    delta = (f1_opt - f1_def) * 100
    h3.append((name, f1_def, f1_opt, delta))
    print(f"{name:<16}{f1_def:>12.4f}{f1_opt:>12.4f}{delta:>+16.2f}")
print()

# ---------------------------------------------------------------
# 4) H2 — TANPA SMOTE vs DENGAN SMOTE (keduanya pakai hyperparameter Optuna)
# ---------------------------------------------------------------
print("=" * 74)
print("H2 — TANPA SMOTE vs DENGAN SMOTE  (hyperparameter sama-sama hasil Optuna)")
print("=" * 74)
print(f"{'Model':<16}{'F1 tanpa SMOTE':>16}{'F1 + SMOTE':>13}{'Selisih (poin)':>16}")
print("-" * 74)
h2 = []
for name in MODELS:
    f1_ns, _ = run(name, OPTUNA_PARAMS[name], Xtr_ns, ytr_ns)
    f1_sm, _ = run(name, OPTUNA_PARAMS[name], X_train_smote, y_train_smote)
    delta = (f1_sm - f1_ns) * 100
    h2.append((name, f1_ns, f1_sm, delta))
    print(f"{name:<16}{f1_ns:>16.4f}{f1_sm:>13.4f}{delta:>+16.2f}")
print()

# ---------------------------------------------------------------
# 5) Simpan hasil
# ---------------------------------------------------------------
pd.DataFrame(h3, columns=["Model", "F1_default", "F1_optuna", "Selisih_poin"]).to_csv(
    f"{BASE}/hasil_H3_default_vs_optuna.csv", index=False)
pd.DataFrame(h2, columns=["Model", "F1_tanpa_SMOTE", "F1_dengan_SMOTE", "Selisih_poin"]).to_csv(
    f"{BASE}/hasil_H2_smote.csv", index=False)
print("Hasil disimpan: hasil_H3_default_vs_optuna.csv & hasil_H2_smote.csv")
