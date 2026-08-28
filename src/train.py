import numpy as np
import optuna
import joblib
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS_DIR = Path(__file__).parent.parent / "models"
N_SPLITS = 5
RANDOM_STATE = 42


def _cv_score(model, X, y):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()


# ── Decision Tree (baseline, GridSearch manual) ────────────────────────────
def train_decision_tree(X_train, y_train):
    print("  [1/4] Decision Tree — tuning...")
    best_score, best_params = -1, {}
    for max_depth in [3, 5, 7, 10, None]:
        for min_samples_split in [2, 5, 10]:
            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
            s = _cv_score(model, X_train, y_train)
            if s > best_score:
                best_score = s
                best_params = {"max_depth": max_depth, "min_samples_split": min_samples_split}

    model = DecisionTreeClassifier(**best_params, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    print(f"     Best CV F1-macro: {best_score:.4f} | Params: {best_params}")
    return model, best_params, best_score


# ── Random Forest (Optuna) ─────────────────────────────────────────────────
def train_random_forest(X_train, y_train, n_trials=40):
    print("  [2/4] Random Forest — Optuna tuning...")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        model = RandomForestClassifier(**params)
        return _cv_score(model, X_train, y_train)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params.update({"class_weight": "balanced", "random_state": RANDOM_STATE, "n_jobs": -1})
    model = RandomForestClassifier(**best_params)
    model.fit(X_train, y_train)
    print(f"     Best CV F1-macro: {study.best_value:.4f} | Params: {study.best_params}")
    return model, study.best_params, study.best_value


# ── XGBoost (Optuna) ───────────────────────────────────────────────────────
def train_xgboost(X_train, y_train, n_trials=40):
    print("  [3/4] XGBoost — Optuna tuning...")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "objective": "multi:softmax",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "use_label_encoder": False,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        model = XGBClassifier(**params)
        return _cv_score(model, X_train, y_train)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params.update({
        "objective": "multi:softmax", "num_class": 3,
        "eval_metric": "mlogloss", "use_label_encoder": False,
        "random_state": RANDOM_STATE, "n_jobs": -1
    })
    model = XGBClassifier(**best_params)
    model.fit(X_train, y_train)
    print(f"     Best CV F1-macro: {study.best_value:.4f} | Params: {study.best_params}")
    return model, study.best_params, study.best_value


# ── LightGBM (Optuna) ──────────────────────────────────────────────────────
def train_lightgbm(X_train, y_train, n_trials=40):
    print("  [4/4] LightGBM — Optuna tuning...")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "class_weight": "balanced",
            "objective": "multiclass",
            "num_class": 3,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = LGBMClassifier(**params)
        return _cv_score(model, X_train, y_train)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params.update({
        "class_weight": "balanced", "objective": "multiclass", "num_class": 3,
        "random_state": RANDOM_STATE, "n_jobs": -1, "verbose": -1
    })
    model = LGBMClassifier(**best_params)
    model.fit(X_train, y_train)
    print(f"     Best CV F1-macro: {study.best_value:.4f} | Params: {study.best_params}")
    return model, study.best_params, study.best_value


def train_all(X_train, y_train, n_trials=40):
    MODELS_DIR.mkdir(exist_ok=True)
    results = {}

    dt_model, dt_params, dt_score = train_decision_tree(X_train, y_train)
    joblib.dump(dt_model, MODELS_DIR / "dt_model.pkl")
    results["Decision Tree"] = {"model": dt_model, "best_params": dt_params, "cv_f1": dt_score}

    rf_model, rf_params, rf_score = train_random_forest(X_train, y_train, n_trials)
    joblib.dump(rf_model, MODELS_DIR / "rf_model.pkl")
    results["Random Forest"] = {"model": rf_model, "best_params": rf_params, "cv_f1": rf_score}

    xgb_model, xgb_params, xgb_score = train_xgboost(X_train, y_train, n_trials)
    joblib.dump(xgb_model, MODELS_DIR / "xgb_model.pkl")
    results["XGBoost"] = {"model": xgb_model, "best_params": xgb_params, "cv_f1": xgb_score}

    lgbm_model, lgbm_params, lgbm_score = train_lightgbm(X_train, y_train, n_trials)
    joblib.dump(lgbm_model, MODELS_DIR / "lgbm_model.pkl")
    results["LightGBM"] = {"model": lgbm_model, "best_params": lgbm_params, "cv_f1": lgbm_score}

    return results


def load_model(name: str):
    model_files = {
        "Decision Tree": "dt_model.pkl",
        "Random Forest": "rf_model.pkl",
        "XGBoost": "xgb_model.pkl",
        "LightGBM": "lgbm_model.pkl",
    }
    path = MODELS_DIR / model_files[name]
    return joblib.load(path)
