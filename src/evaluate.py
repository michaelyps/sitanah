import numpy as np
import json
import shap
import joblib
from pathlib import Path
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)

MODELS_DIR = Path(__file__).parent.parent / "models"
LABEL_ORDER = ["Rendah", "Sedang", "Tinggi"]


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test)

    try:
        y_prob = model.predict_proba(X_test)
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
    except Exception:
        auc = None

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc_macro": float(auc) if auc is not None else None,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred,
            target_names=LABEL_ORDER,
            output_dict=True,
            zero_division=0
        ),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist() if auc is not None else None,
    }


def compute_shap(model, X_train: np.ndarray, X_test: np.ndarray,
                 feature_names: list, model_name: str) -> dict:
    print(f"  Computing SHAP for {model_name}...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    shap_data = {
        "shap_values": shap_values if isinstance(shap_values, list)
                       else [shap_values[:, :, i] for i in range(3)],
        "expected_value": explainer.expected_value,
        "feature_names": feature_names,
        "X_test": X_test,
    }

    shap_path = MODELS_DIR / f"shap_{model_name.lower().replace(' ', '_')}.pkl"
    joblib.dump(shap_data, shap_path)
    return shap_data


def evaluate_all(trained_results: dict, X_train: np.ndarray,
                 X_test: np.ndarray, y_test: np.ndarray,
                 feature_names: list) -> dict:
    all_metrics = {}

    for name, info in trained_results.items():
        print(f"  Evaluating {name}...")
        model = info["model"]
        metrics = evaluate_model(model, X_test, y_test)
        metrics["best_params"] = info["best_params"]
        metrics["cv_f1"] = info["cv_f1"]
        all_metrics[name] = metrics

        try:
            compute_shap(model, X_train, X_test, feature_names, name)
        except Exception as e:
            print(f"    SHAP skipped for {name}: {e}")

    metrics_to_save = {}
    for name, m in all_metrics.items():
        metrics_to_save[name] = {k: v for k, v in m.items()
                                 if k not in ("y_pred", "y_prob")}

    with open(MODELS_DIR / "evaluation_results.json", "w") as f:
        json.dump(metrics_to_save, f, indent=2, default=str)

    print("  Evaluation results saved.")
    return all_metrics


def compute_learning_curves(trained_results: dict, X_train: np.ndarray,
                             y_train: np.ndarray, X_test: np.ndarray,
                             y_test: np.ndarray) -> None:
    """Train setiap model pada subset data yang makin besar, catat F1 train & val."""
    print("  Computing learning curves (±3-5 menit)...")
    lc_data = {}
    fractions = np.linspace(0.1, 1.0, 10)

    for name, info in trained_results.items():
        print(f"    → {name}")
        model = info["model"]
        sizes, train_f1s, val_f1s = [], [], []

        for frac in fractions:
            n = max(int(len(X_train) * frac), 50)
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_train), n, replace=False)
            X_sub, y_sub = X_train[idx], y_train[idx]
            try:
                m = clone(model)
                m.fit(X_sub, y_sub)
                train_f1s.append(float(f1_score(y_sub, m.predict(X_sub),
                                                average="macro", zero_division=0)))
                val_f1s.append(float(f1_score(y_test, m.predict(X_test),
                                              average="macro", zero_division=0)))
                sizes.append(int(n))
            except Exception as e:
                print(f"      Skipped frac={frac:.1f}: {e}")

        lc_data[name] = {"sizes": sizes, "train_f1": train_f1s, "val_f1": val_f1s}

    with open(MODELS_DIR / "learning_curves.json", "w") as f:
        json.dump(lc_data, f, indent=2)
    print("  Learning curves saved → models/learning_curves.json")


def load_evaluation_results() -> dict:
    path = MODELS_DIR / "evaluation_results.json"
    with open(path) as f:
        return json.load(f)


def load_shap_data(model_name: str) -> dict:
    path = MODELS_DIR / f"shap_{model_name.lower().replace(' ', '_')}.pkl"
    return joblib.load(path)


def print_summary(all_metrics: dict) -> None:
    print("\n" + "=" * 65)
    print(f"{'Model':<18} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC':>8}")
    print("-" * 65)
    for name, m in all_metrics.items():
        auc = m["roc_auc_macro"]
        auc_str = f"{auc:.4f}" if auc else "  N/A  "
        print(f"{name:<18} {m['accuracy']:>9.4f} {m['precision_macro']:>10.4f} "
              f"{m['recall_macro']:>8.4f} {m['f1_macro']:>8.4f} {auc_str:>8}")
    print("=" * 65)
