import sys
import io
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from sklearn.metrics import roc_curve, auc, f1_score
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from preprocessing import LABEL_ORDER
from ui_components import render_sidebar

st.set_page_config(page_title="Analisis Model — SiTanah", page_icon="📈", layout="wide")
render_sidebar()

MODELS_DIR = Path("models")
EVAL_PATH  = MODELS_DIR / "evaluation_results.json"
LC_PATH    = MODELS_DIR / "learning_curves.json"
MODEL_NAMES = ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]
MODEL_FILES = {
    "Decision Tree": "dt_model.pkl",
    "Random Forest": "rf_model.pkl",
    "XGBoost":       "xgb_model.pkl",
    "LightGBM":      "lgbm_model.pkl",
}
RISK_COLORS = {"Rendah": "#27AE60", "Sedang": "#F39C12", "Tinggi": "#E74C3C"}
MODEL_COLORS = {
    "Decision Tree": "#95A5A6",
    "Random Forest": "#27AE60",
    "XGBoost":       "#E74C3C",
    "LightGBM":      "#9B59B6",
}
FEATURE_DISPLAY = [
    "Luas Tanah", "Umur Sertifikat", "Jml Peralihan",
    "Kelengkapan Dok", "Jml Layanan", "Luas Tdk Wajar",
    "Jenis Hak", "Kecamatan", "Jenis Layanan",
    "Status Blokir", "Riwayat Pengaduan"
]

# ── Loaders ────────────────────────────────────────────────────────────────
@st.cache_data
def load_eval():
    with open(EVAL_PATH) as f:
        return json.load(f)

@st.cache_resource
def load_model(name):
    return joblib.load(MODELS_DIR / MODEL_FILES[name])

@st.cache_resource
def load_test_data():
    return joblib.load(MODELS_DIR / "test_data.pkl")

@st.cache_resource
def load_shap(model_name):
    path = MODELS_DIR / f"shap_{model_name.lower().replace(' ', '_')}.pkl"
    return joblib.load(path) if path.exists() else None

@st.cache_data
def load_learning_curves():
    if LC_PATH.exists():
        with open(LC_PATH) as f:
            return json.load(f)
    return None

@st.cache_resource
def compute_all_predictions():
    """Jalankan semua model pada test set, kembalikan y_pred dan y_prob per model."""
    td = joblib.load(MODELS_DIR / "test_data.pkl")
    X_test = td["X_test"]
    preds = {}
    probs = {}
    for name in MODEL_NAMES:
        try:
            m = joblib.load(MODELS_DIR / MODEL_FILES[name])
            preds[name] = m.predict(X_test).tolist()
            probs[name] = m.predict_proba(X_test).tolist()
        except Exception as e:
            st.warning(f"Gagal load {name}: {e}")
    return preds, probs


# ── Helper plots ──────────────────────────────────────────────────────────
def buf_confusion_matrix(cm, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER,
                ax=ax, linewidths=0.5, linecolor="white")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0); plt.close(); return buf

def buf_roc(y_test, y_prob, title):
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    y_prob_arr = np.array(y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    colors = [RISK_COLORS["Rendah"], RISK_COLORS["Sedang"], RISK_COLORS["Tinggi"]]
    for i, (label, color) in enumerate(zip(LABEL_ORDER, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob_arr[:, i])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0); plt.close(); return buf

def buf_shap_summary(shap_data):
    shap_vals = shap_data["shap_values"]
    if isinstance(shap_vals, list):
        sv = np.mean([np.abs(s) for s in shap_vals], axis=0)
    else:
        sv = np.abs(shap_vals)
    mean_shap = sv.mean(axis=0)
    idx = np.argsort(mean_shap)[::-1][:10]
    names = [FEATURE_DISPLAY[i] if i < len(FEATURE_DISPLAY) else f"F{i}" for i in idx]
    vals  = mean_shap[idx]
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(vals)))
    ax.barh(names[::-1], vals[::-1], color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title("Feature Importance — SHAP (Global)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0); plt.close(); return buf


# ── Guard ──────────────────────────────────────────────────────────────────
st.markdown("## 📈 Analisis Model")
st.divider()

if not EVAL_PATH.exists():
    st.warning("⚠️ Belum ada hasil evaluasi. Jalankan `python train_pipeline.py` terlebih dahulu.")
    st.stop()

eval_results = load_eval()
test_data    = load_test_data()
y_test       = np.array(test_data["y_test"])
X_test       = test_data["X_test"]

# ── Top-level tabs ─────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Perbandingan Model",
    "🔬 Detail per Model",
    "📐 Uji Statistik",
    "📉 Learning Curves",
    "🔍 SHAP Perbandingan",
])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Perbandingan Model
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    metrics_rows = []
    for name, m in eval_results.items():
        metrics_rows.append({
            "Model": name,
            "Accuracy":       m["accuracy"],
            "Precision":      m["precision_macro"],
            "Recall":         m["recall_macro"],
            "F1-Score":       m["f1_macro"],
            "ROC-AUC":        m.get("roc_auc_macro") or 0,
            "CV F1-Macro":    m.get("cv_f1") or 0,
        })
    metrics_df = pd.DataFrame(metrics_rows)
    best_model = metrics_df.loc[metrics_df["F1-Score"].idxmax(), "Model"]

    radar_metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig_radar = go.Figure()
    for _, row in metrics_df.iterrows():
        vals = [row[m] for m in radar_metrics] + [row[radar_metrics[0]]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=radar_metrics + [radar_metrics[0]],
            fill="toself", name=row["Model"], opacity=0.6,
            line_color=MODEL_COLORS.get(row["Model"], "#333")
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True, height=400,
        title=dict(text="Radar Chart — Perbandingan Metrik", font_size=13)
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(fig_radar, use_container_width=True)
    with c2:
        disp = metrics_df.copy()
        for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CV F1-Macro"]:
            disp[col] = disp[col].apply(lambda x: f"{x:.4f}")
        def hl_best(s):
            try:
                mx = max(float(v) for v in s)
                return [("background-color:#1a6e3c;color:white;font-weight:700"
                         if float(v) == mx else "") for v in s]
            except Exception:
                return [""] * len(s)
        styled = disp.set_index("Model").style.apply(
            hl_best, axis=0,
            subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        )
        st.markdown(f"**Model Terbaik: 🏆 {best_model}**")
        st.dataframe(styled, use_container_width=True, height=210)

    st.divider()
    st.markdown("**Perbandingan Bar Chart per Metrik**")
    fig_bar = go.Figure()
    bar_metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    bar_colors  = ["#1B4F8A", "#2980B9", "#27AE60", "#F39C12", "#E74C3C"]
    for metric, color in zip(bar_metrics, bar_colors):
        fig_bar.add_trace(go.Bar(
            name=metric, x=metrics_df["Model"], y=metrics_df[metric],
            marker_color=color, opacity=0.85
        ))
    fig_bar.update_layout(
        barmode="group", height=360,
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="#333333"),
        legend=dict(orientation="h", y=1.05, font=dict(color="#333")),
        yaxis=dict(range=[0, 1.05], title="Score",
                   tickfont=dict(color="#333"), title_font=dict(color="#333")),
        xaxis=dict(tickfont=dict(color="#333")),
    )
    st.plotly_chart(fig_bar, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Detail per Model
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    model_tabs = st.tabs(MODEL_NAMES)
    for mtab, mname in zip(model_tabs, MODEL_NAMES):
        with mtab:
            m = eval_results.get(mname, {})
            if not m:
                st.warning(f"Data untuk {mname} tidak ditemukan.")
                continue

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy",  f"{m['accuracy']:.4f}")
            c2.metric("Precision", f"{m['precision_macro']:.4f}")
            c3.metric("Recall",    f"{m['recall_macro']:.4f}")
            c4.metric("F1-Score",  f"{m['f1_macro']:.4f}")

            cl, cr = st.columns(2)
            with cl:
                st.markdown("**Confusion Matrix**")
                st.image(buf_confusion_matrix(m["confusion_matrix"],
                         f"Confusion Matrix — {mname}"), use_container_width=True)
            with cr:
                try:
                    mdl = load_model(mname)
                    y_prob_live = mdl.predict_proba(X_test)
                    st.markdown("**ROC-AUC Curve (One-vs-Rest)**")
                    st.image(buf_roc(y_test, y_prob_live.tolist(),
                             f"ROC Curve — {mname}"), use_container_width=True)
                except Exception as e:
                    st.info(f"ROC curve tidak tersedia: {e}")

            st.markdown("**Classification Report**")
            if m.get("classification_report"):
                cr_data = m["classification_report"]
                rows = []
                for label in LABEL_ORDER:
                    if label in cr_data:
                        rows.append({
                            "Kelas": label,
                            "Precision": f"{cr_data[label]['precision']:.4f}",
                            "Recall":    f"{cr_data[label]['recall']:.4f}",
                            "F1-Score":  f"{cr_data[label]['f1-score']:.4f}",
                            "Support":   int(cr_data[label]["support"])
                        })
                st.dataframe(pd.DataFrame(rows).set_index("Kelas"),
                             use_container_width=True, height=145)

            st.markdown("**SHAP Feature Importance (Global)**")
            shap_data = load_shap(mname)
            if shap_data:
                st.image(buf_shap_summary(shap_data), use_container_width=True)
                st.caption("Mean |SHAP Value|: rata-rata kontribusi absolut setiap fitur.")
            else:
                st.info("SHAP data tidak tersedia.")

            with st.expander("Best Hyperparameters (Optuna)"):
                if m.get("best_params"):
                    st.json(m["best_params"])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — Uji Statistik (McNemar + Calibration)
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Uji McNemar — Signifikansi Perbedaan antar Model")
    st.markdown(
        "McNemar's test membandingkan dua model secara statistik berdasarkan pola kesalahan "
        "pada test set. **p < 0.05** berarti perbedaan performa kedua model signifikan secara statistik."
    )

    with st.spinner("Menghitung prediksi semua model..."):
        all_preds, all_probs = compute_all_predictions()

    available_models = [n for n in MODEL_NAMES if n in all_preds]

    if len(available_models) >= 2:
        n_models = len(available_models)
        pval_matrix  = np.ones((n_models, n_models))
        stat_matrix  = np.zeros((n_models, n_models))

        for i, m1 in enumerate(available_models):
            for j, m2 in enumerate(available_models):
                if i == j:
                    continue
                pred1 = np.array(all_preds[m1])
                pred2 = np.array(all_preds[m2])
                correct1 = (pred1 == y_test)
                correct2 = (pred2 == y_test)
                b = np.sum(correct1 & ~correct2)
                c = np.sum(~correct1 & correct2)
                if b + c == 0:
                    pval_matrix[i, j] = 1.0
                else:
                    stat = (abs(b - c) - 1) ** 2 / (b + c)
                    pval_matrix[i, j] = float(1 - chi2.cdf(stat, df=1))
                    stat_matrix[i, j] = float(stat)

        pval_df = pd.DataFrame(pval_matrix,
                               index=available_models, columns=available_models)

        fig_mcn, ax = plt.subplots(figsize=(7, 5))
        mask = np.eye(n_models, dtype=bool)
        annot = np.where(mask, "—",
                         np.vectorize(lambda v: f"{v:.4f}")(pval_matrix))
        cmap = sns.diverging_palette(10, 130, as_cmap=True)
        sns.heatmap(pval_matrix, annot=annot, fmt="", cmap="RdYlGn",
                    xticklabels=available_models, yticklabels=available_models,
                    ax=ax, vmin=0, vmax=0.1, linewidths=0.5,
                    cbar_kws={"label": "p-value"}, mask=mask)
        ax.set_title("McNemar's Test — p-value Matrix\n(hijau = signifikan berbeda)",
                     fontsize=11, fontweight="bold")
        plt.tight_layout()
        buf_mcn = io.BytesIO()
        plt.savefig(buf_mcn, format="png", dpi=130, bbox_inches="tight")
        buf_mcn.seek(0); plt.close()

        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.image(buf_mcn, use_container_width=True)
        with c2:
            st.markdown("**Interpretasi:**")
            sig_pairs = []
            not_sig   = []
            for i, m1 in enumerate(available_models):
                for j, m2 in enumerate(available_models):
                    if j <= i:
                        continue
                    p = pval_matrix[i, j]
                    if p < 0.05:
                        sig_pairs.append(f"✅ **{m1}** vs **{m2}**: p={p:.4f} (signifikan)")
                    else:
                        not_sig.append(f"⬜ **{m1}** vs **{m2}**: p={p:.4f} (tidak signifikan)")
            for s in sig_pairs + not_sig:
                st.markdown(s)
            st.info("Hipotesis nol: kedua model membuat kesalahan dengan pola yang sama. "
                    "p < 0.05 → tolak H₀ → model berbeda secara signifikan.")

    st.divider()

    # ── Calibration Curves ──────────────────────────────────────────────
    st.markdown("### Calibration Curves — Keandalan Probabilitas")
    st.markdown(
        "Calibration curve menunjukkan seberapa andal probabilitas yang dikeluarkan model. "
        "Garis diagonal = probabilitas sempurna. Kurva di atas diagonal = *under-confident*, "
        "di bawah = *over-confident*."
    )

    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    fig_cal, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    fig_cal.suptitle("Calibration Curves (One-vs-Rest)", fontsize=12, fontweight="bold")

    for ax, (class_idx, class_name) in enumerate(zip([0, 1, 2], LABEL_ORDER)):
        axes[ax].plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5, label="Sempurna")
        for mname in available_models:
            mdl = load_model(mname)
            if not hasattr(mdl, "predict_proba"):
                continue
            y_prob_all = mdl.predict_proba(X_test)
            prob_true, prob_pred = calibration_curve(
                y_bin[:, class_idx], y_prob_all[:, class_idx], n_bins=8, strategy="uniform"
            )
            axes[ax].plot(prob_pred, prob_true, marker="o", markersize=4,
                          label=mname, color=MODEL_COLORS.get(mname, "#333"), lw=1.8)
        axes[ax].set_title(f"Kelas: {class_name}", fontsize=10)
        axes[ax].set_xlabel("Mean Predicted Probability")
        if ax == 0:
            axes[ax].set_ylabel("Fraction of Positives")
        axes[ax].legend(fontsize=7.5)
        axes[ax].set_xlim([0, 1]); axes[ax].set_ylim([0, 1])

    plt.tight_layout()
    buf_cal = io.BytesIO()
    plt.savefig(buf_cal, format="png", dpi=130, bbox_inches="tight")
    buf_cal.seek(0); plt.close()
    st.image(buf_cal, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — Learning Curves
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Learning Curves — Kurva Pembelajaran Model")
    st.markdown(
        "Learning curve menunjukkan bagaimana performa model (F1-Macro) berubah "
        "seiring bertambahnya jumlah data training. "
        "Gap besar antara train dan val mengindikasikan *overfitting*; "
        "keduanya rendah mengindikasikan *underfitting*."
    )

    lc_data = load_learning_curves()
    if lc_data is None:
        st.info("📋 Learning curves belum tersedia. Jalankan ulang `python train_pipeline.py` "
                "untuk menghitung learning curves (±3-5 menit tambahan).")
    else:
        fig_lc = go.Figure()
        for mname in MODEL_NAMES:
            if mname not in lc_data:
                continue
            d = lc_data[mname]
            color = MODEL_COLORS.get(mname, "#333")
            fig_lc.add_trace(go.Scatter(
                x=d["sizes"], y=d["train_f1"], name=f"{mname} (Train)",
                line=dict(color=color, dash="dot", width=1.8),
                mode="lines+markers", marker_size=5
            ))
            fig_lc.add_trace(go.Scatter(
                x=d["sizes"], y=d["val_f1"], name=f"{mname} (Val)",
                line=dict(color=color, width=2.2),
                mode="lines+markers", marker_size=6
            ))
        fig_lc.update_layout(
            xaxis_title="Jumlah Data Training",
            yaxis_title="F1-Score Macro",
            yaxis=dict(range=[0, 1.05], tickfont=dict(color="#333"),
                       title_font=dict(color="#333")),
            xaxis=dict(tickfont=dict(color="#333"), title_font=dict(color="#333")),
            height=440,
            plot_bgcolor="white", paper_bgcolor="white",
            font=dict(color="#333333"),
            legend=dict(orientation="h", y=-0.25, x=0, font=dict(color="#333")),
            title=dict(text="Learning Curves — Train vs Validation F1 (garis penuh = validasi)",
                       font=dict(color="#333333"))
        )
        st.plotly_chart(fig_lc, use_container_width=True)

        st.markdown("**Per-Model Detail**")
        model_lc_tabs = st.tabs([n for n in MODEL_NAMES if n in lc_data])
        for lc_tab, mname in zip(model_lc_tabs, [n for n in MODEL_NAMES if n in lc_data]):
            with lc_tab:
                d = lc_data[mname]
                gap = [t - v for t, v in zip(d["train_f1"], d["val_f1"])]
                max_gap = max(gap) if gap else 0
                final_val = d["val_f1"][-1] if d["val_f1"] else 0
                ca, cb, cc = st.columns(3)
                ca.metric("F1 Val (100% data)", f"{final_val:.4f}")
                cb.metric("F1 Train (100% data)", f"{d['train_f1'][-1]:.4f}" if d["train_f1"] else "—")
                cc.metric("Max Train-Val Gap", f"{max_gap:.4f}",
                          delta="⚠️ Overfitting" if max_gap > 0.08 else "✅ OK",
                          delta_color="inverse")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 — SHAP Perbandingan antar Model
# ═══════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### SHAP Feature Importance — Perbandingan antar Model")
    st.markdown(
        "Grafik berikut membandingkan rata-rata kontribusi absolut (Mean |SHAP Value|) "
        "setiap fitur di seluruh model. Ini menunjukkan apakah semua model sepakat "
        "tentang fitur mana yang paling penting."
    )

    shap_importance = {}
    for mname in MODEL_NAMES:
        sd = load_shap(mname)
        if sd is None:
            continue
        sv = sd["shap_values"]
        if isinstance(sv, list):
            combined = np.mean([np.abs(s) for s in sv], axis=0)
        else:
            combined = np.abs(sv)
        shap_importance[mname] = combined.mean(axis=0)

    if shap_importance:
        n_features = len(FEATURE_DISPLAY)
        fig_shap_cmp = go.Figure()
        for mname, importances in shap_importance.items():
            fig_shap_cmp.add_trace(go.Bar(
                name=mname,
                x=FEATURE_DISPLAY[:n_features],
                y=importances[:n_features].tolist(),
                marker_color=MODEL_COLORS.get(mname, "#333"),
                opacity=0.85
            ))
        fig_shap_cmp.update_layout(
            barmode="group", height=420,
            xaxis_title="Fitur", yaxis_title="Mean |SHAP Value|",
            xaxis_tickangle=-35,
            plot_bgcolor="white", paper_bgcolor="white",
            font=dict(color="#333333"),
            legend=dict(orientation="h", y=1.1, font=dict(color="#333")),
            xaxis=dict(tickfont=dict(color="#333"), title_font=dict(color="#333")),
            yaxis=dict(tickfont=dict(color="#333"), title_font=dict(color="#333")),
            title=dict(text="Perbandingan SHAP Feature Importance antar Model",
                       font=dict(color="#333333"))
        )
        st.plotly_chart(fig_shap_cmp, use_container_width=True)

        st.markdown("**Ranking Fitur per Model**")
        rank_data = {}
        for mname, importances in shap_importance.items():
            ranked = sorted(zip(FEATURE_DISPLAY[:n_features], importances[:n_features]),
                            key=lambda x: x[1], reverse=True)
            rank_data[mname] = [f"{i+1}. {name}" for i, (name, _) in enumerate(ranked[:5])]

        rank_df = pd.DataFrame(rank_data, index=[f"Rank {i+1}" for i in range(5)])
        st.dataframe(rank_df, use_container_width=True)

        st.caption(
            "Fitur yang konsisten masuk top-5 di semua model merupakan indikator risiko "
            "yang paling robust dan dapat diandalkan."
        )
    else:
        st.info("SHAP data tidak tersedia. Jalankan ulang train_pipeline.py.")

st.divider()
st.caption("SiTanah — Sistem Klasifikasi Risiko Sengketa Tanah | ATR/BPN | 2026")
