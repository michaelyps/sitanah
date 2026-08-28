import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent / "src"))
from ui_components import render_sidebar

st.set_page_config(
    page_title="SiTanah — Sistem Deteksi Risiko Sengketa Tanah",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_sidebar()

MODELS_DIR = Path("models")
DATA_PATH = Path("data/raw/data_pertanahan.csv")
EVAL_PATH = MODELS_DIR / "evaluation_results.json"

RISK_COLORS = {"Rendah": "#27AE60", "Sedang": "#F39C12", "Tinggi": "#E74C3C"}
MODEL_NAMES = ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]


def models_exist() -> bool:
    return all((MODELS_DIR / f"{m.lower().replace(' ', '_')}_model.pkl").exists()
               for m in ["dt", "rf", "xgb", "lgbm"]) and EVAL_PATH.exists()


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_eval():
    with open(EVAL_PATH) as f:
        return json.load(f)



# ── Main ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="margin:0;font-size:1.8rem;">🏛️ SiTanah</h1>
    <p style="margin:0.3rem 0 0;opacity:0.9;">
        Sistem Klasifikasi Potensi Risiko Sengketa Tanah — ATR/BPN
    </p>
</div>
""", unsafe_allow_html=True)

if not models_exist():
    st.warning("⚠️ Model belum dilatih. Jalankan terlebih dahulu:")
    st.code("python train_pipeline.py", language="bash")
    st.info("Proses training membutuhkan waktu ±5–10 menit.")
    st.stop()

df = load_data()
eval_results = load_eval()

# ── KPI Cards ──────────────────────────────────────────────────────────────
best_model_name = max(eval_results, key=lambda k: eval_results[k]["f1_macro"])
best_f1 = eval_results[best_model_name]["f1_macro"]
best_acc = eval_results[best_model_name]["accuracy"]

label_counts = df["risk_label"].value_counts()
total = len(df)

col1, col2, col3, col4, col5 = st.columns(5)
kpis = [
    ("Total Data",    f"{total:,}",                             "bidang tanah",                                     ""),
    ("Risiko Rendah", f"{label_counts.get('Rendah', 0):,}",    f"{label_counts.get('Rendah',0)/total*100:.1f}%",   "mc-rendah"),
    ("Risiko Sedang", f"{label_counts.get('Sedang', 0):,}",    f"{label_counts.get('Sedang',0)/total*100:.1f}%",   "mc-sedang"),
    ("Risiko Tinggi", f"{label_counts.get('Tinggi', 0):,}",    f"{label_counts.get('Tinggi',0)/total*100:.1f}%",   "mc-tinggi"),
    ("Model Terbaik", best_model_name,                          f"F1 = {best_f1:.3f}",                              "mc-model"),
]
for col, (label, value, sub, extra) in zip([col1, col2, col3, col4, col5], kpis):
    with col:
        st.markdown(f"""
        <div class="metric-card {extra}">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Charts ─────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Distribusi Risiko per Kecamatan")
    cross = df.groupby(["kecamatan", "risk_label"]).size().reset_index(name="count")
    fig = px.bar(
        cross, x="kecamatan", y="count", color="risk_label",
        color_discrete_map=RISK_COLORS,
        category_orders={"risk_label": ["Rendah", "Sedang", "Tinggi"]},
        labels={"count": "Jumlah Bidang", "kecamatan": "Kecamatan", "risk_label": "Risiko"},
        height=350
    )
    fig.update_layout(
        legend_title="Risiko", xaxis_tickangle=-30,
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="#333333"),
        legend=dict(orientation="h", y=1.1, font=dict(color="#333333")),
        xaxis=dict(tickfont=dict(color="#333333"), title_font=dict(color="#333333")),
        yaxis=dict(tickfont=dict(color="#333333"), title_font=dict(color="#333333")),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Perbandingan Performa Model")
    metrics_df = pd.DataFrame({
        name: {
            "Accuracy": v["accuracy"],
            "Precision": v["precision_macro"],
            "Recall": v["recall_macro"],
            "F1-Score": v["f1_macro"],
            "ROC-AUC": v.get("roc_auc_macro") or 0,
        }
        for name, v in eval_results.items()
    }).T.reset_index().rename(columns={"index": "Model"})

    fig2 = go.Figure()
    metrics_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    colors = ["#1B4F8A", "#2980B9", "#27AE60", "#F39C12", "#E74C3C"]
    for metric, color in zip(metrics_cols, colors):
        fig2.add_trace(go.Bar(
            name=metric, x=metrics_df["Model"], y=metrics_df[metric],
            marker_color=color, opacity=0.85
        ))
    fig2.update_layout(
        barmode="group", height=350,
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="#333333"),
        legend=dict(orientation="h", y=1.1, font=dict(color="#333333")),
        yaxis=dict(range=[0, 1.05], title="Score",
                   tickfont=dict(color="#333333"), title_font=dict(color="#333333")),
        xaxis=dict(title="Model",
                   tickfont=dict(color="#333333"), title_font=dict(color="#333333")),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Model Metrics Table ────────────────────────────────────────────────────
st.subheader("Ringkasan Metrik Evaluasi")
display_df = metrics_df.copy()
for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
    display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")

st.dataframe(
    display_df.set_index("Model"),
    use_container_width=True,
    height=200
)

# ── Distribution Pie ───────────────────────────────────────────────────────
st.subheader("Distribusi Kategori Risiko")
col_p1, col_p2 = st.columns([1, 2])
with col_p1:
    fig_pie = px.pie(
        values=label_counts.values,
        names=label_counts.index,
        color=label_counts.index,
        color_discrete_map=RISK_COLORS,
        hole=0.4,
        height=280
    )
    fig_pie.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)
with col_p2:
    st.markdown("**Tentang Sistem**")
    st.markdown("""
    SiTanah menggunakan **Machine Learning** untuk mengklasifikasikan potensi
    risiko sengketa tanah berdasarkan data administrasi pertanahan ATR/BPN.

    **Algoritma yang dibandingkan:**
    - 🌳 **Decision Tree** — model baseline, mudah diinterpretasi
    - 🌲 **Random Forest** — ensemble bagging, robust terhadap noise
    - ⚡ **XGBoost** — gradient boosting, performa tinggi
    - 💡 **LightGBM** — leaf-wise boosting, efisien & akurat

    **Fitur unggulan:**
    - Hyperparameter tuning dengan **Optuna**
    - Penanganan ketidakseimbangan kelas dengan **SMOTE**
    - Evaluasi dengan **Stratified K-Fold CV** (5-fold)
    - Explainability dengan **SHAP**
    """)
