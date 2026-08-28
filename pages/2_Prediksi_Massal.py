import sys
import io
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from preprocessing import ALL_FEATURES, LABEL_ORDER, decode_labels
from labeling import detect_luas_outlier
from ui_components import render_sidebar

st.set_page_config(page_title="Prediksi Massal — SiTanah", page_icon="📂", layout="wide")
render_sidebar()

MODELS_DIR = Path("models")
MODEL_FILES = {
    "Random Forest": "rf_model.pkl",
    "XGBoost": "xgb_model.pkl",
    "LightGBM": "lgbm_model.pkl",
    "Decision Tree": "dt_model.pkl",
}
RISK_COLORS = {"Rendah": "#27AE60", "Sedang": "#F39C12", "Tinggi": "#E74C3C"}

TEMPLATE_COLUMNS = [
    "nib", "jenis_hak", "luas_tanah", "kecamatan", "tahun_terbit",
    "jumlah_peralihan", "status_blokir", "kelengkapan_dokumen",
    "riwayat_pengaduan", "jenis_layanan_terakhir", "jumlah_layanan"
]

TEMPLATE_SAMPLE = [
    {"nib": "137100000001", "jenis_hak": "HM", "luas_tanah": 250.0, "kecamatan": "Tebet",
     "tahun_terbit": 2005, "jumlah_peralihan": 2, "status_blokir": 0,
     "kelengkapan_dokumen": 90.0, "riwayat_pengaduan": 0,
     "jenis_layanan_terakhir": "Balik Nama", "jumlah_layanan": 3},
    {"nib": "137100000002", "jenis_hak": "HGB", "luas_tanah": 800.0, "kecamatan": "Setiabudi",
     "tahun_terbit": 1995, "jumlah_peralihan": 5, "status_blokir": 1,
     "kelengkapan_dokumen": 65.0, "riwayat_pengaduan": 1,
     "jenis_layanan_terakhir": "Peralihan Hak", "jumlah_layanan": 7},
    {"nib": "137100000003", "jenis_hak": "HP", "luas_tanah": 150.0, "kecamatan": "Jagakarsa",
     "tahun_terbit": 2015, "jumlah_peralihan": 0, "status_blokir": 0,
     "kelengkapan_dokumen": 100.0, "riwayat_pengaduan": 0,
     "jenis_layanan_terakhir": "Pengecekan Sertifikat", "jumlah_layanan": 1},
]


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS_DIR / MODEL_FILES[name])

@st.cache_resource
def load_preprocessor():
    return joblib.load(MODELS_DIR / "preprocessor.pkl")


def preprocess_uploaded(df_raw: pd.DataFrame, preprocessor) -> tuple:
    df = df_raw.copy()

    # Derived features
    df["umur_sertifikat"] = datetime.now().year - df["tahun_terbit"]
    df["luas_tidak_wajar"] = detect_luas_outlier(df["luas_tanah"])

    # Ensure types
    df["status_blokir"] = df["status_blokir"].astype(int)
    df["riwayat_pengaduan"] = df["riwayat_pengaduan"].astype(int)

    X = df[ALL_FEATURES]
    X_proc = preprocessor.transform(X)
    return X_proc, df


# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("## 📂 Prediksi Massal")
st.markdown("Upload file CSV untuk mendapatkan prediksi risiko sengketa bagi banyak bidang tanah sekaligus.")
st.divider()

# ── Template Download ───────────────────────────────────────────────────────
with st.expander("📥 Download Template CSV", expanded=True):
    template_df = pd.DataFrame(TEMPLATE_SAMPLE)
    csv_template = template_df.to_csv(index=False).encode("utf-8")
    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        st.markdown("Download template berikut, isi dengan data bidang tanah Anda, lalu upload kembali.")
        st.dataframe(template_df, use_container_width=True, height=130)
    with col_t2:
        st.download_button(
            "⬇️ Download Template",
            data=csv_template,
            file_name="template_prediksi.csv",
            mime="text/csv",
            use_container_width=True
        )

# ── Upload ─────────────────────────────────────────────────────────────────
st.markdown("### Upload Data")
col_up1, col_up2 = st.columns([3, 1])
with col_up1:
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])
with col_up2:
    selected_model = st.selectbox("Model", list(MODEL_FILES.keys()), index=1)

if uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file)
        st.success(f"File berhasil diupload: **{len(df_raw)} baris** ditemukan.")

        # Validate columns
        missing_cols = [c for c in TEMPLATE_COLUMNS if c not in df_raw.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan: {missing_cols}")
            st.stop()

        preprocessor = load_preprocessor()
        model = load_model(selected_model)
        X_proc, df_feat = preprocess_uploaded(df_raw, preprocessor)

        y_pred_enc = model.predict(X_proc)
        y_pred = decode_labels(y_pred_enc)
        y_prob = model.predict_proba(X_proc)

        # Build result dataframe
        result_df = df_raw.copy()
        result_df["prediksi_risiko"] = y_pred
        result_df["prob_rendah"] = (y_prob[:, 0] * 100).round(1)
        result_df["prob_sedang"] = (y_prob[:, 1] * 100).round(1)
        result_df["prob_tinggi"] = (y_prob[:, 2] * 100).round(1)
        result_df["model"] = selected_model

        st.divider()
        st.markdown("### Hasil Prediksi")

        # ── KPI ────────────────────────────────────────────────────────────
        count_r = (y_pred == "Rendah").sum()
        count_s = (y_pred == "Sedang").sum()
        count_t = (y_pred == "Tinggi").sum()
        total = len(y_pred)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Bidang", total)
        c2.metric("🟢 Risiko Rendah", f"{count_r} ({count_r/total:.0%})")
        c3.metric("🟡 Risiko Sedang", f"{count_s} ({count_s/total:.0%})")
        c4.metric("🔴 Risiko Tinggi", f"{count_t} ({count_t/total:.0%})")

        col_ch1, col_ch2 = st.columns([1, 2])

        with col_ch1:
            fig_pie = px.pie(
                values=[count_r, count_s, count_t],
                names=["Rendah", "Sedang", "Tinggi"],
                color=["Rendah", "Sedang", "Tinggi"],
                color_discrete_map=RISK_COLORS,
                hole=0.4, height=250
            )
            fig_pie.update_layout(margin=dict(t=20, b=20))
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_ch2:
            if "kecamatan" in result_df.columns:
                cross = result_df.groupby(["kecamatan", "prediksi_risiko"]).size() \
                                 .reset_index(name="count")
                fig_bar = px.bar(
                    cross, x="kecamatan", y="count", color="prediksi_risiko",
                    color_discrete_map=RISK_COLORS,
                    category_orders={"prediksi_risiko": ["Rendah", "Sedang", "Tinggi"]},
                    labels={"count": "Jumlah", "kecamatan": "Kecamatan",
                            "prediksi_risiko": "Risiko"},
                    height=250
                )
                fig_bar.update_layout(
                    plot_bgcolor="white", paper_bgcolor="white",
                    legend=dict(orientation="h", y=1.1), xaxis_tickangle=-30
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        # ── Result Table ───────────────────────────────────────────────────
        st.markdown("**Tabel Hasil Lengkap**")

        def highlight_risk(val):
            colors = {"Rendah": "#d5f5e3", "Sedang": "#fef9e7", "Tinggi": "#fce4e4"}
            return f"background-color: {colors.get(val, '')}"

        display_cols = (
            [c for c in ["nib", "jenis_hak", "luas_tanah", "kecamatan"] if c in result_df.columns]
            + ["prediksi_risiko", "prob_rendah", "prob_sedang", "prob_tinggi"]
        )
        try:
            styled_result = result_df[display_cols].style.map(highlight_risk, subset=["prediksi_risiko"])
        except AttributeError:
            styled_result = result_df[display_cols].style.applymap(highlight_risk, subset=["prediksi_risiko"])
        st.dataframe(styled_result, use_container_width=True, height=350)

        # ── Prioritas Tinggi ───────────────────────────────────────────────
        high_risk = result_df[result_df["prediksi_risiko"] == "Tinggi"]
        if len(high_risk) > 0:
            st.warning(f"⚠️ Ditemukan **{len(high_risk)} bidang tanah Risiko Tinggi** yang perlu perhatian segera.")
            with st.expander("Lihat daftar Risiko Tinggi"):
                st.dataframe(high_risk[display_cols], use_container_width=True)

        # ── Export ─────────────────────────────────────────────────────────
        st.markdown("### Export Hasil")
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            csv_result = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download CSV Lengkap",
                data=csv_result,
                file_name="hasil_prediksi_risiko.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_e2:
            csv_high = high_risk.to_csv(index=False).encode("utf-8") if len(high_risk) > 0 else b""
            st.download_button(
                "⬇️ Download Risiko Tinggi Saja",
                data=csv_high,
                file_name="risiko_tinggi.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=len(high_risk) == 0
            )

    except Exception as e:
        st.error(f"Error saat memproses file: {e}")
        st.exception(e)
else:
    st.info("Upload file CSV untuk memulai prediksi massal.")
    st.markdown("**Format kolom yang diperlukan:**")
    st.code(", ".join(TEMPLATE_COLUMNS))
