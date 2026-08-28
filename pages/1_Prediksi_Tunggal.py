import sys
import io
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from preprocessing import (
    ALL_FEATURES, LABEL_ORDER, CATEGORICAL_FEATURES,
    NUMERIC_FEATURES, BINARY_FEATURES, encode_labels, decode_labels
)
from data_generator import KECAMATAN_LIST, JENIS_HAK_LIST, JENIS_LAYANAN_LIST
from labeling import detect_luas_outlier
from ui_components import render_sidebar

st.set_page_config(page_title="Prediksi Tunggal — SiTanah", page_icon="🔍", layout="wide")
render_sidebar()

st.markdown("""
<style>
    .risk-badge-rendah {
        background:#27AE60;color:white;padding:0.6rem 1.5rem;
        border-radius:25px;font-size:1.3rem;font-weight:700;
    }
    .risk-badge-sedang {
        background:#F39C12;color:white;padding:0.6rem 1.5rem;
        border-radius:25px;font-size:1.3rem;font-weight:700;
    }
    .risk-badge-tinggi {
        background:#E74C3C;color:white;padding:0.6rem 1.5rem;
        border-radius:25px;font-size:1.3rem;font-weight:700;
    }
    .prob-bar { border-radius:8px; height:20px; }
</style>
""", unsafe_allow_html=True)

MODELS_DIR = Path("models")
MODEL_FILES = {
    "Random Forest": "rf_model.pkl",
    "XGBoost": "xgb_model.pkl",
    "LightGBM": "lgbm_model.pkl",
    "Decision Tree": "dt_model.pkl",
}
RISK_COLORS = {"Rendah": "#27AE60", "Sedang": "#F39C12", "Tinggi": "#E74C3C"}
RISK_EMOJI = {"Rendah": "🟢", "Sedang": "🟡", "Tinggi": "🔴"}
RISK_ICON = {"Rendah": "✅", "Sedang": "⚠️", "Tinggi": "🚨"}


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS_DIR / MODEL_FILES[name])

@st.cache_resource
def load_preprocessor():
    return joblib.load(MODELS_DIR / "preprocessor.pkl")

@st.cache_resource
def load_shap_data(model_name):
    path = MODELS_DIR / f"shap_{model_name.lower().replace(' ', '_')}.pkl"
    if path.exists():
        return joblib.load(path)
    return None


def build_input_df(inputs: dict) -> pd.DataFrame:
    row = {
        "jenis_hak": inputs["jenis_hak"],
        "luas_tanah": inputs["luas_tanah"],
        "kecamatan": inputs["kecamatan"],
        "tahun_terbit": inputs["tahun_terbit"],
        "umur_sertifikat": datetime.now().year - inputs["tahun_terbit"],
        "jumlah_peralihan": inputs["jumlah_peralihan"],
        "status_blokir": int(inputs["status_blokir"]),
        "kelengkapan_dokumen": inputs["kelengkapan_dokumen"],
        "riwayat_pengaduan": int(inputs["riwayat_pengaduan"]),
        "jenis_layanan_terakhir": inputs["jenis_layanan"],
        "jumlah_layanan": inputs["jumlah_layanan"],
    }
    df = pd.DataFrame([row])
    df["luas_tidak_wajar"] = 0
    return df[ALL_FEATURES]


# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("## 🔍 Prediksi Tunggal")
st.markdown(
    "Digunakan ketika **permohonan layanan dari masyarakat masuk ke kantor BPN**. "
    "Petugas menginput data historis bidang tanah untuk menilai potensi risiko sengketa "
    "sebagai bahan pertimbangan sebelum permohonan diproses lebih lanjut."
)
st.divider()

# ── Input Form ─────────────────────────────────────────────────────────────
with st.form("form_prediksi"):
    st.markdown("**Identifikasi Bidang Tanah & Permohonan**")

    col_nib1, col_nib2, col_nib3 = st.columns([2, 2, 2])
    with col_nib1:
        nib = st.text_input(
            "NIB (Nomor Identifikasi Bidang)",
            placeholder="Contoh: 13710000000100001",
            help="NIB terdiri dari 18 digit angka. Hanya sebagai identifikasi, tidak mempengaruhi prediksi."
        )
    with col_nib2:
        layanan_dimohon = st.selectbox(
            "Permohonan Layanan yang Diajukan",
            ["Balik Nama", "Peralihan Hak", "Hak Tanggungan", "Roya",
             "Pemecahan", "Penggabungan", "Pengecekan Sertifikat", "PTSL", "Lainnya"],
            help="Jenis layanan yang sedang dimohon masyarakat. "
                 "Digunakan sebagai konteks asesmen, tidak digunakan sebagai fitur model."
        )
    with col_nib3:
        st.markdown("")
        st.caption(
            "⚠️ **Alur penggunaan:** Permohonan layanan masuk → Petugas input data historis "
            "bidang tanah → Sistem prediksi risiko → Hasil jadi pertimbangan sebelum diproses."
        )

    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Data Sertifikat**")
        jenis_hak = st.selectbox("Jenis Hak", JENIS_HAK_LIST)
        tahun_terbit = st.number_input("Tahun Terbit Sertifikat", 1960, 2024, 2010)
        luas_tanah = st.number_input("Luas Tanah (m²)", 10.0, 500000.0, 250.0, step=10.0)
        kecamatan = st.selectbox("Kecamatan", sorted(KECAMATAN_LIST))

    with col2:
        st.markdown("**Riwayat & Status**")
        jumlah_peralihan = st.number_input("Jumlah Peralihan Hak", 0, 20, 1)
        status_blokir = st.radio("Status Blokir", ["Tidak", "Ya"],
                                  horizontal=True) == "Ya"
        riwayat_pengaduan = st.radio("Riwayat Pengaduan", ["Tidak", "Ya"],
                                      horizontal=True) == "Ya"

    with col3:
        st.markdown("**Dokumen & Layanan**")
        kelengkapan_dokumen = st.slider("Kelengkapan Dokumen (%)", 0, 100, 85)
        jenis_layanan = st.selectbox("Jenis Layanan Terakhir", JENIS_LAYANAN_LIST)
        jumlah_layanan = st.number_input("Jumlah Layanan Tercatat", 0, 20, 2)

    st.markdown("")
    col_m, col_b = st.columns([2, 1])
    with col_m:
        selected_model = st.selectbox(
            "Pilih Model Prediksi",
            list(MODEL_FILES.keys()),
            index=1,
            help="Random Forest dan XGBoost biasanya memberikan akurasi terbaik"
        )
    with col_b:
        submitted = st.form_submit_button("🔍 Prediksi Sekarang", use_container_width=True,
                                          type="primary")

# ── Computation (hanya saat tombol diklik) ─────────────────────────────────
if submitted:
    inputs = {
        "jenis_hak": jenis_hak, "luas_tanah": luas_tanah,
        "kecamatan": kecamatan, "tahun_terbit": tahun_terbit,
        "jumlah_peralihan": jumlah_peralihan, "status_blokir": status_blokir,
        "kelengkapan_dokumen": kelengkapan_dokumen,
        "riwayat_pengaduan": riwayat_pengaduan,
        "jenis_layanan": jenis_layanan, "jumlah_layanan": jumlah_layanan,
    }
    try:
        preprocessor = load_preprocessor()
        model = load_model(selected_model)
        df_input = build_input_df(inputs)
        X_proc = preprocessor.transform(df_input)
        y_pred_enc = model.predict(X_proc)
        y_pred = decode_labels(y_pred_enc)[0]
        y_prob = model.predict_proba(X_proc)[0]
        nib_display = nib.strip() if nib and nib.strip() else "—"

        # Simpan ke session_state agar tetap ada saat widget lain di-interact
        st.session_state["pred"] = {
            "y_pred": y_pred,
            "y_pred_enc": int(y_pred_enc[0]),
            "y_prob": y_prob.tolist(),
            "X_proc": X_proc.tolist(),
            "inputs": inputs,
            "nib_display": nib_display,
            "selected_model": selected_model,
            "nib": nib,
            "layanan_dimohon": layanan_dimohon,
            "jenis_hak": jenis_hak, "luas_tanah": luas_tanah,
            "kecamatan": kecamatan, "tahun_terbit": tahun_terbit,
            "jumlah_peralihan": jumlah_peralihan, "status_blokir": status_blokir,
            "kelengkapan_dokumen": kelengkapan_dokumen,
            "riwayat_pengaduan": riwayat_pengaduan,
            "jenis_layanan": jenis_layanan, "jumlah_layanan": jumlah_layanan,
        }
    except Exception as e:
        st.error(f"Error saat prediksi: {e}")
        st.exception(e)

# ── Display (dari session_state, tetap ada saat widget lain di-interact) ────
if "pred" in st.session_state:
    p             = st.session_state["pred"]
    y_pred        = p["y_pred"]
    y_pred_enc    = np.array([p["y_pred_enc"]])
    y_prob        = p["y_prob"]
    X_proc        = np.array(p["X_proc"])
    inputs        = p["inputs"]
    nib_display   = p["nib_display"]
    selected_model= p["selected_model"]
    jenis_hak     = p["jenis_hak"];    luas_tanah        = p["luas_tanah"]
    kecamatan     = p["kecamatan"];    tahun_terbit      = p["tahun_terbit"]
    jumlah_peralihan = p["jumlah_peralihan"]
    status_blokir    = p["status_blokir"]
    kelengkapan_dokumen = p["kelengkapan_dokumen"]
    riwayat_pengaduan   = p["riwayat_pengaduan"]
    jenis_layanan = p["jenis_layanan"]; jumlah_layanan = p["jumlah_layanan"]
    model            = load_model(selected_model)
    nib              = p["nib"]
    layanan_dimohon  = p.get("layanan_dimohon", "—")

    try:
        st.divider()
        st.markdown("### Hasil Prediksi")

        # Info bar: NIB + permohonan layanan
        info_parts = []
        if nib_display != "—":
            info_parts.append(f"NIB: <b>{nib_display}</b>")
        info_parts.append(f"Permohonan: <b>{layanan_dimohon}</b>")
        st.markdown(
            f"<div style='font-size:0.92rem;color:#aaa;margin-bottom:0.6rem;padding:0.5rem 0.8rem;"
            f"background:rgba(255,255,255,0.04);border-radius:8px;border-left:3px solid #1B4F8A'>"
            f"{' &nbsp;|&nbsp; '.join(info_parts)}</div>",
            unsafe_allow_html=True
        )

        col_res1, col_res2 = st.columns([1, 2])

        with col_res1:
            st.markdown(f"""
            <div style="text-align:center;padding:1.5rem;
                        background:{RISK_COLORS[y_pred]}15;
                        border:2px solid {RISK_COLORS[y_pred]};
                        border-radius:12px;">
                <div style="font-size:3rem">{RISK_ICON[y_pred]}</div>
                <div style="font-size:1rem;color:#666;margin:0.3rem 0">Tingkat Risiko</div>
                <span class="risk-badge-{y_pred.lower()}">{y_pred}</span>
                <div style="font-size:0.85rem;color:#999;margin-top:0.8rem">
                    Model: {selected_model}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_res2:
            st.markdown("**Probabilitas per Kelas**")
            fig_prob = go.Figure(go.Bar(
                x=y_prob,
                y=LABEL_ORDER,
                orientation="h",
                marker_color=[RISK_COLORS[l] for l in LABEL_ORDER],
                text=[f"{p:.1%}" for p in y_prob],
                textposition="outside"
            ))
            fig_prob.update_layout(
                xaxis=dict(range=[0, 1.1], title="Probabilitas",
                           tickfont=dict(color="#333"), title_font=dict(color="#333"),
                           gridcolor="#e0e0e0"),
                yaxis=dict(tickfont=dict(color="#333")),
                font=dict(color="#333333"),
                height=200,
                margin=dict(l=10, r=60, t=10, b=30),
                plot_bgcolor="white", paper_bgcolor="white"
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            umur = datetime.now().year - tahun_terbit
            st.markdown(f"""
            **Ringkasan Input:**
            {"NIB: " + nib_display + " | " if nib_display != "—" else ""}{jenis_hak} | {luas_tanah:,.0f} m² | {kecamatan} | Terbit {tahun_terbit} ({umur} thn)
            | Peralihan: {jumlah_peralihan}x | Dokumen: {kelengkapan_dokumen}%
            | Blokir: {"Ya" if status_blokir else "Tidak"}
            | Pengaduan: {"Ya" if riwayat_pengaduan else "Tidak"}
            """)

        # ── SHAP Waterfall ─────────────────────────────────────────────────
        st.markdown("### Penjelasan SHAP — Mengapa Model Memberikan Prediksi Ini?")
        shap_data = load_shap_data(selected_model)

        if shap_data:
            try:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_proc)
                expected = explainer.expected_value

                pred_class_idx = y_pred_enc[0]

                if isinstance(shap_vals, list):
                    sv = shap_vals[pred_class_idx][0]
                    ev = expected[pred_class_idx] if hasattr(expected, '__len__') else expected
                elif hasattr(shap_vals, 'ndim') and shap_vals.ndim == 3:
                    # 3D array: (n_samples, n_features, n_classes) — e.g. Random Forest multi-class
                    sv = shap_vals[0, :, pred_class_idx]
                    ev = expected[pred_class_idx] if hasattr(expected, '__len__') else expected
                else:
                    sv = shap_vals[0]
                    ev = expected

                feature_names_display = [
                    "Luas Tanah", "Umur Sertifikat", "Jml Peralihan",
                    "Kelengkapan Dok", "Jml Layanan", "Luas Tdk Wajar",
                    "Jenis Hak", "Kecamatan", "Jenis Layanan",
                    "Status Blokir", "Riwayat Pengaduan"
                ]

                shap_exp = shap.Explanation(
                    values=sv,
                    base_values=ev,
                    data=X_proc[0],
                    feature_names=feature_names_display
                )
                fig_shap, ax = plt.subplots(figsize=(9, 4))
                shap.plots.waterfall(shap_exp, max_display=10, show=False)
                plt.title(f"Kontribusi Fitur — Kelas: {y_pred}", fontsize=11, pad=10)
                plt.tight_layout()
                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
                buf.seek(0)
                st.image(buf, use_container_width=True)
                plt.close()

                st.info(
                    "**Cara membaca SHAP:** Batang merah berarti fitur tersebut "
                    "meningkatkan probabilitas kelas ini. Batang biru berarti fitur "
                    "tersebut menurunkan probabilitas. Semakin panjang batang, "
                    "semakin besar pengaruhnya."
                )
            except Exception as e:
                st.warning(f"SHAP tidak dapat ditampilkan: {e}")
        else:
            st.info("SHAP data tidak ditemukan. Jalankan ulang train_pipeline.py.")

        st.divider()

        # ── Mode Perbandingan Model ─────────────────────────────────────────
        st.markdown("### 🔄 Perbandingan Semua Model")
        st.markdown("Prediksi yang sama dijalankan pada seluruh model untuk perbandingan.")
        compare_rows = []
        for mname, mfile in MODEL_FILES.items():
            try:
                m_cmp = load_model(mname)
                pred_enc = m_cmp.predict(X_proc)
                pred_lbl = decode_labels(pred_enc)[0]
                prob_cmp  = m_cmp.predict_proba(X_proc)[0]
                compare_rows.append({
                    "Model": mname,
                    "Prediksi": pred_lbl,
                    "P(Rendah)": f"{prob_cmp[0]:.1%}",
                    "P(Sedang)": f"{prob_cmp[1]:.1%}",
                    "P(Tinggi)": f"{prob_cmp[2]:.1%}",
                })
            except Exception:
                pass

        cmp_df = pd.DataFrame(compare_rows)

        def hl_risk(val):
            bg = {"Rendah": "#1a6e3c", "Sedang": "#7d5200", "Tinggi": "#8b1a1a"}
            return (f"background-color: {bg.get(val, '')}; color: white; "
                    f"font-weight: 700; border-radius: 4px; padding: 2px 8px;"
                    if val in bg else "")

        try:
            styled_cmp = cmp_df.set_index("Model").style.map(hl_risk, subset=["Prediksi"])
        except AttributeError:
            styled_cmp = cmp_df.set_index("Model").style.applymap(hl_risk, subset=["Prediksi"])
        st.dataframe(styled_cmp, use_container_width=True, height=180)

        # Konsensus
        preds_all = [r["Prediksi"] for r in compare_rows]
        konsensus = max(set(preds_all), key=preds_all.count)
        pct = preds_all.count(konsensus) / len(preds_all) * 100
        st.info(f"**Konsensus Model:** {RISK_EMOJI[konsensus]} **{konsensus}** "
                f"({pct:.0f}% model sepakat)")

        st.divider()

        # ── Analisis Sensitivitas ───────────────────────────────────────────
        st.markdown("### 📊 Analisis Sensitivitas")
        st.markdown(
            "Pilih satu fitur numerik untuk melihat bagaimana probabilitas risiko berubah "
            "ketika nilai fitur tersebut divariasikan, dengan semua fitur lain tetap sama."
        )

        sens_features = {
            "Kelengkapan Dokumen (%)": ("kelengkapan_dokumen", 0, 100, 1),
            "Jumlah Peralihan Hak":    ("jumlah_peralihan",    0, 20,  1),
            "Luas Tanah (m²)":         ("luas_tanah",          10, 5000, 50),
            "Jumlah Layanan":          ("jumlah_layanan",       0, 20,  1),
            "Tahun Terbit":            ("tahun_terbit",         1960, 2024, 1),
        }
        sel_feat_label = st.selectbox("Fitur yang divariasikan:", list(sens_features.keys()))
        feat_key, feat_min, feat_max, feat_step = sens_features[sel_feat_label]

        preprocessor_sens = load_preprocessor()
        n_points = 40
        vary_vals = np.linspace(feat_min, feat_max, n_points)
        prob_rendah, prob_sedang, prob_tinggi = [], [], []

        for val in vary_vals:
            inp_mod = {**inputs, feat_key: val}
            if feat_key == "tahun_terbit":
                inp_mod["tahun_terbit"] = int(val)
            df_mod = build_input_df(inp_mod)
            X_mod  = preprocessor_sens.transform(df_mod)
            p = model.predict_proba(X_mod)[0]
            prob_rendah.append(p[0])
            prob_sedang.append(p[1])
            prob_tinggi.append(p[2])

        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(x=vary_vals, y=prob_rendah, name="Rendah",
                                      line=dict(color="#27AE60", width=2.2), fill="tozeroy",
                                      fillcolor="rgba(39,174,96,0.08)"))
        fig_sens.add_trace(go.Scatter(x=vary_vals, y=prob_sedang, name="Sedang",
                                      line=dict(color="#F39C12", width=2.2)))
        fig_sens.add_trace(go.Scatter(x=vary_vals, y=prob_tinggi, name="Tinggi",
                                      line=dict(color="#E74C3C", width=2.2)))
        # Marker nilai saat ini
        cur_val = inputs.get(feat_key, vary_vals[len(vary_vals)//2])
        fig_sens.add_vline(x=cur_val, line_dash="dash", line_color="#555",
                           annotation_text=f"Nilai saat ini: {cur_val}",
                           annotation_position="top right")
        fig_sens.update_layout(
            xaxis_title=sel_feat_label, yaxis_title="Probabilitas",
            yaxis=dict(range=[0, 1.05], tickfont=dict(color="#333"),
                       title_font=dict(color="#333")),
            xaxis=dict(tickfont=dict(color="#333"), title_font=dict(color="#333")),
            height=360, plot_bgcolor="white", paper_bgcolor="white",
            font=dict(color="#333333"),
            legend=dict(orientation="h", y=1.1, font=dict(color="#333")),
            title=dict(text=f"Sensitivitas Prediksi terhadap {sel_feat_label}",
                       font=dict(color="#333333", size=13))
        )
        st.plotly_chart(fig_sens, use_container_width=True)
        st.caption(f"Model: {selected_model}. Fitur lain dipertahankan pada nilai yang diinput.")

        st.divider()

        # ── Export Laporan HTML ─────────────────────────────────────────────
        st.markdown("### 📄 Export Laporan")
        umur_exp = datetime.now().year - tahun_terbit
        shap_table_html = ""
        try:
            explainer_exp = shap.TreeExplainer(model)
            sv_exp = explainer_exp.shap_values(X_proc)
            exp_val = explainer_exp.expected_value
            pred_idx = y_pred_enc[0]
            if isinstance(sv_exp, list):
                sv_row = sv_exp[pred_idx][0]
            elif hasattr(sv_exp, 'ndim') and sv_exp.ndim == 3:
                sv_row = sv_exp[0, :, pred_idx]
            else:
                sv_row = sv_exp[0]
            feat_labels = [
                "Luas Tanah", "Umur Sertifikat", "Jml Peralihan",
                "Kelengkapan Dok", "Jml Layanan", "Luas Tdk Wajar",
                "Jenis Hak", "Kecamatan", "Jenis Layanan",
                "Status Blokir", "Riwayat Pengaduan"
            ]
            shap_rows = sorted(zip(feat_labels, sv_row), key=lambda x: abs(x[1]), reverse=True)
            shap_table_html = "".join(
                f"<tr><td>{n}</td><td style='color:{'#E74C3C' if v>0 else '#2980B9'};font-weight:600'>"
                f"{'+' if v>0 else ''}{v:.4f}</td></tr>"
                for n, v in shap_rows[:8]
            )
        except Exception:
            pass

        risk_color_map = {"Rendah": "#27AE60", "Sedang": "#F39C12", "Tinggi": "#E74C3C"}
        html_report = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<title>Laporan Risiko Sengketa — {nib_display}</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 780px; margin: 40px auto; color: #333; }}
  .header {{ background: #1B4F8A; color: white; padding: 24px 32px; border-radius: 10px; }}
  .header h1 {{ margin:0; font-size:1.5rem; }}
  .header p  {{ margin:4px 0 0; opacity:.8; font-size:.9rem; }}
  .badge {{ display:inline-block; background:{risk_color_map[y_pred]}; color:white;
            padding:8px 24px; border-radius:20px; font-size:1.3rem; font-weight:700; }}
  .section {{ margin-top:28px; }}
  .section h2 {{ font-size:1rem; border-bottom:2px solid #1B4F8A; padding-bottom:6px; color:#1B4F8A; }}
  table {{ width:100%; border-collapse:collapse; font-size:.88rem; }}
  td, th {{ padding:8px 12px; border:1px solid #ddd; }}
  th {{ background:#f0f4f8; font-weight:600; }}
  .prob-bar {{ height:16px; border-radius:4px; display:inline-block; }}
  .footer {{ margin-top:40px; font-size:.75rem; color:#999; text-align:center; }}
</style>
</head>
<body>
<div class="header">
  <h1>🏛️ SiTanah — Laporan Klasifikasi Risiko Sengketa Tanah</h1>
  <p>ATR/BPN · Bina Nusantara University · Dicetak: {datetime.now().strftime('%d %B %Y %H:%M')}</p>
</div>

<div class="section">
  <h2>Identifikasi Bidang Tanah</h2>
  <table>
    <tr><th>NIB</th><td>{nib_display}</td><th>Permohonan Layanan</th><td><b>{layanan_dimohon}</b></td></tr>
    <tr><th>Jenis Hak</th><td>{jenis_hak}</td><th>&nbsp;</th><td>&nbsp;</td></tr>
    <tr><th>Luas Tanah</th><td>{luas_tanah:,.0f} m²</td><th>Kecamatan</th><td>{kecamatan}</td></tr>
    <tr><th>Tahun Terbit</th><td>{tahun_terbit} ({umur_exp} tahun)</td><th>Jml Peralihan</th><td>{jumlah_peralihan}x</td></tr>
    <tr><th>Status Blokir</th><td>{"Ya" if status_blokir else "Tidak"}</td>
        <th>Riwayat Pengaduan</th><td>{"Ya" if riwayat_pengaduan else "Tidak"}</td></tr>
    <tr><th>Kelengkapan Dok</th><td>{kelengkapan_dokumen}%</td>
        <th>Jml Layanan</th><td>{jumlah_layanan}</td></tr>
    <tr><th>Jenis Layanan</th><td colspan="3">{jenis_layanan}</td></tr>
  </table>
</div>

<div class="section">
  <h2>Hasil Klasifikasi Risiko</h2>
  <p>Model: <strong>{selected_model}</strong></p>
  <p>Tingkat Risiko: <span class="badge">{y_pred}</span></p>
  <table style="margin-top:12px">
    <tr><th>Kelas</th><th>Probabilitas</th></tr>
    <tr><td>Rendah</td><td>{y_prob[0]:.1%}</td></tr>
    <tr><td>Sedang</td><td>{y_prob[1]:.1%}</td></tr>
    <tr><td>Tinggi</td><td>{y_prob[2]:.1%}</td></tr>
  </table>
</div>

{"<div class='section'><h2>Kontribusi Fitur (SHAP Top-8)</h2><table><tr><th>Fitur</th><th>SHAP Value</th></tr>" + shap_table_html + "</table><p style='font-size:.8rem;color:#666'>Nilai positif (merah) meningkatkan probabilitas kelas ini; negatif (biru) menurunkan.</p></div>" if shap_table_html else ""}

<div class="section">
  <h2>Perbandingan Semua Model</h2>
  <table>
    <tr><th>Model</th><th>Prediksi</th><th>P(Rendah)</th><th>P(Sedang)</th><th>P(Tinggi)</th></tr>
    {"".join(f"<tr><td>{r['Model']}</td><td><strong>{r['Prediksi']}</strong></td><td>{r['P(Rendah)']}</td><td>{r['P(Sedang)']}</td><td>{r['P(Tinggi)']}</td></tr>" for r in compare_rows)}
  </table>
</div>

<div class="footer">
  Dokumen ini dibuat secara otomatis oleh SiTanah — Sistem Klasifikasi Risiko Sengketa Tanah.<br>
  Hanya sebagai alat bantu pengambilan keputusan. Keputusan akhir tetap pada petugas berwenang.
</div>
</body></html>"""

        html_bytes = html_report.encode("utf-8")
        fname = f"laporan_{nib_display.replace(' ','_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        st.download_button(
            "⬇️ Download Laporan (HTML — buka di browser, lalu Print → Save as PDF)",
            data=html_bytes,
            file_name=fname,
            mime="text/html",
            use_container_width=True
        )

        st.divider()

        # ── Riwayat Prediksi ───────────────────────────────────────────────
        HISTORY_DIR  = Path("history")
        HISTORY_FILE = HISTORY_DIR / "predictions.csv"
        HISTORY_DIR.mkdir(exist_ok=True)

        history_row = pd.DataFrame([{
            "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "nib":              nib_display,
            "permohonan":       layanan_dimohon,
            "model":            selected_model,
            "prediksi":         y_pred,
            "prob_rendah":      f"{y_prob[0]:.4f}",
            "prob_sedang":      f"{y_prob[1]:.4f}",
            "prob_tinggi":      f"{y_prob[2]:.4f}",
            "jenis_hak":        jenis_hak,
            "luas_tanah":       luas_tanah,
            "kecamatan":        kecamatan,
            "kelengkapan_dok":  kelengkapan_dokumen,
            "status_blokir":    "Ya" if status_blokir else "Tidak",
            "riwayat_pengaduan": "Ya" if riwayat_pengaduan else "Tidak",
        }])
        if HISTORY_FILE.exists():
            history_row.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
        else:
            history_row.to_csv(HISTORY_FILE, index=False)

        with st.expander("📋 Riwayat Prediksi Terakhir"):
            if HISTORY_FILE.exists():
                try:
                    hist_df = pd.read_csv(HISTORY_FILE, on_bad_lines="skip")
                except Exception:
                    hist_df = pd.DataFrame()
                hist_df = hist_df.tail(20).iloc[::-1].reset_index(drop=True)

                def hl_risk_hist(val):
                    bg = {"Rendah": "#1a6e3c", "Sedang": "#7d5200", "Tinggi": "#8b1a1a"}
                    return (f"background-color: {bg.get(val, '')}; color: white; font-weight: 700;"
                            if val in bg else "")

                try:
                    styled_hist = hist_df.style.map(hl_risk_hist, subset=["prediksi"])
                except AttributeError:
                    styled_hist = hist_df.style.applymap(hl_risk_hist, subset=["prediksi"])
                st.dataframe(
                    styled_hist,
                    use_container_width=True, height=280
                )
                csv_hist = hist_df.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download Riwayat CSV", csv_hist,
                                   "riwayat_prediksi.csv", "text/csv")
            else:
                st.info("Belum ada riwayat prediksi.")

    except Exception as e:
        st.error(f"Error saat prediksi: {e}")
        st.exception(e)
