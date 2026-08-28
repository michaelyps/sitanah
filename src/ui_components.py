import streamlit as st

GLOBAL_CSS = """
<style>
    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1B4F8A 0%, #154070 100%) !important;
    }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    [data-testid="stSidebarNavItems"] { display: none !important; }
    [data-testid="stSidebarNav"]      { display: none !important; }

    /* Nav link hover */
    [data-testid="stSidebar"] [data-testid="stPageLink"] > div {
        border-radius: 8px !important;
        padding: 0.35rem 0.6rem !important;
        transition: background 0.15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stPageLink"]:hover > div {
        background: rgba(255,255,255,0.12) !important;
    }

    /* ── Main header ── */
    .main-header {
        background: linear-gradient(135deg, #1B4F8A 0%, #2980B9 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 4px 20px rgba(27, 79, 138, 0.28);
    }

    /* ── KPI cards ── */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        text-align: center;
        border-left: 5px solid #1B4F8A;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #1B4F8A;
        line-height: 1.1;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #888;
        margin-top: 0.25rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #aaa;
        margin-top: 3px;
    }
    /* Warna per risiko */
    .mc-rendah { border-left-color: #27AE60 !important; }
    .mc-rendah .metric-value { color: #27AE60 !important; }
    .mc-sedang { border-left-color: #F39C12 !important; }
    .mc-sedang .metric-value { color: #F39C12 !important; }
    .mc-tinggi { border-left-color: #E74C3C !important; }
    .mc-tinggi .metric-value { color: #E74C3C !important; }
    .mc-model  { border-left-color: #8E44AD !important; }
    .mc-model  .metric-value { color: #8E44AD !important; font-size: 1.05rem !important; }

    /* ── Misc ── */
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
"""

_SIDEBAR_LOGO = """
<div style="padding:0.5rem 0 0.5rem">
    <div style="display:flex;align-items:center;gap:0.8rem">
        <div style="
            background:rgba(255,255,255,0.15);
            border:1.5px solid rgba(255,255,255,0.22);
            border-radius:12px;
            padding:10px 13px;
            font-size:1.8rem;
            line-height:1;
            flex-shrink:0;
        ">🏛️</div>
        <div>
            <div style="font-size:1.35rem;font-weight:800;letter-spacing:-0.5px;line-height:1.1">
                SiTanah
            </div>
            <div style="font-size:0.68rem;color:rgba(255,255,255,0.62);font-weight:500;
                        line-height:1.45;margin-top:3px">
                Sistem Klasifikasi Risiko<br>Sengketa Tanah
            </div>
        </div>
    </div>
    <div style="height:1px;background:rgba(255,255,255,0.15);margin:0.9rem 0 0.3rem"></div>
</div>
"""

_SIDEBAR_NAV_HEADER = """
<div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;
            letter-spacing:1px;color:rgba(255,255,255,0.5);
            margin:0.6rem 0 0.2rem">Navigasi</div>
"""

_SIDEBAR_ALGO = """
<div style="margin-top:0.8rem">
    <div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;
                letter-spacing:1px;color:rgba(255,255,255,0.5);margin-bottom:0.4rem">
        Algoritma
    </div>
    <div style="font-size:0.82rem;line-height:2.1;color:rgba(255,255,255,0.82)">
        🌳 Decision Tree<br>
        🌲 Random Forest<br>
        ⚡ XGBoost<br>
        💡 LightGBM
    </div>
</div>
"""

_SIDEBAR_FOOTER = """
<div style="margin-top:1.5rem">
    <div style="height:1px;background:rgba(255,255,255,0.15);margin-bottom:0.75rem"></div>
    <div style="font-size:0.67rem;color:rgba(255,255,255,0.4);text-align:center;line-height:1.7">
        🏢 ATR/BPN<br>
        Bina Nusantara University · 2026
    </div>
</div>
"""


def render_sidebar():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(_SIDEBAR_LOGO, unsafe_allow_html=True)
        st.markdown(_SIDEBAR_NAV_HEADER, unsafe_allow_html=True)
        st.page_link("app.py",                          label="Dashboard",       icon="📊")
        st.page_link("pages/1_Prediksi_Tunggal.py",     label="Prediksi Tunggal", icon="🔍")
        st.page_link("pages/2_Prediksi_Massal.py",      label="Prediksi Massal",  icon="📂")
        st.page_link("pages/3_Analisis_Model.py",       label="Analisis Model",   icon="📈")
        st.page_link("pages/4_Panduan.py",              label="Panduan",          icon="📖")
        st.markdown(_SIDEBAR_ALGO,   unsafe_allow_html=True)
        st.markdown(_SIDEBAR_FOOTER, unsafe_allow_html=True)
