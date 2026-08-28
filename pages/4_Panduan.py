import sys
import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from ui_components import render_sidebar

st.set_page_config(page_title="Panduan — SiTanah", page_icon="📖", layout="wide")
render_sidebar()

st.markdown("## 📖 Panduan Penggunaan SiTanah")
st.divider()

# ── Tentang Sistem ──────────────────────────────────────────────────────────
with st.expander("🏛️ Tentang SiTanah", expanded=True):
    st.markdown("""
    **SiTanah** (Sistem Klasifikasi Risiko Sengketa Tanah) adalah aplikasi berbasis
    *machine learning* yang dikembangkan untuk mendukung petugas **ATR/BPN** dalam
    mendeteksi potensi risiko sengketa pada bidang tanah yang sudah terdaftar.

    Sistem ini membandingkan empat algoritma klasifikasi:

    | Algoritma | Tipe | Keterangan |
    |---|---|---|
    | 🌳 Decision Tree | Baseline | Mudah diinterpretasi, sebagai pembanding |
    | 🌲 Random Forest | Ensemble Bagging | Robust terhadap noise data |
    | ⚡ XGBoost | Gradient Boosting | Performa tinggi pada data tabular |
    | 💡 LightGBM | Leaf-wise Boosting | Efisien dan akurat |

    **Teknologi utama:**
    - **SMOTE** — mengatasi ketidakseimbangan kelas (class imbalance)
    - **Optuna** — hyperparameter tuning otomatis (40 trial per model)
    - **Stratified K-Fold CV** — evaluasi yang adil (5-fold)
    - **SHAP** — explainability: mengapa model memberikan prediksi tertentu

    > ⚠️ Sistem ini merupakan alat bantu pengambilan keputusan, bukan pengganti
    > keputusan petugas berwenang. Hasil prediksi harus dikonfirmasi dengan
    > verifikasi lapangan dan penelusuran dokumen.
    """)

# ── Fitur Risiko ────────────────────────────────────────────────────────────
with st.expander("📋 Fitur yang Digunakan dalam Prediksi"):
    st.markdown("""
    Model menggunakan **11 fitur administratif** dari data pertanahan ATR/BPN:

    | Fitur | Tipe | Penjelasan |
    |---|---|---|
    | Luas Tanah (m²) | Numerik | Luas bidang tanah dalam meter persegi |
    | Umur Sertifikat | Numerik | Tahun sekarang dikurangi tahun terbit sertifikat |
    | Jumlah Peralihan Hak | Numerik | Berapa kali kepemilikan berpindah tangan |
    | Kelengkapan Dokumen (%) | Numerik | Persentase kelengkapan dokumen administrasi |
    | Jumlah Layanan Tercatat | Numerik | Total permohonan layanan yang pernah diajukan |
    | Luas Tidak Wajar | Biner | Apakah luas tanah terdeteksi sebagai outlier |
    | Jenis Hak | Kategorik | HM / HGB / HGU / HP / HPL |
    | Kecamatan | Kategorik | Lokasi administratif bidang tanah |
    | Jenis Layanan Terakhir | Kategorik | Permohonan layanan terakhir yang diajukan |
    | Status Blokir | Biner | Apakah sertifikat sedang diblokir (0/1) |
    | Riwayat Pengaduan | Biner | Apakah pernah ada pengaduan tercatat (0/1) |

    **Fitur yang tidak digunakan (keterbatasan):**
    - Koordinat geografis / data spasial (membutuhkan analisis GIS terpisah)
    - Data pengadilan aktif
    - Status pajak PBB
    """)

# ── Label Risiko ────────────────────────────────────────────────────────────
with st.expander("🚦 Kategori Risiko Sengketa"):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style="background:#d5f5e3;border-radius:10px;padding:1rem;text-align:center;color:#2C3E50">
            <div style="font-size:2rem">🟢</div>
            <div style="font-weight:800;font-size:1.1rem;color:#196F3D">Risiko RENDAH</div>
            <div style="font-size:.85rem;margin-top:.5rem">
                Bidang tanah dengan indikator administratif yang baik.
                Sertifikat lengkap, tidak ada blokir, sedikit peralihan.
                Dapat diproses langsung.
            </div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background:#fef9e7;border-radius:10px;padding:1rem;text-align:center;color:#2C3E50">
            <div style="font-size:2rem">🟡</div>
            <div style="font-weight:800;font-size:1.1rem;color:#935116">Risiko SEDANG</div>
            <div style="font-size:.85rem;margin-top:.5rem">
                Terdapat beberapa indikator risiko namun belum kritis.
                Disarankan verifikasi dokumen lebih lanjut sebelum
                permohonan diproses.
            </div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="background:#fce4e4;border-radius:10px;padding:1rem;text-align:center;color:#2C3E50">
            <div style="font-size:2rem">🔴</div>
            <div style="font-weight:800;font-size:1.1rem;color:#A93226">Risiko TINGGI</div>
            <div style="font-size:.85rem;margin-top:.5rem">
                Indikator risiko sengketa tinggi: blokir aktif, riwayat
                pengaduan, banyak peralihan. Perlu investigasi dan
                verifikasi menyeluruh sebelum layanan diproses.
            </div>
        </div>""", unsafe_allow_html=True)

# ── Cara Pakai — Prediksi Tunggal ───────────────────────────────────────────
with st.expander("🔍 Cara Menggunakan Prediksi Tunggal"):
    st.markdown("""
    Halaman **Prediksi Tunggal** digunakan untuk menganalisis satu bidang tanah
    saat ada permohonan layanan masuk.

    **Langkah-langkah:**
    1. **Isi NIB** (opsional) — Nomor Identifikasi Bidang, 18 digit, hanya untuk identifikasi
    2. **Isi Data Sertifikat** — jenis hak, tahun terbit, luas tanah, kecamatan
    3. **Isi Riwayat & Status** — jumlah peralihan, status blokir, riwayat pengaduan
    4. **Isi Dokumen & Layanan** — kelengkapan dokumen, jenis layanan terakhir, jumlah layanan
    5. **Pilih Model** — disarankan Random Forest atau LightGBM
    6. **Klik "Prediksi Sekarang"**

    **Fitur yang tersedia setelah prediksi:**
    - 🎯 **Hasil prediksi** dengan badge risiko dan probabilitas per kelas
    - 🔎 **Penjelasan SHAP** — waterfall chart fitur mana yang paling berpengaruh
    - 🔄 **Perbandingan semua model** — lihat apakah semua model sepakat
    - 📊 **Analisis sensitivitas** — bagaimana probabilitas berubah jika satu fitur diubah
    - 📄 **Export laporan HTML** — dapat dicetak sebagai PDF dari browser
    - 📋 **Riwayat prediksi** — log semua prediksi yang pernah dilakukan
    """)

# ── Cara Pakai — Prediksi Massal ───────────────────────────────────────────
with st.expander("📂 Cara Menggunakan Prediksi Massal"):
    st.markdown("""
    Halaman **Prediksi Massal** digunakan untuk menganalisis banyak bidang tanah sekaligus,
    misalnya untuk audit seluruh bidang di satu kecamatan.

    **Langkah-langkah:**
    1. **Download template CSV** — klik tombol "⬇️ Download Template"
    2. **Isi template** di Excel atau spreadsheet — satu baris per bidang tanah
    3. **Upload file CSV** yang sudah diisi
    4. **Pilih model** yang akan digunakan untuk prediksi
    5. Sistem akan menampilkan hasil prediksi lengkap dengan visualisasi

    **Kolom yang diperlukan dalam CSV:**

    | Kolom | Contoh Nilai |
    |---|---|
    | nib | 137100000001 |
    | jenis_hak | HM / HGB / HGU / HP / HPL |
    | luas_tanah | 250.0 |
    | kecamatan | Tebet |
    | tahun_terbit | 2005 |
    | jumlah_peralihan | 2 |
    | status_blokir | 0 (tidak) / 1 (ya) |
    | kelengkapan_dokumen | 90.0 (persen) |
    | riwayat_pengaduan | 0 (tidak) / 1 (ya) |
    | jenis_layanan_terakhir | Balik Nama |
    | jumlah_layanan | 3 |

    **Output yang tersedia:**
    - Tabel hasil dengan warna risiko
    - Grafik distribusi per kecamatan
    - Daftar khusus bidang Risiko Tinggi
    - Export CSV lengkap atau hanya Risiko Tinggi
    """)

# ── Analisis Model ──────────────────────────────────────────────────────────
with st.expander("📈 Memahami Halaman Analisis Model"):
    st.markdown("""
    Halaman **Analisis Model** menyediakan evaluasi mendalam terhadap semua model.

    | Tab | Isi |
    |---|---|
    | 📊 Perbandingan Model | Radar chart + tabel metrik semua model |
    | 🔬 Detail per Model | Confusion matrix, ROC-AUC, classification report, SHAP per model |
    | 📐 Uji Statistik | **McNemar's test** (signifikansi perbedaan model) + **Calibration curves** |
    | 📉 Learning Curves | Kurva belajar model — deteksi overfitting/underfitting |
    | 🔍 SHAP Perbandingan | Perbandingan feature importance SHAP antar semua model |

    **Memahami metrik evaluasi:**

    | Metrik | Arti |
    |---|---|
    | Accuracy | Persentase prediksi yang benar secara keseluruhan |
    | Precision (Macro) | Dari semua yang diprediksi satu kelas, berapa persen benar |
    | Recall (Macro) | Dari semua data satu kelas, berapa persen berhasil terdeteksi |
    | F1-Score (Macro) | Rata-rata harmonis Precision dan Recall — metrik utama |
    | ROC-AUC | Kemampuan model membedakan antar kelas (1.0 = sempurna) |
    | CV F1-Macro | F1 dari Stratified K-Fold CV 5-fold — estimasi performa real |

    **McNemar's Test:** p < 0.05 artinya dua model berbeda secara statistik signifikan.
    Ini penting untuk klaim "Model A lebih baik dari Model B" dalam skripsi.

    **Calibration Curves:** Semakin dekat dengan garis diagonal, semakin andal probabilitas
    yang dihasilkan model.
    """)

# ── FAQ ─────────────────────────────────────────────────────────────────────
with st.expander("❓ FAQ — Pertanyaan Umum"):
    st.markdown("""
    **Q: Apakah data yang saya input tersimpan di server?**
    A: Tidak. Semua data diproses secara lokal di komputer Anda dan tidak dikirim ke mana pun.

    **Q: Apakah prediksi ini bisa langsung dijadikan keputusan resmi?**
    A: Tidak. SiTanah adalah alat bantu analisis. Keputusan resmi tetap harus melalui
    proses verifikasi dokumen dan prosedur ATR/BPN yang berlaku.

    **Q: Bagaimana jika semua model memberikan prediksi yang berbeda?**
    A: Perhatikan model dengan akurasi tertinggi (lihat di Analisis Model). Ketidaksepakatan
    antar model bisa menjadi sinyal bahwa bidang tanah tersebut perlu verifikasi lebih teliti.

    **Q: Mengapa ada bidang tanah baru tapi tidak perlu diprediksi?**
    A: Bidang tanah yang baru didaftarkan (pendaftaran pertama / PTSL) belum memiliki
    riwayat administrasi, sehingga risikonya secara alami rendah. SiTanah dirancang untuk
    bidang yang sudah terdaftar dan memiliki riwayat layanan.

    **Q: Bagaimana cara menghasilkan learning curves?**
    A: Jalankan ulang `python train_pipeline.py`. Learning curves akan otomatis dihitung
    setelah training selesai (menambah ±3-5 menit waktu training).

    **Q: Apakah bisa menambah data sendiri?**
    A: Saat ini data bersifat sintetis. Untuk integrasi data nyata ATR/BPN, diperlukan
    koneksi ke database internal BPN yang merupakan arah pengembangan selanjutnya.
    """)

# ── Menjalankan Ulang ───────────────────────────────────────────────────────
with st.expander("⚙️ Cara Menjalankan Ulang Training"):
    st.markdown("Jika ingin melatih ulang model dari awal:")
    st.code("""cd /Users/evansurbakti/skripsi-sengketa-tanah

# Aktifkan virtual environment
source venv311/bin/activate

# Jalankan training pipeline
python train_pipeline.py

# Setelah selesai, jalankan aplikasi
streamlit run app.py""", language="bash")
    st.warning("Training membutuhkan waktu **±10-15 menit** (termasuk learning curves). "
               "Pastikan tidak ada proses Streamlit lain yang berjalan saat training.")

st.divider()
st.caption("SiTanah — Sistem Klasifikasi Risiko Sengketa Tanah | ATR/BPN | Bina Nusantara University | 2026")
