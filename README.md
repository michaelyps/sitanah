# SiTanah — Sistem Klasifikasi Potensi Risiko Sengketa Tanah

Kode sumber pendamping skripsi:

> **Comparison of Random Forest and XGBoost Algorithms for Classifying Land Dispute
> Potential into Low, Medium, and High Risk Based on Land Administration Data**

| | |
|---|---|
| Penulis | Michael Yosavani Putra (2802601681) |
| | Muhammad Khairul Muaz (2802609204) |
| Program Studi | Computer Science, Universitas Bina Nusantara |
| Pembimbing | Dennise Adrianto, S.Kom., M.T.I |
| Tahun | 2026 |

---

## Ringkasan

SiTanah mengklasifikasikan potensi risiko sengketa sebuah bidang tanah ke dalam tiga
kategori — **Rendah**, **Sedang**, dan **Tinggi** — berdasarkan 11 fitur administrasi
pertanahan. Sistem membandingkan empat algoritma berbasis pohon, lalu menyajikan
hasilnya sebagai aplikasi web *decision support system* bagi petugas ATR/BPN.

Penelitian membandingkan **Random Forest** dan **XGBoost** sebagai algoritma utama,
dengan **Decision Tree** sebagai baseline dan **LightGBM** sebagai pembanding tambahan.
Ketidakseimbangan kelas ditangani dengan SMOTE, hyperparameter dioptimasi dengan Optuna
(40 trial), dan perbedaan antar model diuji secara statistik dengan uji McNemar.

## Hasil

Diukur pada 400 bidang tanah uji yang terpisah sejak awal dari data latih.

| Model | Akurasi | F1-macro | ROC-AUC |
|---|---|---|---|
| Decision Tree | 0,8950 | 0,8712 | 0,9051 |
| **Random Forest** | **0,9225** | **0,8971** | **0,9518** |
| XGBoost | 0,9125 | 0,8825 | 0,9518 |
| LightGBM | 0,9075 | 0,8728 | 0,9489 |

Uji McNemar menunjukkan Random Forest berbeda signifikan dari Decision Tree
(p = 0,0153), namun tidak berbeda signifikan dari XGBoost (p = 0,3865).

Analisis SHAP mengidentifikasi **riwayat pengaduan**, **jumlah peralihan hak**, dan
**kelengkapan dokumen** sebagai tiga fitur paling berpengaruh.

## Catatan tentang data

Dataset yang digunakan bersifat **sintetis** (2.000 rekaman), dibangkitkan dengan
`src/data_generator.py` menggunakan distribusi dan korelasi antarfitur yang disusun
berdasarkan pengetahuan domain pertanahan. Data pertanahan nyata tidak digunakan
karena memuat informasi pribadi pemilik tanah yang dilindungi regulasi perlindungan
data, serta keterbatasan akses terhadap rekam jejak sengketa historis.

Data kuesioner pada `data/kuesioner/` bersifat anonim — hanya memuat unit kerja,
masa kerja, dan skor Likert, tanpa identitas responden.

Seluruh komponen acak memakai `random_state = 42` untuk reproducibility.

## Cara menjalankan

```bash
# 1. Masuk ke direktori proyek
cd skripsi-sengketa-tanah

# 2. Buat dan aktifkan virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Pasang dependencies
pip install -r requirements.txt

# 4. Jalankan pipeline training (±10–15 menit)
python train_pipeline.py

# 5. Jalankan aplikasi web
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

Langkah 4 dapat dilewati jika folder `models/` sudah berisi model terlatih.

## Struktur proyek

```
skripsi-sengketa-tanah/
├── app.py                        # Dashboard utama Streamlit
├── train_pipeline.py             # Pipeline training semua model
├── eksperimen_default_vs_optuna.py
├── pages/
│   ├── 1_Prediksi_Tunggal.py     # Prediksi satu bidang + SHAP
│   ├── 2_Prediksi_Massal.py      # Prediksi batch dari CSV
│   ├── 3_Analisis_Model.py       # ROC, kalibrasi, McNemar
│   └── 4_Panduan.py
├── src/
│   ├── data_generator.py         # Generator data sintetis
│   ├── labeling.py               # Aturan skor & pelabelan risiko
│   ├── preprocessing.py          # Split, scaling, encoding, SMOTE
│   ├── train.py                  # Training + Optuna tuning
│   ├── evaluate.py               # Evaluasi komprehensif + SHAP
│   └── ui_components.py          # Komponen UI reusable
├── models/                       # Model terlatih & preprocessor
├── data/
│   ├── raw/                      # Dataset 2.000 rekaman
│   └── kuesioner/                # Data kuesioner (anonim)
└── gambar/                       # Gambar hasil evaluasi
```

## Lisensi

MIT — lihat [LICENSE](LICENSE).
