import numpy as np
import pandas as pd
from datetime import datetime

KECAMATAN_LIST = [
    "Cilandak", "Pasar Minggu", "Jagakarsa", "Pesanggrahan", "Kebayoran Lama",
    "Kebayoran Baru", "Mampang Prapatan", "Pancoran", "Tebet", "Setiabudi"
]

JENIS_HAK_LIST = ["HM", "HGB", "HGU", "HP", "HPL"]
JENIS_LAYANAN_LIST = [
    "Balik Nama", "Pemecahan", "Pengecekan Sertifikat",
    "Peralihan Hak", "Hak Tanggungan", "PTSL", "Roya", "Penggabungan"
]

def generate_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    jenis_hak = rng.choice(
        JENIS_HAK_LIST,
        size=n_samples,
        p=[0.55, 0.25, 0.05, 0.10, 0.05]
    )

    luas_tanah = np.where(
        jenis_hak == "HGU",
        rng.uniform(5000, 100000, n_samples),
        np.where(
            jenis_hak == "HGB",
            rng.uniform(100, 5000, n_samples),
            rng.uniform(50, 3000, n_samples)
        )
    ).round(2)

    kecamatan = rng.choice(KECAMATAN_LIST, size=n_samples)

    tahun_min, tahun_max = 1960, 2022
    tahun_terbit = rng.integers(tahun_min, tahun_max + 1, size=n_samples)
    umur_sertifikat = datetime.now().year - tahun_terbit

    # Older sertifikats tend to have more peralihan
    base_peralihan = rng.integers(0, 6, size=n_samples)
    peralihan_boost = (umur_sertifikat > 30).astype(int) * rng.integers(0, 3, size=n_samples)
    jumlah_peralihan = np.clip(base_peralihan + peralihan_boost, 0, 12)

    # Status blokir: 8% base, higher for HGU
    blokir_prob = np.where(jenis_hak == "HGU", 0.20, 0.07)
    status_blokir = rng.binomial(1, blokir_prob).astype(int)

    # Kelengkapan dokumen: mostly high, lower for older and more peralihan
    base_doc = rng.uniform(60, 100, n_samples)
    doc_penalty = (umur_sertifikat > 30) * rng.uniform(0, 20, n_samples)
    doc_penalty += (jumlah_peralihan > 3) * rng.uniform(0, 15, n_samples)
    kelengkapan_dokumen = np.clip(base_doc - doc_penalty, 0, 100).round(1)

    # Riwayat pengaduan: correlated with status_blokir and peralihan
    pengaduan_prob = (
        0.05
        + status_blokir * 0.45
        + (jumlah_peralihan > 4).astype(float) * 0.15
        + (kelengkapan_dokumen < 60).astype(float) * 0.10
    )
    pengaduan_prob = np.clip(pengaduan_prob, 0, 0.95)
    riwayat_pengaduan = rng.binomial(1, pengaduan_prob).astype(int)

    jenis_layanan = rng.choice(JENIS_LAYANAN_LIST, size=n_samples)

    jumlah_layanan = rng.integers(0, 8, size=n_samples)

    # NIB sintetis
    nib = [f"1371{str(i).zfill(6)}{rng.integers(100,999)}" for i in range(n_samples)]

    df = pd.DataFrame({
        "nib": nib,
        "jenis_hak": jenis_hak,
        "luas_tanah": luas_tanah,
        "kecamatan": kecamatan,
        "tahun_terbit": tahun_terbit,
        "umur_sertifikat": umur_sertifikat,
        "jumlah_peralihan": jumlah_peralihan,
        "status_blokir": status_blokir,
        "kelengkapan_dokumen": kelengkapan_dokumen,
        "riwayat_pengaduan": riwayat_pengaduan,
        "jenis_layanan_terakhir": jenis_layanan,
        "jumlah_layanan": jumlah_layanan,
    })

    return df


if __name__ == "__main__":
    df = generate_data(2000)
    print(df.head())
    print(df.describe())
    print(df.dtypes)
