import numpy as np
import pandas as pd


def detect_luas_outlier(series: pd.Series) -> pd.Series:
    """IQR-based detection for abnormal luas tanah."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 3.0 * iqr
    upper = q3 + 3.0 * iqr
    return ((series < lower) | (series > upper)).astype(int)


def compute_risk_score(df: pd.DataFrame) -> pd.Series:
    """
    Scoring system untuk menentukan tingkat risiko sengketa tanah.

    Indikator & Bobot (maks = 17):
    - Status Blokir          : +4
    - Riwayat Pengaduan      : +3
    - Jumlah Peralihan >5    : +3  | 3-5: +2  | 1-2: +1
    - Kelengkapan Dok <50%   : +3  | 50-74%: +2  | 75-89%: +1
    - Luas Tidak Wajar (IQR) : +2
    - Umur Sertifikat >40 th : +1
    - Jenis Hak HGU          : +1

    Kategori:
    - 0 – 3   → Risiko Rendah
    - 4 – 7   → Risiko Sedang
    - ≥ 8     → Risiko Tinggi
    """
    score = pd.Series(np.zeros(len(df), dtype=int), index=df.index)

    score += (df["status_blokir"] == 1).astype(int) * 4
    score += (df["riwayat_pengaduan"] == 1).astype(int) * 3

    score += np.where(df["jumlah_peralihan"] > 5, 3,
             np.where(df["jumlah_peralihan"] > 2, 2,
             np.where(df["jumlah_peralihan"] > 0, 1, 0)))

    score += np.where(df["kelengkapan_dokumen"] < 50, 3,
             np.where(df["kelengkapan_dokumen"] < 75, 2,
             np.where(df["kelengkapan_dokumen"] < 90, 1, 0)))

    score += detect_luas_outlier(df["luas_tanah"]) * 2
    score += (df["umur_sertifikat"] > 40).astype(int) * 1
    score += (df["jenis_hak"] == "HGU").astype(int) * 1

    return score


def assign_label(score: pd.Series) -> pd.Series:
    return pd.cut(
        score,
        bins=[-1, 3, 7, 100],
        labels=["Rendah", "Sedang", "Tinggi"]
    ).astype(str)


def add_label_noise(labels: pd.Series, noise_rate: float = 0.04,
                    random_state: int = 42) -> pd.Series:
    """
    Tambahkan sedikit label noise agar perbandingan antar model lebih bermakna
    dan tidak trivially mempelajari scoring function.
    """
    rng = np.random.default_rng(random_state)
    classes = ["Rendah", "Sedang", "Tinggi"]
    noisy = labels.copy()
    n_noisy = int(len(labels) * noise_rate)
    noise_idx = rng.choice(len(labels), size=n_noisy, replace=False)
    for idx in noise_idx:
        current = noisy.iloc[idx]
        alternatives = [c for c in classes if c != current]
        noisy.iloc[idx] = rng.choice(alternatives)
    return noisy


def apply_labeling(df: pd.DataFrame, noise_rate: float = 0.04,
                   random_state: int = 42) -> pd.DataFrame:
    df = df.copy()
    df["luas_tidak_wajar"] = detect_luas_outlier(df["luas_tanah"])
    df["risk_score"] = compute_risk_score(df)
    clean_label = assign_label(df["risk_score"])
    df["risk_label"] = add_label_noise(clean_label, noise_rate, random_state)
    return df


if __name__ == "__main__":
    from data_generator import generate_data
    df = generate_data(2000)
    df = apply_labeling(df)
    print(df["risk_label"].value_counts())
    print(df[["risk_score", "risk_label"]].head(10))
