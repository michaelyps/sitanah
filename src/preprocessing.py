import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib


NUMERIC_FEATURES = [
    "luas_tanah", "umur_sertifikat", "jumlah_peralihan",
    "kelengkapan_dokumen", "jumlah_layanan", "luas_tidak_wajar"
]

CATEGORICAL_FEATURES = [
    "jenis_hak", "kecamatan", "jenis_layanan_terakhir"
]

BINARY_FEATURES = ["status_blokir", "riwayat_pengaduan"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

TARGET_COL = "risk_label"
LABEL_ORDER = ["Rendah", "Sedang", "Tinggi"]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([("scaler", StandardScaler())])
    categorical_pipe = Pipeline([
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop"
    )


def encode_labels(y: pd.Series) -> np.ndarray:
    le = LabelEncoder()
    le.classes_ = np.array(LABEL_ORDER)
    return le.transform(y)


def decode_labels(y_enc: np.ndarray) -> np.ndarray:
    return np.array(LABEL_ORDER)[y_enc]


def prepare_data(df: pd.DataFrame, test_size: float = 0.2,
                 random_state: int = 42, apply_smote: bool = True):
    X = df[ALL_FEATURES].copy()
    y = encode_labels(df[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    if apply_smote:
        smote = SMOTE(random_state=random_state, k_neighbors=5)
        X_train_proc, y_train = smote.fit_resample(X_train_proc, y_train)

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor, X_test


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    names = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + BINARY_FEATURES
    )
    return names


def save_preprocessor(preprocessor: ColumnTransformer, path: str) -> None:
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str) -> ColumnTransformer:
    return joblib.load(path)
