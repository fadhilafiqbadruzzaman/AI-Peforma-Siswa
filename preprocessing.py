"""Prapemrosesan data performa siswa, sama persis dengan yang dipakai di notebook.

Dipakai bersama oleh train.py, app.py, dan eksperimen_ai.ipynb supaya data yang
diprediksi diproses dengan cara yang sama seperti data training dan terhindar dari
data leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

NAMA_FILE_DATASET = "Student_performance_data _.csv"

FITUR_SKENARIO_1 = [
    "Age",
    "Gender",
    "Ethnicity",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
]

FITUR_SKENARIO_2 = [
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
]

KOLOM_TARGET = "GradeClass"

LABEL_KELAS = {
    0: "A (Sangat Baik)",
    1: "B (Baik)",
    2: "C (Cukup)",
    3: "D (Kurang)",
    4: "F (Berisiko Tinggi / Gagal)",
}

LABEL_KELAS_SINGKAT = ["A (0)", "B (1)", "C (2)", "D (3)", "F (4)"]

OPSI_GENDER = {0: "Laki-laki (0)", 1: "Perempuan (1)"}
OPSI_ETHNICITY = {
    0: "Caucasian / Kelompok 0",
    1: "African American / Kelompok 1",
    2: "Asian / Kelompok 2",
    3: "Other / Kelompok 3",
}
OPSI_PENDIDIKAN_ORTU = {
    0: "0 - Tidak Sekolah / Dasar",
    1: "1 - SMA / Sederajat",
    2: "2 - Diploma / Sebagian Kuliah",
    3: "3 - Sarjana (S1)",
    4: "4 - Pascasarjana (S2/S3)",
}
OPSI_DUKUNGAN_ORTU = {
    0: "0 - Tidak Ada",
    1: "1 - Rendah",
    2: "2 - Sedang",
    3: "3 - Tinggi",
    4: "4 - Sangat Tinggi",
}
OPSI_BINER = {0: "Tidak (0)", 1: "Ya (1)"}


def muat_dataset(path_csv=None):
    """Membaca dataset CSV dan menyiapkan fitur serta target tanpa leakage."""
    if path_csv is None:
        path_csv = Path(__file__).parent / NAMA_FILE_DATASET
    df = pd.read_csv(path_csv)
    y = df[KOLOM_TARGET].astype(int)
    X_s1 = df[FITUR_SKENARIO_1].copy()
    X_s2 = df[FITUR_SKENARIO_2].copy()
    return df, X_s1, X_s2, y


def siapkan_input_siswa(data_dict, fitur=None):
    """Membentuk DataFrame input satu/banyak siswa sesuai urutan kolom fitur."""
    kolom = fitur if fitur is not None else FITUR_SKENARIO_1
    if isinstance(data_dict, pd.DataFrame):
        return data_dict[kolom].copy()
    return pd.DataFrame([{k: data_dict[k] for k in kolom}])


def buat_preprocessor_s1(untuk_scaling=True):
    """Membangun ColumnTransformer untuk 12 fitur (Skenario 1)."""
    transformers = [
        (
            "ohe",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            ["Ethnicity"],
        )
    ]
    if untuk_scaling:
        transformers.append(
            (
                "scaler",
                StandardScaler(),
                ["Age", "StudyTimeWeekly", "Absences", "ParentalEducation", "ParentalSupport"],
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="passthrough")


def buat_preprocessor_s2(untuk_scaling=True):
    """Membangun ColumnTransformer untuk 4 fitur perilaku belajar (Skenario 2 / EWS)."""
    transformers = []
    if untuk_scaling:
        transformers.append(
            (
                "scaler",
                StandardScaler(),
                ["StudyTimeWeekly", "Absences", "ParentalSupport"],
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="passthrough")


def random_oversample(X, y, random_state=42):
    """Melakukan Random Oversampling pada array fitur yang sudah di-transform."""
    rng = np.random.RandomState(random_state)
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    max_count = counts.max()
    X_parts, y_parts = [], []
    for cls in classes:
        idx = np.where(y_arr == cls)[0]
        chosen = rng.choice(idx, size=max_count, replace=True) if len(idx) < max_count else idx
        X_parts.append(X[chosen])
        y_parts.append(y_arr[chosen])
    X_res = np.vstack(X_parts)
    y_res = np.concatenate(y_parts)
    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]


def smote_oversample(X, y, k_neighbors=5, random_state=42):
    """Melakukan SMOTE sederhana berbasis NearestNeighbors pada training fold."""
    rng = np.random.RandomState(random_state)
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    max_count = counts.max()
    X_parts, y_parts = [X], [y_arr]
    for cls in classes:
        idx = np.where(y_arr == cls)[0]
        n_needed = max_count - len(idx)
        if n_needed <= 0:
            continue
        X_cls = X[idx]
        k = min(k_neighbors, len(X_cls) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X_cls)
        neighbors = nn.kneighbors(X_cls, return_distance=False)[:, 1:]
        synth = []
        for _ in range(n_needed):
            i = rng.randint(0, len(X_cls))
            nn_idx = neighbors[i, rng.randint(0, k)]
            alpha = rng.rand()
            synth.append(X_cls[i] + alpha * (X_cls[nn_idx] - X_cls[i]))
        X_parts.append(np.asarray(synth))
        y_parts.append(np.full(n_needed, cls, dtype=y_arr.dtype))
    X_res = np.vstack(X_parts)
    y_res = np.concatenate(y_parts)
    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]


class LeakFreeExperimentClassifier(BaseEstimator, ClassifierMixin):
    """Pembungkus Pipeline anti-leakage untuk preprocessing, class weighting, ROS, dan SMOTE."""

    def __init__(self, preprocessor, estimator, balancing="baseline", random_state=42):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.balancing = balancing
        self.random_state = random_state

    def fit(self, X, y):
        self.preprocessor_ = clone(self.preprocessor)
        X_t = self.preprocessor_.fit_transform(X)
        y_arr = np.asarray(y)
        self.estimator_ = clone(self.estimator)

        if self.balancing == "baseline":
            self.estimator_.fit(X_t, y_arr)
        elif self.balancing == "class_weight":
            if isinstance(self.estimator_, RandomForestClassifier):
                self.estimator_.set_params(class_weight="balanced")
                self.estimator_.fit(X_t, y_arr)
            else:
                sw = compute_sample_weight("balanced", y_arr)
                self.estimator_.fit(X_t, y_arr, sample_weight=sw)
        elif self.balancing == "ros":
            X_res, y_res = random_oversample(X_t, y_arr, random_state=self.random_state)
            self.estimator_.fit(X_res, y_res)
        elif self.balancing == "smote":
            X_res, y_res = smote_oversample(X_t, y_arr, random_state=self.random_state)
            self.estimator_.fit(X_res, y_res)
        else:
            raise ValueError(f"Unknown balancing: {self.balancing}")

        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(self.preprocessor_.transform(X))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(self.preprocessor_.transform(X))


def status_ews(kelas):
    """Mengelompokkan kategori GradeClass ke status Early Warning System."""
    kelas = int(kelas)
    if kelas in (0, 1):
        return "AMAN"
    if kelas in (2, 3):
        return "PANTAU"
    return "INTERVENSI SEGERA"
