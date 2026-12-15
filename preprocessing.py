"""Prapemrosesan data performa siswa, sama persis dengan yang dipakai di notebook.

Dipakai bersama oleh train.py, app.py, dan eksperimen_ai.ipynb supaya data yang
diprediksi diproses dengan cara yang sama seperti data training dan terhindar dari
data leakage.
"""

from pathlib import Path  # Buat atur lokasi file CSV biar aman dibuka di Windows maupun OS lain
import numpy as np  # Buat olah array angka & acak data pas oversampling
import pandas as pd  # Buat baca CSV dan ngolah tabel data siswa (DataFrame)
from sklearn.base import BaseEstimator, ClassifierMixin, clone  # Cetakan dasar scikit-learn biar pembungkus buatan sendiri cocok dipakai di GridSearchCV
from sklearn.compose import ColumnTransformer  # Buat ngasih perlakuan beda ke tiap kolom (misal kolom etnis di-encode, angka di-scale)
from sklearn.ensemble import RandomForestClassifier  # Dipakai buat ngecek apakah modelnya Random Forest pas ngatur bobot kelas
from sklearn.neighbors import NearestNeighbors  # Buat nyari tetangga terdekat waktu bikin data sintetis di algoritma SMOTE
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Alat buat ngubah kategori etnis jadi kolom 0/1 (OHE) & nyamain skala angka (Scaler)
from sklearn.utils.class_weight import compute_sample_weight  # Buat ngitung bobot otomatis supaya kelas yang datanya dikit lebih diperhatiin model

# Nama file CSV dataset performa siswa yang dipakai di seluruh project
NAMA_FILE_DATASET = "Student_performance_data _.csv"

# 12 fitur untuk Skenario 1 — StudentID & GPA sengaja dibuang supaya model nggak "nyontek" nilai akhir (target leakage)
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

# 4 fitur paling berpengaruh buat mode deteksi dini (Early Warning System) di Skenario 2
FITUR_SKENARIO_2 = [
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
]

# Target yang mau ditebak: GradeClass (0=A sampai 4=F, jumlahnya timpang karena kelas F sekitar 50%)
KOLOM_TARGET = "GradeClass"

# Arti kode angka prediksi (0-4) buat ditampilin jadi teks nilai A sampai F di hasil prediksi
LABEL_KELAS = {
    0: "A (Sangat Baik)",
    1: "B (Baik)",
    2: "C (Cukup)",
    3: "D (Kurang)",
    4: "F (Berisiko Tinggi / Gagal)",
}

# Label pendek kelas A-F khusus buat sumbu bawah grafik batang & confusion matrix
LABEL_KELAS_SINGKAT = ["A (0)", "B (1)", "C (2)", "D (3)", "F (4)"]

# Pilihan teks buat dropdown jenis kelamin di form Streamlit
OPSI_GENDER = {0: "Laki-laki (0)", 1: "Perempuan (1)"}

# Pilihan teks buat dropdown kelompok etnis (0-3) di form Streamlit
OPSI_ETHNICITY = {
    0: "Caucasian / Kelompok 0",
    1: "African American / Kelompok 1",
    2: "Asian / Kelompok 2",
    3: "Other / Kelompok 3",
}

# Pilihan tingkat pendidikan orang tua (berurutan dari 0=Dasar sampai 4=S2/S3)
OPSI_PENDIDIKAN_ORTU = {
    0: "0 - Tidak Sekolah / Dasar",
    1: "1 - SMA / Sederajat",
    2: "2 - Diploma / Sebagian Kuliah",
    3: "3 - Sarjana (S1)",
    4: "4 - Pascasarjana (S2/S3)",
}

# Pilihan tingkat dukungan orang tua ke siswa (0=Tidak ada sampai 4=Sangat tinggi)
OPSI_DUKUNGAN_ORTU = {
    0: "0 - Tidak Ada",
    1: "1 - Rendah",
    2: "2 - Sedang",
    3: "3 - Tinggi",
    4: "4 - Sangat Tinggi",
}

# Pilihan standar Tidak (0) / Ya (1) buat input les, ekskul, olahraga, musik, dan sosial
OPSI_BINER = {0: "Tidak (0)", 1: "Ya (1)"}


# Baca CSV dataset lalu langsung pisahkan fitur Skenario 1 (12 fitur), Skenario 2 (4 fitur), dan label target
def muat_dataset(path_csv=None):
    """Membaca dataset CSV dan menyiapkan fitur serta target tanpa leakage."""
    # Kalau nggak dikasih path khusus, otomatis ambil file CSV di folder project ini
    if path_csv is None:
        path_csv = Path(__file__).parent / NAMA_FILE_DATASET
    # Baca CSV lalu pisahkan kolom target (y) dan dua set fitur (Skenario 1 & Skenario 2)
    df = pd.read_csv(path_csv)
    y = df[KOLOM_TARGET].astype(int)
    X_s1 = df[FITUR_SKENARIO_1].copy()
    X_s2 = df[FITUR_SKENARIO_2].copy()
    return df, X_s1, X_s2, y


# Rapikan data input dari form Streamlit jadi tabel 1 baris dengan urutan kolom yang sesuai permintaan model
def siapkan_input_siswa(data_dict, fitur=None):
    """Membentuk DataFrame input satu/banyak siswa sesuai urutan kolom fitur."""
    # Pilih daftar kolom fitur yang mau dipakai (default pakai 12 fitur Skenario 1)
    kolom = fitur if fitur is not None else FITUR_SKENARIO_1
    # Kalau inputnya udah tabel DataFrame tinggal urutkan kolomnya; kalau dari form Streamlit (dict) ubah jadi tabel 1 baris
    if isinstance(data_dict, pd.DataFrame):
        return data_dict[kolom].copy()
    return pd.DataFrame([{k: data_dict[k] for k in kolom}])


def buat_preprocessor_s1(untuk_scaling=True):
    """Membangun ColumnTransformer untuk 12 fitur (Skenario 1)."""
    # Ethnicity diubah pakai One-Hot Encoding karena cuma kode kelompok etnis, bukan angka berurutan
    transformers = [
        (
            "ohe",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            ["Ethnicity"],
        )
    ]
    # StandardScaler cuma dipasang buat GNB & SMOTE (butuh skala angka setara); RF & XGBoost nggak butuh scaling
    if untuk_scaling:
        transformers.append(
            (
                "scaler",
                StandardScaler(),
                ["Age", "StudyTimeWeekly", "Absences", "ParentalEducation", "ParentalSupport"],
            )
        )
    # Sisanya (fitur Ya/Tidak 0-1) dilewatin langsung tanpa diubah (passthrough)
    return ColumnTransformer(transformers=transformers, remainder="passthrough")


# Preprocessor khusus 4 fitur EWS (nggak ada Ethnicity, jadi cuma pasang scaling kalau dipakai GNB/SMOTE)
def buat_preprocessor_s2(untuk_scaling=True):
    """Membangun ColumnTransformer untuk 4 fitur perilaku belajar (Skenario 2 / EWS)."""
    transformers = []
    # Pasang StandardScaler di 3 fitur angka/ordinal jika model butuh scaling
    if untuk_scaling:
        transformers.append(
            (
                "scaler",
                StandardScaler(),
                ["StudyTimeWeekly", "Absences", "ParentalSupport"],
            )
        )
    # Kolom Tutoring (0/1) dilewatin apa adanya (passthrough)
    return ColumnTransformer(transformers=transformers, remainder="passthrough")


# Cara 1 atasi kelas timpang (ROS): gandakan data kelas yang jumlahnya sedikit (misal kelas A) secara acak sampai seimbang
def random_oversample(X, y, random_state=42):
    """Melakukan Random Oversampling pada array fitur yang sudah di-transform."""
    # Siapkan pengacak angka tetap & hitung jumlah siswa di tiap kelas buat tahu patokan kelas terbanyak (kelas F)
    rng = np.random.RandomState(random_state)
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    max_count = counts.max()
    X_parts, y_parts = [], []
    # Loop tiap kelas: kalau datanya lebih dikit dari kelas F, gandakan secara acak sampai jumlahnya sama
    for cls in classes:
        idx = np.where(y_arr == cls)[0]
        chosen = rng.choice(idx, size=max_count, replace=True) if len(idx) < max_count else idx
        X_parts.append(X[chosen])
        y_parts.append(y_arr[chosen])
    # Gabungkan semua kelas yang udah seimbang lalu kocok urutannya biar nggak ngumpul per kelas
    X_res = np.vstack(X_parts)
    y_res = np.concatenate(y_parts)
    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]


# Cara 2 atasi kelas timpang (SMOTE): bikin data sintetis baru buat kelas minoritas dari titik di antara tetangga terdekat (k-NN)
def smote_oversample(X, y, k_neighbors=5, random_state=42):
    """Melakukan SMOTE sederhana berbasis NearestNeighbors pada training fold."""
    # Hitung jumlah data tiap kelas & mulai dari data asli terlebih dahulu
    rng = np.random.RandomState(random_state)
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    max_count = counts.max()
    X_parts, y_parts = [X], [y_arr]
    # Loop tiap kelas minoritas untuk mencari berapa banyak data sintetis yang perlu dibuat
    for cls in classes:
        idx = np.where(y_arr == cls)[0]
        n_needed = max_count - len(idx)
        if n_needed <= 0:
            continue
        # Cari k tetangga terdekat (k-NN) di dalam kelas yang sama
        X_cls = X[idx]
        k = min(k_neighbors, len(X_cls) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X_cls)
        neighbors = nn.kneighbors(X_cls, return_distance=False)[:, 1:]
        # Bikin data siswa sintetis baru dari titik acak di antara sampel asli dan tetangganya
        synth = []
        for _ in range(n_needed):
            i = rng.randint(0, len(X_cls))
            nn_idx = neighbors[i, rng.randint(0, k)]
            alpha = rng.rand()
            synth.append(X_cls[i] + alpha * (X_cls[nn_idx] - X_cls[i]))
        X_parts.append(np.asarray(synth))
        y_parts.append(np.full(n_needed, cls, dtype=y_arr.dtype))
    # Gabungkan data asli + data sintetis tadi, lalu acak urutan barisnya
    X_res = np.vstack(X_parts)
    y_res = np.concatenate(y_parts)
    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]


class LeakFreeExperimentClassifier(BaseEstimator, ClassifierMixin):
    """Pembungkus Pipeline anti-leakage untuk preprocessing, class weighting, ROS, dan SMOTE."""

    # Simpan komponen preprocessing, algoritma model, dan pilihan cara atasi data timpang
    def __init__(self, preprocessor, estimator, balancing="baseline", random_state=42):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.balancing = balancing
        self.random_state = random_state

    def fit(self, X, y):
        # Penjaga anti-leakage: salin & fit preprocessor cuma di data training tiap fold CV (data ujian nggak boleh ikut)
        self.preprocessor_ = clone(self.preprocessor)
        X_t = self.preprocessor_.fit_transform(X)
        y_arr = np.asarray(y)
        self.estimator_ = clone(self.estimator)

        if self.balancing == "baseline":
            # Latih polos tanpa penyeimbangan data
            self.estimator_.fit(X_t, y_arr)
        elif self.balancing == "class_weight":
            # Kasih bobot/penalti lebih besar kalau salah nebak kelas minoritas — ini yang dipakai di model final
            if isinstance(self.estimator_, RandomForestClassifier):
                self.estimator_.set_params(class_weight="balanced")
                self.estimator_.fit(X_t, y_arr)
            else:
                sw = compute_sample_weight("balanced", y_arr)
                self.estimator_.fit(X_t, y_arr, sample_weight=sw)
        elif self.balancing == "ros":
            # Gandakan kelas minoritas pakai Random Oversampling di data training
            X_res, y_res = random_oversample(X_t, y_arr, random_state=self.random_state)
            self.estimator_.fit(X_res, y_res)
        elif self.balancing == "smote":
            # Tambah data sintetis pakai SMOTE di data training
            X_res, y_res = smote_oversample(X_t, y_arr, random_state=self.random_state)
            self.estimator_.fit(X_res, y_res)
        else:
            raise ValueError(f"Unknown balancing: {self.balancing}")

        # Simpan daftar label kelas hasil training supaya dikenali oleh scikit-learn
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        # Pas nebak data baru, cukup pakai aturan transform dari data training tadi (jangan di-fit ulang)
        return self.estimator_.predict(self.preprocessor_.transform(X))

    def predict_proba(self, X):
        # Sama seperti predict(), tapi keluarannya persentase peluang tiap kelas (A sampai F)
        return self.estimator_.predict_proba(self.preprocessor_.transform(X))


# Ubah hasil tebakan kelas nilai jadi status peringatan di aplikasi: A/B -> AMAN, C/D -> PANTAU, F -> INTERVENSI SEGERA
def status_ews(kelas):
    """Mengelompokkan kategori GradeClass ke status Early Warning System."""
    kelas = int(kelas)
    if kelas in (0, 1):
        return "AMAN"
    if kelas in (2, 3):
        return "PANTAU"
    return "INTERVENSI SEGERA"
