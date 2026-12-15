"""Melatih ulang model final dari notebook dan menyimpannya ke folder models/.

Langkah dan parameter sama dengan notebook (split 80:20, random_state=42,
stratify=y, skema Class Weighting untuk menangani ketimpangan kelas), sehingga
hasil evaluasinya identik dengan tabel hasil eksperimen di notebook.

Jalankan:  python train.py
"""

import json  # Buat nyimpan ringkasan skor evaluasi ke file metrik.json
import os  # Buat bikin folder models/ dan nyambungin path file

import joblib  # Buat nyimpan model yang udah dilatih jadi file .pkl
from sklearn.ensemble import RandomForestClassifier  # Algoritma Random Forest (gabungan banyak pohon keputusan / bagging)
from sklearn.metrics import (  # Kumpulan rumus buat ngukur nilai ujian model (akurasi, precision, recall, F1, & ROC-AUC)
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # Alat buat bagi data 80:20 & uji silang 5-lipatan (5-Fold CV)
from sklearn.naive_bayes import GaussianNB  # Algoritma Gaussian Naive Bayes (hitung peluang berbasis distribusi normal)
from xgboost import XGBClassifier  # Algoritma XGBoost (pohon keputusan bertahap yang saling koreksi error / gradient boosting)

from preprocessing import (  # Ambil pembungkus anti-leakage, preprocessor, & pemuat dataset dari preprocessing.py
    LeakFreeExperimentClassifier,
    buat_preprocessor_s1,
    buat_preprocessor_s2,
    muat_dataset,
)

# Nama folder tujuan buat naruh hasil file model (.pkl) dan metrik.json
FOLDER_MODEL = "models"

# Settingan parameter terbaik tiap algoritma hasil pencarian GridSearchCV di notebook:
# GNB: penghalus varians biar perhitungan peluang Gaussian tetap stabil
PARAM_GNB = {"var_smoothing": 1e-9}
# Random Forest Skenario 1 & 2: atur jumlah pohon & batas kedalaman (max_depth=10) biar nggak sekadar hafalan/overfit
PARAM_RF_S1 = {"n_estimators": 200, "max_depth": 10, "min_samples_split": 5, "random_state": 42, "n_jobs": 1}
PARAM_RF_S2 = {"n_estimators": 100, "max_depth": 10, "min_samples_split": 2, "random_state": 42, "n_jobs": 1}
# XGBoost: atur jumlah pohon, kedalaman, & kecepatan belajar boosting (learning_rate=0.05)
PARAM_XGB = {
    "n_estimators": 100,
    "max_depth": 7,
    "learning_rate": 0.05,
    "random_state": 42,
    "eval_metric": "mlogloss",
    "n_jobs": 1,
}


# Hitung skor ujian model di data testing — fokus ke f1_macro & roc_auc biar penilaian tetap adil di kelas yang datanya sedikit
def hitung_metrik(y_asli, y_prediksi, y_prob):
    return {
        "accuracy": float(accuracy_score(y_asli, y_prediksi)),
        "precision_macro": float(precision_score(y_asli, y_prediksi, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_asli, y_prediksi, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_asli, y_prediksi, average="macro", zero_division=0)),
        "roc_auc_ovr": float(roc_auc_score(y_asli, y_prob, multi_class="ovr", average="macro")),
    }


# Rakit ke-3 model (GNB pakai scaling, RF & XGBoost tanpa scaling) dengan metode Class Weighting
def buat_kandidat_model(untuk_skenario_2=False):
    # Pilih preprocessor & settingan RF sesuai skenario (4 fitur buat Skenario 2, 12 fitur buat Skenario 1)
    prep_builder = buat_preprocessor_s2 if untuk_skenario_2 else buat_preprocessor_s1
    param_rf = PARAM_RF_S2 if untuk_skenario_2 else PARAM_RF_S1
    return {
        "gaussian_naive_bayes": LeakFreeExperimentClassifier(
            preprocessor=prep_builder(untuk_scaling=True),
            estimator=GaussianNB(**PARAM_GNB),
            balancing="class_weight",
            random_state=42,
        ),
        "random_forest": LeakFreeExperimentClassifier(
            preprocessor=prep_builder(untuk_scaling=False),
            estimator=RandomForestClassifier(**param_rf),
            balancing="class_weight",
            random_state=42,
        ),
        "xgboost": LeakFreeExperimentClassifier(
            preprocessor=prep_builder(untuk_scaling=False),
            estimator=XGBClassifier(**PARAM_XGB),
            balancing="class_weight",
            random_state=42,
        ),
    }


def evaluasi_dan_simpan(model_dict, X_train, X_test, y_train, y_test, simpan_pkl=True, suffix=""):
    # Siapkan skema 5-Fold Stratified CV biar proporsi kelas A-F di tiap lipatan tetap seimbang
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ringkasan = {}

    for nama, clf in model_dict.items():
        # Tes kestabilan dulu pakai 5-Fold CV di data training, baru latih penuh di 80% data & uji di 20% data testing
        cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)

        # Hitung seluruh skor testing lalu gabungkan dengan rata-rata skor CV F1-Macro
        metrik = hitung_metrik(y_test, y_pred, y_prob)
        metrik["cv_f1_macro"] = float(cv_scores.mean())
        ringkasan[nama] = metrik

        # Simpan model yang udah dilatih ke file .pkl biar nanti tinggal di-load sama app.py
        if simpan_pkl:
            nama_file = f"{nama}{suffix}.pkl"
            joblib.dump(clf, os.path.join(FOLDER_MODEL, nama_file))

        # Cetak ringkasan skor tiap model ke terminal pas script training dijalankan
        print(
            f"{nama + suffix:24s} | CV F1: {metrik['cv_f1_macro']:.4f} | "
            f"Acc: {metrik['accuracy']:.4f} | F1 Macro: {metrik['f1_macro']:.4f} | "
            f"ROC-AUC: {metrik['roc_auc_ovr']:.4f}"
        )

    return ringkasan


def main():
    # Muat CSV dataset menjadi fitur Skenario 1 (12 fitur), Skenario 2 (4 fitur), dan target y
    _, X_s1, X_s2, y = muat_dataset()

    # Bagi data 80% buat latihan (training) dan 20% buat ujian (testing); stratify=y jaga proporsi kelas A-F tetap sama
    X1_train, X1_test, y1_train, y1_test = train_test_split(
        X_s1, y, test_size=0.20, random_state=42, stratify=y
    )
    X2_train, X2_test, y2_train, y2_test = train_test_split(
        X_s2, y, test_size=0.20, random_state=42, stratify=y
    )

    # Pastikan folder models/ udah tersedia sebelum nyimpan file .pkl & JSON
    os.makedirs(FOLDER_MODEL, exist_ok=True)

    # Tahap 1: Latih & simpan ketiga model utama Skenario 1 (12 fitur) ke folder models/
    print("=== Melatih & Mengevaluasi Model Skenario 1 (12 Fitur - Class Weighting) ===")
    metrik_s1 = evaluasi_dan_simpan(
        buat_kandidat_model(untuk_skenario_2=False),
        X1_train,
        X1_test,
        y1_train,
        y1_test,
        simpan_pkl=True,
    )

    # Tahap 2: Latih model Skenario 2 (4 fitur), lalu simpan model XGBoost-nya khusus buat mode EWS di Streamlit
    print("\n=== Melatih & Mengevaluasi Model Skenario 2 (4 Fitur EWS - Class Weighting) ===")
    model_s2 = buat_kandidat_model(untuk_skenario_2=True)
    metrik_s2 = evaluasi_dan_simpan(
        model_s2,
        X2_train,
        X2_test,
        y2_train,
        y2_test,
        simpan_pkl=False,
    )
    joblib.dump(model_s2["xgboost"], os.path.join(FOLDER_MODEL, "xgboost_ews.pkl"))

    # Tahap 3: Bungkus info jumlah data & semua skor evaluasi ke metrik.json supaya otomatis kebaca di tabel sidebar Streamlit
    ringkasan = {
        "jumlah_train": int(len(X1_train)),
        "jumlah_test": int(len(X1_test)),
        "skenario_1": metrik_s1,
        "skenario_2": metrik_s2,
    }

    with open(os.path.join(FOLDER_MODEL, "metrik.json"), "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2)

    print(f"\nSemua model (.pkl) dan metrik.json tersimpan di folder {FOLDER_MODEL}/")


# Jalankan proses training di atas waktu kita ketik perintah: python train.py
if __name__ == "__main__":
    main()
