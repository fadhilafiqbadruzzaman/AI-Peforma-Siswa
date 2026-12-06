"""Melatih ulang model final dari notebook dan menyimpannya ke folder models/.

Langkah dan parameter sama dengan notebook (split 80:20, random_state=42,
stratify=y, skema Class Weighting untuk menangani ketimpangan kelas), sehingga
hasil evaluasinya identik dengan tabel hasil eksperimen di notebook.

Jalankan:  python train.py
"""

import json
import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

from preprocessing import (
    LeakFreeExperimentClassifier,
    buat_preprocessor_s1,
    buat_preprocessor_s2,
    muat_dataset,
)

FOLDER_MODEL = "models"

# Parameter terbaik hasil 5-Fold Stratified CV (GridSearchCV scoring='f1_macro')
PARAM_GNB = {"var_smoothing": 1e-9}
PARAM_RF_S1 = {"n_estimators": 200, "max_depth": 10, "min_samples_split": 5, "random_state": 42, "n_jobs": 1}
PARAM_RF_S2 = {"n_estimators": 100, "max_depth": 10, "min_samples_split": 2, "random_state": 42, "n_jobs": 1}
PARAM_XGB = {
    "n_estimators": 100,
    "max_depth": 7,
    "learning_rate": 0.05,
    "random_state": 42,
    "eval_metric": "mlogloss",
    "n_jobs": 1,
}


def hitung_metrik(y_asli, y_prediksi, y_prob):
    return {
        "accuracy": float(accuracy_score(y_asli, y_prediksi)),
        "precision_macro": float(precision_score(y_asli, y_prediksi, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_asli, y_prediksi, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_asli, y_prediksi, average="macro", zero_division=0)),
        "roc_auc_ovr": float(roc_auc_score(y_asli, y_prob, multi_class="ovr", average="macro")),
    }


def buat_kandidat_model(untuk_skenario_2=False):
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
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ringkasan = {}

    for nama, clf in model_dict.items():
        cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)

        metrik = hitung_metrik(y_test, y_pred, y_prob)
        metrik["cv_f1_macro"] = float(cv_scores.mean())
        ringkasan[nama] = metrik

        if simpan_pkl:
            nama_file = f"{nama}{suffix}.pkl"
            joblib.dump(clf, os.path.join(FOLDER_MODEL, nama_file))

        print(
            f"{nama + suffix:24s} | CV F1: {metrik['cv_f1_macro']:.4f} | "
            f"Acc: {metrik['accuracy']:.4f} | F1 Macro: {metrik['f1_macro']:.4f} | "
            f"ROC-AUC: {metrik['roc_auc_ovr']:.4f}"
        )

    return ringkasan


def main():
    _, X_s1, X_s2, y = muat_dataset()

    X1_train, X1_test, y1_train, y1_test = train_test_split(
        X_s1, y, test_size=0.20, random_state=42, stratify=y
    )
    X2_train, X2_test, y2_train, y2_test = train_test_split(
        X_s2, y, test_size=0.20, random_state=42, stratify=y
    )

    os.makedirs(FOLDER_MODEL, exist_ok=True)

    print("=== Melatih & Mengevaluasi Model Skenario 1 (12 Fitur - Class Weighting) ===")
    metrik_s1 = evaluasi_dan_simpan(
        buat_kandidat_model(untuk_skenario_2=False),
        X1_train,
        X1_test,
        y1_train,
        y1_test,
        simpan_pkl=True,
    )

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
    # Simpan model XGBoost Skenario 2 untuk mode Early Warning System (4 fitur)
    joblib.dump(model_s2["xgboost"], os.path.join(FOLDER_MODEL, "xgboost_ews.pkl"))

    ringkasan = {
        "jumlah_train": int(len(X1_train)),
        "jumlah_test": int(len(X1_test)),
        "skenario_1": metrik_s1,
        "skenario_2": metrik_s2,
    }

    with open(os.path.join(FOLDER_MODEL, "metrik.json"), "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2)

    print(f"\nSemua model (.pkl) dan metrik.json tersimpan di folder {FOLDER_MODEL}/")


if __name__ == "__main__":
    main()
