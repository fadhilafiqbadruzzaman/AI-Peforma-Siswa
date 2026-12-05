# Klasifikasi Performa Akademik Siswa (POC)

Proyek ini berisi eksperimen klasifikasi performa akademik siswa sekolah menengah (`GradeClass`) menggunakan dataset `Student_performance_data _.csv` (2.392 baris, 15 kolom). Model yang dibandingkan adalah **Gaussian Naive Bayes (GNB)**, **Random Forest**, dan **XGBoost**, lengkap dengan pengujian prototipe *Early Warning System* (EWS) berbasis 4 fitur perilaku belajar.

## Ringkasan Dataset & Temuan EDA

- **Ukuran dan kualitas data:** 2.392 siswa dengan 15 kolom (`0` missing values, `0` baris duplikat, dan `0` outlier IQR pada fitur numerik).
- **Ketimpangan kelas (`GradeClass`):** kelas `4 (F)` mendominasi sebanyak **1.211 siswa (50,63%)**, sementara kelas `0 (A)` hanya **107 siswa (4,47%)** atau sekitar 11,3 : 1. Karena ketimpangan ini, metrik evaluasi utama yang dipakai adalah **Macro F1-Score**, bukan sekadar Accuracy.
- **Alasan `StudentID` dan `GPA` dikeluarkan:** `StudentID` hanya berfungsi sebagai penanda unik. Sementara itu, `GPA` berkorelasi sangat kuat terhadap `GradeClass` (Pearson `-0,7828`, Spearman `-0,8226`) dan menjadi dasar aturan pembagian kelas pada **92,98% data (2.224 baris)**. Memasukkan `GPA` akan memicu *target leakage* karena `GPA` merupakan nilai akhir yang membentuk label target. Di sisi lain, terdapat **7,02% data (168 baris)** yang labelnya menyimpang dari aturan ambang `GPA` (*label noise*), yang menjadi batas wajar performa model saat memprediksi tanpa `GPA`.

![Distribusi Kelas Target GradeClass](distribusi_gradeclass.png)

## Desain Eksperimen

Data dibagi menjadi **80% data latih (1.913 siswa)** dan **20% data uji (479 siswa)** menggunakan `train_test_split` dengan `stratify=y` dan `random_state=42`.

Untuk mencegah *data leakage* selama validasi silang (`StratifiedKFold` 5-fold via `GridSearchCV` dengan `scoring='f1_macro'`), seluruh proses preprocessing (`ColumnTransformer`), pembobotan kelas, maupun resampling dibungkus di dalam `LeakFreeExperimentClassifier` agar selalu di-fit hanya pada training fold:

1. **Skenario 1 — Eksperimen Utama (12 Fitur)**  
   Menggunakan seluruh fitur demografi, kebiasaan belajar, dukungan orang tua, dan aktivitas ekstrakurikuler (tanpa `StudentID` dan `GPA`). Fitur nominal `Ethnicity` di-encode dengan `OneHotEncoder(drop='first')`, sedangkan `StandardScaler` diterapkan khusus pada pipeline GNB dan SMOTE. Pada skenario ini diuji 4 skema penanganan imbalance:
   - **Baseline** (tanpa penyeimbangan)
   - **Class Weighting** (`class_weight='balanced'` untuk Random Forest, `compute_sample_weight('balanced')` untuk GNB & XGBoost)
   - **Random Oversampling (ROS)**
   - **SMOTE** (*k-Nearest Neighbors*, `k=5`)

2. **Skenario 2 — Eksperimen Lanjutan / EWS (4 Fitur)**  
   Hanya memakai 4 fitur yang berkaitan langsung dengan perilaku belajar dan intervensi dini: `StudyTimeWeekly`, `Absences`, `Tutoring`, dan `ParentalSupport`. Tujuannya menguji apakah performa klasifikasi masih cukup terjaga dengan input yang jauh lebih ringkas.

## Hasil Pengujian (Test Set — 479 Siswa)

Berikut hasil evaluasi pada 20% data uji untuk skema **Class Weighting** di kedua skenario (dihitung dari confusion matrix hasil running di `cm_skenario1.png` dan `cm_skenario2.png`):

| Skenario | Model | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Skenario 1 (12 Fitur)** | Gaussian Naive Bayes | 0,5929 | 0,4402 | 0,4572 | 0,4399 |
| **Skenario 1 (12 Fitur)** | **Random Forest** | **0,6785** | **0,5332** | **0,5373** | **0,5317** |
| **Skenario 1 (12 Fitur)** | XGBoost | 0,6472 | 0,5036 | 0,4996 | 0,4966 |
| **Skenario 2 (4 Fitur)** | Gaussian Naive Bayes | 0,6221 | 0,4804 | 0,4912 | 0,4789 |
| **Skenario 2 (4 Fitur)** | **Random Forest** | 0,6472 | **0,5209** | **0,5331** | **0,5212** |
| **Skenario 2 (4 Fitur)** | XGBoost | **0,6514** | 0,5083 | 0,5127 | 0,5057 |

Catatan dari artefak model tersimpan:
- Pada seleksi 5-Fold CV Skenario 1, model yang tersimpan sebagai pemenang CV (`model_terbaik_s1_cv.pkl`) adalah **XGBoost dengan Random Oversampling (`ros`)**, yang mencatat `Accuracy = 0,6660` dan `Macro F1-Score = 0,5127` di test set. Sementara di test set, **Random Forest (`class_weight='balanced'`)** (`model_terbaik_rf_s1.pkl`) masih mencetak Macro F1 tertinggi (`0,5317`).
- Pada Skenario 2 yang hanya memakai 4 fitur, penurunan skornya sangat kecil (RF `0,5212`, XGB `0,5057`, dan GNB justru membaik ke `0,4789`). Hal ini selaras dengan grafik *feature importance* yang menunjukkan `Absences` sebagai fitur paling dominan, diikuti `StudyTimeWeekly`, `ParentalSupport`, dan `Tutoring`.
- Di bagian akhir notebook juga tersedia simulasi EWS menggunakan `model_terbaik_xgb_s2.pkl` untuk membaca data siswa baru, menghitung probabilitas risiko kelas `F`, lalu mengelompokkan status menjadi `AMAN`, `PANTAU`, atau `INTERVENSI SEGERA`.

![Confusion Matrix Skenario 1](cm_skenario1.png)

![Confusion Matrix Skenario 2](cm_skenario2.png)

![Perbandingan Feature Importance](feature_importance.png)

## Struktur Berkas

- `eksperimen_ai.ipynb` — Notebook utama berisi EDA (15 tahap), preprocessing, eksperimen Skenario 1 & 2, evaluasi, *error analysis*, dan simulasi EWS.
- `Student_performance_data _.csv` — Dataset performa siswa (2.392 baris, 15 kolom).
- `model_terbaik_rf_s1.pkl` — Model Random Forest Skenario 1 (`class_weight='balanced'`, `n_estimators=200`, `max_depth=10`, `min_samples_split=5`).
- `model_terbaik_s1_cv.pkl` — Model pemenang CV Skenario 1 (XGBoost + `ros`, `n_estimators=200`, `max_depth=5`, `learning_rate=0,05`).
- `model_terbaik_xgb_s2.pkl` — Model XGBoost Skenario 2 (`class_weight`, `n_estimators=100`, `max_depth=7`, `learning_rate=0,05`).
- `distribusi_gradeclass.png`, `cm_skenario1.png`, `cm_skenario2.png`, `feature_importance.png` — Grafik hasil EDA, confusion matrix, dan feature importance.

## Cara Menjalankan

1. Pastikan Python sudah terpasang beserta library yang dipakai di notebook:
   ```bash
   pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost joblib
   ```
2. Buka dan jalankan seluruh sel di `eksperimen_ai.ipynb` secara berurutan.
3. Jika ingin memuat berkas `.pkl` di skrip terpisah di luar notebook, definisikan kelas `LeakFreeExperimentClassifier` di modul `__main__` terlebih dahulu sebelum memanggil `joblib.load()`, karena objek pipeline diserialisasi langsung dari notebook.
