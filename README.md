# Klasifikasi Performa Akademik Siswa (`GNB`, `Random Forest`, `XGBoost`)

Project mata kuliah **Kecerdasan Buatan** untuk membandingkan tiga algoritma — **Gaussian Naive Bayes (GNB)**, **Random Forest (RF)**, dan **XGBoost** — dalam memprediksi kategori nilai akhir siswa (`GradeClass`: A sampai F) dari dataset `Student_performance_data _.csv`. Selain notebook eksperimen, saya juga bikin aplikasi demo Streamlit supaya modelnya bisa langsung dicoba lewat form input, termasuk mode *Early Warning System* (EWS) yang cuma butuh 4 fitur.

Repo ini dibagi jadi dua bagian utama:

- **Notebook** ([eksperimen_ai.ipynb](eksperimen_ai.ipynb)): tempat saya eksplorasi data (EDA), uji skenario preprocessing, bandingin teknik penanganan data timpang, tuning hyperparameter, analisis error, sampai simulasi EWS.
- **Aplikasi demo** ([app.py](app.py)): web app Streamlit buat nyoba prediksi ketiga model sekaligus secara interaktif.

## Demo Aplikasi

Di [app.py](app.py), ada dua mode yang bisa dicoba:

1. **Skenario 1 (12 Fitur Lengkap):** isi profil siswa (atau klik tombol profil contoh biar cepat), nanti keluar prediksi `GradeClass`, status EWS (`AMAN`, `PANTAU`, atau `INTERVENSI SEGERA`), probabilitas kelas `F`, dan grafik distribusi probabilitas dari GNB, Random Forest, dan XGBoost secara berdampingan.
2. **Skenario 2 (EWS 4 Fitur):** cuma pakai `StudyTimeWeekly`, `Absences`, `Tutoring`, dan `ParentalSupport` buat deteksi dini siswa berisiko.

Cara jalankannya ada di bagian [Cara Menjalankan → Aplikasi demo](#aplikasi-demo).

## Dataset & Masalah Utama

Dataset yang saya pakai (`Student_performance_data _.csv`) punya **2.392 baris** dan **15 kolom**. Waktu dicek di awal, datanya bersih: **0 missing values**, **0 baris duplikat**, dan **0 outlier IQR** pada fitur numerik.

Ada dua hal penting yang langsung kelihatan pas EDA dan menentukan cara saya ngolah data:

1. **Kenapa `StudentID` dan `GPA` saya buang:**
   `StudentID` jelas cuma ID unik. Kalau `GPA`, korelasinya ke `GradeClass` sangat tinggi (Pearson `-0,7828`, Spearman `-0,8226`) dan ternyata jadi aturan pembagian kelas di **92,98% data (2.224 siswa)**. Kalau `GPA` ikut dimasukkan, model bakal "nyontek" nilai akhir (*target leakage*). Sisanya ada **7,02% data (168 siswa)** yang label `GradeClass`-nya tidak sesuai aturan ambang `GPA` (*label noise*) — ini sekaligus jadi batas wajar kenapa akurasi model tanpa `GPA` tidak akan tembus ~93%+.
2. **Kelasnya timpang:**
   Kelas `4 (F)` jumlahnya **1.211 siswa (50,63%)**, sedangkan kelas `0 (A)` cuma **107 siswa (4,47%)** (sekitar 11,3 : 1). Karena itu saya tidak cuma ngandelin Accuracy, tapi fokus ke **Macro F1-Score** supaya performa di kelas minoritas tetap kelihatan.

Data saya bagi **80% training (1.913 siswa)** dan **20% testing (479 siswa)** pakai `train_test_split` dengan `stratify=y` dan `random_state=42`.

<img src="images/distribusi_kelas.png" alt="Distribusi kelas target GradeClass" width="520">

## Alur Pengerjaan Eksperimen

1. **EDA:** cek tipe data, missing value, duplikat, sebaran nilai, outlier IQR, korelasi Spearman, dan audit hubungan `GPA` ke `GradeClass`.
2. **Preprocessing anti-leakage:** buang `StudentID` dan `GPA`. Fitur nominal `Ethnicity` di-encode pakai `OneHotEncoder(drop='first')`, sementara `StandardScaler` dipasang khusus untuk GNB dan SMOTE (untuk RF & XGBoost non-SMOTE tidak perlu scaling).
3. **Uji skenario imbalance:** di notebook saya bandingkan *Baseline*, *Class Weighting*, *Random Oversampling*, dan *SMOTE* lewat pembungkus `LeakFreeExperimentClassifier` supaya encoding, scaling, bobot kelas, dan resampling selalu di-fit di dalam training fold CV saja.
4. **Tuning 5-fold Stratified CV:** cari parameter terbaik dengan `GridSearchCV(scoring='f1_macro')` di data training, baru dites sekali di 20% data testing.
5. **Skenario 2 (4 Fitur EWS):** ngetes seberapa jauh skornya turun kalau input dipangkas jadi 4 fitur kebiasaan belajar & dukungan orang tua saja.
6. **Packaging model & app:** pindahkan fungsi preprocessing ke [preprocessing.py](preprocessing.py), buat [train.py](train.py) untuk simpan model final ke `models/`, dan sambungkan ke [app.py](app.py).

## Hasil

Hasil di **20% data testing (479 siswa)** untuk skema **Class Weighting** (yang paling seimbang dan konsisten dipakai di aplikasi):

| Skenario | Model | 5-Fold CV F1-Macro | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1-Score | ROC-AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Skenario 1 (12 Fitur)** | Gaussian Naive Bayes | 0,4606 | 0,5929 | 0,4402 | 0,4572 | 0,4399 | 0,8090 |
| **Skenario 1 (12 Fitur)** | **Random Forest** | 0,5784 | **0,6785** | **0,5332** | **0,5373** | **0,5317** | **0,8514** |
| **Skenario 1 (12 Fitur)** | XGBoost | **0,5942** | 0,6472 | 0,5036 | 0,4996 | 0,4966 | 0,8312 |
| **Skenario 2 (4 Fitur EWS)** | Gaussian Naive Bayes | 0,5163 | 0,6221 | 0,4804 | 0,4912 | 0,4789 | **0,8341** |
| **Skenario 2 (4 Fitur EWS)** | **Random Forest** | 0,5484 | 0,6472 | **0,5209** | **0,5331** | **0,5212** | 0,8248 |
| **Skenario 2 (4 Fitur EWS)** | XGBoost | **0,5610** | **0,6514** | 0,5083 | 0,5127 | 0,5057 | 0,8166 |

Dari hasil di atas, di Skenario 1 **Random Forest** paling tinggi di data testing (`Accuracy = 0,6785`, `Macro F1 = 0,5317`), walau di CV skor XGBoost sedikit lebih tinggi (`0,5942`). GNB tertinggal di Skenario 1 (`Macro F1 = 0,4399`), tapi menariknya pas fitur dikurangi jadi 4 fitur saja di Skenario 2, skor GNB justru naik ke `0,4789` karena fitur-fitur yang korelasinya lemah sudah ikut tersaring.

![Perbandingan kinerja model](images/perbandingan_model.png)

Confusion matrix untuk kedua skenario:

![Confusion Matrix Skenario 1](images/cm_skenario1.png)

![Confusion Matrix Skenario 2](images/cm_skenario2.png)

Kalau dilihat dari *feature importance* Random Forest dan XGBoost, `Absences` paling mendominasi jauh, disusul `StudyTimeWeekly`, `ParentalSupport`, dan `Tutoring`. Itu sebabnya pas dipangkas ke 4 fitur di Skenario 2, performanya hampir tidak jatuh (RF masih `0,5212` dan XGBoost malah naik tipis ke `0,5057`).

![Perbandingan Feature Importance](images/feature_importance.png)

## Cara Menjalankan

### Notebook

Buka [eksperimen_ai.ipynb](eksperimen_ai.ipynb) di Jupyter, VS Code, atau Google Colab lalu jalankan semua sel berurutan.

### Aplikasi demo

Sebaiknya pakai **virtual environment (venv)** biar library tidak bentrok sama Python global.

**1. Buat & aktifkan venv**

```bash
python -m venv .venv
```

| OS | Perintah |
|---|---|
| Linux / macOS | `source .venv/bin/activate` |
| Windows (CMD) | `.venv\Scripts\activate.bat` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |

**2. Install dependency**

```bash
pip install -r requirements.txt
```

**3. Jalankan Streamlit**

```bash
streamlit run app.py
```

Setelah jalan, buka `http://localhost:8501` di browser.

**4. Latih ulang model (kalau mau regenerate `.pkl` & `metrik.json`)**

File model sudah ada di folder [models/](models/), jadi aplikasi bisa langsung dipakai. Kalau mau melatih ulang dari CSV:

```bash
python train.py
```

## Pakai Model di Script Lain

Semua file `.pkl` sudah satu paket dengan preprocessing-nya (`LeakFreeExperimentClassifier` di [preprocessing.py](preprocessing.py)), jadi tinggal load dan kirim input yang sudah dirapikan pakai `siapkan_input_siswa`:

```python
import joblib
from preprocessing import siapkan_input_siswa, status_ews

model = joblib.load("models/random_forest.pkl")
df_siswa = siapkan_input_siswa({
    "Age": 17, "Gender": 1, "Ethnicity": 0, "ParentalEducation": 3,
    "StudyTimeWeekly": 18.5, "Absences": 2, "Tutoring": 1, "ParentalSupport": 4,
    "Extracurricular": 1, "Sports": 0, "Music": 1, "Volunteering": 0,
})
prediksi = int(model.predict(df_siswa)[0])
print(prediksi, status_ews(prediksi))
```

## Struktur Repository

```
.
├── .gitignore
├── Student_performance_data _.csv   # dataset performa siswa (2.392 baris, 15 kolom)
├── eksperimen_ai.ipynb              # notebook eksperimen (EDA, CV, evaluasi, EWS)
├── app.py                           # aplikasi demo Streamlit
├── train.py                         # script training ulang & simpan model ke models/
├── preprocessing.py                 # definisi fitur, preprocessor, & wrapper model
├── Docs/
│   └── Pembagian_Tugas_Tim.pdf      # dokumen pembagian tugas kelompok
├── models/
│   ├── gaussian_naive_bayes.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── xgboost_ews.pkl              # model XGBoost khusus 4 fitur EWS
│   └── metrik.json                  # skor testing & CV untuk sidebar app.py
├── images/
│   ├── distribusi_kelas.png
│   ├── perbandingan_model.png
│   ├── cm_skenario1.png
│   ├── cm_skenario2.png
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

## Library yang Dipakai

Python, scikit-learn, XGBoost, pandas, NumPy, SciPy, Matplotlib, Seaborn, joblib, Streamlit, Altair.

## Pembagian Tugas Kelompok (5 Anggota)

Project ini dikerjakan berlima oleh Kelompok 6 dengan pembagian fokus kerja dari hulu ke hilir sebagai berikut:

| Anggota | Fokus Utama | Bagian yang Dikerjakan |
| :--- | :--- | :--- |
| **Fadhil** | **Data & EDA** | Audit `Student_performance_data _.csv` (cek *missing value*, duplikat, outlier IQR), analisis korelasi, identifikasi *target leakage* `GPA` & `StudentID`, serta bikin grafik distribusi kelas di [eksperimen_ai.ipynb](eksperimen_ai.ipynb). |
| **Dika** | **Preprocessing & Imbalance** | Split data 80:20 (`stratify=y`), susun pipeline anti-leakage di [preprocessing.py](preprocessing.py) (`OneHotEncoder`, `StandardScaler`), serta uji perbandingan *Baseline*, *Class Weighting*, *Random Oversampling*, dan *SMOTE*. |
| **Alif** | **Modeling & Tuning** | Implementasi dan tuning 5-Fold Stratified CV (`GridSearchCV` dengan `f1_macro`) untuk GNB, Random Forest, dan XGBoost, eksperimen Skenario 2 (4 fitur EWS), serta simpan model final lewat [train.py](train.py) ke `models/`. |
| **Dava** | **Evaluasi & Analisis** | Hitung metrik evaluasi di data testing (Accuracy, Macro F1, Precision/Recall, ROC-AUC), analisis *Confusion Matrix* dan *Feature Importance*, lalu merangkum perbandingan hasil antar model. |
| **Zefana** | **Aplikasi Demo & Dokumentasi** | Bangun antarmuka Streamlit di [app.py](app.py) untuk Mode 12 Fitur dan Mode EWS 4 Fitur, tes integrasi model + `requirements.txt`, serta rapikan [README.md](README.md) dan bahan presentasi. |
