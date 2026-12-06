"""Demo klasifikasi performa akademik siswa & Early Warning System.

Membandingkan Gaussian Naive Bayes (GNB), Random Forest (RF), dan XGBoost
pada dataset Student_performance_data _.csv.

Jalankan:  streamlit run app.py
"""

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from preprocessing import (
    FITUR_SKENARIO_1,
    FITUR_SKENARIO_2,
    LABEL_KELAS,
    LABEL_KELAS_SINGKAT,
    OPSI_BINER,
    OPSI_DUKUNGAN_ORTU,
    OPSI_ETHNICITY,
    OPSI_GENDER,
    OPSI_PENDIDIKAN_ORTU,
    siapkan_input_siswa,
    status_ews,
)

FOLDER_MODEL = Path(__file__).parent / "models"

CONTOH_SISWA = {
    "Siswa Berprestasi (A/B)": {
        "Age": 17,
        "Gender": 1,
        "Ethnicity": 0,
        "ParentalEducation": 3,
        "StudyTimeWeekly": 18.5,
        "Absences": 2,
        "Tutoring": 1,
        "ParentalSupport": 4,
        "Extracurricular": 1,
        "Sports": 0,
        "Music": 1,
        "Volunteering": 0,
    },
    "Siswa Perlu Pantauan (C/D)": {
        "Age": 16,
        "Gender": 0,
        "Ethnicity": 1,
        "ParentalEducation": 2,
        "StudyTimeWeekly": 9.0,
        "Absences": 12,
        "Tutoring": 0,
        "ParentalSupport": 2,
        "Extracurricular": 0,
        "Sports": 1,
        "Music": 0,
        "Volunteering": 0,
    },
    "Siswa Berisiko Tinggi (F)": {
        "Age": 18,
        "Gender": 0,
        "Ethnicity": 0,
        "ParentalEducation": 1,
        "StudyTimeWeekly": 2.5,
        "Absences": 25,
        "Tutoring": 0,
        "ParentalSupport": 1,
        "Extracurricular": 0,
        "Sports": 0,
        "Music": 0,
        "Volunteering": 0,
    },
}

st.set_page_config(page_title="Klasifikasi Performa Siswa", page_icon="🎓", layout="wide")


@st.cache_resource
def muat_model():
    model_s1 = {
        "Gaussian Naive Bayes": joblib.load(FOLDER_MODEL / "gaussian_naive_bayes.pkl"),
        "Random Forest": joblib.load(FOLDER_MODEL / "random_forest.pkl"),
        "XGBoost": joblib.load(FOLDER_MODEL / "xgboost.pkl"),
    }
    model_ews = joblib.load(FOLDER_MODEL / "xgboost_ews.pkl")
    metrik = json.loads((FOLDER_MODEL / "metrik.json").read_text(encoding="utf-8"))
    return model_s1, model_ews, metrik


def isi_contoh(profil):
    for kunci, nilai in profil.items():
        st.session_state[f"s1_{kunci}"] = nilai


def inisialisasi_state():
    bawaan = CONTOH_SISWA["Siswa Perlu Pantauan (C/D)"]
    for kunci, nilai in bawaan.items():
        st.session_state.setdefault(f"s1_{kunci}", nilai)


def tampilkan_hasil_model(nama, clf, df_input):
    prediksi = int(clf.predict(df_input)[0])
    probabilitas = clf.predict_proba(df_input)[0]
    kelas_urut = [int(c) for c in clf.classes_]
    idx_pred = kelas_urut.index(prediksi)
    idx_f = kelas_urut.index(4)
    prob_pred = float(probabilitas[idx_pred])
    prob_f = float(probabilitas[idx_f])
    ews = status_ews(prediksi)

    st.markdown(f"### {nama}")
    teks_label = f"GradeClass {prediksi} — {LABEL_KELAS[prediksi]}"
    if ews == "AMAN":
        st.success(f"✅ {teks_label}  |  Status: **{ews}**")
    elif ews == "PANTAU":
        st.warning(f"⚠️ {teks_label}  |  Status: **{ews}**")
    else:
        st.error(f"🚨 {teks_label}  |  Status: **{ews}**")

    c1, c2 = st.columns(2)
    c1.metric("Keyakinan Prediksi", f"{prob_pred:.1%}")
    c2.metric("Risiko Kelas F", f"{prob_f:.1%}")

    df_prob = pd.DataFrame(
        {
            "Kelas": [LABEL_KELAS_SINGKAT[c] for c in kelas_urut],
            "Probabilitas": [float(p) for p in probabilitas],
            "Terpilih": ["Ya" if c == prediksi else "Tidak" for c in kelas_urut],
        }
    )

    grafik = (
        alt.Chart(df_prob)
        .mark_bar()
        .encode(
            x=alt.X("Kelas:N", sort=LABEL_KELAS_SINGKAT, title=None),
            y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), title="Probabilitas"),
            color=alt.Color(
                "Terpilih:N",
                scale=alt.Scale(domain=["Ya", "Tidak"], range=["#2b5c8f", "#cbd5e1"]),
                legend=None,
            ),
            tooltip=["Kelas", alt.Tooltip("Probabilitas:Q", format=".1%")],
        )
        .properties(height=220)
    )
    st.altair_chart(grafik, width="stretch")


def ambil_feature_importance(model_s1):
    rf = model_s1["Random Forest"]
    xgb = model_s1["XGBoost"]
    nama_fitur = [name.split("__")[-1] for name in rf.preprocessor_.get_feature_names_out()]
    return pd.DataFrame(
        {
            "Fitur": nama_fitur,
            "Random Forest": rf.estimator_.feature_importances_,
            "XGBoost": xgb.estimator_.feature_importances_,
        }
    ).sort_values("Random Forest", ascending=False)


model_s1, model_ews, metrik = muat_model()
inisialisasi_state()

with st.sidebar:
    st.header("Tentang")
    st.write(
        "Demo project **Kecerdasan Buatan**: perbandingan **Gaussian Naive Bayes (GNB)**, "
        "**Random Forest (RF)**, dan **XGBoost** untuk klasifikasi performa akademik siswa "
        "(`GradeClass` A–F) menggunakan skema *Class Weighting*."
    )

    st.subheader("Kinerja pada data testing (Skenario 1)")
    df_metrik_s1 = (
        pd.DataFrame(
            {
                "GNB": metrik["skenario_1"]["gaussian_naive_bayes"],
                "Random Forest": metrik["skenario_1"]["random_forest"],
                "XGBoost": metrik["skenario_1"]["xgboost"],
            }
        )
        .loc[["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr", "cv_f1_macro"]]
        .rename(
            index={
                "accuracy": "Accuracy",
                "precision_macro": "Precision (Macro)",
                "recall_macro": "Recall (Macro)",
                "f1_macro": "Macro F1-Score",
                "roc_auc_ovr": "ROC-AUC (OvR)",
                "cv_f1_macro": "5-Fold CV F1-Macro",
            }
        )
    )
    st.dataframe(df_metrik_s1.style.format("{:.4f}"), width="stretch")
    st.caption(f"{metrik['jumlah_train']} siswa training, {metrik['jumlah_test']} siswa testing.")

    st.subheader("Keterbatasan")
    st.caption(
        "Fitur `GPA` sengaja dikeluarkan untuk mencegah target leakage karena merupakan "
        "nilai akhir pembentuk `GradeClass`. Selain itu terdapat sekitar 7,02% inkonsistensi "
        "label (label noise) pada dataset asli."
    )

st.title("🎓 Klasifikasi Performa Akademik Siswa")
st.write(
    "Masukkan profil demografi dan kebiasaan belajar siswa untuk membandingkan prediksi "
    "**Gaussian Naive Bayes**, **Random Forest**, dan **XGBoost**."
)

tab1, tab2 = st.tabs(["📊 Skenario 1: Prediksi Lengkap (12 Fitur)", "🚨 Skenario 2: Early Warning System (4 Fitur)"])

with tab1:
    st.caption("Isi cepat menggunakan profil contoh:")
    kol_contoh = st.columns(len(CONTOH_SISWA))
    for kol, (label, profil) in zip(kol_contoh, CONTOH_SISWA.items()):
        kol.button(label, on_click=isi_contoh, args=(profil,), width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("Usia (`Age`)", min_value=15, max_value=18, step=1, key="s1_Age")
        st.selectbox("Jenis Kelamin (`Gender`)", options=list(OPSI_GENDER.keys()), format_func=lambda x: OPSI_GENDER[x], key="s1_Gender")
        st.selectbox("Etnis (`Ethnicity`)", options=list(OPSI_ETHNICITY.keys()), format_func=lambda x: OPSI_ETHNICITY[x], key="s1_Ethnicity")
        st.selectbox("Pendidikan Orang Tua (`ParentalEducation`)", options=list(OPSI_PENDIDIKAN_ORTU.keys()), format_func=lambda x: OPSI_PENDIDIKAN_ORTU[x], key="s1_ParentalEducation")

    with c2:
        st.slider("Jam Belajar / Minggu (`StudyTimeWeekly`)", min_value=0.0, max_value=20.0, step=0.5, key="s1_StudyTimeWeekly")
        st.slider("Jumlah Absensi (`Absences`)", min_value=0, max_value=30, step=1, key="s1_Absences")
        st.selectbox("Ikut Les Tambahan (`Tutoring`)", options=list(OPSI_BINER.keys()), format_func=lambda x: OPSI_BINER[x], key="s1_Tutoring")
        st.selectbox("Dukungan Orang Tua (`ParentalSupport`)", options=list(OPSI_DUKUNGAN_ORTU.keys()), format_func=lambda x: OPSI_DUKUNGAN_ORTU[x], key="s1_ParentalSupport")

    with c3:
        st.selectbox("Ekstrakurikuler (`Extracurricular`)", options=list(OPSI_BINER.keys()), format_func=lambda x: OPSI_BINER[x], key="s1_Extracurricular")
        st.selectbox("Olahraga (`Sports`)", options=list(OPSI_BINER.keys()), format_func=lambda x: OPSI_BINER[x], key="s1_Sports")
        st.selectbox("Musik (`Music`)", options=list(OPSI_BINER.keys()), format_func=lambda x: OPSI_BINER[x], key="s1_Music")
        st.selectbox("Kegiatan Sosial (`Volunteering`)", options=list(OPSI_BINER.keys()), format_func=lambda x: OPSI_BINER[x], key="s1_Volunteering")

    if st.button("Prediksi Performa (3 Model)", type="primary", width="stretch"):
        data_input = {k: st.session_state[f"s1_{k}"] for k in FITUR_SKENARIO_1}
        df_input = siapkan_input_siswa(data_input, FITUR_SKENARIO_1)

        kol_model = st.columns(3)
        for kol, (nama, clf) in zip(kol_model, model_s1.items()):
            with kol:
                tampilkan_hasil_model(nama, clf, df_input)

        with st.expander("Lihat fitur paling berpengaruh (Random Forest vs XGBoost) & data input"):
            st.dataframe(df_input, width="stretch")
            df_imp = ambil_feature_importance(model_s1)
            st.dataframe(df_imp.round(4), width="stretch")

with tab2:
    st.write(
        "Mode ringkas berbasis **4 fitur perilaku belajar** (`StudyTimeWeekly`, `Absences`, "
        "`Tutoring`, `ParentalSupport`) menggunakan model **XGBoost EWS**."
    )
    e1, e2 = st.columns(2)
    with e1:
        ews_study = st.slider("Jam Belajar / Minggu", min_value=0.0, max_value=20.0, value=9.0, step=0.5, key="ews_study")
        ews_absences = st.slider("Jumlah Absensi", min_value=0, max_value=30, value=12, step=1, key="ews_absences")
    with e2:
        ews_tutoring = st.selectbox("Ikut Les Tambahan", options=list(OPSI_BINER.keys()), format_func=lambda x: OPSI_BINER[x], key="ews_tutor")
        ews_support = st.selectbox("Dukungan Orang Tua", options=list(OPSI_DUKUNGAN_ORTU.keys()), index=2, format_func=lambda x: OPSI_DUKUNGAN_ORTU[x], key="ews_support")

    if st.button("Cek Status EWS", type="primary", width="stretch"):
        df_ews = siapkan_input_siswa(
            {
                "StudyTimeWeekly": ews_study,
                "Absences": ews_absences,
                "Tutoring": ews_tutoring,
                "ParentalSupport": ews_support,
            },
            FITUR_SKENARIO_2,
        )
        tampilkan_hasil_model("XGBoost EWS (4 Fitur)", model_ews, df_ews)
