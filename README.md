# Dashboard Analisis & Prediksi Risiko Mortalitas Neonatal (UAS-ML)

Aplikasi Streamlit interaktif yang dibangun dari notebook `uas_DezaArlian.ipynb`, dataset `neonatal_mortality_dataset (2) - neonatal_mortality_dataset (2).csv`, dan artifak model tersimpan `best_neonatal_mortality_model.joblib`.

## Fitur Utama

1. **Prediksi & Simulasi Klinis (`🩺 Prediksi & Simulasi`)**
   - Simulasi pasien tunggal dengan skenario preset (Risiko Rendah, Sedang, Tinggi) maupun input kustom.
   - Menampilkan probabilitas risiko dari **Random Forest** (`best_neonatal_mortality_model.joblib`) beserta pembanding **Logistic Regression**.
   - Penjelasan faktor kasus lokal dan grafik sensitivitas *What-If* terhadap berat lahir dan komplikasi persalinan.
   - **Prediksi Batch (Upload CSV)** lengkap dengan template unduhan dan ekspor hasil prediksi.

2. **Metodologi & Penjelasan Notebook (`📘 Metodologi & Penjelasan Notebook`)**
   - Penjelasan alur kerja end-to-end dari `uas_DezaArlian.ipynb`: *Data Understanding*, penanganan missing value `Delivery_Complications` (`Unknown`), deteksi outlier IQR pada `Birth_Weight_kg`, `OneHotEncoder`, `RobustScaler`, pembobotan kelas seimbang, hingga pemilihan model.

3. **Eksplorasi Data Interaktif (`📊 Eksplorasi Data (EDA)`)**
   - Filter interaktif berdasarkan outcome, komplikasi, dan tempat persalinan.
   - Grafik distribusi komplikasi vs mortalitas, scatter *Gestational Age vs Birth Weight*, histogram numerik, serta tabel outlier IQR.

4. **Evaluasi & Feature Importance (`📈 Evaluasi & Feature Importance`)**
   - Perbandingan **Logistic Regression** dan **Random Forest** pada holdout test set (20%, n=100) serta **5-Fold Stratified Cross-Validation** pada data latih (n=400).
   - Kurva ROC, Confusion Matrix, *Permutation Importance* (F1-score), dan *Gini Feature Importance*.

5. **Kesimpulan & Batasan Klinis (`⚠️ Kesimpulan & Batasan Klinis`)**
   - Analisis kritis mengenai kehati-hatian terhadap skor 1.00 pada dataset kecil (500 baris), asimetri dampak False Negative vs False Positive, serta catatan temporal fitur `Breastfeeding_Initiation_hrs`.

## Struktur Proyek

```text
UAS-ML/
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── model_utils.py
│   └── ui_components.py
├── app.py
├── best_neonatal_mortality_model.joblib
├── neonatal_mortality_dataset (2) - neonatal_mortality_dataset (2).csv
├── uas_DezaArlian.ipynb
├── requirements.txt
└── README.md
```

## Cara Menjalankan

```powershell
# (Opsional) Install dependensi jika belum tersedia
pip install -r requirements.txt

# Jalankan Streamlit
streamlit run app.py
```

Jika perintah `python` / `streamlit` tidak langsung dikenali di PATH Windows, gunakan Python langsung:

```powershell
C:\Users\user\AppData\Local\Python\bin\python.exe -m streamlit run app.py
```
