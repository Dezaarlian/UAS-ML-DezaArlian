"""Aplikasi Streamlit: Sistem Analisis & Prediksi Risiko Mortalitas Neonatal."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.model_utils import (
    FEATURE_INFO,
    TARGET_COL,
    compute_iqr_summary,
    explain_patient_factors,
    load_dataset,
    load_saved_best_model,
    run_notebook_benchmark,
)
from src.ui_components import (
    inject_css,
    render_factor_list,
    render_hero,
    render_kpi_card,
    render_pipeline_step,
    render_prediction_card,
)

st.set_page_config(
    page_title="Neonatal Mortality ML Dashboard — UAS ML",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

OUTCOME_COLORS = {"Alive": "#059669", "Died": "#DC2626"}
OUTCOME_SCALE = alt.Scale(domain=["Alive", "Died"], range=["#059669", "#DC2626"])


@st.cache_data(show_spinner=False)
def get_cached_data() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource(show_spinner="Memuat model Random Forest & evaluasi notebook...")
def get_cached_models_and_eval():
    df_raw = load_dataset()
    best_model, model_status = load_saved_best_model(df_raw)
    benchmark = run_notebook_benchmark(df_raw, saved_rf=best_model)
    return best_model, model_status, benchmark


df = get_cached_data()
best_model, model_status, benchmark = get_cached_models_and_eval()

df_display = df.copy()
df_display["Delivery_Complications_Clean"] = df_display["Delivery_Complications"].fillna("Unknown")

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 🩺 Neonatal ML Explorer")
    st.caption("Dashboard Interaktif berbasis `uas_DezaArlian.ipynb`")
    st.divider()

    st.markdown("**Status Artifak & Runtime**")
    st.success(f"Model aktif: **Random Forest**")
    st.markdown(
        f"""
        - **Berkas Model**: `{model_status['source']}`
        - **Mode Muat**: {model_status['mode']}
        - **scikit-learn**: `{model_status['sklearn_runtime']}`
        - **Dataset**: `500 baris × 8 kolom`
        """
    )
    st.divider()
    st.markdown("**Ringkasan Cepat Dataset**")
    alive_n = int((df[TARGET_COL] == "Alive").sum())
    died_n = int((df[TARGET_COL] == "Died").sum())
    st.write(f"• Alive: **{alive_n}** ({alive_n / len(df) * 100:.1f}%)")
    st.write(f"• Died: **{died_n}** ({died_n / len(df) * 100:.1f}%)")
    st.write(f"• Missing `Delivery_Complications`: **{df['Delivery_Complications'].isna().sum()}** (61.4%)")
    st.divider()
    st.info(
        "Model ini disusun untuk tujuan **akademik & eksplorasi UAS Machine Learning**, "
        "bukan sebagai alat keputusan klinis tanpa validasi medis eksternal."
    )

# --- HERO HEADER ---
render_hero(
    badge="UAS MACHINE LEARNING • KLASIFIKASI BINER NEONATAL",
    title="Analisis & Prediksi Risiko Mortalitas Neonatal",
    subtitle=(
        "Aplikasi interaktif yang mengintegrasikan dataset neonatal (500 observasi), "
        "pipeline Random Forest tersimpan (best_neonatal_mortality_model.joblib), "
        "pembanding Logistic Regression, serta seluruh metodologi dan temuan dari notebook uas_DezaArlian.ipynb."
    ),
)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Catatan Penting Klinis & Metodologis:</strong> Meskipun model Random Forest mencapai skor sangat tinggi pada
        pembagian holdout uji (Accuracy & F1 = 1.00 pada 100 data uji), dataset hanya berukuran 500 baris tanpa dokumentasi
        asal institusi dan tanpa validasi eksternal. Gunakan hasil prediksi sebagai bahan analisis risiko dan pembelajaran,
        bukan keputusan diagnosis medis mandiri.
    </div>
    """,
    unsafe_allow_html=True,
)

# --- TOP KPI ROW ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Total Observasi", "500 Baris", "7 fitur prediktor • 1 target biner")
with k2:
    render_kpi_card("Proporsi Target", "70.2% / 29.8%", "351 Alive vs 149 Died")
with k3:
    rf_row = benchmark["holdout_df"].loc[benchmark["holdout_df"]["Model"] == "Random Forest"].iloc[0]
    render_kpi_card("F1-Score (Test RF)", f"{rf_row['F1-Score (Died)']:.2f}", f"ROC-AUC: {rf_row['ROC-AUC']:.4f} • n=100")
with k4:
    rf_cv = benchmark["cv_df"].loc[benchmark["cv_df"]["Model"] == "Random Forest"].iloc[0]
    render_kpi_card(
        "5-Fold CV F1 (RF)",
        f"{rf_cv['f1 mean']:.4f}",
        f"Std: ±{rf_cv['f1 std']:.4f} pada 400 data latih",
    )

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

# --- MAIN NAVIGATION TABS ---
tab_sim, tab_overview, tab_eda, tab_eval, tab_ethics = st.tabs(
    [
        "🩺 Prediksi & Simulasi",
        "📘 Metodologi & Penjelasan Notebook",
        "📊 Eksplorasi Data (EDA)",
        "📈 Evaluasi & Feature Importance",
        "⚠️ Kesimpulan & Batasan Klinis",
    ]
)

# ==============================================================================
# TAB 1: INTERACTIVE PREDICTION & BATCH SCORING
# ==============================================================================
with tab_sim:
    st.subheader("Simulasi Prediksi Pasien Neonatal")
    st.caption(
        "Uji model `best_neonatal_mortality_model.joblib` secara langsung menggunakan profil klinis pasien tunggal "
        "atau unggah berkas CSV untuk prediksi batch."
    )

    mode_pred = st.radio(
        "Pilih Mode Prediksi",
        ["Simulasi Kasus Tunggal", "Prediksi Batch (Upload CSV)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode_pred == "Simulasi Kasus Tunggal":
        # Preset scenario helper
        presets = {
            "Kustom / Manual": None,
            "🟢 Profil Risiko Rendah (Cukup Bulan, Berat Normal)": {
                "Birth_Weight_kg": 3.25,
                "Gestational_Age_weeks": 39,
                "Maternal_Age_years": 27,
                "Antenatal_Visits": 7,
                "Delivery_Complications": "Unknown",
                "Place_of_Delivery": "Hospital",
                "Breastfeeding_Initiation_hrs": 2,
            },
            "🟡 Profil Perlu Pemantauan (Prematur Ringan, Komplikasi Unknown)": {
                "Birth_Weight_kg": 2.35,
                "Gestational_Age_weeks": 34,
                "Maternal_Age_years": 33,
                "Antenatal_Visits": 3,
                "Delivery_Complications": "Unknown",
                "Place_of_Delivery": "Clinic",
                "Breastfeeding_Initiation_hrs": 10,
            },
            "🔴 Profil Risiko Tinggi (Asfiksia + BBLR + Prematur)": {
                "Birth_Weight_kg": 1.85,
                "Gestational_Age_weeks": 31,
                "Maternal_Age_years": 38,
                "Antenatal_Visits": 1,
                "Delivery_Complications": "Asphyxia",
                "Place_of_Delivery": "Home",
                "Breastfeeding_Initiation_hrs": 18,
            },
        }

        if "sim_values" not in st.session_state:
            st.session_state["sim_values"] = presets["🟢 Profil Risiko Rendah (Cukup Bulan, Berat Normal)"].copy()

        preset_col1, preset_col2 = st.columns([2, 1])
        with preset_col1:
            selected_preset = st.selectbox(
                "Muat Skenario Contoh Cepat (Opsional):",
                list(presets.keys()),
                index=0,
                help="Pilih skenario contoh untuk mengisi form otomatis, lalu ubah nilai sesuai kebutuhan.",
            )
        with preset_col2:
            st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
            if st.button("Terapkan Skenario", width="stretch", disabled=(presets[selected_preset] is None)):
                st.session_state["sim_values"] = presets[selected_preset].copy()
                st.rerun()

        sv = st.session_state["sim_values"]

        col_form, col_result = st.columns([1.05, 1.15], gap="large")

        with col_form:
            with st.container(border=True):
                st.markdown("#### Input Parameter Klinis (7 Fitur)")
                c_a, c_b = st.columns(2)
                with c_a:
                    birth_weight = st.number_input(
                        "Berat Lahir (Birth_Weight_kg)",
                        min_value=0.50,
                        max_value=6.00,
                        value=float(sv["Birth_Weight_kg"]),
                        step=0.05,
                        help="Rentang dataset: 0.86 – 5.11 kg. Median: 2.81 kg.",
                    )
                    maternal_age = st.slider(
                        "Usia Ibu (Maternal_Age_years)",
                        min_value=15,
                        max_value=45,
                        value=int(sv["Maternal_Age_years"]),
                        help="Rentang dataset: 15 – 44 tahun.",
                    )
                    complications = st.selectbox(
                        "Komplikasi Persalinan (Delivery_Complications)",
                        options=["Unknown", "Asphyxia", "Sepsis", "Preeclampsia"],
                        index=["Unknown", "Asphyxia", "Sepsis", "Preeclampsia"].index(sv["Delivery_Complications"]),
                        help="Pada dataset, nilai kosong (61.4%) diperlakukan sebagai kategori 'Unknown', bukan 'No complication'.",
                    )

                with c_b:
                    gest_age = st.slider(
                        "Usia Kehamilan (Gestational_Age_weeks)",
                        min_value=26,
                        max_value=42,
                        value=int(sv["Gestational_Age_weeks"]),
                        help="Rentang dataset: 28 – 41 minggu.",
                    )
                    anc_visits = st.slider(
                        "Kunjungan Antenatal (Antenatal_Visits)",
                        min_value=0,
                        max_value=12,
                        value=int(sv["Antenatal_Visits"]),
                        help="Jumlah kunjungan ANC (dataset: 0 – 9).",
                    )
                    place = st.selectbox(
                        "Tempat Persalinan (Place_of_Delivery)",
                        options=["Hospital", "Clinic", "Home"],
                        index=["Hospital", "Clinic", "Home"].index(sv["Place_of_Delivery"]),
                    )

                bf_hrs = st.slider(
                    "Inisiasi Menyusui (Breastfeeding_Initiation_hrs)",
                    min_value=0,
                    max_value=24,
                    value=int(sv["Breastfeeding_Initiation_hrs"]),
                    help="Rentang dataset: 0 – 23 jam. Catatan notebook: variabel ini baru diketahui setelah kelahiran.",
                )
                st.caption(
                    "ℹ️ *Catatan temporal dari notebook*: `Breastfeeding_Initiation_hrs` baru diketahui setelah bayi lahir, "
                    "sehingga model ini merepresentasikan penilaian risiko setelah persalinan berlangsung."
                )

        # Build input DataFrame matching exact column names
        comp_val = np.nan if complications == "Unknown" else complications
        patient_dict = {
            "Birth_Weight_kg": birth_weight,
            "Gestational_Age_weeks": gest_age,
            "Maternal_Age_years": maternal_age,
            "Antenatal_Visits": anc_visits,
            "Delivery_Complications": comp_val,
            "Place_of_Delivery": place,
            "Breastfeeding_Initiation_hrs": bf_hrs,
        }
        input_df = pd.DataFrame([patient_dict])

        rf_prob_died = float(best_model.predict_proba(input_df)[0, 1])
        rf_pred = "Died" if rf_prob_died >= 0.5 else "Alive"
        lr_model = benchmark["models"]["Logistic Regression"]
        lr_prob_died = float(lr_model.predict_proba(input_df)[0, 1])

        with col_result:
            render_prediction_card(rf_prob_died, rf_pred, lr_prob_died)

            st.markdown("#### Analisis Faktor Kasus Ini")
            patient_explain_input = dict(patient_dict)
            patient_explain_input["Delivery_Complications"] = complications
            factors = explain_patient_factors(patient_explain_input, df)
            render_factor_list(factors)

        # Interactive "What-If" Sensitivity Explorer
        with st.expander("🔍 Simulasi Sensitivitas ('What-If' Berat Lahir & Komplikasi)", expanded=False):
            st.write(
                "Grafik di bawah memperlihatkan bagaimana probabilitas risiko kematian (Random Forest) berubah "
                "ketika **Birth_Weight_kg** divariasikan dari 1.0 kg hingga 4.5 kg pada seluruh kategori komplikasi, "
                "dengan usia kehamilan, lokasi persalinan, dan fitur lainnya tetap mengikuti input Anda saat ini."
            )
            weights_grid = np.round(np.linspace(1.0, 4.5, 36), 2)
            sens_rows = []
            for comp_opt in ["Unknown", "Asphyxia", "Sepsis", "Preeclampsia"]:
                grid_df = pd.DataFrame(
                    [
                        {
                            "Birth_Weight_kg": float(w),
                            "Gestational_Age_weeks": gest_age,
                            "Maternal_Age_years": maternal_age,
                            "Antenatal_Visits": anc_visits,
                            "Delivery_Complications": np.nan if comp_opt == "Unknown" else comp_opt,
                            "Place_of_Delivery": place,
                            "Breastfeeding_Initiation_hrs": bf_hrs,
                        }
                        for w in weights_grid
                    ]
                )
                probs = best_model.predict_proba(grid_df)[:, 1]
                for w, p in zip(weights_grid, probs):
                    sens_rows.append(
                        {
                            "Birth_Weight_kg": float(w),
                            "Komplikasi": comp_opt,
                            "Probabilitas_Died": float(p),
                        }
                    )
            sens_df = pd.DataFrame(sens_rows)
            sens_chart = (
                alt.Chart(sens_df)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("Birth_Weight_kg:Q", title="Berat Lahir (kg)"),
                    y=alt.Y("Probabilitas_Died:Q", title="Probabilitas Risiko (Died)", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Komplikasi:N", title="Komplikasi"),
                    tooltip=["Komplikasi", "Birth_Weight_kg", alt.Tooltip("Probabilitas_Died:Q", format=".1%")],
                )
                .properties(height=300)
            )
            threshold_rule = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
                strokeDash=[6, 4], color="#64748B"
            ).encode(y="y:Q")
            st.altair_chart(sens_chart + threshold_rule, width="stretch")

    else:
        st.markdown("#### Prediksi Batch via Upload CSV")
        required_cols = [
            "Birth_Weight_kg",
            "Gestational_Age_weeks",
            "Maternal_Age_years",
            "Antenatal_Visits",
            "Delivery_Complications",
            "Place_of_Delivery",
            "Breastfeeding_Initiation_hrs",
        ]
        sample_template = df[required_cols].head(10).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Contoh Template CSV (10 Baris dari Dataset)",
            data=sample_template,
            file_name="contoh_input_neonatal.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Unggah berkas CSV dengan 7 kolom fitur prediktor", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing_cols = [c for c in required_cols if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Kolom wajib tidak ditemukan pada CSV: {', '.join(missing_cols)}")
            else:
                X_batch = batch_df[required_cols].copy()
                probs = best_model.predict_proba(X_batch)[:, 1]
                preds = np.where(probs >= 0.5, "Died", "Alive")
                out_df = batch_df.copy()
                out_df["Prediksi_Outcome"] = preds
                out_df["Probabilitas_Died"] = np.round(probs, 4)
                out_df["Kategori_Risiko"] = pd.cut(
                    probs,
                    bins=[-0.01, 0.25, 0.50, 1.01],
                    labels=["Rendah (<25%)", "Sedang (25–50%)", "Tinggi (>=50%)"],
                )

                b1, b2, b3 = st.columns(3)
                b1.metric("Total Baris Diprediksi", len(out_df))
                b2.metric("Prediksi Alive", int((preds == "Alive").sum()))
                b3.metric("Prediksi Died (Risiko Tinggi)", int((preds == "Died").sum()))

                st.dataframe(out_df, width="stretch")
                st.download_button(
                    label="⬇️ Unduh Hasil Prediksi (.csv)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_neonatal.csv",
                    mime="text/csv",
                )

# ==============================================================================
# TAB 2: METHODOLOGY & NOTEBOOK EXPLANATION
# ==============================================================================
with tab_overview:
    st.subheader("Alur Kerja & Penjelasan Lengkap Notebook (`uas_DezaArlian.ipynb`)")
    st.write(
        "Halaman ini merangkum seluruh tahapan analisis data, keputusan preprocessing, pemodelan, "
        "dan validasi yang ditulis dalam notebook UAS Machine Learning."
    )

    # 5-step pipeline visual
    p1, p2, p3, p4, p5 = st.columns(5)
    with p1:
        render_pipeline_step(
            "Tahap 1",
            "Data Understanding",
            "500 baris, 8 kolom (5 numerik, 2 kategorikal, 1 target biner Alive/Died). 0 duplikat penuh.",
        )
    with p2:
        render_pipeline_step(
            "Tahap 2",
            "Missing Value",
            "307 nilai kosong (61.4%) pada Delivery_Complications diisi 'Unknown', bukan 'No complication'.",
        )
    with p3:
        render_pipeline_step(
            "Tahap 3",
            "Outlier & Scaling",
            "4 outlier Birth_Weight_kg dipertahankan; RobustScaler untuk LR, tanpa scaling untuk RF.",
        )
    with p4:
        render_pipeline_step(
            "Tahap 4",
            "Split & Modeling",
            "Stratified split 80:20 (400 latih, 100 uji). Logistic Regression (baseline) vs Random Forest.",
        )
    with p5:
        render_pipeline_step(
            "Tahap 5",
            "Evaluasi & Ekspor",
            "Holdout test + 5-Fold Stratified CV + Permutation Importance. Model RF disimpan (.joblib).",
        )

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. Pemahaman Data & Catatan Sumber</h4>
                <p>
                    Dataset terdiri atas <strong>500 observasi</strong> dengan distribusi target <strong>351 Alive (70.2%)</strong>
                    dan <strong>149 Died (29.8%)</strong>. Berkas CSV tidak menyertakan keterangan institusi pengumpul data,
                    definisi operasional tiap variabel, maupun waktu pasti pencatatan tiap fitur, sehingga analisis tetap
                    berpegang ketat pada bukti yang ada di data tanpa mengasumsikan asal-usul eksternal.
                </p>
                <p>
                    Target dikodekan menjadi klasifikasi biner dengan kelas positif <strong>1 = Died</strong> dan
                    <strong>0 = Alive</strong>, sehingga metrik Precision, Recall, dan F1 berfokus pada kemampuan model
                    mendeteksi kasus kematian neonatal berisiko tinggi.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>2. Keputusan Preprocessing (Dan Dampaknya Jika Diabaikan)</h4>
                <ul>
                    <li><strong>Missing Value (61.4% pada Delivery_Complications):</strong> Jika baris kosong dihapus, 307 dari 500 data hilang dan komposisi kelas rusak. Jika diisi 'No complication', muncul asumsi tak berdasar. Solusi notebook: isi sebagai kategori <code>Unknown</code>.</li>
                    <li><strong>Outlier Numerik (IQR 1.5×):</strong> Ditemukan 4 nilai ekstrem pada <code>Birth_Weight_kg</code> (0.86, 4.43, 4.65, 5.11 kg). Nilai tidak dihapus karena dapat mencerminkan kondisi neonatal nyata yang kritis; <code>RobustScaler</code> dipilih agar Logistic Regression tahan terhadap ekstrem.</li>
                    <li><strong>Encoding Kategorikal:</strong> Menggunakan <code>OneHotEncoder(handle_unknown="ignore")</code> alih-alih label encoding agar tidak tercipta urutan semu (mis. <em>Hospital &gt; Clinic</em>).</li>
                    <li><strong>Imputasi Numerik:</strong> Meskipun 5 fitur numerik saat ini lengkap, <code>SimpleImputer(strategy="median")</code> tetap dipasang di pipeline agar tangguh saat menerima data baru.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. Strategi Pemodelan: Dua Algoritma Komplementer</h4>
                <p>
                    <strong>Model 1 — Logistic Regression (Baseline Interpretable):</strong><br>
                    Parameter: <code>C=1.0</code>, <code>solver="liblinear"</code>, <code>max_iter=3000</code>,
                    <code>class_weight="balanced"</code>. Menggunakan median imputation + <code>RobustScaler</code> + One-Hot Encoding.
                    Cocok sebagai pembanding linear yang mudah dijelaskan arah pengaruh log-odds-nya.
                </p>
                <p>
                    <strong>Model 2 — Random Forest Classifier (Model Terpilih):</strong><br>
                    Parameter: <code>n_estimators=150</code>, <code>max_depth=None</code>, <code>min_samples_split=4</code>,
                    <code>min_samples_leaf=2</code>, <code>max_features="sqrt"</code>, <code>class_weight="balanced_subsample"</code>.
                    Mampu menangkap interaksi non-linear antarfitur (mis. kombinasi berat lahir rendah, usia gestasi pendek,
                    dan komplikasi persalinan) tanpa memerlukan scaling numerik.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>4. Pembobotan Kelas & Kriteria Pemilihan Model</h4>
                <p>
                    Karena proporsi kelas <em>Died</em> lebih kecil (29.8%), kedua model diberi bobot kelas seimbang
                    (<code>balanced</code> / <code>balanced_subsample</code>) agar tidak bias memprediksi kelas mayoritas <em>Alive</em>.
                </p>
                <p>
                    Model terbaik dipilih berdasarkan <strong>F1-Score kelas Died pada data uji (holdout 20%, n=100)</strong>
                    untuk menyeimbangkan Precision dan Recall pada kasus berisiko tinggi, lalu disimpan menggunakan
                    <code>joblib.dump()</code> sebagai <code>best_neonatal_mortality_model.joblib</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Kamus Variabel & Ringkasan Fitur")
    st.dataframe(pd.DataFrame(FEATURE_INFO), width="stretch", hide_index=True)

# ==============================================================================
# TAB 3: INTERACTIVE EDA
# ==============================================================================
with tab_eda:
    st.subheader("Eksplorasi Data Interaktif (500 Observasi)")
    st.caption("Gunakan filter di bawah untuk meninjau pola distribusi fitur, tingkat mortalitas per kategori, serta outlier IQR.")

    f1, f2, f3 = st.columns(3)
    with f1:
        sel_outcomes = st.multiselect(
            "Filter Outcome", options=["Alive", "Died"], default=["Alive", "Died"]
        )
    with f2:
        comp_opts = ["Unknown", "Asphyxia", "Sepsis", "Preeclampsia"]
        sel_comps = st.multiselect("Filter Komplikasi", options=comp_opts, default=comp_opts)
    with f3:
        place_opts = ["Hospital", "Clinic", "Home"]
        sel_places = st.multiselect("Filter Tempat Persalinan", options=place_opts, default=place_opts)

    filtered_df = df_display[
        df_display[TARGET_COL].isin(sel_outcomes)
        & df_display["Delivery_Complications_Clean"].isin(sel_comps)
        & df_display["Place_of_Delivery"].isin(sel_places)
    ]

    st.write(f"Menampilkan **{len(filtered_df)}** dari **{len(df_display)}** baris data.")

    if len(filtered_df) == 0:
        st.warning("Tidak ada data yang sesuai dengan kombinasi filter saat ini.")
    else:
        c_eda1, c_eda2 = st.columns(2, gap="large")

        with c_eda1:
            st.markdown("##### Proporsi Mortalitas per Komplikasi Persalinan")
            comp_summary = (
                filtered_df.groupby("Delivery_Complications_Clean")[TARGET_COL]
                .agg(
                    Total="size",
                    Died=lambda s: int((s == "Died").sum()),
                    Alive=lambda s: int((s == "Alive").sum()),
                )
                .reset_index()
            )
            comp_summary["Persen_Died"] = (comp_summary["Died"] / comp_summary["Total"] * 100).round(2)
            comp_melt = comp_summary.melt(
                id_vars=["Delivery_Complications_Clean", "Total", "Persen_Died"],
                value_vars=["Alive", "Died"],
                var_name="Outcome",
                value_name="Jumlah",
            )
            chart_comp = (
                alt.Chart(comp_melt)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Delivery_Complications_Clean:N", sort="-x", title="Komplikasi Persalinan"),
                    x=alt.X("Jumlah:Q", title="Jumlah Kasus"),
                    color=alt.Color("Outcome:N", scale=OUTCOME_SCALE, title="Outcome"),
                    tooltip=[
                        alt.Tooltip("Delivery_Complications_Clean:N", title="Komplikasi"),
                        "Outcome",
                        "Jumlah",
                        alt.Tooltip("Persen_Died:Q", title="% Died di Kategori"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_comp, width="stretch")
            st.dataframe(
                comp_summary.rename(columns={"Delivery_Complications_Clean": "Delivery_Complications"}),
                width="stretch",
                hide_index=True,
            )

        with c_eda2:
            st.markdown("##### Hubungan Berat Lahir vs Usia Kehamilan")
            scatter = (
                alt.Chart(filtered_df)
                .mark_circle(size=70, opacity=0.78)
                .encode(
                    x=alt.X("Gestational_Age_weeks:Q", title="Usia Kehamilan (minggu)", scale=alt.Scale(zero=False)),
                    y=alt.Y("Birth_Weight_kg:Q", title="Berat Lahir (kg)", scale=alt.Scale(zero=False)),
                    color=alt.Color(f"{TARGET_COL}:N", scale=OUTCOME_SCALE, title="Outcome"),
                    tooltip=[
                        "Birth_Weight_kg",
                        "Gestational_Age_weeks",
                        alt.Tooltip("Delivery_Complications_Clean:N", title="Komplikasi"),
                        "Place_of_Delivery",
                        TARGET_COL,
                    ],
                )
                .properties(height=280)
                .interactive()
            )
            st.altair_chart(scatter, width="stretch")

            place_summary = (
                filtered_df.groupby("Place_of_Delivery")[TARGET_COL]
                .agg(
                    Total="size",
                    Died=lambda s: int((s == "Died").sum()),
                )
                .reset_index()
            )
            place_summary["Persen_Died"] = (place_summary["Died"] / place_summary["Total"] * 100).round(2)
            st.dataframe(place_summary, width="stretch", hide_index=True)

        st.markdown("##### Distribusi Fitur Numerik berdasarkan Outcome")
        num_choice = st.selectbox(
            "Pilih fitur numerik untuk dibandingkan:",
            [
                "Birth_Weight_kg",
                "Gestational_Age_weeks",
                "Maternal_Age_years",
                "Antenatal_Visits",
                "Breastfeeding_Initiation_hrs",
            ],
        )
        hist_chart = (
            alt.Chart(filtered_df)
            .mark_bar(opacity=0.65)
            .encode(
                x=alt.X(f"{num_choice}:Q", bin=alt.Bin(maxbins=22), title=num_choice),
                y=alt.Y("count()", stack=None, title="Frekuensi"),
                color=alt.Color(f"{TARGET_COL}:N", scale=OUTCOME_SCALE, title="Outcome"),
                tooltip=[TARGET_COL, "count()"],
            )
            .properties(height=260)
        )
        st.altair_chart(hist_chart, width="stretch")

    st.divider()
    st.markdown("#### Analisis Outlier IQR (Sesuai Cell 8 Notebook)")
    iqr_df, bw_outlier_rows = compute_iqr_summary(df)
    st.dataframe(iqr_df, width="stretch", hide_index=True)
    with st.expander("Lihat 4 Baris Ekstrem pada Birth_Weight_kg (Indeks 179, 209, 262, 478)"):
        st.dataframe(bw_outlier_rows, width="stretch")

    with st.expander("Lihat Data Mentah Terfilter"):
        st.dataframe(filtered_df.drop(columns=["Delivery_Complications_Clean"]), width="stretch")

# ==============================================================================
# TAB 4: MODEL EVALUATION & EXPLAINABILITY
# ==============================================================================
with tab_eval:
    st.subheader("Performa Model & Interpretabilitas Fitur")
    st.caption(
        "Seluruh angka di bawah dihitung langsung dari pembagian data latih/uji notebook (80:20, `random_state=42`, stratified) "
        "serta 5-fold Stratified Cross-Validation pada data latih."
    )

    ev_col1, ev_col2 = st.columns([1.15, 0.85], gap="large")
    with ev_col1:
        st.markdown("#### 1. Evaluasi Holdout Test Set (n = 100: 70 Alive, 30 Died)")
        holdout_fmt = benchmark["holdout_df"].copy()
        for col in ["Accuracy", "Precision (Died)", "Recall (Died)", "F1-Score (Died)", "ROC-AUC"]:
            holdout_fmt[col] = holdout_fmt[col].round(4)
        st.dataframe(holdout_fmt, width="stretch", hide_index=True)

        st.markdown("#### 2. 5-Fold Stratified Cross-Validation (Data Latih, n = 400)")
        cv_fmt = benchmark["cv_df"].copy()
        for col in cv_fmt.columns:
            if col != "Model":
                cv_fmt[col] = cv_fmt[col].round(4)
        st.dataframe(cv_fmt, width="stretch", hide_index=True)

    with ev_col2:
        st.markdown("#### Kurva ROC (Holdout Test Set)")
        roc_chart = (
            alt.Chart(benchmark["roc_df"])
            .mark_line(strokeWidth=2.8)
            .encode(
                x=alt.X("FPR:Q", title="False Positive Rate (1 - Specificity)"),
                y=alt.Y("TPR:Q", title="True Positive Rate (Recall)"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=["Logistic Regression", "Random Forest"],
                        range=["#0284C7", "#0F766E"],
                    ),
                ),
                tooltip=["Model", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
            )
            .properties(height=280)
        )
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            strokeDash=[5, 5], color="#94A3B8"
        ).encode(x="x:Q", y="y:Q")
        st.altair_chart(roc_chart + diag, width="stretch")

    st.markdown("#### 3. Confusion Matrix (Holdout Test Set)")
    cm_c1, cm_c2 = st.columns(2, gap="large")
    for col_box, m_name in zip([cm_c1, cm_c2], ["Logistic Regression", "Random Forest"]):
        cm = benchmark["conf_matrices"][m_name]
        cm_rows = []
        labels = ["Alive", "Died"]
        for i, actual_lbl in enumerate(labels):
            for j, pred_lbl in enumerate(labels):
                cm_rows.append({"Aktual": actual_lbl, "Prediksi": pred_lbl, "Jumlah": int(cm[i, j])})
        cm_df = pd.DataFrame(cm_rows)

        with col_box:
            st.markdown(f"**{m_name}**")
            base_cm = alt.Chart(cm_df).encode(
                x=alt.X("Prediksi:N", sort=labels, title="Prediksi Model"),
                y=alt.Y("Aktual:N", sort=labels, title="Label Aktual"),
            )
            rect = base_cm.mark_rect(cornerRadius=6).encode(
                color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
                tooltip=["Aktual", "Prediksi", "Jumlah"],
            )
            text = base_cm.mark_text(fontSize=20, fontWeight="bold").encode(
                text="Jumlah:Q",
                color=alt.condition(alt.datum.Jumlah > 35, alt.value("white"), alt.value("#0F172A")),
            )
            st.altair_chart((rect + text).properties(height=230), width="stretch")

    st.divider()
    st.markdown("#### 4. Analisis Fitur Paling Berpengaruh (Permutation Importance & Gini)")
    st.caption(
        "Permutation Importance mengukur rata-rata penurunan F1-Score kelas `Died` pada data uji ketika nilai satu fitur "
        "diacak (n_repeats = 5). Ini menunjukkan kontribusi fitur pada model, bukan bukti sebab-akibat."
    )

    imp_c1, imp_c2 = st.columns(2, gap="large")
    with imp_c1:
        perm_model_choice = st.radio(
            "Model untuk Permutation Importance:",
            ["Random Forest", "Logistic Regression"],
            horizontal=True,
        )
        perm_df = benchmark["perm_tables"][perm_model_choice]
        perm_chart = (
            alt.Chart(perm_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#0F766E")
            .encode(
                y=alt.Y("Fitur:N", sort="-x", title=None),
                x=alt.X("Rata-rata Penurunan F1:Q", title="Penurunan F1 saat Fitur Diacak"),
                tooltip=[
                    "Fitur",
                    alt.Tooltip("Rata-rata Penurunan F1:Q", format=".4f"),
                    alt.Tooltip("Simpangan Baku:Q", format=".4f"),
                ],
            )
            .properties(height=270)
        )
        st.altair_chart(perm_chart, width="stretch")
        st.dataframe(perm_df.round(4), width="stretch", hide_index=True)

    with imp_c2:
        st.markdown("**Random Forest Feature Importance (Gini / Mean Decrease Impurity)**")
        gini_df = benchmark["rf_gini_df"]
        gini_chart = (
            alt.Chart(gini_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#0284C7")
            .encode(
                y=alt.Y("Fitur Tertransformasi:N", sort="-x", title=None),
                x=alt.X("Importance (Gini):Q", title="Proporsi Importance"),
                tooltip=["Fitur Tertransformasi", alt.Tooltip("Importance (Gini):Q", format=".4f")],
            )
            .properties(height=270)
        )
        st.altair_chart(gini_chart, width="stretch")
        st.dataframe(gini_df.round(4), width="stretch", hide_index=True)

# ==============================================================================
# TAB 5: CONCLUSION, ETHICS & DEPLOYMENT NOTES
# ==============================================================================
with tab_ethics:
    st.subheader("Kesimpulan, Interpretasi Etis & Catatan Penerapan")
    st.write(
        "Bagian ini menyajikan poin kritis dari Bagian 7 notebook `uas_DezaArlian.ipynb` mengenai kesiapan model "
        "dan risiko kesalahan klasifikasi dalam konteks layanan kesehatan."
    )

    e1, e2 = st.columns(2, gap="large")
    with e1:
        st.markdown(
            """
            <div class="info-card">
                <h4>Temuan Utama Pemodelan</h4>
                <ul>
                    <li><strong>Model Terbaik:</strong> Random Forest memperoleh Accuracy, Precision, Recall, dan F1-Score sebesar <strong>1.00</strong> pada holdout test set (n=100), mengungguli Logistic Regression (Accuracy 0.96, F1 kelas Died 0.9333).</li>
                    <li><strong>Validasi Silang:</strong> Pada 5-Fold Stratified CV data latih (n=400), Random Forest tetap stabil dengan rata-rata Accuracy <strong>0.9975 (±0.0050)</strong> dan F1 <strong>0.9957 (±0.0085)</strong>.</li>
                    <li><strong>3 Penggerak Utama:</strong> <code>Delivery_Complications</code> (penurunan F1 0.4609), <code>Birth_Weight_kg</code> (0.3487), dan <code>Gestational_Age_weeks</code> (0.3291).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>Risiko Kesalahan Prediksi (Asimetri Dampak Klinis)</h4>
                <ul>
                    <li><strong>False Negative (Bayi berisiko tinggi diprediksi Alive):</strong> Risiko paling berbahaya secara klinis karena dapat menyebabkan pemantauan atau intervensi medis darurat terlambat diberikan.</li>
                    <li><strong>False Positive (Bayi sehat diprediksi Died):</strong> Dapat memicu kecemasan orang tua dan alokasi sumber daya perawatan intensif yang tidak diperlukan.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with e2:
        st.markdown(
            """
            <div class="info-card">
                <h4>Mengapa Skor 1.00 Harus Disikapi Hati-hati?</h4>
                <ul>
                    <li>Ukuran sampel relatif kecil (<strong>500 baris</strong>; hanya 100 baris pada test set).</li>
                    <li><strong>61.4% nilai kosong</strong> pada <code>Delivery_Complications</code> tidak terdokumentasi alasannya.</li>
                    <li>Asal-usul institusi dan definisi operasional dataset tidak tersedia dalam berkas CSV.</li>
                    <li>Belum ada uji validasi eksternal pada rumah sakit, wilayah, atau periode waktu berbeda.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>Catatan Waktu Prediksi & Syarat Menuju Produksi Klinis</h4>
                <p>
                    <strong>Kebocoran Waktu Fitur:</strong> <code>Breastfeeding_Initiation_hrs</code> baru diketahui
                    <em>setelah</em> persalinan. Jika sistem ditujukan untuk skrining <em>sebelum/saat persalinan</em>,
                    fitur ini wajib dikeluarkan dari model.
                </p>
                <p>
                    <strong>Syarat Kelayakan Klinis:</strong> Verifikasi sumber data, pengumpulan dataset berskala besar dan representatif,
                    validasi eksternal/prospektif, kalibrasi probabilitas, audit bias antar-kelompok demografis,
                    serta pengawasan penuh oleh tenaga medis (<em>clinician-in-the-loop</em>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
