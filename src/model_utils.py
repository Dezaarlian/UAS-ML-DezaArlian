"""Utilities for loading data, loading/verifying the saved model, and reproducing notebook evaluations."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
import sklearn.compose._column_transformer as _ct
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

RANDOM_STATE = 42
TARGET_COL = "Neonatal_Outcome"
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_CANDIDATES = [
    BASE_DIR / "neonatal_mortality_dataset (2) - neonatal_mortality_dataset (2).csv",
    BASE_DIR / "neonatal_mortality_dataset.csv",
]
MODEL_PATH = BASE_DIR / "best_neonatal_mortality_model.joblib"

FEATURE_INFO = [
    {
        "Fitur": "Birth_Weight_kg",
        "Tipe": "Numerik (float)",
        "Rentang Dataset": "0.86 – 5.11 kg",
        "Missing": "0 (0.0%)",
        "Catatan": "Berat lahir bayi. Memiliki 4 outlier IQR [0.86, 4.43, 4.65, 5.11]; dipertahankan karena relevan secara klinis.",
    },
    {
        "Fitur": "Gestational_Age_weeks",
        "Tipe": "Numerik (int)",
        "Rentang Dataset": "28 – 41 minggu",
        "Missing": "0 (0.0%)",
        "Catatan": "Usia kehamilan saat lahir. Prematur (<37 minggu) berkorelasi erat dengan risiko kematian neonatal.",
    },
    {
        "Fitur": "Maternal_Age_years",
        "Tipe": "Numerik (int)",
        "Rentang Dataset": "15 – 44 tahun",
        "Missing": "0 (0.0%)",
        "Catatan": "Usia ibu saat melahirkan.",
    },
    {
        "Fitur": "Antenatal_Visits",
        "Tipe": "Numerik (int)",
        "Rentang Dataset": "0 – 9 kunjungan",
        "Missing": "0 (0.0%)",
        "Catatan": "Jumlah kunjungan pemeriksaan kehamilan (ANC).",
    },
    {
        "Fitur": "Delivery_Complications",
        "Tipe": "Kategorikal",
        "Rentang Dataset": "Unknown (NaN), Sepsis, Asphyxia, Preeclampsia",
        "Missing": "307 (61.4%)",
        "Catatan": "Nilai kosong tidak diasumsikan 'tidak ada komplikasi', melainkan diisi kategori 'Unknown'.",
    },
    {
        "Fitur": "Place_of_Delivery",
        "Tipe": "Kategorikal",
        "Rentang Dataset": "Hospital, Clinic, Home",
        "Missing": "0 (0.0%)",
        "Catatan": "Lokasi persalinan. Di-encode dengan OneHotEncoder agar tidak muncul urutan semu.",
    },
    {
        "Fitur": "Breastfeeding_Initiation_hrs",
        "Tipe": "Numerik (int)",
        "Rentang Dataset": "0 – 23 jam",
        "Missing": "0 (0.0%)",
        "Catatan": "Waktu inisiasi menyusui setelah lahir. Catatan penting: baru diketahui pasca-persalinan.",
    },
]


def resolve_dataset_path() -> Path:
    """Locate the neonatal mortality CSV dataset in the project root."""
    for path in DATASET_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Dataset CSV tidak ditemukan di folder proyek. Pastikan file "
        "'neonatal_mortality_dataset (2) - neonatal_mortality_dataset (2).csv' tersedia."
    )


def load_dataset() -> pd.DataFrame:
    """Load the raw dataset as a DataFrame."""
    return pd.read_csv(resolve_dataset_path())


def _patch_legacy_sklearn_objects(pipeline_obj: Any) -> Any:
    """Patch minor internal attributes when unpickling sklearn 1.6.x pipelines under newer sklearn."""
    if not hasattr(pipeline_obj, "named_steps"):
        return pipeline_obj
    prep = pipeline_obj.named_steps.get("preprocess")
    if prep is not None and hasattr(prep, "named_transformers_"):
        num_tr = prep.named_transformers_.get("num")
        if isinstance(num_tr, SimpleImputer) and not hasattr(num_tr, "_fill_dtype"):
            if hasattr(num_tr, "_fit_dtype"):
                num_tr._fill_dtype = num_tr._fit_dtype
        elif isinstance(num_tr, Pipeline):
            imp = num_tr.named_steps.get("imputer")
            if isinstance(imp, SimpleImputer) and not hasattr(imp, "_fill_dtype") and hasattr(imp, "_fit_dtype"):
                imp._fill_dtype = imp._fit_dtype

        cat_tr = prep.named_transformers_.get("cat")
        if isinstance(cat_tr, Pipeline):
            imp = cat_tr.named_steps.get("imputer")
            if isinstance(imp, SimpleImputer) and not hasattr(imp, "_fill_dtype") and hasattr(imp, "_fit_dtype"):
                imp._fill_dtype = imp._fit_dtype
    return pipeline_obj


def _build_pipelines(numeric_features: list[str], categorical_features: list[str]) -> dict[str, Pipeline]:
    """Construct the exact Logistic Regression & Random Forest pipelines defined in uas_DezaArlian.ipynb."""
    preprocessor_lr = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    preprocessor_rf = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    return {
        "Logistic Regression": Pipeline(
            [
                ("preprocess", preprocessor_lr),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        solver="liblinear",
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", preprocessor_rf),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=None,
                        min_samples_split=4,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def load_saved_best_model(df: pd.DataFrame) -> tuple[Pipeline, dict[str, str]]:
    """
    Load best_neonatal_mortality_model.joblib safely.
    Includes compatibility shims for sklearn 1.6.1 -> 1.9.x unpickling and falls back to
    retraining the exact notebook pipeline if unpickling fails.
    """
    status = {
        "source": str(MODEL_PATH.name),
        "sklearn_runtime": sklearn.__version__,
        "mode": "Artifak .joblib Asli (Compat Shim)",
    }

    if MODEL_PATH.exists():
        try:
            if not hasattr(_ct, "_RemainderColsList"):
                _ct._RemainderColsList = type("_RemainderColsList", (list,), {})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = joblib.load(MODEL_PATH)
                model = _patch_legacy_sklearn_objects(model)
                # Sanity inference check on 1 row
                sample_x = df.drop(columns=[TARGET_COL]).iloc[[0]]
                _ = model.predict_proba(sample_x)
                return model, status
        except Exception as exc:
            status["mode"] = f"Fallback Re-train Notebook ({type(exc).__name__})"

    # Fallback: exact notebook pipeline
    X = df.drop(columns=TARGET_COL)
    y = (df[TARGET_COL] == "Died").astype(int)
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    rf = _build_pipelines(num_cols, cat_cols)["Random Forest"]
    rf.fit(X_train, y_train)
    status["source"] = "Pipeline Random Forest (uas_DezaArlian.ipynb)"
    return rf, status


def run_notebook_benchmark(df: pd.DataFrame, saved_rf: Pipeline | None = None) -> dict[str, Any]:
    """
    Reproduce the exact evaluation suite from uas_DezaArlian.ipynb:
    - Stratified 80/20 split (random_state=42)
    - Holdout metrics for Logistic Regression & Random Forest
    - Confusion matrices & ROC curve coordinates
    - 5-fold Stratified Cross-Validation on training set
    - Permutation importance (F1) on test set
    - Tree feature importances for Random Forest
    """
    X = df.drop(columns=TARGET_COL)
    y = (df[TARGET_COL] == "Died").astype(int)

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    models = _build_pipelines(numeric_features, categorical_features)
    for name, pipe in models.items():
        if name == "Random Forest" and saved_rf is not None:
            models[name] = saved_rf
        else:
            pipe.fit(X_train, y_train)

    holdout_rows = []
    conf_matrices = {}
    roc_points = []
    perm_tables = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        conf_matrices[name] = cm

        holdout_rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision (Died)": precision_score(y_test, y_pred, zero_division=0),
                "Recall (Died)": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score (Died)": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        for f_val, t_val in zip(fpr, tpr):
            roc_points.append({"Model": name, "FPR": float(f_val), "TPR": float(t_val)})

        perm = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="f1",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        perm_tables[name] = (
            pd.DataFrame(
                {
                    "Fitur": X.columns,
                    "Rata-rata Penurunan F1": perm.importances_mean,
                    "Simpangan Baku": perm.importances_std,
                }
            )
            .sort_values("Rata-rata Penurunan F1", ascending=False)
            .reset_index(drop=True)
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    cv_rows = []
    # For CV, fit fresh pipelines on each fold so CV remains unbiased
    cv_pipelines = _build_pipelines(numeric_features, categorical_features)
    for name, pipe in cv_pipelines.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        row: dict[str, Any] = {"Model": name}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"{metric} mean"] = float(vals.mean())
            row[f"{metric} std"] = float(vals.std())
        cv_rows.append(row)

    # Extract Random Forest Gini importances mapped to transformed feature names
    rf_pipe = models["Random Forest"]
    ohe = rf_pipe.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
    cat_names = ohe.get_feature_names_out(categorical_features).tolist()
    all_transformed_names = numeric_features + cat_names
    rf_gini_df = (
        pd.DataFrame(
            {
                "Fitur Tertransformasi": all_transformed_names,
                "Importance (Gini)": rf_pipe.named_steps["model"].feature_importances_,
            }
        )
        .sort_values("Importance (Gini)", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "models": models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "holdout_df": pd.DataFrame(holdout_rows),
        "cv_df": pd.DataFrame(cv_rows),
        "conf_matrices": conf_matrices,
        "roc_df": pd.DataFrame(roc_points),
        "perm_tables": perm_tables,
        "rf_gini_df": rf_gini_df,
    }


def compute_iqr_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute IQR outlier summary table and rows outside IQR for Birth_Weight_kg."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    rows = []
    for col in numeric_cols:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        vals = [round(float(v), 2) for v in df.loc[mask, col].tolist()]
        rows.append(
            {
                "Fitur": col,
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "IQR": round(iqr, 4),
                "Batas Bawah": round(lower, 4),
                "Batas Atas": round(upper, 4),
                "Jumlah Outlier": int(mask.sum()),
                "Nilai Ekstrem": ", ".join(map(str, vals)) if vals else "—",
            }
        )

    bw_q1 = df["Birth_Weight_kg"].quantile(0.25)
    bw_q3 = df["Birth_Weight_kg"].quantile(0.75)
    bw_iqr = bw_q3 - bw_q1
    lo, hi = bw_q1 - 1.5 * bw_iqr, bw_q3 + 1.5 * bw_iqr
    bw_outliers = df.loc[(df["Birth_Weight_kg"] < lo) | (df["Birth_Weight_kg"] > hi)].copy()
    bw_outliers["Delivery_Complications"] = bw_outliers["Delivery_Complications"].fillna("Unknown")

    return pd.DataFrame(rows), bw_outliers


def explain_patient_factors(patient: dict[str, Any], df: pd.DataFrame) -> list[dict[str, str]]:
    """
    Generate transparent clinical & data-driven observations for a single patient input
    relative to the dataset statistics and complication rates in uas_DezaArlian.ipynb.
    """
    factors = []
    comp = patient["Delivery_Complications"]
    if pd.isna(comp) or comp == "Unknown":
        factors.append(
            {
                "level": "info",
                "title": "Komplikasi Persalinan: Unknown",
                "detail": "Pada dataset, 307 kasus (61.4%) berlabel Unknown dengan tingkat kematian historis 12.38%.",
            }
        )
    elif comp in ("Asphyxia", "Sepsis"):
        rate = "72.37%" if comp == "Asphyxia" else "68.83%"
        factors.append(
            {
                "level": "high",
                "title": f"Komplikasi Kritis: {comp}",
                "detail": f"Fitur paling berpengaruh pada model (penurunan F1 tertinggi). Tingkat kematian historis pada kategori {comp} di dataset mencapai {rate}.",
            }
        )
    else:
        factors.append(
            {
                "level": "low",
                "title": "Komplikasi: Preeclampsia",
                "detail": "Pada dataset latih (40 kasus), proporsi kematian neonatal pada kategori Preeclampsia tercatat 7.50%.",
            }
        )

    bw = float(patient["Birth_Weight_kg"])
    if bw < 1.18 or bw > 4.39:
        factors.append(
            {
                "level": "warn",
                "title": f"Berat Lahir Ekstrem (Outlier IQR): {bw:.2f} kg",
                "detail": "Berada di luar batas IQR dataset (1.18 – 4.39 kg). Berat lahir sangat rendah (<2.5 kg) merupakan pendorong risiko utama pada Random Forest.",
            }
        )
    elif bw < 2.50:
        factors.append(
            {
                "level": "high",
                "title": f"Berat Badan Lahir Rendah (BBLR): {bw:.2f} kg",
                "detail": "Di bawah ambang klinis 2.50 kg (dan di bawah median dataset 2.81 kg), meningkatkan probabilitas kelas Died.",
            }
        )
    else:
        factors.append(
            {
                "level": "low",
                "title": f"Berat Lahir Normal/Adekuat: {bw:.2f} kg",
                "detail": "Berada di rentang >= 2.50 kg (median dataset: 2.81 kg).",
            }
        )

    ga = int(patient["Gestational_Age_weeks"])
    if ga < 32:
        factors.append(
            {
                "level": "high",
                "title": f"Sangat Prematur: {ga} minggu",
                "detail": "Usia kehamilan < 32 minggu merupakan faktor risiko utama ketiga menurut permutation importance.",
            }
        )
    elif ga < 37:
        factors.append(
            {
                "level": "warn",
                "title": f"Prematur Moderat/Akhir: {ga} minggu",
                "detail": "Di bawah usia cukup bulan (37 minggu). Perlu dipantau bersama berat lahir dan komplikasi.",
            }
        )
    else:
        factors.append(
            {
                "level": "low",
                "title": f"Cukup Bulan (Aterm): {ga} minggu",
                "detail": "Usia kehamilan >= 37 minggu (median dataset: 34 minggu).",
            }
        )

    place = patient["Place_of_Delivery"]
    place_death_rate = (
        (df.loc[df["Place_of_Delivery"] == place, TARGET_COL] == "Died").mean() * 100
    )
    factors.append(
        {
            "level": "info",
            "title": f"Lokasi Persalinan: {place}",
            "detail": f"Tingkat kematian historis pada lokasi {place} di dataset sebesar {place_death_rate:.1f}%.",
        }
    )

    return factors
