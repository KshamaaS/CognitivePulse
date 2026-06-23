"""
risk_model.py — CognitivePulse

Trains and serves an XGBoost classifier on the Alzheimer's dataset to produce:
  - A calibrated risk score (0–100) for any input patient profile
  - SHAP values for per-feature contribution to that score
  - Global feature importance for the population-level dashboard

The model is trained once at startup and cached to disk at data/model.json.
For the HuggingFace Space, a pre-trained model is included in the repo so
inference is instantaneous without re-training on every cold start.

On GPU (e.g. Colab T4): set device="cuda" when calling train_model() for
faster tree building with XGBoost's GPU-accelerated histogram method.
"""

from __future__ import annotations

import os
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.preprocessing import label_binarize

from data_loader import FEATURE_COLS, TARGET_COL, FEATURE_META

MODEL_PATH = Path(__file__).parent / "data" / "model.pkl"
SHAP_EXPLAINER_PATH = Path(__file__).parent / "data" / "shap_explainer.pkl"

# XGBoost hyperparameters tuned for this dataset size (~2K rows, 33 features)
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1.83,  # neg/pos ratio for the published class balance
    "eval_metric": "auc",
    "random_state": 42,
}


def train_model(df: pd.DataFrame, device: str = "cpu") -> tuple:
    """
    Trains an XGBoost classifier + fits a SHAP TreeExplainer.
    Returns (model, explainer, cv_results_dict)
    On GPU: pass device="cuda" to use XGBoost's gpu_hist tree method.
    """
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    params = XGB_PARAMS.copy()
    if device == "cuda":
        params["device"] = "cuda"
        params["tree_method"] = "hist"

    model = xgb.XGBClassifier(**params)

    # 5-fold stratified cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    cv_f1 = cross_val_score(model, X, y, cv=cv, scoring="f1")

    # Fit on the full dataset for deployment
    model.fit(X, y, verbose=False)

    # SHAP TreeExplainer
    explainer = shap.TreeExplainer(model)

    cv_results = {
        "auc_mean": round(float(cv_auc.mean()), 4),
        "auc_std": round(float(cv_auc.std()), 4),
        "f1_mean": round(float(cv_f1.mean()), 4),
        "f1_std": round(float(cv_f1.std()), 4),
    }

    # Persist
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(str(MODEL_PATH.with_suffix(".json")))
    with open(SHAP_EXPLAINER_PATH, "wb") as f:
        pickle.dump(explainer, f)

    return model, explainer, cv_results


def load_or_train(df: pd.DataFrame, force_retrain: bool = False) -> tuple:
    """Loads a cached model if available; trains otherwise."""
    model_json = MODEL_PATH.with_suffix(".json")
    if not force_retrain and model_json.exists() and SHAP_EXPLAINER_PATH.exists():
        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.load_model(str(model_json))
        with open(SHAP_EXPLAINER_PATH, "rb") as f:
            explainer = pickle.load(f)
        return model, explainer, None
    return train_model(df)


def predict_patient(model, explainer, patient: dict) -> dict:
    """
    Given a dict of feature_name -> value for a single patient,
    returns risk_score (0–100) and SHAP values for each feature.
    """
    row = pd.DataFrame([{f: patient.get(f, 0) for f in FEATURE_COLS}])
    X = row[FEATURE_COLS].values

    prob = float(model.predict_proba(X)[0, 1])
    risk_score = round(prob * 100, 1)

    shap_vals = explainer.shap_values(X)[0]  # shape: (n_features,)
    contributions = {
        FEATURE_COLS[i]: round(float(shap_vals[i]), 4)
        for i in range(len(FEATURE_COLS))
    }

    return {
        "risk_score": risk_score,
        "risk_probability": round(prob, 4),
        "risk_band": _risk_band(prob),
        "shap_contributions": contributions,
        "top_drivers": _top_drivers(contributions),
    }


def _risk_band(prob: float) -> str:
    if prob < 0.25:
        return "low"
    if prob < 0.50:
        return "moderate"
    if prob < 0.75:
        return "elevated"
    return "high"


def _top_drivers(contributions: dict, n: int = 5) -> list:
    """Returns the top n features by absolute SHAP contribution."""
    sorted_feats = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    return [
        {
            "feature": feat,
            "label": FEATURE_META.get(feat, {}).get("label", feat),
            "shap_value": val,
            "direction": "increases risk" if val > 0 else "decreases risk",
            "modifiable": FEATURE_META.get(feat, {}).get("modifiable", False),
        }
        for feat, val in sorted_feats[:n]
    ]


def global_feature_importance(model) -> pd.DataFrame:
    """Returns a DataFrame of feature importances (gain) for the global dashboard."""
    importance = model.get_booster().get_score(importance_type="gain")
    df = pd.DataFrame(
        [(FEATURE_META.get(k, {}).get("label", k), round(v, 2))
         for k, v in importance.items()],
        columns=["Feature", "Importance"],
    ).sort_values("Importance", ascending=False).reset_index(drop=True)
    return df


if __name__ == "__main__":
    from data_loader import load_dataset
    df, source = load_dataset()
    print(f"Training on {source} data ({len(df)} rows)…")
    model, explainer, cv = train_model(df)
    print(f"CV AUC: {cv['auc_mean']:.3f} ± {cv['auc_std']:.3f}")
    print(f"CV F1:  {cv['f1_mean']:.3f} ± {cv['f1_std']:.3f}")

    sample_patient = {
        "Age": 68, "Gender": 0, "Ethnicity": 0, "EducationLevel": 2,
        "BMI": 29.5, "Smoking": 0, "AlcoholConsumption": 5.0,
        "PhysicalActivity": 2.5, "DietQuality": 5.0, "SleepQuality": 6.0,
        "FamilyHistoryAlzheimers": 1, "CardiovascularDisease": 1,
        "Diabetes": 0, "Depression": 0, "HeadInjury": 0, "Hypertension": 1,
        "SystolicBP": 148, "DiastolicBP": 88, "CholesterolTotal": 240,
        "CholesterolLDL": 158, "CholesterolHDL": 45, "CholesterolTriglycerides": 185,
        "MMSE": 25, "FunctionalAssessment": 7.0, "MemoryComplaints": 1,
        "BehavioralProblems": 0, "ADL": 7.5, "Confusion": 0,
        "Disorientation": 0, "PersonalityChanges": 0,
        "DifficultyCompletingTasks": 0, "Forgetfulness": 1,
    }
    result = predict_patient(model, explainer, sample_patient)
    import json
    print(json.dumps(result, indent=2))
