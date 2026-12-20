"""
Train and compare Random Forest, XGBoost, and LightGBM (Base & Tuned)
using 5-fold Spatial Block Cross-Validation, generate SHAP summary,
and persist the best model pipeline + metadata for the Web GIS DSS.
"""
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ml_engine import (
    FEATURE_COLS,
    MODELS_DIR,
    PROCESSED_DIR,
    build_preprocessor,
    classify_fair_price,
    evaluate_spatial_cv,
    fit_full_pipeline,
    get_candidate_models,
    predict_tl_m2,
    prepare_feature_df,
)

DATA_CSV = PROCESSED_DIR / "public_regression_dataset.csv"
SHAP_FIG = PROJECT_ROOT / "reports" / "figures" / "shap_summary_best_model.png"


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_CSV)
    n_samples = len(df)
    print(f"Loaded public dataset: {n_samples} samples, {df.shape[1]} columns.")

    models = get_candidate_models()
    table_rows = []
    best_name = None
    best_rmse = np.inf
    best_r2 = -np.inf
    best_cfg = None
    best_oof = None
    best_blocks = None

    for name, cfg in models.items():
        r2_val, rmse_val, oof_pred, blocks = evaluate_spatial_cv(df, cfg)
        table_rows.append({
            "Model": name,
            "Samples": n_samples,
            "Spatial_R2 (TL/m2)": round(r2_val, 4),
            "Spatial_RMSE (TL/m2)": round(rmse_val, 2),
        })
        if rmse_val < best_rmse:
            best_rmse = rmse_val
            best_r2 = r2_val
            best_name = name
            best_cfg = cfg
            best_oof = oof_pred
            best_blocks = blocks

    comp_df = pd.DataFrame(table_rows).sort_values("Spatial_RMSE (TL/m2)")
    comp_df.to_csv(PROCESSED_DIR / "models_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n=== Model Comparison (Spatial Block CV) ===")
    print(comp_df.to_string(index=False))

    pairs = [
        ("XGBoost", "XGB_Base", "XGB_Tuned"),
        ("LightGBM", "LGBM_Base", "LGBM_Tuned"),
        ("Random Forest", "RF_Base", "RF_Tuned"),
    ]
    bt_rows = []
    for fam, b_name, t_name in pairs:
        b_row = comp_df.loc[comp_df["Model"] == b_name].iloc[0]
        t_row = comp_df.loc[comp_df["Model"] == t_name].iloc[0]
        bt_rows.append({
            "Model_Family": fam,
            "Samples": n_samples,
            "Base_R2": b_row["Spatial_R2 (TL/m2)"],
            "Tuned_R2": t_row["Spatial_R2 (TL/m2)"],
            "Diff_R2 (Tuned - Base)": round(float(t_row["Spatial_R2 (TL/m2)"] - b_row["Spatial_R2 (TL/m2)"]), 4),
            "Base_RMSE": b_row["Spatial_RMSE (TL/m2)"],
            "Tuned_RMSE": t_row["Spatial_RMSE (TL/m2)"],
            "Diff_RMSE (Tuned - Base)": round(float(t_row["Spatial_RMSE (TL/m2)"] - b_row["Spatial_RMSE (TL/m2)"]), 2),
        })
    bt_df = pd.DataFrame(bt_rows)
    bt_df.to_csv(PROCESSED_DIR / "base_vs_tuned_comparison.csv", index=False, encoding="utf-8-sig")

    # Fit best pipeline on full dataset
    print(f"\nBest Model: {best_name} | Spatial R2={best_r2:.4f} | Spatial RMSE={best_rmse:.2f} TL/m2")
    best_pipe = fit_full_pipeline(df, best_cfg)

    joblib.dump(best_pipe, MODELS_DIR / "model_pipeline.joblib")
    joblib.dump(best_pipe, MODELS_DIR / "base_model_pipeline.joblib")

    # SHAP explanation
    X_feat = prepare_feature_df(df)
    X_trans = best_pipe.named_steps["prep"].transform(X_feat)
    X_trans_arr = np.ascontiguousarray(X_trans, dtype=np.float64)
    feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
    X_trans_df = pd.DataFrame(X_trans_arr, columns=feat_names)

    model_step = best_pipe.named_steps["model"]
    masker = shap.maskers.Independent(X_trans_df, max_samples=len(X_trans_df))
    explainer = shap.Explainer(model_step.predict, masker)
    shap_values = explainer(X_trans_df)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values.values, X_trans_df, max_display=12, show=False)
    plt.tight_layout()
    SHAP_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(SHAP_FIG, dpi=250)
    plt.close()
    print(f"Saved {SHAP_FIG}")

    # Parcel predictions table
    full_pred = predict_tl_m2(best_pipe, df)
    study_median_parcel = float(np.median(full_pred))
    parcel_df = df[[
        "parcel_id", "listing_date", "district", "latitude", "longitude", "x", "y",
        "land_category", "Imar_Durumu", "Tapu_Durumu", "Kimden", "Kaks_Emsal", "Gabari",
        "m2", "Fiyat_TL", "unit_tl_m2"
    ]].copy()
    parcel_df["spatial_block"] = best_blocks
    parcel_df["pred_oof_tl_m2"] = np.round(best_oof, 2)
    parcel_df["pred_full_tl_m2"] = np.round(full_pred, 2)
    parcel_df["residual_oof_tl_m2"] = np.round(parcel_df["unit_tl_m2"] - parcel_df["pred_oof_tl_m2"], 2)

    fair_labels = []
    pct_diffs = []
    for ask, pred in zip(parcel_df["unit_tl_m2"], parcel_df["pred_oof_tl_m2"]):
        lbl, pct = classify_fair_price(float(ask), float(pred))
        fair_labels.append(lbl)
        pct_diffs.append(pct)
    parcel_df["fair_price_class"] = fair_labels
    parcel_df["price_diff_pct"] = pct_diffs
    parcel_df.to_csv(PROCESSED_DIR / "parcel_predictions.csv", index=False, encoding="utf-8-sig")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = {
        "version": "v1.0.0",
        "updated_at": now_iso,
        "best_model_name": best_name,
        "n_samples": int(n_samples),
        "n_uploaded_samples": 0,
        "spatial_r2": round(best_r2, 4),
        "spatial_rmse": round(best_rmse, 2),
        "study_median_tl_m2": round(study_median_parcel, 2),
        "features": FEATURE_COLS,
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (MODELS_DIR / "base_model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (MODELS_DIR / "model_history.json").write_text(json.dumps([meta], indent=2), encoding="utf-8")
    print("Saved model pipeline and metadata (v1.0.0)")


if __name__ == "__main__":
    main()
