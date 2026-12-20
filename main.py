"""
FastAPI Backend for the Istanbul GIS & ML-Based Land Parcel Valuation DSS.

100% standalone backend: all spatial feature computation, prediction,
scenario simulation, validation, model retraining, and map data serving
run locally without external third-party APIs.
"""
from __future__ import annotations

import io
import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.ml_engine import (
    CONFIG_DIR,
    DATA_DIR,
    FEATURE_COLS,
    LAYERS_DIR,
    MODELS_DIR,
    OSM_LAYERS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    LocalSpatialEngine,
    classify_fair_price,
    classify_value_tier,
    compute_grid_and_district_predictions,
    evaluate_spatial_cv,
    fit_full_pipeline,
    get_candidate_models,
    map_imar_to_category,
    predict_tl_m2,
)

UPLOADS_DIR = DATA_DIR / "uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

app = FastAPI(
    title="Istanbul GIS & ML Land Parcel Valuation DSS",
    version="1.0.0",
)

# Thread lock for state / model updates
STATE_LOCK = threading.Lock()


class AppState:
    def __init__(self) -> None:
        self.spatial = LocalSpatialEngine()
        self.project_info = json.loads((CONFIG_DIR / "project_info.json").read_text(encoding="utf-8"))
        self.grid_base_df = pd.read_csv(LAYERS_DIR / "study_grid_base.csv")
        self.ilce_gdf = self.spatial.ilce_gdf
        self.pending_upload_df: pd.DataFrame | None = None
        self.active_uploaded_df: pd.DataFrame | None = None
        self.reload_artifacts()

    def reload_artifacts(self) -> None:
        self.model_pipe = joblib.load(MODELS_DIR / "model_pipeline.joblib")
        self.model_metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
        self.model_history = json.loads((MODELS_DIR / "model_history.json").read_text(encoding="utf-8"))
        self.base_df = pd.read_csv(PROCESSED_DIR / "public_regression_dataset.csv")
        self.parcel_preds_df = pd.read_csv(PROCESSED_DIR / "parcel_predictions.csv")
        self.grid_preds_df = pd.read_csv(PROCESSED_DIR / "grid_predictions.csv")
        self.ilce_price_geojson = json.loads((PROCESSED_DIR / "ilce_price_index.geojson").read_text(encoding="utf-8"))
        self.models_comp_df = pd.read_csv(PROCESSED_DIR / "models_comparison.csv")
        self.moran_summary = json.loads((PROCESSED_DIR / "moran_summary.json").read_text(encoding="utf-8"))

        # Ensure price_index exists on parcel predictions
        grid_med = float(self.model_metadata.get("grid_median_tl_m2") or self.model_metadata.get("study_median_tl_m2") or 1.0)
        if "price_index" not in self.parcel_preds_df.columns:
            self.parcel_preds_df["price_index"] = np.round((self.parcel_preds_df["pred_oof_tl_m2"] / grid_med) * 100.0, 2)
        if "source" not in self.parcel_preds_df.columns:
            self.parcel_preds_df["source"] = "base"


STATE: AppState | None = None


def get_state() -> AppState:
    global STATE
    if STATE is None:
        STATE = AppState()
    return STATE


@app.on_event("startup")
def startup_event() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    get_state()


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    latitude: float = Field(..., ge=40.5, le=41.7)
    longitude: float = Field(..., ge=27.7, le=30.3)
    m2: float = Field(500.0, gt=0)
    Imar_Durumu: str = "Konut Imarli"
    Tapu_Durumu: str = "Müstakil Tapulu"
    Kimden: str = "Emlakci"
    Kaks_Emsal: str = "0.5"
    Gabari: str = "9.5"
    asking_price_tl: float | None = Field(None, gt=0)
    asking_unit_tl_m2: float | None = Field(None, gt=0)


class InfraPoint(BaseModel):
    type: str = Field(..., pattern="^(public_transport|park|school|hospital)$")
    latitude: float = Field(..., ge=40.5, le=41.7)
    longitude: float = Field(..., ge=27.7, le=30.3)
    name: str = "New Facility"


class ScenarioRequest(BaseModel):
    parcel_id: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    base_m2: float = Field(500.0, gt=0)
    base_imar: str = "Konut Imarli"
    base_emsal: str = "0.5"
    base_gabari: str = "9.5"
    base_tapu: str = "Müstakil Tapulu"
    new_m2: float | None = Field(None, gt=0)
    new_imar: str | None = None
    new_emsal: str | None = None
    new_gabari: str | None = None
    extra_infra: list[InfraPoint] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Static & Info Endpoints
# ---------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    st = get_state()
    return {
        "status": "ok",
        "version": st.model_metadata.get("version"),
        "n_parcels": len(st.parcel_preds_df),
        "n_grid_cells": len(st.grid_preds_df),
    }


@app.get("/api/layers/basemap")
def get_offline_basemap():
    path = LAYERS_DIR / "basemap_vectors.geojson"
    return FileResponse(path, media_type="application/geo+json")


@app.get("/api/figures/{fig_name}")
def get_figure(fig_name: str):
    allowed = {
        "lisa_map.png",
        "shap_summary_best_model.png",
        "sentinel2_rgb_istanbul.png",
    }
    if fig_name not in allowed:
        raise HTTPException(status_code=404, detail="Figure not found")
    path = FIGURES_DIR / fig_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Figure file missing")
    return FileResponse(path, media_type="image/png")


def _serialize_bootstrap(st: AppState) -> dict[str, Any]:
    st.project_info = json.loads((CONFIG_DIR / "project_info.json").read_text(encoding="utf-8"))
    parcels = st.parcel_preds_df.fillna("").to_dict(orient="records")
    grid_pts = st.grid_preds_df[
        ["cell_id", "district", "latitude", "longitude", "pred_tl_m2", "price_index", "value_tier"]
    ].to_dict(orient="records")

    imars = sorted([str(x) for x in st.parcel_preds_df["Imar_Durumu"].dropna().unique() if str(x).strip()])
    tapus = sorted([str(x) for x in st.parcel_preds_df["Tapu_Durumu"].dropna().unique() if str(x).strip()])
    emsals = sorted([str(x) for x in st.parcel_preds_df["Kaks_Emsal"].dropna().unique() if str(x).strip()])
    gabaris = sorted([str(x) for x in st.parcel_preds_df["Gabari"].dropna().unique() if str(x).strip()])
    districts = sorted([str(x) for x in st.ilce_gdf["ilce_name"].unique()])

    return {
        "project_info": st.project_info,
        "model_metadata": st.model_metadata,
        "model_history": st.model_history,
        "models_comparison": st.models_comp_df.to_dict(orient="records"),
        "moran_summary": st.moran_summary,
        "options": {
            "imar_list": imars,
            "tapu_list": tapus,
            "emsal_list": emsals,
            "gabari_list": gabaris,
            "districts": districts,
            "value_classes": ["Underpriced", "Fair", "Overpriced"],
        },
        "parcels": parcels,
        "grid_points": grid_pts,
        "ilce_geojson": st.ilce_price_geojson,
    }


@app.get("/api/bootstrap")
def bootstrap():
    st = get_state()
    return JSONResponse(_serialize_bootstrap(st))


# ---------------------------------------------------------------------------
# Prediction & Fair-Price Check
# ---------------------------------------------------------------------------
@app.post("/api/predict")
def predict_location(req: PredictRequest):
    st = get_state()
    ad_attrs = {
        "m2": req.m2,
        "Imar_Durumu": req.Imar_Durumu,
        "Tapu_Durumu": req.Tapu_Durumu,
        "Kimden": req.Kimden,
        "Kaks_Emsal": req.Kaks_Emsal,
        "Gabari": req.Gabari,
        "land_category": map_imar_to_category(req.Imar_Durumu),
    }
    feat_row, district, in_study = st.spatial.compute_point_features(
        req.latitude, req.longitude, ad_attrs=ad_attrs
    )
    feat_df = pd.DataFrame([feat_row])
    pred_unit = float(predict_tl_m2(st.model_pipe, feat_df)[0])
    grid_med = float(st.model_metadata.get("grid_median_tl_m2") or 1.0)
    price_idx = round((pred_unit / grid_med) * 100.0, 2)
    total_pred = round(pred_unit * req.m2, 2)

    fair_result = None
    asking_unit = req.asking_unit_tl_m2
    if asking_unit is None and req.asking_price_tl is not None:
        asking_unit = req.asking_price_tl / req.m2
    if asking_unit is not None:
        lbl, diff_pct = classify_fair_price(asking_unit, pred_unit)
        fair_result = {
            "asking_unit_tl_m2": round(asking_unit, 2),
            "asking_total_tl": round(asking_unit * req.m2, 2),
            "predicted_unit_tl_m2": round(pred_unit, 2),
            "predicted_total_tl": total_pred,
            "diff_pct": diff_pct,
            "label": lbl,
            "tolerance_pct": 15,
        }

    return {
        "district": district,
        "in_study_area": in_study,
        "latitude": req.latitude,
        "longitude": req.longitude,
        "predicted_unit_tl_m2": round(pred_unit, 2),
        "predicted_total_tl": total_pred,
        "price_index": price_idx,
        "value_tier": classify_value_tier(price_idx),
        "fair_check": fair_result,
        "computed_features": feat_row,
        "model_version": st.model_metadata.get("version"),
    }


# ---------------------------------------------------------------------------
# Search & Filter Listings
# ---------------------------------------------------------------------------
@app.get("/api/search")
def search_listings(
    min_budget: float | None = Query(None, ge=0),
    max_budget: float | None = Query(None, ge=0),
    min_m2: float | None = Query(None, ge=0),
    max_m2: float | None = Query(None, ge=0),
    imar: str | None = Query(None),
    district: str | None = Query(None),
    value_class: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
):
    st = get_state()
    df = st.parcel_preds_df.copy()

    if min_budget is not None:
        df = df[df["Fiyat_TL"] >= min_budget]
    if max_budget is not None:
        df = df[df["Fiyat_TL"] <= max_budget]
    if min_m2 is not None:
        df = df[df["m2"] >= min_m2]
    if max_m2 is not None:
        df = df[df["m2"] <= max_m2]
    if imar and imar != "ALL":
        df = df[df["Imar_Durumu"].astype(str) == imar]
    if district and district != "ALL":
        df = df[df["district"].astype(str) == district]
    if value_class and value_class != "ALL":
        df = df[df["fair_price_class"].astype(str) == value_class]

    # Best-value sorting: lowest price_diff_pct (most underpriced compared to predicted value)
    df = df.sort_values("price_diff_pct", ascending=True)
    total_matches = len(df)
    results = df.head(limit).fillna("").to_dict(orient="records")

    return {
        "total_matches": total_matches,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Scenario Simulator
# ---------------------------------------------------------------------------
@app.post("/api/scenario")
def run_scenario(req: ScenarioRequest):
    st = get_state()
    grid_med = float(st.model_metadata.get("grid_median_tl_m2") or 1.0)

    # Resolve target location & base attributes
    if req.parcel_id:
        match = st.base_df[st.base_df["parcel_id"] == req.parcel_id]
        if match.empty and st.active_uploaded_df is not None:
            match = st.active_uploaded_df[st.active_uploaded_df["parcel_id"] == req.parcel_id]
        if match.empty:
            raise HTTPException(status_code=404, detail=f"Parcel {req.parcel_id} not found")
        base_row = match.iloc[0].to_dict()
        lat = float(base_row["latitude"])
        lon = float(base_row["longitude"])
        district = str(base_row.get("district", "Istanbul"))
    elif req.latitude is not None and req.longitude is not None:
        lat = req.latitude
        lon = req.longitude
        ad_base = {
            "m2": req.base_m2,
            "Imar_Durumu": req.base_imar,
            "Kaks_Emsal": req.base_emsal,
            "Gabari": req.base_gabari,
            "Tapu_Durumu": req.base_tapu,
            "land_category": map_imar_to_category(req.base_imar),
        }
        base_row, district, _ = st.spatial.compute_point_features(lat, lon, ad_attrs=ad_base)
    else:
        raise HTTPException(status_code=400, detail="Provide either parcel_id or latitude/longitude")

    before_pred = float(predict_tl_m2(st.model_pipe, pd.DataFrame([base_row]))[0])

    # Build scenario row
    extra_list = [item.model_dump() for item in req.extra_infra]
    new_imar = req.new_imar or str(base_row["Imar_Durumu"])
    scen_ad = {
        "m2": req.new_m2 if req.new_m2 is not None else float(base_row["m2"]),
        "Imar_Durumu": new_imar,
        "Kaks_Emsal": req.new_emsal or str(base_row["Kaks_Emsal"]),
        "Gabari": req.new_gabari or str(base_row["Gabari"]),
        "Tapu_Durumu": str(base_row["Tapu_Durumu"]),
        "Kimden": str(base_row["Kimden"]),
        "land_category": map_imar_to_category(new_imar),
    }
    after_row, _, _ = st.spatial.compute_point_features(
        lat, lon, ad_attrs=scen_ad, extra_infra=extra_list
    )
    after_pred = float(predict_tl_m2(st.model_pipe, pd.DataFrame([after_row]))[0])

    delta_tl = round(after_pred - before_pred, 2)
    delta_pct = round(((after_pred - before_pred) / before_pred) * 100.0, 2) if before_pred > 0 else 0.0

    # Spatial spillover on nearby existing parcels within 4000m of new infrastructure
    affected_parcels: list[dict[str, Any]] = []
    if extra_list:
        all_train_df = st.base_df.copy()
        if st.active_uploaded_df is not None and not st.active_uploaded_df.empty:
            all_train_df = pd.concat([all_train_df, st.active_uploaded_df], ignore_index=True)

        # Find parcels within 4km of any added infrastructure point
        infra_xy = [st.spatial.to_32635.transform(item["longitude"], item["latitude"]) for item in extra_list]
        px = all_train_df["x"].values
        py = all_train_df["y"].values
        min_d = np.full(len(all_train_df), np.inf)
        for ix, iy in infra_xy:
            d = np.hypot(px - ix, py - iy)
            min_d = np.minimum(min_d, d)

        nearby = all_train_df[min_d <= 4000.0].copy()
        if not nearby.empty:
            before_nearby = predict_tl_m2(st.model_pipe, nearby)
            updated_rows = []
            for _, r in nearby.iterrows():
                r_dict = r.to_dict()
                new_osm = st.spatial.compute_osm_features(float(r_dict["x"]), float(r_dict["y"]), extra_infra=extra_list)
                r_dict.update(new_osm)
                updated_rows.append(r_dict)
            after_nearby_df = pd.DataFrame(updated_rows)
            after_nearby = predict_tl_m2(st.model_pipe, after_nearby_df)

            nearby["before_tl_m2"] = np.round(before_nearby, 2)
            nearby["after_tl_m2"] = np.round(after_nearby, 2)
            nearby["delta_tl_m2"] = np.round(after_nearby - before_nearby, 2)
            nearby["delta_pct"] = np.round(((after_nearby - before_nearby) / np.maximum(before_nearby, 1.0)) * 100.0, 2)
            nearby = nearby.sort_values("delta_pct", ascending=False)
            affected_parcels = nearby[[
                "parcel_id", "district", "latitude", "longitude", "Imar_Durumu",
                "before_tl_m2", "after_tl_m2", "delta_tl_m2", "delta_pct"
            ]].head(30).to_dict(orient="records")

    return {
        "target": {
            "district": district,
            "latitude": lat,
            "longitude": lon,
            "before_tl_m2": round(before_pred, 2),
            "after_tl_m2": round(after_pred, 2),
            "delta_tl_m2": delta_tl,
            "delta_pct": delta_pct,
            "before_price_index": round((before_pred / grid_med) * 100.0, 2),
            "after_price_index": round((after_pred / grid_med) * 100.0, 2),
            "before_total_tl": round(before_pred * float(base_row["m2"]), 2),
            "after_total_tl": round(after_pred * float(scen_ad["m2"]), 2),
            "before_dist_public_transport_m": base_row["dist_public_transport_m"],
            "after_dist_public_transport_m": after_row["dist_public_transport_m"],
            "before_dist_park_m": base_row["dist_park_m"],
            "after_dist_park_m": after_row["dist_park_m"],
        },
        "affected_parcels": affected_parcels,
    }


# ---------------------------------------------------------------------------
# Upload Template, Validation & Retraining
# ---------------------------------------------------------------------------
@app.get("/api/template/{fmt}")
def download_template(fmt: str):
    sample_rows = [
        {
            "parcel_id": "NEW-001",
            "listing_date": "18/12/2026",
            "latitude": 41.0452,
            "longitude": 29.0124,
            "m2": 450,
            "Fiyat_TL": 36000000,
            "unit_tl_m2": 80000,
            "Imar_Durumu": "Konut Imarli",
            "Tapu_Durumu": "Müstakil Tapulu",
            "Kimden": "Emlakci",
            "Kaks_Emsal": "0.75",
            "Gabari": "12.5",
        },
        {
            "parcel_id": "NEW-002",
            "listing_date": "18/12/2026",
            "latitude": 41.1580,
            "longitude": 28.6950,
            "m2": 1200,
            "Fiyat_TL": 15600000,
            "unit_tl_m2": 13000,
            "Imar_Durumu": "Tarla",
            "Tapu_Durumu": "Hisseli Tapu",
            "Kimden": "Ev Sahibi",
            "Kaks_Emsal": "Belirtilmemis",
            "Gabari": "Belirtilmemis",
        },
    ]
    df_t = pd.DataFrame(sample_rows)
    if fmt.lower() == "csv":
        buf = io.StringIO()
        df_t.to_csv(buf, index=False, encoding="utf-8-sig")
        return Response(
            content=buf.getvalue().encode("utf-8-sig"),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=upload_template.csv"},
        )
    if fmt.lower() == "geojson":
        features = []
        for row in sample_rows:
            props = {k: v for k, v in row.items() if k not in ("latitude", "longitude")}
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]},
                "properties": props,
            })
        gj = json.dumps({"type": "FeatureCollection", "features": features}, indent=2)
        return Response(
            content=gj,
            media_type="application/geo+json",
            headers={"Content-Disposition": "attachment; filename=upload_template.geojson"},
        )
    raise HTTPException(status_code=400, detail="Supported template formats: csv, geojson")


@app.post("/api/upload")
async def upload_data(file: UploadFile = File(...)):
    st = get_state()
    filename = (file.filename or "").lower()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if filename.endswith(".csv"):
            df_in = pd.read_csv(io.BytesIO(raw_bytes))
        elif filename.endswith(".geojson") or filename.endswith(".json"):
            gj = json.loads(raw_bytes.decode("utf-8"))
            if gj.get("type") != "FeatureCollection" or not isinstance(gj.get("features"), list):
                raise ValueError("GeoJSON must be a FeatureCollection with a features array.")
            rows = []
            for idx, feat in enumerate(gj["features"]):
                geom = feat.get("geometry") or {}
                if geom.get("type") != "Point" or not isinstance(geom.get("coordinates"), list) or len(geom["coordinates"]) < 2:
                    raise ValueError(f"Feature #{idx + 1}: geometry must be a GeoJSON Point [lon, lat].")
                props = dict(feat.get("properties") or {})
                props["longitude"] = geom["coordinates"][0]
                props["latitude"] = geom["coordinates"][1]
                rows.append(props)
            df_in = pd.DataFrame(rows)
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file format. Please upload a .csv or .geojson file following the template.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc

    if df_in.empty:
        raise HTTPException(status_code=400, detail="Uploaded dataset contains 0 rows.")

    # Column validation
    errors: list[str] = []
    required_base = {"latitude", "longitude", "m2", "Imar_Durumu"}
    missing = sorted(required_base - set(df_in.columns))
    if missing:
        errors.append(f"Missing required column(s): {', '.join(missing)}")
    if "unit_tl_m2" not in df_in.columns and "Fiyat_TL" not in df_in.columns:
        errors.append("Dataset must include either 'unit_tl_m2' or 'Fiyat_TL' as target price column.")

    if errors:
        raise HTTPException(status_code=422, detail={"message": "Column validation failed", "errors": errors})

    # Row-level coordinate & numeric validation
    validated_rows: list[dict[str, Any]] = []
    row_errors: list[str] = []
    existing_gis_cols = [c for c in FEATURE_COLS if c not in ("latitude", "longitude", "x", "y", "m2", "Imar_Durumu", "Tapu_Durumu", "Kimden", "Kaks_Emsal", "Gabari", "land_category", "has_exact_coords")]

    for i, r in df_in.iterrows():
        row_num = i + 1
        try:
            lat = float(r["latitude"])
            lon = float(r["longitude"])
            m2_val = float(r["m2"])
        except (TypeError, ValueError):
            row_errors.append(f"Row {row_num}: latitude, longitude, and m2 must be valid numbers.")
            continue

        if np.isnan(lat) or np.isnan(lon) or not (40.5 <= lat <= 41.7) or not (27.7 <= lon <= 30.3):
            row_errors.append(f"Row {row_num}: coordinates ({lat}, {lon}) are outside Istanbul bounds (lat 40.5–41.7, lon 27.7–30.3).")
            continue
        if np.isnan(m2_val) or m2_val <= 0:
            row_errors.append(f"Row {row_num}: m2 must be > 0.")
            continue

        unit_val = pd.to_numeric(r.get("unit_tl_m2"), errors="coerce") if "unit_tl_m2" in df_in.columns else np.nan
        fiyat_val = pd.to_numeric(r.get("Fiyat_TL"), errors="coerce") if "Fiyat_TL" in df_in.columns else np.nan
        if pd.isna(unit_val) and pd.isna(fiyat_val):
            row_errors.append(f"Row {row_num}: missing both unit_tl_m2 and Fiyat_TL.")
            continue
        if pd.isna(unit_val):
            unit_val = float(fiyat_val) / m2_val
        if pd.isna(fiyat_val):
            fiyat_val = float(unit_val) * m2_val
        if float(unit_val) <= 0 or float(fiyat_val) <= 0:
            row_errors.append(f"Row {row_num}: price values must be > 0.")
            continue

        imar = str(r.get("Imar_Durumu") or "").strip()
        if not imar or imar.lower() == "nan":
            row_errors.append(f"Row {row_num}: Imar_Durumu cannot be empty.")
            continue

        ad_attrs = {
            "m2": m2_val,
            "Imar_Durumu": imar,
            "Tapu_Durumu": str(r.get("Tapu_Durumu") or "Müstakil Tapulu"),
            "Kimden": str(r.get("Kimden") or "Emlakci"),
            "Kaks_Emsal": str(r.get("Kaks_Emsal") or "Belirtilmemis"),
            "Gabari": str(r.get("Gabari") or "Belirtilmemis"),
            "land_category": str(r.get("land_category") or map_imar_to_category(imar)),
            "has_exact_coords": str(r.get("has_exact_coords") if pd.notna(r.get("has_exact_coords")) else "True"),
        }

        # Always compute local features if any GIS/RS feature is missing
        has_all_feats = all(col in df_in.columns and pd.notna(r.get(col)) for col in existing_gis_cols)
        feat_row, district, _ = st.spatial.compute_point_features(lat, lon, ad_attrs=ad_attrs)
        if has_all_feats:
            for col in existing_gis_cols:
                feat_row[col] = int(r[col]) if col == "land_cover_mode" else float(r[col])

        pid = str(r.get("parcel_id") or f"UPL-{row_num:03d}")
        if pid.lower() == "nan" or not pid.strip():
            pid = f"UPL-{row_num:03d}"

        feat_row["parcel_id"] = pid
        feat_row["listing_date"] = str(r.get("listing_date") or datetime.now().strftime("%d/%m/%Y"))
        feat_row["district"] = district
        feat_row["Fiyat_TL"] = round(float(fiyat_val), 2)
        feat_row["unit_tl_m2"] = round(float(unit_val), 2)
        feat_row["source"] = "uploaded"
        validated_rows.append(feat_row)

    if row_errors:
        raise HTTPException(
            status_code=422,
            detail={
                "message": f"Validation failed on {len(row_errors)} row(s).",
                "errors": row_errors[:25],
            },
        )

    validated_df = pd.DataFrame(validated_rows)
    with STATE_LOCK:
        st.pending_upload_df = validated_df
        validated_df.to_csv(UPLOADS_DIR / "pending_upload.csv", index=False, encoding="utf-8-sig")

    return {
        "status": "validated",
        "filename": file.filename,
        "n_rows": len(validated_df),
        "auto_computed_gis_features": not all(col in df_in.columns for col in existing_gis_cols),
        "preview": validated_df[[
            "parcel_id", "district", "latitude", "longitude", "m2", "unit_tl_m2",
            "Imar_Durumu", "dist_main_road_m", "dist_public_transport_m", "NDVI"
        ]].head(10).to_dict(orient="records"),
    }


@app.post("/api/retrain")
def retrain_model():
    st = get_state()
    with STATE_LOCK:
        if st.pending_upload_df is None or st.pending_upload_df.empty:
            raise HTTPException(status_code=400, detail="No validated uploaded data available. Upload a valid CSV or GeoJSON first.")

        before_meta = dict(st.model_metadata)
        new_rows = st.pending_upload_df.copy()

        # Combine base dataset + existing active uploaded + new uploaded rows
        base_part = st.base_df.copy()
        base_part["source"] = "base"
        parts = [base_part]
        if st.active_uploaded_df is not None and not st.active_uploaded_df.empty:
            parts.append(st.active_uploaded_df.copy())
        parts.append(new_rows)
        combined_df = pd.concat(parts, ignore_index=True)

        # Deduplicate parcel_id keeping latest
        combined_df = combined_df.drop_duplicates(subset=["parcel_id"], keep="last").reset_index(drop=True)

        # Evaluate with 5-fold Spatial Block CV and fit updated model
        best_name = before_meta.get("best_model_name", "XGB_Base")
        best_cfg = get_candidate_models().get(best_name, get_candidate_models()["XGB_Base"])

        new_r2, new_rmse, oof_pred, blocks = evaluate_spatial_cv(combined_df, best_cfg)
        new_pipe = fit_full_pipeline(combined_df, best_cfg)

        # Re-predict regular grid & districts
        grid_out, ilce_geojson, grid_median = compute_grid_and_district_predictions(
            new_pipe, st.grid_base_df, st.ilce_gdf
        )
        full_pred = predict_tl_m2(new_pipe, combined_df)

        # Build updated parcel_predictions
        parcel_df = combined_df[[
            "parcel_id", "listing_date", "district", "latitude", "longitude", "x", "y",
            "land_category", "Imar_Durumu", "Tapu_Durumu", "Kimden", "Kaks_Emsal", "Gabari",
            "m2", "Fiyat_TL", "unit_tl_m2", "source"
        ]].copy()
        parcel_df["spatial_block"] = blocks
        parcel_df["pred_oof_tl_m2"] = np.round(oof_pred, 2)
        parcel_df["pred_full_tl_m2"] = np.round(full_pred, 2)
        parcel_df["residual_oof_tl_m2"] = np.round(parcel_df["unit_tl_m2"] - parcel_df["pred_oof_tl_m2"], 2)
        parcel_df["price_index"] = np.round((parcel_df["pred_oof_tl_m2"] / grid_median) * 100.0, 2)

        fair_labels, diff_pcts = [], []
        for ask, pred in zip(parcel_df["unit_tl_m2"], parcel_df["pred_oof_tl_m2"]):
            lbl, pct = classify_fair_price(float(ask), float(pred))
            fair_labels.append(lbl)
            diff_pcts.append(pct)
        parcel_df["fair_price_class"] = fair_labels
        parcel_df["price_diff_pct"] = diff_pcts

        # Increment version
        prev_ver = str(before_meta.get("version", "v1.0.0")).lstrip("v")
        major, minor, patch = [int(p) for p in prev_ver.split(".")]
        new_version = f"v{major}.{minor + 1}.{patch}"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        n_uploaded_total = int((combined_df["source"] == "uploaded").sum())
        new_meta = {
            "version": new_version,
            "updated_at": now_iso,
            "best_model_name": best_name,
            "n_samples": int(len(combined_df)),
            "n_uploaded_samples": n_uploaded_total,
            "spatial_r2": round(new_r2, 4),
            "spatial_rmse": round(new_rmse, 2),
            "study_median_tl_m2": round(float(np.median(full_pred)), 2),
            "grid_median_tl_m2": grid_median,
            "n_grid_cells": int(len(grid_out)),
            "grid_step_m": int(before_meta.get("grid_step_m", 1000)),
            "features": FEATURE_COLS,
        }

        # Persist updated model & predictions
        joblib.dump(new_pipe, MODELS_DIR / "model_pipeline.joblib")
        (MODELS_DIR / "model_metadata.json").write_text(json.dumps(new_meta, indent=2), encoding="utf-8")

        history = list(st.model_history)
        history.append(new_meta)
        (MODELS_DIR / "model_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        parcel_df.to_csv(PROCESSED_DIR / "parcel_predictions.csv", index=False, encoding="utf-8-sig")
        grid_out.to_csv(PROCESSED_DIR / "grid_predictions.csv", index=False, encoding="utf-8-sig")
        (PROCESSED_DIR / "ilce_price_index.geojson").write_text(json.dumps(ilce_geojson), encoding="utf-8")

        st.active_uploaded_df = combined_df[combined_df["source"] == "uploaded"].copy()
        st.pending_upload_df = None
        st.reload_artifacts()

        payload = _serialize_bootstrap(st)
        payload["comparison"] = {
            "before": {
                "version": before_meta.get("version"),
                "updated_at": before_meta.get("updated_at"),
                "n_samples": before_meta.get("n_samples"),
                "spatial_r2": before_meta.get("spatial_r2"),
                "spatial_rmse": before_meta.get("spatial_rmse"),
                "grid_median_tl_m2": before_meta.get("grid_median_tl_m2"),
            },
            "after": {
                "version": new_meta["version"],
                "updated_at": new_meta["updated_at"],
                "n_samples": new_meta["n_samples"],
                "spatial_r2": new_meta["spatial_r2"],
                "spatial_rmse": new_meta["spatial_rmse"],
                "grid_median_tl_m2": new_meta["grid_median_tl_m2"],
            },
        }
        return JSONResponse(payload)


@app.post("/api/reset")
def reset_to_base_model():
    st = get_state()
    with STATE_LOCK:
        shutil.copyfile(MODELS_DIR / "base_model_pipeline.joblib", MODELS_DIR / "model_pipeline.joblib")
        base_meta = json.loads((MODELS_DIR / "base_model_metadata.json").read_text(encoding="utf-8"))
        (MODELS_DIR / "model_metadata.json").write_text(json.dumps(base_meta, indent=2), encoding="utf-8")
        (MODELS_DIR / "model_history.json").write_text(json.dumps([base_meta], indent=2), encoding="utf-8")

        base_pipe = joblib.load(MODELS_DIR / "model_pipeline.joblib")
        grid_out, ilce_geojson, grid_median = compute_grid_and_district_predictions(
            base_pipe, st.grid_base_df, st.ilce_gdf
        )
        grid_out.to_csv(PROCESSED_DIR / "grid_predictions.csv", index=False, encoding="utf-8-sig")
        (PROCESSED_DIR / "ilce_price_index.geojson").write_text(json.dumps(ilce_geojson), encoding="utf-8")

        best_cfg = get_candidate_models().get(base_meta["best_model_name"], get_candidate_models()["XGB_Base"])
        _, _, oof_pred, blocks = evaluate_spatial_cv(st.base_df, best_cfg)
        full_pred = predict_tl_m2(base_pipe, st.base_df)

        parcel_df = st.base_df[[
            "parcel_id", "listing_date", "district", "latitude", "longitude", "x", "y",
            "land_category", "Imar_Durumu", "Tapu_Durumu", "Kimden", "Kaks_Emsal", "Gabari",
            "m2", "Fiyat_TL", "unit_tl_m2"
        ]].copy()
        parcel_df["source"] = "base"
        parcel_df["spatial_block"] = blocks
        parcel_df["pred_oof_tl_m2"] = np.round(oof_pred, 2)
        parcel_df["pred_full_tl_m2"] = np.round(full_pred, 2)
        parcel_df["residual_oof_tl_m2"] = np.round(parcel_df["unit_tl_m2"] - parcel_df["pred_oof_tl_m2"], 2)
        parcel_df["price_index"] = np.round((parcel_df["pred_oof_tl_m2"] / grid_median) * 100.0, 2)

        fair_labels, diff_pcts = [], []
        for ask, pred in zip(parcel_df["unit_tl_m2"], parcel_df["pred_oof_tl_m2"]):
            lbl, pct = classify_fair_price(float(ask), float(pred))
            fair_labels.append(lbl)
            diff_pcts.append(pct)
        parcel_df["fair_price_class"] = fair_labels
        parcel_df["price_diff_pct"] = diff_pcts
        parcel_df.to_csv(PROCESSED_DIR / "parcel_predictions.csv", index=False, encoding="utf-8-sig")

        st.active_uploaded_df = None
        st.pending_upload_df = None
        st.reload_artifacts()
        return JSONResponse(_serialize_bootstrap(st))


# ---------------------------------------------------------------------------
# Download Valuation Results
# ---------------------------------------------------------------------------
@app.get("/api/download/{artifact}")
def download_results(artifact: str):
    st = get_state()
    if artifact == "parcels.csv":
        return FileResponse(PROCESSED_DIR / "parcel_predictions.csv", media_type="text/csv", filename="istanbul_parcel_valuations.csv")
    if artifact == "grid.csv":
        return FileResponse(PROCESSED_DIR / "grid_predictions.csv", media_type="text/csv", filename="istanbul_grid_valuations.csv")
    if artifact == "models_comparison.csv":
        return FileResponse(PROCESSED_DIR / "models_comparison.csv", media_type="text/csv", filename="models_comparison.csv")
    if artifact == "parcels.geojson":
        df = st.parcel_preds_df
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326")
        return Response(
            content=gdf.to_json(),
            media_type="application/geo+json",
            headers={"Content-Disposition": "attachment; filename=istanbul_parcel_valuations.geojson"},
        )
    if artifact == "grid.geojson":
        df = st.grid_preds_df
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326")
        return Response(
            content=gdf.to_json(),
            media_type="application/geo+json",
            headers={"Content-Disposition": "attachment; filename=istanbul_grid_valuations.geojson"},
        )
    raise HTTPException(status_code=404, detail="Unknown download artifact")
