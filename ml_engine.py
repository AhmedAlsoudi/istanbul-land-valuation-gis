"""
Standalone GIS Feature Engine & Spatial ML Pipeline for Istanbul Land Valuation.

All spatial feature extraction (OSM distances/counts, district lookup, and
local Remote Sensing raster grid lookup) runs 100% locally using stored files
in `data/layers/` without any external API calls.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.strtree import STRtree
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
LAYERS_DIR = DATA_DIR / "layers"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"

FEATURE_COLS = [
    "latitude", "longitude", "x", "y",
    "land_category", "Imar_Durumu", "Tapu_Durumu", "Kimden",
    "Kaks_Emsal", "Gabari", "m2", "has_exact_coords",
    "dist_main_road_m", "dist_supermarket_m", "n_supermarket_1000m", "n_supermarket_3000m",
    "dist_school_m", "n_school_1000m", "n_school_3000m", "dist_hospital_m",
    "dist_park_m", "dist_public_transport_m", "dist_coastline_m", "dist_waterway_m",
    "NDVI", "NDBI", "MNDWI", "viirs_nightlights",
    "elevation", "slope_deg", "built_up_share", "built_up_change", "land_cover_mode",
]

CAT_COLS = [
    "land_category", "Imar_Durumu", "Tapu_Durumu", "Kimden",
    "Kaks_Emsal", "Gabari", "has_exact_coords", "land_cover_mode",
]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]

OSM_LAYERS = [
    "main_road", "supermarket", "school", "hospital",
    "park", "public_transport", "coastline", "waterway",
]
RADII_CONFIG = {"supermarket": [1000, 3000], "school": [1000, 3000]}

RS_COLS = [
    "NDVI", "NDBI", "MNDWI", "viirs_nightlights",
    "elevation", "slope_deg", "built_up_share", "built_up_change", "land_cover_mode",
]

FAIR_TOLERANCE = 0.15  # +/- 15% threshold


def map_imar_to_category(imar: str) -> str:
    s = str(imar or "").strip().lower()
    if "ticari" in s and "konut" in s:
        return "konutticaret"
    if "ticari" in s:
        return "imarli-ticari"
    if "villa" in s:
        return "imarli-villa"
    if "sanayi" in s:
        return "imarli-sanayi"
    if "depo" in s or "antrepo" in s:
        return "depo-antrepo-izinli"
    if "turistik" in s:
        return "turistik-arsa"
    if "tarla" in s:
        return "tarla"
    if "bah" in s:
        return "bahce"
    if "özel" in s or "ozel" in s:
        return "ozel-kullanim"
    if "çiftlik" in s or "ciftlik" in s:
        return "arsa-ciftlik"
    if "muhtelif" in s:
        return "muhtelif-arsa"
    return "imarli-konut"


def classify_fair_price(asking_tl_m2: float, predicted_tl_m2: float, tol: float = FAIR_TOLERANCE) -> tuple[str, float]:
    if predicted_tl_m2 <= 0:
        return "Fair", 0.0
    pct_diff = (asking_tl_m2 - predicted_tl_m2) / predicted_tl_m2
    if pct_diff < -tol:
        label = "Underpriced"
    elif pct_diff > tol:
        label = "Overpriced"
    else:
        label = "Fair"
    return label, round(pct_diff * 100.0, 2)


def classify_value_tier(price_index: float) -> str:
    if price_index < 75:
        return "Low (<75)"
    if price_index < 125:
        return "Moderate (75-125)"
    if price_index < 200:
        return "High (125-200)"
    return "Prime (>200)"


class LocalSpatialEngine:
    """Loads all local vector & raster layers into fast spatial indices."""

    def __init__(self) -> None:
        self.to_32635 = Transformer.from_crs(4326, 32635, always_xy=True)
        self.to_4326 = Transformer.from_crs(32635, 4326, always_xy=True)

        # Load 39 Istanbul districts
        self.ilce_gdf = gpd.read_file(LAYERS_DIR / "ilce_boundaries.geojson")
        self.ilce_geoms = list(self.ilce_gdf.geometry.values)
        self.ilce_names = list(self.ilce_gdf["ilce_name"].values)
        self.ilce_tree = STRtree(self.ilce_geoms)

        self.ilce_32635 = self.ilce_gdf.to_crs(32635)
        self.study_union_32635 = self.ilce_32635.geometry.union_all()

        # Load OSM layers (EPSG:32635) and build STRtrees
        gpkg_path = LAYERS_DIR / "osm_layers_32635.gpkg"
        available = {name for name, _ in pyogrio.list_layers(gpkg_path)}
        self.osm_geoms: dict[str, list[Any]] = {}
        self.osm_trees: dict[str, STRtree] = {}
        for layer in OSM_LAYERS:
            if layer in available:
                g = gpd.read_file(gpkg_path, layer=layer)
                g = g[g.geometry.notna() & ~g.geometry.is_empty]
                geoms = list(g.geometry.values)
                self.osm_geoms[layer] = geoms
                self.osm_trees[layer] = STRtree(geoms)

        # Load local Remote Sensing 500m raster grid
        rs_data = np.load(LAYERS_DIR / "rs_feature_grid.npz")
        self.rs_xs = rs_data["xs"]
        self.rs_ys = rs_data["ys"]
        self.rs_dx = float(self.rs_xs[1] - self.rs_xs[0])
        self.rs_dy = float(self.rs_ys[1] - self.rs_ys[0])
        self.rs_arrays = {col: rs_data[col] for col in RS_COLS}

    def lookup_district(self, lat: float, lon: float) -> tuple[str, bool]:
        pt = Point(lon, lat)
        hits = self.ilce_tree.query(pt, predicate="intersects")
        if len(hits) > 0:
            return str(self.ilce_names[int(hits[0])]), True
        # Fallback to nearest district if slightly outside coastline tolerance
        idx = int(self.ilce_tree.nearest(pt))
        dist_deg = pt.distance(self.ilce_geoms[idx])
        return str(self.ilce_names[idx]), bool(dist_deg < 0.05)

    def lookup_rs_features(self, x: float, y: float) -> dict[str, float | int]:
        ix = int(np.clip(round((x - self.rs_xs[0]) / self.rs_dx), 0, len(self.rs_xs) - 1))
        iy = int(np.clip(round((y - self.rs_ys[0]) / self.rs_dy), 0, len(self.rs_ys) - 1))
        out: dict[str, float | int] = {}
        for col in RS_COLS:
            val = self.rs_arrays[col][iy, ix]
            out[col] = int(val) if col == "land_cover_mode" else float(val)
        return out

    def compute_osm_features(
        self,
        x: float,
        y: float,
        extra_infra: list[dict[str, Any]] | None = None,
    ) -> dict[str, float | int]:
        """Compute exact OSM distances & counts in EPSG:32635, with optional scenario features."""
        pt = Point(x, y)
        extra_by_layer: dict[str, list[Point]] = {}
        if extra_infra:
            for item in extra_infra:
                layer = item.get("type")
                if layer in OSM_LAYERS:
                    ex, ey = self.to_32635.transform(float(item["longitude"]), float(item["latitude"]))
                    extra_by_layer.setdefault(layer, []).append(Point(ex, ey))

        feats: dict[str, float | int] = {}
        for layer in OSM_LAYERS:
            tree = self.osm_trees[layer]
            geoms = self.osm_geoms[layer]
            nearest_idx = int(tree.nearest(pt))
            min_dist = float(pt.distance(geoms[nearest_idx]))

            for ept in extra_by_layer.get(layer, []):
                ed = float(pt.distance(ept))
                if ed < min_dist:
                    min_dist = ed
            feats[f"dist_{layer}_m"] = round(min_dist, 1)

            for r in RADII_CONFIG.get(layer, []):
                buf = pt.buffer(r)
                cnt = int(len(tree.query(buf, predicate="intersects")))
                for ept in extra_by_layer.get(layer, []):
                    if pt.distance(ept) <= r:
                        cnt += 1
                feats[f"n_{layer}_{r}m"] = cnt

        return feats

    def compute_point_features(
        self,
        latitude: float,
        longitude: float,
        ad_attrs: dict[str, Any] | None = None,
        extra_infra: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], str, bool]:
        ad = ad_attrs or {}
        x, y = self.to_32635.transform(longitude, latitude)
        district, in_study_area = self.lookup_district(latitude, longitude)
        osm_feats = self.compute_osm_features(x, y, extra_infra=extra_infra)
        rs_feats = self.lookup_rs_features(x, y)

        imar = str(ad.get("Imar_Durumu") or "Konut Imarli")
        land_cat = str(ad.get("land_category") or map_imar_to_category(imar))

        row: dict[str, Any] = {
            "latitude": float(latitude),
            "longitude": float(longitude),
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "land_category": land_cat,
            "Imar_Durumu": imar,
            "Tapu_Durumu": str(ad.get("Tapu_Durumu") or "Müstakil Tapulu"),
            "Kimden": str(ad.get("Kimden") or "Emlakci"),
            "Kaks_Emsal": str(ad.get("Kaks_Emsal") or "Belirtilmemis"),
            "Gabari": str(ad.get("Gabari") or "Belirtilmemis"),
            "m2": float(ad.get("m2") or 500.0),
            "has_exact_coords": str(ad.get("has_exact_coords") if ad.get("has_exact_coords") is not None else "True"),
        }
        row.update(osm_feats)
        row.update(rs_feats)
        return row, district, in_study_area


def prepare_feature_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURE_COLS].copy()
    for c in CAT_COLS:
        out[c] = out[c].astype(str)
    for c in NUM_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])


def get_candidate_models() -> dict[str, Any]:
    return {
        "RF_Base": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "RF_Tuned": RandomForestRegressor(
            n_estimators=400, max_depth=10, min_samples_leaf=4,
            max_features="sqrt", random_state=42, n_jobs=-1,
        ),
        "XGB_Base": XGBRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1,
        ),
        "XGB_Tuned": XGBRegressor(
            n_estimators=300, learning_rate=0.04, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
        ),
        "LGBM_Base": LGBMRegressor(
            n_estimators=200, learning_rate=0.1, random_state=42, verbose=-1, n_jobs=-1,
        ),
        "LGBM_Tuned": LGBMRegressor(
            n_estimators=300, learning_rate=0.04, num_leaves=15,
            min_child_samples=15, subsample=0.8, random_state=42, verbose=-1, n_jobs=-1,
        ),
    }


def evaluate_spatial_cv(df: pd.DataFrame, model_cfg: Any | None = None) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Run 5-fold Spatial Block CV and return (R2, RMSE, oof_pred, blocks)."""
    X = prepare_feature_df(df)
    y = df["unit_tl_m2"].values.astype(float)
    y_log = np.log1p(y)

    n_splits = min(5, max(2, len(df) // 20))
    blocks = KMeans(n_clusters=n_splits, random_state=42, n_init=10).fit_predict(df[["x", "y"]].values)
    gkf = GroupKFold(n_splits=n_splits)

    est = model_cfg if model_cfg is not None else get_candidate_models()["XGB_Base"]
    oof_pred = np.zeros(len(df))
    for tr_idx, va_idx in gkf.split(X, y_log, groups=blocks):
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        pipe.fit(X.iloc[tr_idx], y_log[tr_idx])
        pred_log = pipe.predict(X.iloc[va_idx])
        oof_pred[va_idx] = np.expm1(np.clip(pred_log, 0, None))

    r2_val = float(r2_score(y, oof_pred))
    rmse_val = float(root_mean_squared_error(y, oof_pred))
    return r2_val, rmse_val, oof_pred, blocks


def fit_full_pipeline(df: pd.DataFrame, model_cfg: Any | None = None) -> Pipeline:
    X = prepare_feature_df(df)
    y_log = np.log1p(df["unit_tl_m2"].values.astype(float))
    est = model_cfg if model_cfg is not None else get_candidate_models()["XGB_Base"]
    pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
    pipe.fit(X, y_log)
    return pipe


def predict_tl_m2(pipe: Pipeline, X_df: pd.DataFrame) -> np.ndarray:
    X = prepare_feature_df(X_df)
    pred_log = pipe.predict(X)
    return np.expm1(np.clip(pred_log, 0, None))


def compute_grid_and_district_predictions(
    pipe: Pipeline,
    grid_base_df: pd.DataFrame,
    ilce_gdf: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], float]:
    """
    Predict TL/m2 over the pre-cached study-area regular grid, compute Land Price Index
    (study-area median = 100), and aggregate median predictions per district.
    """
    preds = predict_tl_m2(pipe, grid_base_df)
    study_median = float(np.median(preds))
    if study_median <= 0:
        study_median = 1.0

    grid_out = grid_base_df[["cell_id", "district", "latitude", "longitude", "x", "y"]].copy()
    grid_out["pred_tl_m2"] = np.round(preds, 2)
    grid_out["price_index"] = np.round((preds / study_median) * 100.0, 2)
    grid_out["value_tier"] = [classify_value_tier(idx) for idx in grid_out["price_index"]]

    # Aggregate by district
    dist_stats = (
        grid_out.groupby("district", as_index=False)
        .agg(
            median_pred_tl_m2=("pred_tl_m2", "median"),
            mean_pred_tl_m2=("pred_tl_m2", "mean"),
            median_price_index=("price_index", "median"),
            n_cells=("cell_id", "count"),
        )
    )
    ilce_merged = ilce_gdf.merge(dist_stats, left_on="ilce_name", right_on="district", how="left")
    ilce_merged["median_pred_tl_m2"] = ilce_merged["median_pred_tl_m2"].fillna(study_median).round(2)
    ilce_merged["mean_pred_tl_m2"] = ilce_merged["mean_pred_tl_m2"].fillna(study_median).round(2)
    ilce_merged["median_price_index"] = ilce_merged["median_price_index"].fillna(100.0).round(2)
    ilce_merged["n_cells"] = ilce_merged["n_cells"].fillna(0).astype(int)
    ilce_geojson = json.loads(ilce_merged.to_json())

    return grid_out, ilce_geojson, round(study_median, 2)
