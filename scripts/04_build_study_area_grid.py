"""
Generate a regular 1000m spatial grid across all 39 Istanbul districts,
compute local OSM + Remote Sensing features for every grid cell,
predict unit land values (TL/m2) and Land Price Index (study-area median = 100),
and save both the reusable base feature grid and predicted grid/district layers.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from shapely.geometry import Point

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ml_engine import (
    LAYERS_DIR,
    MODELS_DIR,
    OSM_LAYERS,
    PROCESSED_DIR,
    RADII_CONFIG,
    RS_COLS,
    compute_grid_and_district_predictions,
)

GRID_STEP_M = 1000.0


def build_grid_base_features(ilce_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    ilce_32635 = ilce_gdf.to_crs(32635)
    minx, miny, maxx, maxy = ilce_32635.total_bounds

    xs = np.arange(minx + GRID_STEP_M / 2, maxx, GRID_STEP_M)
    ys = np.arange(miny + GRID_STEP_M / 2, maxy, GRID_STEP_M)
    xx, yy = np.meshgrid(xs, ys)
    cand_x = xx.ravel()
    cand_y = yy.ravel()

    pts_32635 = gpd.GeoDataFrame(
        {"x": cand_x, "y": cand_y},
        geometry=[Point(xy) for xy in zip(cand_x, cand_y)],
        crs="EPSG:32635",
    )
    joined = gpd.sjoin(pts_32635, ilce_32635[["ilce_name", "geometry"]], how="inner", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")].reset_index(drop=True)
    joined = joined.rename(columns={"ilce_name": "district"})
    joined.insert(0, "cell_id", [f"G-{i + 1:04d}" for i in range(len(joined))])
    print(f"Created {len(joined)} regular {int(GRID_STEP_M)}m grid cells inside Istanbul districts.")

    # Transform to WGS84
    to_4326 = Transformer.from_crs(32635, 4326, always_xy=True)
    lons, lats = to_4326.transform(joined["x"].values, joined["y"].values)
    joined["latitude"] = np.round(lats, 6)
    joined["longitude"] = np.round(lons, 6)
    joined["x"] = np.round(joined["x"].values, 2)
    joined["y"] = np.round(joined["y"].values, 2)

    # Standard representative residential parcel assumptions for grid valuation
    joined["land_category"] = "imarli-konut"
    joined["Imar_Durumu"] = "Konut Imarli"
    joined["Tapu_Durumu"] = "Müstakil Tapulu"
    joined["Kimden"] = "Emlakci"
    joined["Kaks_Emsal"] = "0.5"
    joined["Gabari"] = "9.5"
    joined["m2"] = 500.0
    joined["has_exact_coords"] = "True"

    # Compute OSM distances & counts using fast GeoPandas spatial joins
    gpkg_path = LAYERS_DIR / "osm_layers_32635.gpkg"
    available = {name for name, _ in pyogrio.list_layers(gpkg_path)}
    for layer in OSM_LAYERS:
        if layer not in available:
            continue
        g = gpd.read_file(gpkg_path, layer=layer)
        g = g[g.geometry.notna() & ~g.geometry.is_empty][["geometry"]]

        j = gpd.sjoin_nearest(joined[["geometry"]], g, how="left", distance_col="d")
        j = j[~j.index.duplicated(keep="first")]
        joined[f"dist_{layer}_m"] = j["d"].round(1).values

        for r in RADII_CONFIG.get(layer, []):
            buf = joined[["geometry"]].copy()
            buf["geometry"] = buf.geometry.buffer(r)
            jj = gpd.sjoin(buf, g, predicate="intersects")
            joined[f"n_{layer}_{r}m"] = jj.groupby(level=0).size().reindex(joined.index).fillna(0).astype(int).values

    # Lookup local Remote Sensing grid
    rs_data = np.load(LAYERS_DIR / "rs_feature_grid.npz")
    rs_xs, rs_ys = rs_data["xs"], rs_data["ys"]
    dx, dy = float(rs_xs[1] - rs_xs[0]), float(rs_ys[1] - rs_ys[0])
    ixs = np.clip(np.round((joined["x"].values - rs_xs[0]) / dx).astype(int), 0, len(rs_xs) - 1)
    iys = np.clip(np.round((joined["y"].values - rs_ys[0]) / dy).astype(int), 0, len(rs_ys) - 1)
    for col in RS_COLS:
        vals = rs_data[col][iys, ixs]
        joined[col] = vals.astype(int) if col == "land_cover_mode" else np.round(vals.astype(float), 6)

    grid_base = pd.DataFrame(joined.drop(columns=["geometry"]))
    base_path = LAYERS_DIR / "study_grid_base.csv"
    grid_base.to_csv(base_path, index=False, encoding="utf-8-sig")
    print(f"Saved reusable grid base features: {base_path} ({base_path.stat().st_size / 1024:.1f} KB)")
    return grid_base


def main():
    ilce_gdf = gpd.read_file(LAYERS_DIR / "ilce_boundaries.geojson")
    grid_base = build_grid_base_features(ilce_gdf)

    pipe = joblib.load(MODELS_DIR / "model_pipeline.joblib")
    grid_out, ilce_geojson, grid_median = compute_grid_and_district_predictions(pipe, grid_base, ilce_gdf)

    grid_csv = PROCESSED_DIR / "grid_predictions.csv"
    grid_out.to_csv(grid_csv, index=False, encoding="utf-8-sig")

    ilce_out = PROCESSED_DIR / "ilce_price_index.geojson"
    ilce_out.write_text(json.dumps(ilce_geojson), encoding="utf-8")

    # Update metadata with grid median
    meta_path = MODELS_DIR / "model_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["grid_median_tl_m2"] = grid_median
    meta["n_grid_cells"] = int(len(grid_out))
    meta["grid_step_m"] = int(GRID_STEP_M)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (MODELS_DIR / "base_model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (MODELS_DIR / "model_history.json").write_text(json.dumps([meta], indent=2), encoding="utf-8")

    print(f"Saved {grid_csv} ({len(grid_out)} cells, study-area grid median = {grid_median:.2f} TL/m2)")
    print(f"Saved {ilce_out}")


if __name__ == "__main__":
    main()
