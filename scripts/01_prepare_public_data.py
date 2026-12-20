"""
Prepare public, anonymized dataset, spatial layers, local raster grid,
and lightweight offline vector basemap for the Istanbul Land Valuation DSS.

Privacy Note (Course Deliverable Rule):
Raw listing URLs and Ilan_No identifiers are NEVER written to the public
repository outputs. Listings receive an anonymous parcel_id (IST-001..IST-300).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = Path(r"c:\Users\ahmed\Desktop\GIS proj\GIS proj\01")

RAW_ORIG_CSV = SRC_ROOT / "data" / "raw" / "clean_land_dataset-original.csv"
REG_V2_CSV = SRC_ROOT / "data" / "processed" / "ML" / "regression_dataset-v2.csv"
ILCE_SRC_GEOJSON = SRC_ROOT / "data" / "istanbul cord" / "ilce_geojson.json"
OSM_GPKG = PROJECT_ROOT / "data" / "layers" / "osm_layers_32635.gpkg"

OUT_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_LAYERS = PROJECT_ROOT / "data" / "layers"


def build_ilce_boundaries() -> gpd.GeoDataFrame:
    ilce = gpd.read_file(ILCE_SRC_GEOJSON)
    ilce["ilce_name"] = ilce["display_name"].astype(str).apply(lambda s: s.split(",")[0].strip())
    ilce_clean = ilce[["ilce_name", "geometry"]].copy()
    ilce_clean["geometry"] = ilce_clean.geometry.simplify(0.0004, preserve_topology=True)
    out_path = OUT_LAYERS / "ilce_boundaries.geojson"
    ilce_clean.to_file(out_path, driver="GeoJSON")
    print(f"Saved {out_path} ({len(ilce_clean)} districts, {out_path.stat().st_size / 1024:.1f} KB)")
    return ilce_clean


def build_public_dataset(ilce_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    df_ml = pd.read_csv(REG_V2_CSV)
    df_orig = pd.read_csv(RAW_ORIG_CSV)[["Ilan_No", "Ilan_Tarihi"]].drop_duplicates("Ilan_No")

    merged = df_ml.merge(df_orig, on="Ilan_No", how="left")
    merged = merged.rename(columns={"Ilan_Tarihi": "listing_date"})
    merged["listing_date"] = merged["listing_date"].fillna("2026-11-01")

    # Assign anonymous IDs and remove raw Ilan_No
    merged.insert(0, "parcel_id", [f"IST-{i + 1:03d}" for i in range(len(merged))])
    merged = merged.drop(columns=["Ilan_No"])

    # Spatial join with Istanbul 39 districts
    pts = gpd.GeoDataFrame(
        merged[["parcel_id"]].copy(),
        geometry=[Point(xy) for xy in zip(merged["longitude"], merged["latitude"])],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, ilce_gdf[["ilce_name", "geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    merged["district"] = joined["ilce_name"].fillna("Istanbul").values

    # Reorder columns cleanly
    front_cols = [
        "parcel_id", "listing_date", "district", "latitude", "longitude", "x", "y",
        "unit_tl_m2", "Fiyat_TL", "m2", "land_category", "Imar_Durumu",
        "Tapu_Durumu", "Kimden", "Kaks_Emsal", "Gabari", "has_exact_coords"
    ]
    other_cols = [c for c in merged.columns if c not in front_cols]
    merged = merged[front_cols + other_cols]

    csv_path = OUT_PROCESSED / "public_regression_dataset.csv"
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Saved {csv_path} ({merged.shape[0]} rows, {merged.shape[1]} cols)")

    # Save anonymized GeoPackage point layer (EPSG:4326)
    gdf_pts = gpd.GeoDataFrame(
        merged.copy(),
        geometry=[Point(xy) for xy in zip(merged["longitude"], merged["latitude"])],
        crs="EPSG:4326",
    )
    gpkg_path = OUT_PROCESSED / "value_points.gpkg"
    gdf_pts.to_file(gpkg_path, layer="value_points", driver="GPKG")
    print(f"Saved {gpkg_path}")
    return merged


def build_rs_feature_grid(df: pd.DataFrame, ilce_gdf: gpd.GeoDataFrame) -> None:
    """
    Create a local 500m raster grid of GEE remote-sensing features (EPSG:32635)
    interpolated via IDW (k=8) from the 300 observed GEE points so any location
    in Istanbul can query RS features locally without calling GEE APIs.
    """
    ilce_32635 = ilce_gdf.to_crs(32635)
    minx, miny, maxx, maxy = ilce_32635.total_bounds
    step = 500.0
    xs = np.arange(minx, maxx + step, step)
    ys = np.arange(miny, maxy + step, step)
    xx, yy = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])

    src_xy = df[["x", "y"]].values
    tree = cKDTree(src_xy)
    dists, idxs = tree.query(grid_pts, k=8)
    weights = 1.0 / np.maximum(dists, 1e-3) ** 2
    weights /= weights.sum(axis=1, keepdims=True)

    rs_cont_cols = [
        "NDVI", "NDBI", "MNDWI", "viirs_nightlights",
        "elevation", "slope_deg", "built_up_share", "built_up_change"
    ]
    arrays = {}
    for col in rs_cont_cols:
        vals = df[col].values[idxs]
        interp = (vals * weights).sum(axis=1).reshape(len(ys), len(xs)).astype(np.float32)
        arrays[col] = interp

    # Nearest land_cover_mode
    nearest_idx = idxs[:, 0]
    arrays["land_cover_mode"] = df["land_cover_mode"].values[nearest_idx].reshape(len(ys), len(xs)).astype(np.int16)

    out_npz = OUT_LAYERS / "rs_feature_grid.npz"
    np.savez_compressed(out_npz, xs=xs.astype(np.float64), ys=ys.astype(np.float64), **arrays)
    print(f"Saved {out_npz} (shape={len(ys)}x{len(xs)}, {out_npz.stat().st_size / 1024:.1f} KB)")


def build_offline_vector_basemap() -> None:
    """
    Create a lightweight WGS84 GeoJSON with coastline, waterways, and
    major road segments (>400m) for fast 100% offline map rendering.
    """
    features = []
    for layer_name, min_len in [("coastline", 0.0), ("waterway", 300.0), ("main_road", 450.0)]:
        g = gpd.read_file(OSM_GPKG, layer=layer_name)
        g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
        if min_len > 0:
            g = g[g.geometry.length >= min_len].copy()
        g["geometry"] = g.geometry.simplify(50.0, preserve_topology=True)
        g = g.to_crs(4326)
        g["layer_type"] = layer_name
        gj = json.loads(g[["layer_type", "geometry"]].to_json())
        features.extend(gj["features"])

    out_gj = OUT_LAYERS / "basemap_vectors.geojson"
    with open(out_gj, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    print(f"Saved {out_gj} ({len(features)} vector features, {out_gj.stat().st_size / 1024:.1f} KB)")


def write_data_dictionary() -> None:
    content = """# Data Dictionary — Istanbul Land Valuation Dataset (Public Anonymized)

> **Privacy Notice:** In compliance with course guidelines, raw listing URLs and `Ilan_No` identifiers are excluded from this public dataset and retained only in the private project appendix.

| Column | Type | Unit / Values | Source | Description |
| :--- | :--- | :--- | :--- | :--- |
| `parcel_id` | string | ID (`IST-001`..`IST-300`) | Anonymized | Anonymous parcel identifier |
| `listing_date` | string | DD/MM/YYYY | Listing Metadata | Date the land listing was recorded (Nov–Dec 2026) |
| `district` | string | Name (39 İlçeler) | OpenStreetMap / Spatial Join | Istanbul district (İlçe) name |
| `latitude` | float | degrees (WGS84) | Parcel Coordinate | WGS84 latitude |
| `longitude` | float | degrees (WGS84) | Parcel Coordinate | WGS84 longitude |
| `x` | float | meters (EPSG:32635) | Projected CRS (UTM Zone 35N) | Projected Easting coordinate |
| `y` | float | meters (EPSG:32635) | Projected CRS (UTM Zone 35N) | Projected Northing coordinate |
| `unit_tl_m2` | float | TRY / m² | Computed (`Fiyat_TL / m2`) | Target label: unit land price per square meter |
| `Fiyat_TL` | float | TRY | Listing Metadata | Asking total price in Turkish Lira |
| `m2` | float | m² | Listing Metadata | Parcel area in square meters |
| `land_category` | string | category | Listing Metadata | Normalized land category slug |
| `Imar_Durumu` | string | category | Listing Metadata | Zoning / development status |
| `Tapu_Durumu` | string | category | Listing Metadata | Title deed status |
| `Kimden` | string | category | Listing Metadata | Seller type |
| `Kaks_Emsal` | string | ratio / text | Listing Metadata | Floor area ratio (Emsal / KAKS) |
| `Gabari` | string | meters / text | Listing Metadata | Maximum permitted building height |
| `has_exact_coords` | bool | boolean | Listing Metadata | Whether exact map coordinate was available |
| `dist_main_road_m` | float | meters | OpenStreetMap (local GPKG) | Nearest main road distance (EPSG:32635) |
| `dist_supermarket_m` | float | meters | OpenStreetMap (local GPKG) | Nearest supermarket distance |
| `n_supermarket_1000m` | int | count | OpenStreetMap (local GPKG) | Supermarkets within 1000 m |
| `n_supermarket_3000m` | int | count | OpenStreetMap (local GPKG) | Supermarkets within 3000 m |
| `dist_school_m` | float | meters | OpenStreetMap (local GPKG) | Nearest school distance |
| `n_school_1000m` | int | count | OpenStreetMap (local GPKG) | Schools within 1000 m |
| `n_school_3000m` | int | count | OpenStreetMap (local GPKG) | Schools within 3000 m |
| `dist_hospital_m` | float | meters | OpenStreetMap (local GPKG) | Nearest hospital distance |
| `dist_park_m` | float | meters | OpenStreetMap (local GPKG) | Nearest park distance |
| `dist_public_transport_m` | float | meters | OpenStreetMap (local GPKG) | Nearest rail/metro/tram/ferry station distance |
| `dist_coastline_m` | float | meters | OpenStreetMap (local GPKG) | Nearest coastline distance |
| `dist_waterway_m` | float | meters | OpenStreetMap (local GPKG) | Nearest river/stream/canal distance |
| `NDVI` | float | index [-1, 1] | GEE Sentinel-2 SR (2025–2026) | Mean vegetation index in 250 m buffer (10 m) |
| `NDBI` | float | index [-1, 1] | GEE Sentinel-2 SR (2025–2026) | Mean built-up index in 250 m buffer (10 m) |
| `MNDWI` | float | index [-1, 1] | GEE Sentinel-2 SR (2025–2026) | Mean water index in 250 m buffer (10 m) |
| `viirs_nightlights` | float | nW·cm⁻²·sr⁻¹ | GEE NOAA VIIRS (2025–2026) | Mean nighttime light radiance in 250 m buffer |
| `elevation` | float | meters | GEE SRTM 30 m | Mean terrain elevation in 250 m buffer |
| `slope_deg` | float | degrees | GEE SRTM 30 m | Mean terrain slope in 250 m buffer |
| `built_up_share` | float | proportion [0, 1] | GEE Dynamic World (2025–2026) | Mean built-up probability in 250 m buffer |
| `built_up_change` | float | delta proportion | GEE Dynamic World (2025–26 vs 2020–21) | Built-up share change over 5 years |
| `land_cover_mode` | int | class 0–8 | GEE Dynamic World (2025–2026) | Dominant land cover class in 250 m buffer |
"""
    (OUT_PROCESSED / "data_dictionary.md").write_text(content, encoding="utf-8")
    print("Saved data_dictionary.md")


def main():
    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT_LAYERS.mkdir(parents=True, exist_ok=True)
    ilce_gdf = build_ilce_boundaries()
    df = build_public_dataset(ilce_gdf)
    build_rs_feature_grid(df, ilce_gdf)
    build_offline_vector_basemap()
    write_data_dictionary()


if __name__ == "__main__":
    main()
