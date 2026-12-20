# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25457950.svg)](https://doi.org/10.5281/zenodo.25457950)

> **Course:** CME434 Geographic Information Systems — Department of Computer Engineering, Karabük University  
> **Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
> **Hosted Web GIS Application:** [https://YOUR-HOSTED-APP-URL](https://istanbul-land-valuation-gis-deploy.onrender.com) *(Update after deploying to Hugging Face Spaces or Render)*

---

## Group Members

| # | Full Name | Student Number |
| :--- | :--- | :--- |
| 1 | **ABDULLA SABAA ALLIL** | `2210213553` |
| 2 | **AHMED AL-SOUDI** | `2210213530` |
| 3 | **OMAR AHMED** | `2210213614` |
| 4 | **MOHAMMAD MEZEL** | `2210213525` |

*(Update student numbers in `README.md` and `config/project_info.json` before creating the final GitHub release for Zenodo.)*

---

## Project Overview

This open-source Web GIS and Machine Learning Decision Support System (DSS) estimates land parcel unit values (**TL/m²**) and **Land Price Indices (study-area median = 100)** across **Istanbul, Türkiye (39 Districts / İlçeler)**. It combines parcel listing attributes, local OpenStreetMap (OSM) accessibility layers, and Google Earth Engine (GEE) remote-sensing indicators (Sentinel-2, SRTM, VIIRS Nighttime Lights, Dynamic World) into a standalone FastAPI + Leaflet web application.

> **Guidance Only Disclaimer:** All predicted land values (TL/m²) and Price Indices produced by this system are for academic research and decision support only. They do **not** constitute an official appraisal by a licensed valuation expert.

> **Data Privacy & Compliance Notice:** In accordance with project guidelines, raw listing `URL`s and `İlan No` identifiers are excluded from this public GitHub repository and Zenodo archive, and are retained solely in the private project report appendix. Only anonymized `parcel_id` (`IST-001`–`IST-300`), `listing_date`, coordinates, parcel attributes, target prices, and spatial/remote-sensing features are published here.

---

## Key Capabilities (Web GIS Application)

1. **Interactive Click-to-Value Map & Parcel Inspector:** Click any point in Istanbul to compute local OSM accessibility and Remote Sensing features on the standalone backend and predict TL/m², total price, and Land Price Index.
2. **Fair-Price Check for Buyers (±15%):** Compare asking prices against ML predictions and classify parcels as **Underpriced**, **Fair**, or **Overpriced**.
3. **Best-Value Search & Filtering:** Search listings by budget (TL), parcel area (m²), and zoning (`İmar Durumu`), and filter by district and value class.
4. **Urban Planning Scenario Simulator:** Modify zoning/`Emsal`/`Gabari` or place hypothetical new **Metro/Rail Stations, Parks, Schools, or Hospitals** on the map to evaluate parcel-level and 4 km neighbourhood spillover impacts.
5. **Land Price Index Maps:** Switch between **39 District (İlçe) Choropleth** and **1 km Regular Study-Area Grid** views (`study-area median = 100`) with a clear legend.
6. **Data Upload, Validation & Model Retraining:** Download CSV/GeoJSON templates, upload new listings with automated schema and coordinate validation, retrain the model with 5-fold Spatial Block CV, view before/after metrics and version history, and download updated results.
7. **Standalone Offline-Capable Backend:** All vector layers (`osm_layers_32635.gpkg`, `ilce_boundaries.geojson`, `basemap_vectors.geojson`), local remote-sensing grid (`rs_feature_grid.npz`), and Leaflet assets are bundled locally—no GEE or Google Maps API calls are made at runtime. An optional online OpenStreetMap tile layer can be toggled on/off.

---

## Methodology & Spatial Evaluation Summary

- **Study Area:** Istanbul Province (39 İlçeler), Türkiye; 300 land listings collected Nov–Dec 2026; Sentinel-2 RGB reference exported via Google Earth Engine (`reports/gee_feature_extraction.js`).
- **Spatial Autocorrelation:** Global Moran's I on `log(unit_tl_m2)` ($k=8$ KNN) = **0.6934** ($z = 26.40$, $p = 0.001$), confirming strong spatial clustering; LISA cluster map saved in `reports/figures/lisa_map.png`.
- **Feature Engineering (33 Features):**
  - *Parcel Attributes:* `m2`, `Imar_Durumu`, `Tapu_Durumu`, `Kaks_Emsal`, `Gabari`, `Kimden`, `land_category`, `has_exact_coords`, coordinates (`latitude`, `longitude`, `x`, `y`).
  - *Local OSM Accessibility (EPSG:32635):* Distances to `main_road`, `public_transport`, `school`, `hospital`, `park`, `supermarket`, `coastline`, `waterway`, plus 1000 m / 3000 m facility counts.
  - *GEE Remote Sensing (250 m buffer):* `NDVI`, `NDBI`, `MNDWI` (Sentinel-2 SR), `viirs_nightlights`, `elevation` & `slope_deg` (SRTM 30 m), `built_up_share`, `built_up_change`, and `land_cover_mode` (Dynamic World).
- **Spatial Block Cross-Validation (5-Fold `KMeans` + `GroupKFold`):** Models compared across **Random Forest**, **XGBoost**, and **LightGBM** (Base & Tuned); best model explained with **SHAP** (`reports/figures/shap_summary_best_model.png`).

---

## Repository Structure

```text
├── app/
│   ├── main.py                  # FastAPI standalone backend
│   ├── ml_engine.py             # Local STRtree OSM + RS feature engine & Spatial ML pipeline
│   └── static/                  # Offline-bundled Leaflet JS/CSS + Web GIS interface
├── config/
│   └── project_info.json        # Project title, course, supervisor & group members
├── data/
│   ├── layers/                  # Local OSM GeoPackage, 39-district GeoJSON, RS grid, vector basemap
│   └── processed/               # Anonymized dataset, data dictionary, grid & parcel predictions
├── models/                      # Saved joblib pipeline, metadata & version history
├── reports/
│   ├── figures/                 # LISA map, SHAP summary, Sentinel-2 RGB
│   └── gee_feature_extraction.js
├── scripts/
│   ├── 01_prepare_public_data.py
│   ├── 02_spatial_autocorrelation.py
│   ├── 03_train_and_evaluate.py
│   └── 04_build_study_area_grid.py
├── Dockerfile                   # Container image for Hugging Face Spaces / Render
├── render.yaml                  # Render deployment blueprint
└── requirements.txt
```

---

## Running Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Then open `http://localhost:7860` in your browser.

To reproduce the full data preparation, spatial autocorrelation, ML training, and grid mapping pipeline from scratch:

```bash
python scripts/02_spatial_autocorrelation.py
python scripts/03_train_and_evaluate.py
python scripts/04_build_study_area_grid.py
```

---

## Hosting & Zenodo Archive Checklist

1. **GitHub:** Push this repository to a **public** GitHub repository (ensure all 4 group members have commits in the commit history).
2. **Zenodo DOI:** Connect your GitHub account at [zenodo.org](https://zenodo.org), enable the repository, and create a GitHub Release (`v1.0.0`). In the Zenodo metadata, list all 4 group members as authors and include `Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab`. Replace `PENDING` in the DOI badge above with your assigned DOI.
3. **Public Web Hosting (Free Python Backend):**
   - **Hugging Face Spaces (Recommended):** Create a new Space -> SDK: **Docker** -> connect/push this repo (runs automatically on port `7860` via `Dockerfile`).
   - **Render:** Create a new Web Service from your GitHub repo using `render.yaml` (`Docker`).
