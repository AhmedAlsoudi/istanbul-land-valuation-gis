"""End-to-end verification tests for all Web GIS DSS backend endpoints."""
import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app


def run_all_tests():
    with TestClient(app) as client:
        # 1. HTML & Mandatory Attribution
        r = client.get("/")
        assert r.status_code == 200
        html = r.text
        html_lower = html.lower()
        for req_str in [
            "A GIS and ML-Based Land Parcel Valuation System for Decision Support",
            "ABDULLA SABAA ALLIL",
            "AHMED AL-SOUDI",
            "OMAR AHMED",
            "MOHAMMAD MEZEL",
            "Sohaib K. M. Abujayyab",
            "not an official appraisal",
        ]:
            assert req_str.lower() in html_lower, f"Missing mandatory text in HTML: {req_str}"
        print("[PASS] GET / & mandatory attribution + disclaimer")

        # 2. Bootstrap & Offline Layers
        r = client.get("/api/bootstrap")
        assert r.status_code == 200
        boot = r.json()
        assert len(boot["parcels"]) == 300
        assert len(boot["grid_points"]) == 5457
        assert len(boot["ilce_geojson"]["features"]) == 39
        assert boot["model_metadata"]["version"] == "v1.0.0"
        print("[PASS] GET /api/bootstrap (300 parcels, 5457 grid cells, 39 districts)")

        assert client.get("/api/layers/basemap").status_code == 200
        for fig in ["lisa_map.png", "shap_summary_best_model.png", "sentinel2_rgb_istanbul.png"]:
            assert client.get(f"/api/figures/{fig}").status_code == 200
        print("[PASS] Offline vector basemap & figures")

        # 3. Click-to-Value Prediction & Fair-Price Check
        r = client.post("/api/predict", json={
            "latitude": 41.055,
            "longitude": 29.020,
            "m2": 400,
            "Imar_Durumu": "Konut Imarli",
            "asking_price_tl": 4000000,
        })
        assert r.status_code == 200
        pred = r.json()
        assert pred["predicted_unit_tl_m2"] > 0
        assert pred["price_index"] > 0
        assert pred["fair_check"]["label"] in ("Underpriced", "Fair", "Overpriced")
        assert "dist_main_road_m" in pred["computed_features"]
        print(f"[PASS] POST /api/predict -> {pred['district']}, {pred['predicted_unit_tl_m2']} TL/m2, FairCheck={pred['fair_check']['label']}")

        # 4. Search & Filter
        r = client.get("/api/search?max_budget=50000000&min_m2=200&imar=Konut%20Imarli")
        assert r.status_code == 200
        sr = r.json()
        assert sr["total_matches"] > 0
        print(f"[PASS] GET /api/search -> {sr['total_matches']} matches")

        # 5. Scenario Simulator (Emsal + New Metro + New Park)
        r = client.post("/api/scenario", json={
            "parcel_id": "IST-002",
            "new_emsal": "1.5",
            "new_imar": "Konut + Ticari Imarli",
            "extra_infra": [
                {"type": "public_transport", "latitude": 41.144, "longitude": 28.461, "name": "New Metro"},
                {"type": "park", "latitude": 41.145, "longitude": 28.459, "name": "New Park"},
            ],
        })
        assert r.status_code == 200
        sc = r.json()
        assert sc["target"]["after_dist_public_transport_m"] <= sc["target"]["before_dist_public_transport_m"]
        assert len(sc["affected_parcels"]) > 0
        print(f"[PASS] POST /api/scenario -> {sc['target']['before_tl_m2']} -> {sc['target']['after_tl_m2']} TL/m2, {len(sc['affected_parcels'])} spillover parcels")

        # 6. Templates + Invalid Upload Validation
        assert client.get("/api/template/csv").status_code == 200
        assert client.get("/api/template/geojson").status_code == 200

        bad_csv = b"latitude,longitude,m2,Imar_Durumu,unit_tl_m2\n10.0,10.0,-5,Tarla,1000\n"
        r_bad = client.post("/api/upload", files={"file": ("bad.csv", io.BytesIO(bad_csv), "text/csv")})
        assert r_bad.status_code == 422
        print("[PASS] POST /api/upload rejects invalid coordinates/m2 with 422 clear error")

        # 7. Valid Upload + Retrain + Reset
        tpl_csv = client.get("/api/template/csv").content
        r_ok = client.post("/api/upload", files={"file": ("upload_template.csv", io.BytesIO(tpl_csv), "text/csv")})
        assert r_ok.status_code == 200
        up_json = r_ok.json()
        assert up_json["n_rows"] == 2
        assert up_json["auto_computed_gis_features"] is True
        print("[PASS] POST /api/upload validates template CSV & computes local GIS/RS features")

        r_ret = client.post("/api/retrain")
        assert r_ret.status_code == 200
        ret_json = r_ret.json()
        assert ret_json["comparison"]["before"]["version"] == "v1.0.0"
        assert ret_json["comparison"]["after"]["version"] == "v1.1.0"
        assert ret_json["comparison"]["after"]["n_samples"] == 302
        print(f"[PASS] POST /api/retrain -> v1.0.0 -> v1.1.0 (R2: {ret_json['comparison']['before']['spatial_r2']} -> {ret_json['comparison']['after']['spatial_r2']})")

        r_rst = client.post("/api/reset")
        assert r_rst.status_code == 200
        assert r_rst.json()["model_metadata"]["version"] == "v1.0.0"
        assert len(r_rst.json()["parcels"]) == 300
        print("[PASS] POST /api/reset restores v1.0.0 cleanly")

        # 8. Downloads
        for art in ["parcels.csv", "parcels.geojson", "grid.csv", "grid.geojson", "models_comparison.csv"]:
            rd = client.get(f"/api/download/{art}")
            assert rd.status_code == 200 and len(rd.content) > 100
        print("[PASS] All 5 download endpoints verified")


if __name__ == "__main__":
    run_all_tests()
