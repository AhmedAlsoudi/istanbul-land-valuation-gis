"""
Compute Global Moran's I and Local Indicators of Spatial Association (LISA)
on log(unit_tl_m2) for the Istanbul land parcel dataset.
"""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN
from shapely.geometry import Point

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = PROJECT_ROOT / "data" / "processed" / "public_regression_dataset.csv"
OUT_FIG = PROJECT_ROOT / "reports" / "figures" / "lisa_map.png"
OUT_JSON = PROJECT_ROOT / "data" / "processed" / "moran_summary.json"


def main():
    df = pd.read_csv(DATA_CSV)
    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(xy) for xy in zip(df["x"], df["y"])],
        crs="EPSG:32635",
    )

    y = np.log(gdf["unit_tl_m2"].values)
    w = KNN.from_dataframe(gdf, k=8)
    w.transform = "r"

    mi = Moran(y, w, permutations=999)
    lisa = Moran_Local(y, w, permutations=999)

    labels = {1: "HH (High-High)", 2: "LH (Low-High)", 3: "LL (Low-Low)", 4: "HL (High-Low)"}
    gdf["lisa_sig"] = lisa.p_sim < 0.05
    gdf["lisa_cluster"] = [
        labels[q] if sig else "Not Significant"
        for q, sig in zip(lisa.q, gdf["lisa_sig"])
    ]

    summary = {
        "global_morans_i": round(float(mi.I), 4),
        "p_value_sim": round(float(mi.p_sim), 4),
        "z_score_sim": round(float(mi.z_sim), 4),
        "n_samples": int(len(gdf)),
        "knn_k": 8,
        "lisa_counts": gdf["lisa_cluster"].value_counts().to_dict(),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Moran's I summary:", summary)

    color_map = {
        "HH (High-High)": "#d7191c",
        "LL (Low-Low)": "#2c7bb6",
        "HL (High-Low)": "#fdae61",
        "LH (Low-High)": "#abd9e9",
        "Not Significant": "#d3d3d3",
    }
    fig, ax = plt.subplots(figsize=(10, 8))
    for cat, color in color_map.items():
        sub = gdf[gdf["lisa_cluster"] == cat]
        if len(sub) > 0:
            sub.plot(
                ax=ax,
                color=color,
                label=f"{cat} ({len(sub)})",
                markersize=45 if cat != "Not Significant" else 20,
                edgecolor="black" if cat != "Not Significant" else "none",
                linewidth=0.5,
                alpha=0.85,
            )

    ax.set_title(
        f"LISA Cluster Map — log(unit_tl_m2)\nGlobal Moran's I = {mi.I:.4f} (p = {mi.p_sim:.4f})",
        fontsize=13,
    )
    ax.set_xlabel("X (m) — EPSG:32635")
    ax.set_ylabel("Y (m) — EPSG:32635")
    ax.legend(title="Cluster Type (p < 0.05)", loc="best")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=200)
    plt.close()
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()
