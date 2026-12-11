"""Task 2 step 1 — spatially stratified sample of fields for satellite extraction.

Strata = shard (10 areas, west->east Sangli) x size class (<0.15 / 0.15–0.5 / >0.5 ha).
Inside each stratum, fields are picked round-robin across their dominant 2024–26 crop,
so sugarcane, Rabi, Kharif and UNKNOWN fields are all represented.

Run:  python src/sample_fields.py
Out:  data/task2_sample_fields.geojson, outputs/tables/task2/sample_summary.csv
"""
import geopandas as gpd
import numpy as np
import pandas as pd

import config as C
from load_data import load_fields, load_seasons


def main():
    fields, seasons = load_fields(), load_seasons()

    # seasons that overlap the Task 2 window
    t0, t1 = pd.Timestamp(C.T2_START), pd.Timestamp(C.T2_END)
    win = seasons[(seasons["season_end"] >= t0) & (seasons["season_start"] <= t1)]
    stats = win.groupby("field_id").agg(
        n_win_seasons=("crop_1", "size"),
        dominant_crop=("crop_1", lambda x: x.value_counts().idxmax()),
    )
    stats = stats[stats["n_win_seasons"] >= C.T2_MIN_SEASONS]

    pix_path = C.TAB_DIR / "p1_pixel_centre_counts.csv"
    pix = pd.read_csv(pix_path)[["field_id", "pixels_b10", "pixels_b5", "pixels_b0", "tier_real"]]

    f = fields.merge(stats, left_on="field_id", right_index=True).merge(pix, on="field_id", how="left")
    f["size_class"] = pd.cut(f["area_ha"], C.T2_SIZE_CLASSES, labels=C.T2_SIZE_LABELS, right=False)

    rng = np.random.default_rng(C.SEED)
    f["rnd"] = rng.random(len(f))
    # rank inside (shard, size, crop) so the first picks cycle through different crops
    f = f.sort_values("rnd")
    f["crop_rank"] = f.groupby(["shard", "size_class", "dominant_crop"], observed=True).cumcount()
    f = f.sort_values(["crop_rank", "rnd"])
    sample = f.groupby(["shard", "size_class"], observed=True).head(C.T2_PER_CELL)

    sample = gpd.GeoDataFrame(sample.drop(columns=["rnd", "crop_rank"]), crs=fields.crs)
    sample = sample.sort_values(["shard", "size_class", "field_id"]).reset_index(drop=True)
    sample["size_class"] = sample["size_class"].astype(str)
    out = C.DATA_DIR / "task2_sample_fields.geojson"
    sample.to_file(out, driver="GeoJSON")

    C.TAB_DIR_T2.mkdir(parents=True, exist_ok=True)
    summary = pd.crosstab(sample["shard"], sample["size_class"], margins=True)
    summary.to_csv(C.TAB_DIR_T2 / "sample_summary.csv")
    print(f"Sampled {len(sample)} fields -> {out}\n")
    print("Fields per shard x size class:\n", summary, "\n")
    print("Dominant crop:\n", sample["dominant_crop"].value_counts().to_string(), "\n")
    print("Buffer tier:\n", sample["tier_real"].value_counts().to_string())


if __name__ == "__main__":
    main()