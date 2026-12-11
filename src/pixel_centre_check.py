"""Count real Sentinel-2 pixel centres inside each field after buffering.

Area >= 100 m² does not guarantee a whole pixel fits inside: the pixel grid is fixed,
so the leftover shape can straddle several pixels. GEE's reduceRegion counts a pixel
only if its CENTRE falls inside the polygon, so this script counts exactly that.
Sentinel-2 10 m pixels in UTM zone 43N sit on a grid aligned to multiples of 10 m.

Run:  python src/pixel_centre_check.py
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import config as C

STEP = C.S2_PIXEL_M


def count_centres(poly, step=STEP):
    """Number of 10 m pixel centres (x = 10k + 5, y = 10k + 5) inside the polygon."""
    if poly is None or poly.is_empty:
        return 0
    minx, miny, maxx, maxy = poly.bounds
    xs = np.arange(np.floor(minx / step) * step + step / 2, maxx, step)
    ys = np.arange(np.floor(miny / step) * step + step / 2, maxy, step)
    if len(xs) == 0 or len(ys) == 0:
        return 0
    X, Y = np.meshgrid(xs, ys)
    return int(shapely.contains_xy(poly, X.ravel(), Y.ravel()).sum())


def main():
    f = gpd.read_parquet(C.CACHE_DIR / "fields_all.parquet").to_crs(C.UTM_CRS)
    geom = f.geometry.make_valid()
    out = pd.DataFrame({"field_id": f["field_id"].values, "area_ha": f["area_ha"].values})

    for b in [10, 5, 0]:
        inner = geom.buffer(-b) if b else geom
        n = np.array([count_centres(p) for p in inner])
        out[f"pixels_b{b}"] = n
        print(f"buffer {b:>2} m: 0 pixels = {(n == 0).mean():6.1%} | "
              f"1-2 pixels = {((n >= 1) & (n <= 2)).mean():6.1%} | median pixels = {np.median(n):.0f}")

    out["tier_real"] = np.select(
        [out["pixels_b10"] >= 1, out["pixels_b5"] >= 1, out["pixels_b0"] >= 1],
        ["buffer_10m", "buffer_5m", "no_buffer"], default="centre_pixel")
    print("\nCascade using real pixel centres:")
    print((100 * out["tier_real"].value_counts(normalize=True)).round(2).to_string())

    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.TAB_DIR / "p1_pixel_centre_counts.csv", index=False)


if __name__ == "__main__":
    main()