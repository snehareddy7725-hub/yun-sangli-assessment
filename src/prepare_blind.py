"""Task 3 — give each blind field its buffer tier (10 m -> 5 m -> 0 m) so extract_gee.py can use it.

Run:  python src/prepare_blind.py
Out:  data/blind_fields_prepared.geojson
"""
import geopandas as gpd
import numpy as np

import config as C
from pixel_centre_check import count_centres


def main():
    b = gpd.read_file(C.DATA_DIR / "blind_test_fields.geojson")
    geom = b.to_crs(C.UTM_CRS).geometry.make_valid()
    n = {bb: np.array([count_centres(g.buffer(-bb) if bb else g) for g in geom]) for bb in (10, 5, 0)}
    b["tier_real"] = np.select([n[10] >= 1, n[5] >= 1, n[0] >= 1],
                               ["buffer_10m", "buffer_5m", "no_buffer"], default="centre_pixel")
    b.to_file(C.DATA_DIR / "blind_fields_prepared.geojson", driver="GeoJSON")
    print(f"{len(b)} blind fields; tiers: {b['tier_real'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
