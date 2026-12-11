"""Task 2 step 3 — pull Sentinel-2 (+ Sentinel-1) per-field time series from Google Earth Engine.

For every sampled field and every satellite image:
  * geometry = field shrunk by its cascade tier (10 m -> 5 m -> 0 m, from Task 1)
  * Sentinel-2: CloudScore+ mask (cs_cdf >= 0.6), reflectance bands + NDVI,
    spatial MEDIAN over the field's pixels (+ pixel count)
  * Sentinel-1: VV, VH (dB) median over the field
Pixels are counted on the 10 m grid of UTM 43N (crs + scale fixed), the same grid used
in Task 1's pixel-centre check.

Requests are split into (field batch x time chunk) pieces; each piece is cached to
data/cache/gee/ so a crash or rerun only fetches what is missing.

Run:   python src/extract_gee.py                       (Task 2 sample, S2 + S1, 2023-10 → 2026-12)
       python src/extract_gee.py --sensor s2
       python src/extract_gee.py --start 2020-10-01 --end 2023-10-01 --tag hist   (history, Task 3)
       python src/extract_gee.py --fields data/blind_fields_prepared.geojson \
                                 --start 2025-01-01 --tag blind                   (blind fields)
Out:   data/task2_{s2,s1}_timeseries[_tag].parquet
"""
import argparse
import json
import os
import time

import ee
import geopandas as gpd
import pandas as pd

import config as C

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
TIER_BUFFER_M = {"buffer_10m": 10, "buffer_5m": 5, "no_buffer": 0}


# ---------------------------------------------------------------- setup
def init_ee():
    project = os.environ.get("EE_PROJECT") or C.EE_PROJECT
    if not project:
        raise SystemExit("Set your GEE project: EE_PROJECT=your-id python src/extract_gee.py "
                         "(or fill EE_PROJECT in src/config.py)")
    ee.Initialize(project=project)


def tier_geometries(sample: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Apply each field's cascade buffer in metres, then return to lat/lon for GEE."""
    g = sample.to_crs(C.UTM_CRS)
    geoms, tiers = [], []
    for geom, tier in zip(g.geometry, g["tier_real"].fillna("no_buffer")):
        if not geom.is_valid:
            geom = geom.buffer(0)
        if tier == "centre_pixel":
            inner = geom.centroid            # GEE returns the pixel containing this point
        else:
            b = TIER_BUFFER_M.get(tier, 0)
            inner = geom.buffer(-b) if b else geom
            if inner.is_empty:
                inner, tier = geom, "no_buffer"
        geoms.append(inner)
        tiers.append(tier)
    out = gpd.GeoDataFrame({"field_id": g["field_id"].values, "tier": tiers},
                           geometry=geoms, crs=C.UTM_CRS)
    return out.to_crs("EPSG:4326")


def to_ee_fc(gdf: gpd.GeoDataFrame) -> ee.FeatureCollection:
    return ee.FeatureCollection(json.loads(gdf.to_json(drop_id=True)))


# ---------------------------------------------------------------- per-image reduction
def _reduce(img, fields_fc, count_prop):
    reducer = ee.Reducer.median().combine(ee.Reducer.count(), sharedInputs=True)
    date = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
    fc = img.reduceRegions(collection=fields_fc, reducer=reducer, scale=C.S2_PIXEL_M, crs=C.UTM_CRS)
    fc = fc.filter(ee.Filter.gt(count_prop, 0))
    extra = {"date": date, "image_id": img.get("system:index")}
    if count_prop.startswith("VV"):
        extra["orbit"] = img.get("orbitProperties_pass")
    return fc.map(lambda f: ee.Feature(None, f.toDictionary()).set(extra))


def s2_table(fields_fc, region, start, end):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterBounds(region).filterDate(start, end)
           .linkCollection(cs, ["cs_cdf"]))

    def prep(img):
        clear = img.select("cs_cdf").gte(C.CS_THRESHOLD)
        refl = img.select(S2_BANDS).divide(10000)
        ndvi = refl.normalizedDifference(["B8", "B4"]).rename("NDVI")
        return ee.Image(refl.addBands(ndvi).updateMask(clear)
                        .copyProperties(img, ["system:time_start", "system:index"]))

    return col.map(prep).map(lambda i: _reduce(i, fields_fc, "NDVI_count")).flatten()


def s1_table(fields_fc, region, start, end):
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(region).filterDate(start, end)
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
           .select(["VV", "VH"]))
    return col.map(lambda i: _reduce(i, fields_fc, "VV_count")).flatten()


# ---------------------------------------------------------------- batching with cache + retry
def fetch(fc, retries=4):
    for attempt in range(retries):
        try:
            return ee.data.computeFeatures({"expression": fc, "fileFormat": "PANDAS_DATAFRAME"})
        except Exception as e:                      # quota / timeout: wait and retry
            wait = 20 * (attempt + 1)
            print(f"    GEE error ({str(e)[:90]}) — retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError("GEE request failed after retries")


def run(sensor: str, geoms: gpd.GeoDataFrame, start: str, end: str, tag: str = ""):
    table_fn = {"s2": s2_table, "s1": s1_table}[sensor]
    C.GEE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bounds = pd.date_range(start, end, freq=f"{C.GEE_CHUNK_MONTHS}MS").tolist()
    bounds = [b.strftime("%Y-%m-%d") for b in bounds]
    if not bounds or bounds[0] != start:
        bounds = [start] + bounds
    if bounds[-1] != end:
        bounds.append(end)
    prefix = f"{sensor}_{tag}" if tag else sensor
    batches = [geoms.iloc[i:i + C.GEE_BATCH_FIELDS] for i in range(0, len(geoms), C.GEE_BATCH_FIELDS)]

    parts = []
    total = len(batches) * (len(bounds) - 1)
    k = 0
    for bi, batch in enumerate(batches):
        fc = to_ee_fc(batch)
        region = fc.geometry().bounds()
        for t0, t1 in zip(bounds[:-1], bounds[1:]):
            k += 1
            path = C.GEE_CACHE_DIR / f"{prefix}_b{bi:02d}_{t0}.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path))
                continue
            print(f"[{prefix}] piece {k}/{total}: batch {bi} ({len(batch)} fields), {t0} → {t1}")
            df = fetch(table_fn(fc, region, t0, t1))
            df.to_parquet(path, index=False)
            parts.append(df)

    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out = out.drop(columns=[c for c in out.columns if c.endswith("_count") and not
                            c.startswith(("NDVI", "VV"))], errors="ignore")
    out = out.rename(columns=lambda c: c.replace("_median", ""))
    dest = C.DATA_DIR / f"task2_{sensor}_timeseries{'_' + tag if tag else ''}.parquet"
    out.to_parquet(dest, index=False)
    print(f"[{sensor}] {len(out):,} field-date rows for {out['field_id'].nunique()} fields -> {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor", choices=["s2", "s1", "both"], default="both")
    ap.add_argument("--fields", default=str(C.DATA_DIR / "task2_sample_fields.geojson"))
    ap.add_argument("--start", default=C.T2_EXTRACT_START)
    ap.add_argument("--end", default=C.T2_END)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    init_ee()
    sample = gpd.read_file(args.fields)
    geoms = tier_geometries(sample)
    print(f"{len(geoms)} fields; tiers: {geoms['tier'].value_counts().to_dict()}")
    for sensor in (["s2", "s1"] if args.sensor == "both" else [args.sensor]):
        run(sensor, geoms, args.start, args.end, args.tag)


if __name__ == "__main__":
    main()
