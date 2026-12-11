"""Load the 10 Sangli shards, combine them and cache them as Parquet."""
import geopandas as gpd
import pandas as pd

import config as C

FIELD_DATES = ["image_date", "latest_start", "latest_end"]
SEASON_DATES = ["season_start", "season_end"]


def _shard_id(path):
    return path.stem.split("_")[-1]          # fields_003 -> "003"


def load_fields(use_cache: bool = True) -> gpd.GeoDataFrame:
    cache = C.CACHE_DIR / "fields_all.parquet"
    if use_cache and cache.exists():
        return gpd.read_parquet(cache)

    paths = sorted(C.SHARD_DIR.glob("fields_*.geojson"))
    if not paths:
        raise FileNotFoundError(f"No fields_*.geojson found in {C.SHARD_DIR}")
    parts = []
    for p in paths:
        g = gpd.read_file(p)
        g["shard"] = _shard_id(p)
        parts.append(g)
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    for col in FIELD_DATES:
        if col in gdf:
            gdf[col] = pd.to_datetime(gdf[col], errors="coerce")

    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(cache)
    return gdf


def load_seasons(use_cache: bool = True) -> pd.DataFrame:
    cache = C.CACHE_DIR / "seasons_all.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    paths = sorted(C.SHARD_DIR.glob("seasons_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No seasons_*.csv found in {C.SHARD_DIR}")
    parts = []
    for p in paths:
        df = pd.read_csv(p, dtype={"field_id": str}, parse_dates=SEASON_DATES)
        df["shard"] = _shard_id(p)
        parts.append(df)
    seasons = pd.concat(parts, ignore_index=True)

    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seasons.to_parquet(cache, index=False)
    return seasons


def validate(fields: pd.DataFrame, seasons: pd.DataFrame) -> dict:
    """Basic integrity checks; prints warnings and returns the numbers."""
    rep = {
        "field_rows": len(fields),
        "unique_field_ids": int(fields["field_id"].nunique()),
        "season_rows": len(seasons),
        "duplicate_season_rows": int(
            seasons.duplicated(["field_id", "season_start", "season_end"]).sum()),
        "seasons_without_field": int((~seasons["field_id"].isin(fields["field_id"])).sum()),
        "fields_without_seasons": int((~fields["field_id"].isin(seasons["field_id"])).sum()),
        "fields_in_multiple_shards": int(
            (fields.groupby("field_id")["shard"].nunique() > 1).sum()),
    }
    if rep["unique_field_ids"] != C.EXPECTED_FIELDS:
        print(f"WARNING: {rep['unique_field_ids']:,} unique fields, brief says {C.EXPECTED_FIELDS:,}")
    if rep["season_rows"] != C.EXPECTED_SEASONS:
        print(f"WARNING: {rep['season_rows']:,} season rows, brief says {C.EXPECTED_SEASONS:,}")
    return rep


if __name__ == "__main__":
    f, s = load_fields(use_cache=False), load_seasons(use_cache=False)
    for k, v in validate(f, s).items():
        print(f"{k:28s} {v:,}")
