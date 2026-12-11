import pandas as pd
import config as C

s = pd.read_parquet(C.CACHE_DIR / "seasons_all.parquet")
g = pd.read_parquet(C.CACHE_DIR / "field_geometry_stats.parquet")[["field_id", "fallback_tier"]]
s = s.merge(g, on="field_id", how="left")
s["is_unknown"] = s["crop_1"] == C.UNKNOWN
s["margin"] = s["conf_1"] - s["conf_2"].fillna(0)

print("\n1) Label quality by buffer tier (do collapsed fields get worse labels?)")
print(s.groupby("fallback_tier")[["is_unknown", "conf_1", "margin"]].mean().round(3))

s = s.sort_values(["field_id", "season_start"])
grp = s.groupby("field_id")
s["gap"] = (s["season_start"] - grp["season_end"].shift()).dt.days
s["prev_crop"] = grp["crop_1"].shift()
short = s[s["gap"].between(0, C.MERGE_GAP_D - 1)]
print(f"\n2) Gaps < 30 d: {len(short):,} | share where crop stays the same: "
      f"{(short['crop_1'] == short['prev_crop']).mean():.1%}")
print(short["gap"].describe().round(1))

print("\n3) ONION vs ONIONS, POTATO vs POTATOES by start year (naming change over time?)")
print(pd.crosstab(s["season_start"].dt.year, s["crop_1"])
        .reindex(columns=["ONION", "ONIONS", "POTATO", "POTATOES"]).fillna(0).astype(int))