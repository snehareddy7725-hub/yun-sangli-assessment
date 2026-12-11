# Yuñ Solutions — Geospatial DS Assessment: Reverse-engineering Google's Sangli crop mapping

Farm-level season detection (AMED Appendix B) and multi-crop classification (Sentinel-1 + Sentinel-2) for Sangli district, Maharashtra, benchmarked against Google's ALU/AMED outputs.

- **Findings:** `REPORT.md` (Tasks 1–3 plus the Task 4 critique memo)
- **Blind submission:** `outputs/blind_predictions.csv`

---

## 1. Setup

Tested on macOS with Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Main dependencies: geopandas, shapely ≥ 2, pandas, numpy, pyarrow, matplotlib, scikit-learn, earthengine-api.

## 2. Data

Copy the candidate pack into `data/`:

```
data/
├── sangli_shards_000_009/      # fields_000…009.geojson, seasons_000…009.csv, shard_inventory.csv
├── blind_test_fields.geojson
└── sample_submission.csv
```

All other files in `data/` are produced by the scripts.

## 3. Google Earth Engine (only needed to re-download satellite data)

```bash
earthengine authenticate
```

Set your Cloud project in `src/config.py` (`EE_PROJECT = "..."`), or pass it as an environment variable: `EE_PROJECT=my-project python src/extract_gee.py`.

**To skip GEE:** the extracted time series are included as `data/task2_*_timeseries*.parquet`. With these files present, every step except `extract_gee.py` runs offline.

## 4. Run order

Run every command from the repository root.

```bash
# ---------- Task 1: data forensics (all 10 shards) ----------
python src/task1_forensics.py       # loads + validates shards, geometry/season/label analysis
python src/pixel_centre_check.py    # real Sentinel-2 pixel centres per field after 10/5/0 m buffers
python src/task1_extra_checks.py    # label quality by buffer tier, short gaps, ONION vs ONIONS

# ---------- Task 2: satellite ingestion + season detection ----------
python src/sample_fields.py         # 360 fields: 10 shards × 3 size classes × 12 (seed 42)
python src/extract_gee.py           # S2 (CloudScore+ ≥ 0.6) + S1, 2023-10 → 2026-12   [GEE]
python src/season_detect.py         # AMED App. B detection + benchmark vs Google + 4 diagnostic plots

# ---------- Task 3: classification + blind submission ----------
python src/prepare_blind.py         # buffer tier for the 297 blind fields
python src/extract_gee.py --start 2020-10-01 --end 2023-10-01 --tag hist                           # [GEE]
python src/extract_gee.py --fields data/blind_fields_prepared.geojson --start 2025-01-01 --tag blind # [GEE]
python src/classify.py              # spatial CV ablation (S2 vs S1+S2, 60 d vs full) + blind_predictions.csv
```

`sample_fields.py` and `prepare_blind.py` need `pixel_centre_check.py` to have run first. Without GEE, skip the three `extract_gee.py` lines.

**Approximate runtimes:**

| Step | Time |
|---|---|
| Task 1 | ~5 min (first run reads all shards and caches them as Parquet) |
| Each GEE extraction | 15–40 min |
| `season_detect.py` | ~3 min |
| `classify.py` | ~5 min |

## 5. Outputs

```
outputs/
├── task1_findings.md, task1_summary.json
├── figures/task1/    # field-size, buffer-collapse, duration, gap, start-month, confidence, UNKNOWN map
├── figures/task2/    # 1_clean_match, 2_monsoon_gap, 3_sugarcane, 4_tiny_field
├── figures/task3/    # confusion matrices for the 4 ablation models
├── tables/task1/     # p1_*, p2_*, p3_* CSVs
├── tables/task2/     # benchmark_metrics, season_matches, sensitivity_min_season_length, …
├── tables/task3/     # ablation_metrics, per_class_metrics, training_seasons, leakage_audit.json, …
├── features/         # cached feature tables (training per ablation model + blind), Parquet
└── blind_predictions.csv
```

## 6. Code layout

| File | Purpose |
|---|---|
| `src/config.py` | **Every path and parameter** (buffers, thresholds, windows, seeds, GEE project). No hardcoded paths elsewhere; the root can be overridden with `YUN_ROOT`. |
| `src/load_data.py` | Load all 10 shards, add a `shard` column, cache as Parquet, integrity checks (counts, duplicates, orphans, shard overlap) |
| `src/task1_forensics.py` | Task 1 parts 1–3: geometry and buffer collapse, season anomalies, label and paper discrepancies |
| `src/pixel_centre_check.py` | Counts 10 m pixel centres (UTM 43N grid) inside each buffered field, the rule GEE `reduceRegions` uses |
| `src/task1_extra_checks.py` | Label quality vs buffer tier, < 30 d gaps, plural/singular label vocabularies |
| `src/sample_fields.py` | Spatially stratified sample for Task 2 |
| `src/extract_gee.py` | Per-field S2/S1 time series from GEE, batched and cached (`data/cache/gee/`), retries, resumable |
| `src/season_detect.py` | 5-day grid → 20-day MA → NDVI ≥ 0.4 → merge < 30 d; Start/End MAE, tIoU, missed/over-split; plots |
| `src/prepare_blind.py` | 10 → 5 → 0 m buffer cascade for the blind fields |
| `src/classify.py` | Stage 1 + labels, causal features, GroupKFold-by-shard CV, ablation, leakage audit, blind predictions |

## 7. Anti-leakage guarantees (checked in `classify.py`)

- **No identity or location features.** lat/lon, field_id/Plus Code, area_ha, shard, buffer tier and boundary_conf are excluded. The script raises an error if any appears.
- **Spatial validation.** `GroupKFold` by shard. The script asserts that no shard or field appears in both train and validation.
- **60-day cutoff.** In-season features use only observations dated ≤ season start + 60 d. There is no interpolation, smoothing or scaling across the cutoff. An automated test replaces all post-day-60 data with noise and confirms the features are unchanged.

Results are written to `outputs/tables/task3/leakage_audit.json`.

## 8. Reproducibility

- **Fixed seed:** `SEED = 42` for sampling and models.
- **Frozen inputs:** every GEE request is cached as a Parquet piece, and the final per-field time series are saved in `data/`. Rerunning offline uses exactly the same satellite inputs. GEE collections (e.g. CloudScore+) can be reprocessed upstream, so a fresh download may differ slightly.
- **Same results on rerun:** all downstream steps are deterministic given the cached time series.
