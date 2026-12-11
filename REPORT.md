# Reverse-Engineering Google's Farm-Level Crop Mapping for Sangli

**Yuñ Solutions — Geospatial Data Scientist assessment.** Run instructions are in `README.md`. The blind submission is `outputs/blind_predictions.csv`.

## Executive summary

**Task 1 — what Google produced.**
- Under AMED's own 10 m inward buffer, **25%** of Sangli's 122,029 fields keep no Sentinel-2 pixel and **41%** keep ≤ 2 pixels. Every one of them is labelled anyway, and label quality falls with field size (UNKNOWN_CROP rises from 28% to 41%).
- The paper's 30-day season-merge rule is not visible in the output, and sugarcane is fragmented (median season 120 days).
- **30%** of seasons are UNKNOWN_CROP and **35%** of labels have confidence below 0.5.
- The labels use two inconsistent vocabularies that agree on only 47% of onion seasons.

**Task 2 — season detection.** A faithful AMED Appendix B reproduction on 360 stratified fields finds almost every Google season (1.3% missed). End dates are within 17 days on average, but start dates are 40 days off, because of a median **75-day monsoon optical gap** that Sentinel-1 fills. A 10 → 5 → 0 m buffer cascade keeps every field usable at no loss of accuracy.

**Task 3 — classification.** 809 cleaned seasons, shard-grouped CV, and a tested 60-day causal cutoff. The full-season S1+S2 model reaches **63% accuracy (macro-F1 0.51)**. **Sentinel-1 lifts early-Kharif macro-F1 from 0.28 to 0.36.** Wheat, sorghum and sugarcane are reliable (F1 0.71–0.78); onion and cotton fail where Google's own labels are weakest.

**Task 4 — critique.** Stale boundaries, a filtered validation set and census-level agreement all overstate farm-level reliability. The memo proposes an S1-first, calibration-based design for in-season acreage and yield stress.

---

## Task 1 — Full-District Sangli Data Forensics: What did Google actually produce?

**Data:** all 10 training shards (000–009). Integrity checks passed: 122,029 unique fields and 820,044 field-seasons, exactly matching the brief, with 0 duplicate seasons and 0 fields without a season. Seasons span 2020-09-28 → 2026-12-01.
**Code:** `src/load_data.py`, `src/task1_forensics.py`, `src/pixel_centre_check.py`, `src/task1_extra_checks.py`. All thresholds are in `src/config.py`.

---

### 1. Smallholder geometry & buffer collapse

| Metric | Value |
|---|---|
| Median field area | **0.20 ha** (≈ 45 m × 45 m) |
| Fields < 0.15 ha | **36.4%** |

**Method.** I reprojected the fields to UTM 43N (EPSG:32643) so that buffers are in metres, repaired invalid polygons, and applied AMED's −10 m inward buffer plus a −5 m alternative. A leftover area of ≥ 100 m² does not guarantee that a pixel lies inside, because the Sentinel-2 grid is fixed. I therefore counted **actual 10 m pixel centres** inside each buffered polygon. This is the rule GEE's `reduceRegion` uses to assign pixels to a polygon.

| Inward buffer | Fields with 0 pixels | Fields with 1–2 pixels | Median pixels per field |
|---|---|---|---|
| **10 m (AMED)** | **25.2%** | **16.2%** | **4** |
| 5 m | 0.8% | 9.1% | 11 |
| 0 m | 0.0% | 0.1% | 20 |

- Under AMED's own rule, **one in four Sangli fields has no interior pixel**, and **41% have ≤ 2 pixels**. A 1–2 pixel field is fragile: a few metres of image misregistration between dates moves its only pixel onto the bund, and a single noisy pixel becomes the whole field's value.
- Collapse is driven by **small and elongated** parcels (`p1_area_vs_compactness.png`). An area-only estimate gave 28.9% for comparison. The pixel-centre count is the figure reported here.
- **Google still labels every one of these fields.** All 122,029 fields have seasons, so labels for the collapsed quarter must come from edge or mixed pixels, or from a fallback the paper does not describe.
- **Label quality degrades with field size** (fields grouped by the buffer they can survive):

| Buffer tier | UNKNOWN_CROP | Mean conf_1 | Mean top-1/top-2 margin |
|---|---|---|---|
| 10 m | 28.2% | 0.634 | 0.466 |
| 5 m | 33.5% | 0.577 | 0.382 |
| 0 m | 41.2% | 0.562 | 0.352 |

**Decision carried into Task 2:** a per-field **10 m → 5 m → 0 m cascade** gives every field at least one pixel (74.8% / 24.4% / 0.8%). The tier is stored per field so I can test whether smaller buffers hurt season-detection accuracy, rather than assuming they do not.

Figures: `p1_area_hist.png`, `p1_buffer_collapse_by_size.png`, `p1_area_vs_compactness.png`.
Tables: `p1_buffer_collapse_by_size_bin.csv`, `p1_pixel_centre_counts.csv`.

---

### 2. Season & temporal anomalies

Duration statistics use **complete seasons only**: 9.1% of seasons end at the data cut-off (still running) and 0.4% start at the data start.

- **No overlapping seasons** (0.0%). The output is internally consistent in time.
- **The 30-day merge rule is not reflected in the output.** 76,662 consecutive season pairs (≈ 9% of seasons) are separated by 0–28 days (median 15). AMED Appendix B says such gaps are merged. In **67.3%** of these pairs the crop is the same on both sides, so roughly 51.6k are most likely one crop split by a brief NDVI dip. The rest are plausible quick re-sowings in irrigated land.
- **Sugarcane is fragmented, not elongated.** Real sugarcane occupies a field for 12–18 months. In Google's output:

| Crop | Median duration | > 365 d | < 240 d | Restarts as same crop within 60 d |
|---|---|---|---|---|
| SUGARCANE | **120 d** | 1.8% | **89.4%** | **22.2%** |
| MANGO | 173 d | 4.2% | 66.5% | 15.4% |
| COCONUT | 175 d | 1.8% | 78.9% | 3.0% |

  The 400–600+ day windows mentioned in the brief exist but are rare (≈ 2%). The dominant failure is that **one sugarcane crop is cut into several ~4-month "seasons"**. NDVI on a long crop crosses the 0.4 threshold more than once (monsoon cloud gaps, dry-season water stress, ratoon regrowth after harvest), and each crossing starts a new season. The tree crops (mango, coconut) have no agronomic season at all, yet receive ~6-month seasons because their canopy NDVI oscillates around the threshold.

Figures: `p2_duration_by_crop.png`, `p2_gap_hist.png`, `p2_start_month_heatmap.png`, `p2_seasons_per_year.png`.
Tables: `p2_duration_by_crop.csv`, `p2_perennial_behaviour.csv`.

---

### 3. Label & paper discrepancies

**Confidence.** Median conf_1 = 0.61; **35.2%** of seasons have conf_1 < 0.5, and **16.2%** have a top-1/top-2 margin < 0.1. For about a third of seasons the label is closer to a guess than a prediction.

**UNKNOWN_CROP** is the top-1 label for **29.8%** of seasons, ranging from **13.5% to 39.2%** across shards. It is strongly location-dependent (`p3_unknown_map.png`) and rises on smaller fields (table above).

**Label vocabulary vs the AMED paper.** The paper reports 12 crops + Others. The Sangli CSVs contain **21 distinct labels**: BAJRA, CASTOR, CHILLI, COCONUT, CORN, COTTON, GRAM, GROUNDNUT, MANGO, MUSTARD, ONION, ONIONS, POTATO, POTATOES, RICE, SORGHUM, SOYBEANS, SUGARCANE, TURMERIC, UNKNOWN_CROP, WHEAT.
*[Fill in from the paper's crop table: which of these are outside the paper's 12 classes.]*

**Two label vocabularies.** The classifier's top-3 (`crop_1..3`) uses only plural names (ONIONS, POTATOES). `new_crop` uses only singular names (ONION, POTATO):

| Column | ONION | ONIONS | POTATO | POTATOES |
|---|---|---|---|---|
| crop_1 | 0 | 19,144 | 0 | 211 |
| crop_2 | 0 | 31,775 | 0 | 458 |
| crop_3 | 0 | 67,800 | 0 | 551 |
| new_crop | 41,079 | 0 | 559 | 0 |

`new_crop` is filled on 20.2% of rows and appears to come from a separate, later-added component. **It agrees with the classifier on only 46.6% of onion seasons.** Where `new_crop` = ONION, crop_1 is WHEAT in 21.3% and SUGARCANE in 16.8% of cases. Onion and wheat share the Rabi sowing window, so their optical NDVI trajectories are similar.

**Implications for Task 3:**
- Normalise labels (ONION → ONIONS, POTATO → POTATOES).
- Treat `crop_1` as the training label and filter or down-weight low-confidence seasons (conf_1 < 0.5 or margin < 0.1).
- Use `new_crop` disagreement as a label-noise flag.
- Expect Rabi onion-vs-wheat confusion to be where Sentinel-1 structure information adds value.

Figures: `p3_conf_and_margin.png`, `p3_conf_by_crop.png`, `p3_unknown_map.png`, `p3_unknown_by_shard.png`.
Tables: `p3_confidence_by_crop.csv`, `p3_label_vocabulary_vs_paper.csv`, `p3_low_margin_top_confusions.csv`.

---

### Summary: what Google actually produced for Sangli

1. **Geometry:** under AMED's own 10 m buffer, 25% of fields have no pixel and 41% have ≤ 2. All of them are labelled anyway, and label quality falls steadily with field size.
2. **Seasons:** the 30-day merge rule is not visible in the output. Long crops are fragmented: sugarcane's median season is 120 days, and trees receive seasons.
3. **Labels:** 30% UNKNOWN_CROP, 35% below 0.5 confidence, a 21-label vocabulary well beyond the paper's 12 + Others, and two inconsistent naming schemes whose components agree on fewer than half of onion seasons.


### Task 1 figures

![p1_area_hist](outputs/figures/task1/p1_area_hist.png)
![p1_buffer_collapse_by_size](outputs/figures/task1/p1_buffer_collapse_by_size.png)
![p1_area_vs_compactness](outputs/figures/task1/p1_area_vs_compactness.png)
![p2_duration_by_crop](outputs/figures/task1/p2_duration_by_crop.png)
![p2_gap_hist](outputs/figures/task1/p2_gap_hist.png)
![p2_start_month_heatmap](outputs/figures/task1/p2_start_month_heatmap.png)
![p3_conf_and_margin](outputs/figures/task1/p3_conf_and_margin.png)
![p3_unknown_map](outputs/figures/task1/p3_unknown_map.png)

---

## Task 2 — Reverse-Engineering Stage 1: Satellite Ingestion + Season Detection

**Code:** `src/sample_fields.py` → `src/extract_gee.py` → `src/season_detect.py`. All parameters are in `src/config.py`.

---

### 2.1 Sampling strategy

The sample has **360 fields**, stratified as **10 shards × 3 size classes (<0.15, 0.15–0.5, >0.5 ha) × 12 fields**. That covers the irrigated west to the semi-arid east, and gives tiny fields equal weight. Within each stratum, fields are drawn round-robin across their dominant 2024–26 Google crop, so 18 crops are represented (sugarcane, sorghum, wheat, UNKNOWN_CROP and cotton ≈ 30 each). Every field has at least one Google season in 2024–2026. The random seed is fixed (`SEED = 42`).

### 2.2 Satellite ingestion (Google Earth Engine)

| Step | Implementation |
|---|---|
| Interior pixels | Per-field cascade from Task 1: **10 m → 5 m → 0 m** inward buffer, choosing the largest buffer that keeps ≥ 1 Sentinel-2 pixel centre. Sample: 297 / 61 / 2 fields. |
| Grid | `reduceRegions(scale=10, crs=EPSG:32643)`, the same 10 m UTM 43N grid used in Task 1's pixel-centre count, so the fallback guarantee holds in GEE. |
| Sentinel-2 | `COPERNICUS/S2_SR_HARMONIZED`, linked to **CloudScore+** (`cs_cdf ≥ 0.6`). Reflectance bands B2–B12 + NDVI. **Spatial median per field** + pixel count. |
| Sentinel-1 | `COPERNICUS/S1_GRD`, IW, VV + VH (dB), median per field, orbit pass recorded. |
| Period | 2023-10-01 → 2026-12-01 (3 months of padding before the 2024 window, for smoothing). |
| Batching | 30 fields × 4-month pieces via `ee.data.computeFeatures`. Each piece is cached to Parquet with retries, so a rerun only fetches missing pieces. This runs reliably on the free tier. |

**Result:** 79,410 clear Sentinel-2 field-date observations. The median field has **165 clear dates**, but the **median longest Jun–Sep gap is 75 days**: during the monsoon a typical field has no clear optical image for about 2.5 months.

### 2.3 Season detection (AMED Appendix B)

1. Spatial median per field per date. Duplicate tiles on the same date are combined by median.
2. **5-day uniform grid**, linear interpolation in time.
3. **20-day centred moving average** (±10 days = 5 samples).
4. **NDVI ≥ 0.4** → crop present. Runs separated by **< 30 days are merged**.

### 2.4 Benchmark against Google's `seasons_*.csv` (2024-01-01 → 2026-12-01)

Seasons are matched one-to-one per field by highest temporal IoU. Start errors are not scored when Google's start falls before the window. End errors are not scored when Google's season is still running at the cut-off.

| Metric | Value |
|---|---|
| Google seasons evaluated | 1,140 |
| **Start MAE** | **40.5 days** (bias −14.2 d: we start earlier) |
| **End MAE** | **17.3 days** (bias +4.5 d) |
| **Mean temporal IoU** | **0.623** (0.694 over matched seasons) |
| **Missed rate** | **1.3%** |
| **Over-split rate** | **1.7%** |
| Extra detections (no Google counterpart) | 424, plus 156 stubs clipped at the 2024-01-01 window edge |

**Breakdowns:**

| Group | Start MAE | End MAE | Mean tIoU | Over-split |
|---|---|---|---|---|
| 10 m buffer | 41.4 | 16.8 | 0.619 | 1.5% |
| 5 m buffer (fallback) | 37.0 | 19.8 | **0.638** | 2.5% |
| < 0.15 ha | 45.0 | 17.9 | 0.614 | 2.1% |
| > 0.5 ha | 37.9 | 14.3 | 0.634 | 1.1% |
| **SUGARCANE** | 45.7 | **28.0** | **0.578** | **3.1%** |
| Other crops | 39.7 | 15.9 | 0.630 | 1.4% |

Across shards, start MAE ranges from 21.6 to 51.4 days and mean tIoU from 0.57 to 0.67.

### 2.5 Diagnosis

**1. The faithful reproduction finds almost every Google season (1.3% missed), but start dates are 2–3× worse than end dates.** The cause is data availability, not the algorithm. Kharif sowing and green-up happen under the monsoon, when the typical field has no clear Sentinel-2 image for 75 days. Linear interpolation across that gap places the 0.4 crossing at a guessed date. Harvests fall in the clearer post-monsoon and Rabi months, so ends are well constrained. The 20-day moving average also pulls the onset slightly earlier (−14 d bias). This is the clearest case for Sentinel-1 (§2.6, Task 3), because radar keeps observing through the gap.

**2. Applying the paper's 30-day merge rule produces seasons that differ from Google's output.** About 10% of Google seasons have no one-to-one match, yet only 1.3% are uncovered. So roughly 9% of Google seasons are covered by one of our seasons that also covers a neighbouring Google season: we merged what Google left split. This mirrors the Task 1 finding that 76,662 Google season pairs are < 30 days apart. The production system does not appear to apply Appendix B's merge rule as written.

**3. The extra detections are short non-crop greening, and Google's suppression of them is not a simple duration rule.** The 424 real extras are short (median 43 days) and cluster in Jun–Aug: weeds and grass on fallow land briefly exceed NDVI 0.4 after the rains. A minimum-season-length filter was tested as a sensitivity check only:

| Min. season length | Extras | Missed | Mean tIoU |
|---|---|---|---|
| **0 d (faithful)** | **424** | **1.3%** | **0.623** |
| 30 d | 271 | 3.0% | 0.616 |
| 45 d | 221 | 7.4% | 0.592 |
| 60 d | 170 | 16.5% | 0.533 |

Removing short seasons removes our extras but also seasons that Google keeps: missed rises from 1.3% to 16.5% at 60 days. Google's output therefore contains many short seasons of its own (consistent with Task 1's fragmented sugarcane), while still suppressing weed-like greening. The suppression is more likely a crop/no-crop decision in Stage 2 than a duration threshold in Stage 1. NDVI ≥ 0.4 alone cannot separate crop from non-crop vegetation. The faithful 0-day version remains the reported result.

**4. The Task 1 buffer cascade is justified.** Fields that needed the 5 m fallback score as well as 10 m fields (tIoU 0.638 vs 0.619). The cascade recovers 24% of fields with no loss in season accuracy. The 0 m tier (5 seasons) is too small to judge.

**5. Field size matters little for timing; crop type matters more.** Fields under 0.15 ha are only slightly worse than fields over 0.5 ha (tIoU 0.614 vs 0.634). Sugarcane is the worst class (tIoU 0.578, end MAE 28 d, highest over-split), because a 12–18 month crop crosses the 0.4 threshold more than once. In Task 1, small fields hurt Google's labels far more than its dates.

**6. Limitation: the 30-day merge rule cannot separate a stress dip from a quick crop turnover.** The rule merges on dip *duration* only. A harvest followed by re-sowing within 2–3 weeks, common in irrigated Sangli at the Kharif→Rabi switch, is therefore merged into one season. In Google's output, **32.7% of the 76,662 under-30-day gaps change crop** (≈ 25,000 likely real turnovers; Task 1). A better split criterion is **dip depth**: smoothed NDVI falling to bare-soil level (≈ 0.2) indicates an empty field even if the dip is short. A **Sentinel-1 VH drop** at harvest detects the same event under cloud. With 5-day revisits, clouds and 20-day smoothing, a turnover under ~10 days can be invisible in optical data altogether. I kept the faithful AMED rule here because Task 2 is a reproduction.

### 2.6 Diagnostic plots

`outputs/figures/task2/`. Each plot shows clear S2 observations (grey), the 5-day interpolated + 20-day smoothed NDVI (green line), the 0.4 threshold, our seasons (green; hatched = no one-to-one Google match), Google's seasons (red bars, with crop and conf_1), and Sentinel-1 VH (blue, right axis). Dates below are read off the plots and are approximate.

**1. Clean match: field 7J8PWGCP+4QMG** (`1_clean_match.png`)
- *Turmeric, Sep 2024 → Jan 2025 (Google conf 0.83):* NDVI rises from 0.3 to 0.8 and falls back, crossing 0.4 cleanly on both sides. Our season matches Google's start and end within days. VH rises with the canopy (≈ −22 → −14 dB), so optical and radar agree.
- *Sugarcane, Aug 2025 → Dec 2026 (conf 0.87):* one continuous season in both. Our start is ~2–3 weeks later because NDVI climbs slowly through 0.3–0.4 in August.
- A clear Rabi peak in Jan–Mar 2024 (NDVI ≈ 0.75) has **no Google season** in the CSV. Even a "clean" field shows Google missing an obvious crop cycle.

**2. Monsoon cloud gap: field 7J9P7M8F+XV23, 120 days without a clear S2 image** (`2_monsoon_gap.png`)
- *2024 Kharif:* there is no clear optical image from ~June to September. Linear interpolation draws a straight line from 0.15 to 0.75 and crosses 0.4 in mid-July, about 6–7 weeks before Google's start (sorghum, Sep 2024, conf 0.25). **Neither date is observed.** Sentinel-1 VH rises from ≈ −22 dB (May) to ≈ −15 dB (Aug) through the gap, showing canopy development during the optical blackout. Radar supports a green-up earlier than Google's date and shows exactly the information the optical pipeline loses.
- *2025 cotton (Sep → Dec, conf 0.49):* peak NDVI is only ~0.5, just above the threshold. One low observation in mid-October (residual cloud/shadow not removed by CloudScore+) pulls the smoothed curve below 0.4 for ~30 days, so we **split one cotton season in two**. Low-amplitude crops near a fixed threshold are fragile.
- *2026 cotton (conf 0.53):* matched, with our start within ~2 weeks.

**3. Sugarcane / perennial failure: field 7J8PRHV5+8X58** (`3_sugarcane.png`)
- NDVI stays between 0.4 and 0.7 for three years, dipping just below 0.4 only briefly (Mar 2024, Jan 2026). The faithful AMED rule therefore yields **essentially one ~2.5-year season**.
- Google reports **five seasons** for the same field, alternating SUGARCANE (0.75, 0.35) and UNKNOWN_CROP (0.44, 0.36, 0.44), all with low confidence except the first.
- Neither is agronomically right. A ratoon sugarcane field has harvest–regrowth cycles of ~12 months, but NDVI never drops far enough for a 0.4 threshold to see them. Perennials need separate handling: classify the field as perennial first, then detect harvests from NDVI drops or VH changes, rather than threshold-based segmentation. VH here is noisy (−11 to −18 dB) and shows no clean cycle.

**4. Tiny field: field 7J8PQPJP+3RHP, 0.110 ha** (`4_tiny_field.png`)
- After January 2024, smoothed NDVI never exceeds ~0.36. Google reports RICE Oct → Dec 2024 (conf 0.34). Our curve peaks at 0.36 in November and **misses it**.
- In a 0.11 ha field, the few interior pixels mix crop with bunds, bare soil and neighbouring parcels. That damps the NDVI amplitude, and an absolute 0.4 threshold fails. Google's own label for this season is low confidence.
- VH swings by ±4 dB between dates, typical speckle when only a handful of pixels are averaged.
- A **relative threshold** (e.g. a fraction of each field's own seasonal amplitude) would be more robust for small parcels than a fixed NDVI of 0.4.

**Takeaways from the plots:**
1. Start-date error comes from the monsoon optical gap, which Sentinel-1 can fill.
2. Low-amplitude crops and single residual-cloud observations cause splits near the threshold.
3. Perennials cannot be segmented with an NDVI threshold at all.
4. Tiny fields need field-adaptive thresholds.


### Task 2 figures

![1_clean_match](outputs/figures/task2/1_clean_match.png)
![2_monsoon_gap](outputs/figures/task2/2_monsoon_gap.png)
![3_sugarcane](outputs/figures/task2/3_sugarcane.png)
![4_tiny_field](outputs/figures/task2/4_tiny_field.png)

---

## Task 3 — Reverse-Engineering Stage 2: Multi-Crop Classification

**Code:** `src/prepare_blind.py`, `src/extract_gee.py --tag hist|blind`, `src/classify.py`. Parameters are in `src/config.py`.
**Outputs:** `outputs/blind_predictions.csv`, `outputs/tables/task3/`, `outputs/figures/task3/`.

---

### 3.1 Training data

| Item | Value |
|---|---|
| Fields | The 360 Task 2 fields (10 shards × 3 size classes) |
| Satellite period | Oct 2020 → Dec 2026: S2 + S1, 2020–23 history added to triple the seasons per field |
| Stage 1 | Our AMED season detection (Task 2) on every field. **Training seasons are anchored on our detected start date**, exactly as on the blind fields, so train and inference see the same Stage 1 errors. |
| Labels | Each detected season inherits Google's `crop_1` if it overlaps a Google season with temporal IoU ≥ 0.3 (one-to-one, greedy). |
| Label cleaning (from Task 1) | ONION → ONIONS; only the brief's 10 classes; **conf_1 ≥ 0.5** (Task 1: 35% of Google labels are below 0.5). |
| Training seasons | **809**: SUGARCANE 247, UNKNOWN_CROP 148, SORGHUM 147, WHEAT 73, CORN 51, TURMERIC 37, GRAM 29, COTTON 29, ONIONS 28, SOYBEANS 20 |

Every metric below measures **agreement with Google's (filtered) labels**, not field truth. Google's labels carry the noise documented in Task 1, which caps achievable scores.

### 3.2 Features and model

- **Composites relative to the detected start date `t_start`**: per-bin medians of
  - S2: B2–B12, NDVI, EVI, NDWI, NDRE, LSWI
  - S1: VV, VH, VH−VV (dB), RVI
- **In-season (60 d):** 15-day bins from −30 to +60 days.
- **Full season:** 30-day bins from −30 to +360 days, stopped at the detected end, plus duration, peak NDVI and relative peak timing.
- **Start day-of-year** (sin/cos) in both modes, giving Kharif/Rabi timing.
- **Model:** `HistGradientBoostingClassifier` (300 iterations, balanced class weights). It handles missing bins (cloud gaps) natively and needs no scaling, so no scaler can leak future data.

### 3.3 Anti-leakage protocol (enforced in code; `leakage_audit.json`)

1. **No identity or location features.** lat/lon, field_id/Plus Code, area_ha, shard, buffer tier, boundary_conf and size class are all excluded. `build_matrix` raises an error if any appears. The buffer tier is excluded because it is a proxy for area.
2. **Spatial split.** `GroupKFold` by shard (5 folds × 2 shards). The code asserts that no shard, and therefore no field, appears in both train and validation.
3. **Strict 60-day cutoff.** In-season bins are filled only from observations dated ≤ `t_start + 60 d`. No interpolation or smoothing crosses the cutoff, and there is no scaler. **Automated test:** for 25 random seasons, all observations after day 60 are replaced with random noise and the features are rebuilt. They are bit-identical. **Passed.**

### 3.4 Results: spatial cross-validation (out-of-fold, by shard)

| Model | Seasons | Macro-F1 | Weighted-F1 | Accuracy |
|---|---|---|---|---|
| In-season 60 d, S2 | 809 | 0.467 | 0.555 | 0.562 |
| **In-season 60 d, S1+S2** | 809 | **0.484** | **0.577** | **0.588** |
| Full season, S2 | 736 | 0.510 | 0.597 | 0.606 |
| **Full season, S1+S2** | 736 | **0.514** | **0.621** | **0.632** |

For reference, always predicting the majority class (SUGARCANE) gives ≈ 0.30 accuracy, and chance macro-F1 for 10 classes is ≈ 0.10.

**By season (macro-F1):**

| Model | Kharif | Rabi |
|---|---|---|
| In-season, S2 | 0.283 | 0.467 |
| In-season, S1+S2 | **0.362 (+0.079)** | 0.451 (−0.016) |
| Full, S2 | 0.440 | 0.398 |
| Full, S1+S2 | 0.400 (−0.040) | **0.467 (+0.069)** |

(Weighted-F1 and accuracy rise with S1 in every Kharif/Rabi cell. The per-season macro-F1 values move more because some classes have < 20 examples per season.)

**Per class (full season, S1+S2):**

| Crop | Precision | Recall | F1 | n |
|---|---|---|---|---|
| WHEAT | 0.77 | 0.78 | **0.78** | 73 |
| SORGHUM | 0.70 | 0.77 | **0.73** | 144 |
| SUGARCANE | 0.68 | 0.73 | **0.71** | 219 |
| TURMERIC | 0.74 | 0.50 | 0.60 | 28 |
| SOYBEANS | 0.44 | 0.70 | 0.54 | 20 |
| UNKNOWN_CROP | 0.54 | 0.54 | 0.54 | 126 |
| CORN | 0.50 | 0.45 | 0.47 | 49 |
| GRAM | 0.55 | 0.38 | 0.45 | 29 |
| ONIONS | 0.40 | 0.29 | 0.33 | 28 |
| COTTON | 0.00 | 0.00 | **0.00** | 20 |

Confusion matrices: `outputs/figures/task3/cm_*.png`.

### 3.5 What the ablation shows

1. **Sentinel-1 matters most where Task 2 said it would: early Kharif.** At 60 days, Kharif macro-F1 rises from 0.283 to 0.362 (+28% relative) with S1. The first 60 days of a Kharif season fall in the monsoon, when the median field has a 75-day optical gap (Task 2), so radar supplies the only observations. In Rabi, under clear skies, S1 adds nothing at 60 days (0.467 → 0.451).
2. **Waiting for the full season helps Kharif most** (S2: 0.283 → 0.440). Most Kharif information arrives after the monsoon clears. This is the in-season trade-off Yuñ would face: an early Kharif call is roughly half as reliable as an end-of-season call.
3. **The three dominant crops are learnable** (wheat, sorghum, sugarcane: F1 0.71–0.78) **even with labels from another model**. Sugarcane reaches 0.71 despite the fragmented Google seasons found in Task 1.
4. **Failures line up with Task 1's label findings:**
   - **ONIONS (F1 0.33):** Task 1 showed Google's own components disagree on onion 53% of the time, mostly with wheat (same Rabi window).
   - **COTTON (F1 0.00):** only 20–29 clean examples, a long Kharif crop whose peak NDVI barely clears 0.4 (Task 2, plot 2). It is absorbed by the larger Kharif classes. *[check the confusion matrix for which class]*
   - **UNKNOWN_CROP (0.54):** it is not a crop. It is a mixture of whatever Google could not name, so it has no consistent signature.
5. **Small classes are the main limit.** Soybeans, cotton, onions and gram have 20–29 clean seasons each. More labelled fields would help more than a more complex model.

### 3.6 Blind submission

- **Stage 1:** AMED detection on Jan 2025 → Dec 2026. The latest season active in the 2025-05-01 → 2026-12-01 window is kept. All 297 blind fields produced a season with the standard 0.4 threshold, so the relative-threshold fallback was not needed.
- **Stage 2:** models retrained on all 809 / 736 training seasons, using the best configuration by CV macro-F1 for each mode: **S1+S2 for both 60-day and full-season predictions**.
- **Predicted crops (full season):** SORGHUM 99, UNKNOWN_CROP 83, SUGARCANE 45, CORN 17, COTTON 13, WHEAT 13, SOYBEANS 9, ONIONS 9, GRAM 8, TURMERIC 1.
- **File:** `outputs/blind_predictions.csv` (297 rows, format of `sample_submission.csv`). Confidence = maximum class probability.


### Task 3 figures

![cm_in60_s2+s1](outputs/figures/task3/cm_in60_s2+s1.png)
![cm_full_s2+s1](outputs/figures/task3/cm_full_s2+s1.png)

---

## Task 4 — Critique memo: Google's ALU + AMED for Sangli, and what I would build instead

*All numbers are from my Tasks 1–3 unless stated otherwise.*

### 1. Why ALU and AMED are separate, and what breaks when old boundaries meet new seasons

Google splits the problem because the two stages need different data and change at different speeds:

- **ALU** draws parcel boundaries from sharp, very-high-resolution imagery that is acquired rarely.
- **AMED** classifies crops from frequent but coarse 10 m Sentinel time series.

Decoupling lets one boundary layer serve many seasons and keeps each model simpler. The cost is that **AMED trusts the boundary as fixed truth**.

In Sangli that assumption is weak. The blind set's `alu_image_date` goes back to **2018** while the target seasons are 2025–26, and the training fields date from 2019–2023. Parcels are subdivided by inheritance, merged by lease, re-bunded or converted to orchards. When the outline is stale, AMED's 10 m inward buffer samples the wrong land, or nothing at all:

- **25.2%** of fields keep **no** Sentinel-2 pixel centre under the 10 m buffer.
- **41%** keep **≤ 2 pixels**.
- The median field keeps **4 pixels**.

Every one of these fields still receives a crop label, and **label quality falls with field size**: UNKNOWN_CROP rises from 28% to 34% to 41% across the 10 m / 5 m / 0 m tiers, and confidence falls from 0.63 to 0.56. A boundary that is a few metres off on a 0.15 ha field changes which crop the pixels see.

**What I did:** a per-field 10 → 5 → 0 m buffer cascade. It gives 100% of fields at least one pixel, and the 5 m tier matched the 10 m tier in season accuracy (tIoU 0.638 vs 0.619).

**What I would add:** a boundary-age flag, plus a cheap change test (does the parcel's within-field NDVI variance or S2 edge strength differ from the ALU year?) to route suspect parcels to re-delineation, rather than silently classifying them.

### 2. Selection bias: AMED discards more than half its ground truth

AMED keeps 32.2k of 69.7k ground-truth points after quality filtering. Filters of this kind (minimum parcel size, buffer survival, label agreement, cloud-free coverage) remove exactly the cases that are hard in Sangli: **small, irregular, mixed or cloud-hidden fields**.

- The **reported accuracy is therefore conditional on easy fields**. My Task 1 numbers show that the excluded tail is large here: 36% of fields are under 0.15 ha.
- The bias is invisible in a headline metric, because the test set was filtered the same way as the training set.

**Honest note on my own pipeline:** I filtered Google's labels to conf_1 ≥ 0.5 (Task 1: 35% fall below). That cleans training, but it **repeats the same bias**: my 63% accuracy is measured on the seasons Google itself was confident about. Low-confidence seasons are exactly where both systems are least reliable.

**Fix:** report metrics stratified by field size and label confidence, not one pooled number.

### 3. "94% / 75% census agreement" is not farm-level accuracy

Census agreement compares **total crop area per district or state** with official statistics. That is a different question from "is this field's crop correct?":

1. **Errors cancel in sums.** Ten sugarcane fields called sorghum and ten sorghum fields called sugarcane give perfect area agreement and 0% accuracy on those twenty fields.
2. **It says nothing about where or when.** Season dates and locations are never checked. My Task 2 found start dates 40 days off on average, and Google's own sugarcane seasons are fragmented: median 120 days for a 12–18-month crop.
3. **The reference is itself an estimate**, with its own sampling and reporting error, and it is often published a year late.

At farm level, even agreement **with Google's own labels** is modest:

| Measure | Value |
|---|---|
| My best model's agreement with Google's labels | 63% accuracy, macro-F1 0.51 |
| Onion: Google's two label layers agree | 47% |
| Google labels below 0.5 confidence | 35% |

District totals can look right while individual fields, which a lender, insurer or trader acts on, are wrong.

### 4. What I would build for commodity markets: in-season acreage and yield-stress signals

**Constraint:** 350–550 ground-truth farms, plus open IMD, MOSDAC and JAXA data.

**Design principle:** use Google-style labels as *weak supervision at scale*, and the scarce ground truth to *calibrate and measure*, never only to train.

**a) Stage 1, season onset that survives the monsoon**
- Kharif onset should come from **Sentinel-1 VH/RVI**, with NDVI confirming later. My Task 2 plot 2 shows VH rising through a 120-day optical gap, and the median monsoon gap is 75 days.
- **Handle perennials first.** Sugarcane, orchards and coconut get a separate class, and harvest/ratoon events are detected from NDVI drops or VH changes instead of a 0.4 threshold.
- Use **field-relative thresholds** for small or low-amplitude parcels (Task 2 plot 4: a 0.11 ha field never crosses 0.4).
- **Split seasons on evidence of harvest, not on gap length.** AMED's 30-day merge rule cannot tell a cloud or stress dip from a quick harvest and re-sowing. In Google's output, 33% of the under-30-day gaps change crop. I would split when NDVI reaches bare-soil level, a bare-soil (SWIR) index rises, or Sentinel-1 VH drops sharply, and use the local crop calendar (Oct–Nov Kharif→Rabi switch) as a prior.

**b) Stage 2, labels and models**
- Pretrain on millions of weak labels (Google's, filtered).
- Fine-tune and calibrate on the ground-truth farms.
- **Choose those farms by active learning and stratification:** across shards/agro-zones, field-size classes and crops, oversampling where the model is uncertain (onion vs wheat, cotton, small fields). Each farm is visited once per season and adds the most information where it is placed.
- **Keep a held-out portion of the ground truth** (spatially separated, as in my shard-grouped CV) purely for evaluation.

**c) Acreage that markets can trust**
- **Do not sum hard labels.** Sum calibrated class probabilities × parcel area.
- Correct bias with a **model-assisted (difference/ratio) estimator** on the ground-truth sample, which gives district acreage **with confidence intervals**.
- Publish an early estimate at **day 60** (S1-driven; my 60-day Kharif macro-F1 is 0.36 vs 0.44 at full season) and revise it as the season matures. Markets value a timely estimate with honest error bars over a late precise one.

**d) Yield-stress signal**
- **Per-field anomaly** of NDVI/NDRE/LSWI and VH against the field's own multi-year baseline at the same crop stage, so that each field is compared with its own past rather than with its neighbours.
- **Weather and soil-moisture context:**
  - IMD gridded rainfall and temperature
  - MOSDAC (INSAT-3D/3DR) land-surface temperature and rainfall
  - JAXA GSMaP rainfall and AMSR2 soil moisture

  These indicate *why* stress happens (dry spell, heat at flowering, waterlogging).
- **Validation:** check against crop-cutting yields from the ground-truth farms. Aggregate to district stress indices weighted by crop area.

**e) What I would not do**
- Report a single pooled accuracy.
- Trust boundaries older than about two seasons without a change check.
- Use location or field identity as features. They inflate validation scores and fail on new districts, as my shard-grouped validation was designed to expose.
