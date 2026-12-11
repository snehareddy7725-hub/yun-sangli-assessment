---
title: "Critique memo: Google ALU + AMED for Sangli, and what I would build instead"
author: "Snehalatha · Yuñ Solutions Geospatial DS assessment · Task 4 · figures from my Tasks 1–3 unless stated"
---

## 1. Why ALU and AMED are separate, and what breaks with old boundaries

The split follows the data: **ALU** draws parcels from rare, very-high-resolution imagery, while **AMED** classifies crops from frequent but coarse 10 m Sentinel time series. One boundary layer then serves many seasons, but **AMED treats it as fixed truth**. In Sangli the boundaries are old: blind-set `alu_image_date` goes back to **2018** for 2025–26 seasons. Parcels are subdivided, merged or converted to orchards over that time, so a stale outline makes the 10 m inward buffer sample the wrong land, or nothing:

- **25%** of fields keep no Sentinel-2 pixel centre under the buffer.
- **41%** keep ≤ 2 pixels, and the median field keeps 4.

All of these fields are labelled anyway, and **label quality falls with field size**: UNKNOWN_CROP rises from 28% → 34% → 41% across the 10 / 5 / 0 m tiers.

My 10 → 5 → 0 m cascade gives every field a pixel at no loss of season accuracy (tIoU 0.638 at 5 m vs 0.619 at 10 m). I would add a **boundary-age flag and a change test** (within-parcel NDVI variance or edge strength vs the ALU year) to send suspect parcels for re-delineation instead of classifying them silently.

## 2. Selection bias: discarding more than half the ground truth

AMED keeps about 32k of 70k ground-truth points (figures as reported in the brief). Quality filters of this kind remove exactly Sangli's hard cases: **small, irregular, mixed or cloud-hidden fields**, and 36% of fields here are under 0.15 ha.

Training and test were filtered alike, so the **reported accuracy is conditional on easy fields**. My pipeline repeats this: I used only Google labels with conf_1 ≥ 0.5 (35% fall below), so **my 63% is measured on seasons Google was confident about**. **Fix:** report metrics by field size and label confidence, and train with confidence weights instead of a hard cut-off.

## 3. "94% / 75% census agreement" is not farm-level accuracy

Census agreement compares **district or state crop-area totals** with official statistics. It does not show that any field is right:

1. **Errors cancel in sums.** Ten sugarcane fields called sorghum plus ten sorghum fields called sugarcane give perfect area agreement and 0% accuracy on those fields.
2. **Location and timing are never tested.** My Task 2 start dates differ from Google's by 40 days on average, and Google's own sugarcane seasons are fragmented (median 120 days for a 12–18-month crop).
3. **The reference is itself an estimate**, published late.

At farm level, agreement is modest even with Google's own labels: my best model reaches 63% accuracy (macro-F1 0.51), and Google's two label layers agree on only 47% of onion seasons. A lender, insurer or trader acts on fields, not district totals.

## 4. What I would build for commodity markets

**Constraint:** 350–550 ground-truth farms, plus open IMD, MOSDAC and JAXA data.

**Principle:** use Google-style labels as **weak supervision at scale**, and the scarce ground truth to **calibrate and measure**.

**a) Season detection that survives the monsoon**
- **Sentinel-1 VH/RVI for Kharif onset.** The median monsoon optical gap is 75 days, and VH visibly tracks canopy growth through it.
- **Perennials first.** Sugarcane and orchards get their own class, with harvest/ratoon events detected from NDVI drops or VH changes, not a 0.4 threshold.
- **Field-relative thresholds** for tiny, low-amplitude parcels.
- **Split on evidence of harvest, not gap length.** 33% of Google's under-30-day gaps change crop. I would split when NDVI reaches bare soil or VH drops, with the Oct–Nov Kharif→Rabi window as a prior.

**b) Labels and models**
- Pretrain on weak labels; fine-tune and calibrate on the ground-truth farms, **placed by active learning and stratification** (agro-zone, field size, crop), oversampling uncertain cases such as onion vs wheat, cotton and small fields.
- Keep a **spatially held-out** subset purely for evaluation.

**c) Acreage with honest uncertainty**
- Sum **calibrated probabilities × parcel area**, not hard labels.
- Correct bias with a **model-assisted (difference/ratio) estimator** on the ground-truth sample, which gives district acreage **with confidence intervals**.
- Publish a **day-60** estimate and revise it as the season matures. My 60-day Kharif macro-F1 is 0.36 vs 0.44 at season end: early, with error bars, beats late and precise.

**d) Yield-stress signal**
- **Per-field anomalies** of NDVI/NDRE/LSWI and VH against the field's own multi-year baseline at the same crop stage.
- **Why stress happens** (dry spell, heat at flowering, waterlogging) from IMD gridded rainfall/temperature, MOSDAC INSAT-3D/3DR land-surface temperature and JAXA GSMaP rainfall / AMSR2 soil moisture.
- **Validation:** check against crop-cutting yields on the ground-truth farms, then aggregate to area-weighted district indices.

**e) What I would avoid:** one pooled accuracy, boundaries older than about two seasons without a change check, and location or field identity as features (they inflate validation and fail in new districts).
