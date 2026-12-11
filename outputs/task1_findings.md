# Task 1 — Sangli data forensics: key numbers (auto-generated, edit before use)

## Data integrity
- 122,029 unique fields, 820,044 field-seasons (0 duplicate rows, 0 fields with no season).
- Seasons span 2020-09-28 → 2026-12-01.

## 1. Smallholder geometry & buffer collapse
- Median field area 0.2018 ha; 36.38% of fields < 0.15 ha.
- Under AMED's 10 m inward buffer, 9.35% of fields become empty and 28.91% keep < 1 pixel of interior (69.47% among fields < 0.15 ha).
- A 5 m buffer reduces collapse to 0.88%.
- Proposed fallback cascade coverage: {'buffer_10m': 71.09, 'buffer_5m': 28.03, 'no_buffer': 0.88}.

## 2. Season & temporal anomalies
- 0.0% of consecutive seasons overlap; 10.98% are separated by less than the 30 d merge gap (should be ~0 if AMED's merge rule were applied as written).
- 9.11% of seasons end at the data cut-off (still running), 0.36% start at the data start — exclude these from duration stats.
- SUGARCANE: median 120.0 d, 1.75% > 365 d, 89.39% < 240 d, 22.16% restart as the same crop within 60 d (fragmentation).
- MANGO: median 173.0 d, 4.17% > 365 d, 66.48% < 240 d, 15.4% restart as the same crop within 60 d (fragmentation).
- COCONUT: median 175.0 d, 1.78% > 365 d, 78.94% < 240 d, 3.03% restart as the same crop within 60 d (fragmentation).

## 3. Label & paper discrepancies
- Median conf_1 = 0.607; 35.23% of labels < 0.5; 16.16% have top-1/top-2 margin < 0.1.
- UNKNOWN_CROP = 29.8% of seasons; ranges 13.5–39.18% across shards.
- 21 distinct labels in the CSVs: BAJRA, CASTOR, CHILLI, COCONUT, CORN, COTTON, GRAM, GROUNDNUT, MANGO, MUSTARD, ONION, ONIONS, POTATO, POTATOES, RICE, SORGHUM, SOYBEANS, SUGARCANE, TURMERIC, UNKNOWN_CROP, WHEAT.
- new_crop is filled on 20.2% of rows.
