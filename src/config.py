"""Central configuration: every path and parameter lives here (no hardcoded paths elsewhere).

Override the project root with the environment variable YUN_ROOT if needed.
"""
import os
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(os.environ.get("YUN_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
SHARD_DIR = DATA_DIR / "sangli_shards_000_009"
CACHE_DIR = DATA_DIR / "cache"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures" / "task1"
TAB_DIR = OUT_DIR / "tables" / "task1"

# ---------------------------------------------------------------- expected sizes (from the brief)
EXPECTED_FIELDS = 122_029
EXPECTED_SEASONS = 820_044

# ---------------------------------------------------------------- geometry
UTM_CRS = "EPSG:32643"          # WGS84 / UTM zone 43N — metric CRS covering Sangli (~74–75.5°E)
S2_PIXEL_M = 10                 # Sentinel-2 10 m bands
BUFFERS_M = [10, 5]             # AMED uses 10 m; 5 m tested as a fallback
MIN_PIXELS = 1                  # minimum interior area (in 10 m pixel equivalents) to call a field "usable"
SMALL_FIELD_HA = 0.15
SIZE_BINS = [0, 0.05, 0.15, 0.5, 1.0, 2.0, np.inf]
SIZE_LABELS = ["<0.05", "0.05–0.15", "0.15–0.5", "0.5–1", "1–2", ">2"]

# ---------------------------------------------------------------- seasons
CENSOR_TOL_D = 7                # seasons ending within 7 d of the data end are treated as still running
MERGE_GAP_D = 30                # AMED merges gaps shorter than 30 days
FRAG_GAP_D = 60                 # same crop restarting within 60 d = likely one crop split in two
PERENNIAL_CROPS = ["SUGARCANE", "MANGO", "COCONUT"]
MIN_CLASS_N = 200               # minimum rows for a crop to get its own box in plots

# ---------------------------------------------------------------- labels
LOW_CONF = 0.5
LOW_MARGIN = 0.10
UNKNOWN = "UNKNOWN_CROP"

# Fill this in from the AMED paper's crop table (12 crops + "Others"), using the
# same spelling as the CSVs (e.g. "SUGARCANE"). Left empty on purpose: copy it
# from the paper rather than guessing.
PAPER_CROPS: set[str] = set()

# Labels the brief itself says are not in the paper.
BRIEF_EXTRA_CROPS = {"TURMERIC", "ONIONS", "MANGO", "COCONUT"}

# ---------------------------------------------------------------- Task 2: sampling & extraction
T2_START = "2024-01-01"         # brief: 2024–2026 time series
T2_END = "2026-12-01"
T2_SIZE_CLASSES = [0, 0.15, 0.5, np.inf]          # tiny / small / larger
T2_SIZE_LABELS = ["<0.15", "0.15–0.5", ">0.5"]
T2_PER_CELL = 12                # fields per (shard × size class) -> 10 × 3 × 12 = 360 fields
T2_MIN_SEASONS = 1              # field must have >= 1 Google season inside the window
SEED = 42
FIG_DIR_T2 = OUT_DIR / "figures" / "task2"
TAB_DIR_T2 = OUT_DIR / "tables" / "task2"

# ---------------------------------------------------------------- Task 2: Google Earth Engine
EE_PROJECT = "et-estimation-nrsc"               # your GEE Cloud project ID, or set env var EE_PROJECT
T2_EXTRACT_START = "2023-10-01" # 3 months of padding before 2024 for smoothing at the edges
CS_THRESHOLD = 0.6              # CloudScore+ cs_cdf >= 0.6 = clear (brief)
GEE_BATCH_FIELDS = 30           # fields per request
GEE_CHUNK_MONTHS = 4            # months per request
GEE_CACHE_DIR = CACHE_DIR / "gee"

# ---------------------------------------------------------------- Task 2: season detection (AMED Appendix B)
T2_EVAL_START = "2024-01-01"    # benchmark window
STEP_D = 5                      # uniform 5-day grid
SMOOTH_D = 20                   # 20-day moving average (centred, ±10 d = 5 samples)
NDVI_THRESH = 0.4               # crop present when smoothed NDVI >= 0.4
MIN_MATCH_OVERLAP_D = 15        # a detected season "covers" a Google season if they overlap >= 15 d
EDGE_D = 30                     # Google starts within 30 d of the window start are not scored for start error
MIN_SEASON_SENSITIVITY_D = [0, 30, 45, 60]   # sensitivity test only; 0 = faithful reproduction

# ---------------------------------------------------------------- Task 3: classification
HIST_START = "2020-10-01"       # extra history for the same 360 fields (more training seasons)
BLIND_START = "2025-01-01"      # blind extraction start (4 months before the eval window)
BLIND_EVAL_START = "2025-05-01"
BLIND_EVAL_END = "2026-12-01"
TARGET_CROPS = ["SUGARCANE", "SORGHUM", "CORN", "WHEAT", "COTTON", "ONIONS",
                "GRAM", "SOYBEANS", "TURMERIC", "UNKNOWN_CROP"]
LABEL_FIX = {"ONION": "ONIONS", "POTATO": "POTATOES"}
LABEL_MIN_CONF = 0.5            # train/validate only on seasons with Google conf_1 >= 0.5
MATCH_IOU = 0.3                 # our detected season inherits a Google label if tIoU >= 0.3
INSEASON_D = 60                 # causal cutoff: nothing after t_start + 60 d
PRE_D = 30                      # pre-season context before t_start (causal)
BIN_D_IN = 15                   # in-season composites: 15-day bins from -30 to +60 d
BIN_D_FULL = 30                 # full-season composites: 30-day bins from -30 to +360 d
FULL_MAX_D = 360
N_FOLDS = 5                     # GroupKFold by shard (2 shards per fold)
FORBIDDEN_FEATURES = ["lat", "lon", "field_id", "id", "area_ha", "shard", "tier", "tier_real",
                      "boundary_conf", "size_class"]
FIG_DIR_T3 = OUT_DIR / "figures" / "task3"
TAB_DIR_T3 = OUT_DIR / "tables" / "task3"
FEAT_DIR = OUT_DIR / "features"     # cached feature tables (Task 3)
