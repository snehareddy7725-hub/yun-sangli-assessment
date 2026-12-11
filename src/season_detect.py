"""Task 2 step 4–5 — AMED Appendix B season detection + benchmark against Google's seasons.

Pipeline per field (Sentinel-2 NDVI, already cloud-masked with CloudScore+ in extract_gee.py):
  1. spatial median per field per date (duplicate tiles on the same date -> median)
  2. 5-day uniform grid, linear interpolation in time
  3. 20-day centred moving average
  4. NDVI >= 0.4 -> "crop present"; runs separated by < 30 d are merged
Benchmark vs Google seasons_*.csv (2024-01-01 → 2026-12-01):
  Start MAE, End MAE (days), mean temporal IoU, missed rate, over-split rate, extra detections.

Run:  python src/season_detect.py
"""
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from load_data import load_seasons

W0, W1 = pd.Timestamp(C.T2_EVAL_START), pd.Timestamp(C.T2_END)
DAY = pd.Timedelta(days=1)


# ======================================================================= 1–3 preprocessing
def field_series(obs: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """obs: rows of one field (date, NDVI). Returns the 5-day grid with raw/interp/smooth NDVI."""
    daily = obs.groupby("date")["NDVI"].median().sort_index()
    grid = pd.date_range(start or C.T2_EXTRACT_START, end or C.T2_END, freq=f"{C.STEP_D}D")
    # put each observation on its nearest grid date, then interpolate in time between them
    snapped = daily.copy()
    snapped.index = grid[np.abs(grid.values[:, None] - daily.index.values[None, :]).argmin(axis=0)]
    snapped = snapped.groupby(level=0).median()
    s = pd.Series(np.nan, index=grid)
    s.loc[snapped.index] = snapped.values
    interp = s.interpolate(method="time", limit_area="inside").ffill().bfill()
    win = C.SMOOTH_D // C.STEP_D + 1                      # 20 d -> 5 samples (t-10 … t+10)
    smooth = interp.rolling(win, center=True, min_periods=1).mean()
    return pd.DataFrame({"raw": s, "interp": interp, "smooth": smooth})


# ======================================================================= 4 segmentation
def segment(smooth: pd.Series, min_len_d: int = 0, thresh: float = None) -> list:
    """NDVI >= threshold runs, gaps < 30 d merged, optional minimum length. Not clipped."""
    on = smooth >= (C.NDVI_THRESH if thresh is None else thresh)
    runs, start = [], None
    for t, v in on.items():
        if v and start is None:
            start = t
        elif not v and start is not None:
            runs.append([start, prev])
            start = None
        prev = t
    if start is not None:
        runs.append([start, prev])
    merged = []
    for r in runs:                                        # merge gaps < 30 days
        if merged and (r[0] - merged[-1][1]).days < C.MERGE_GAP_D:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if (b - a).days >= min_len_d]      # 0 = faithful AMED


def detect_seasons(smooth: pd.Series, min_len_d: int = 0) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    # keep seasons that touch the benchmark window, clipped to it
    return [(max(a, W0), min(b, W1)) for a, b in segment(smooth, min_len_d) if b >= W0 and a <= W1]


# ======================================================================= benchmark
def overlap_d(a0, a1, b0, b1):
    return max(0, (min(a1, b1) - max(a0, b0)).days)


def tiou(a0, a1, b0, b1):
    inter = overlap_d(a0, a1, b0, b1)
    union = (max(a1, b1) - min(a0, b0)).days
    return inter / union if union > 0 else 0.0


def compare_field(fid, det, goo):
    """Greedy one-to-one matching by IoU, plus coverage counts for over-split."""
    rows = []
    pairs = sorted(((tiou(g0, g1, d0, d1), gi, di) for gi, (g0, g1, _, _) in enumerate(goo)
                    for di, (d0, d1) in enumerate(det)), reverse=True)
    used_g, used_d, match = set(), set(), {}
    for iou, gi, di in pairs:
        if iou > 0 and gi not in used_g and di not in used_d:
            match[gi] = (di, iou)
            used_g.add(gi)
            used_d.add(di)
    for gi, (g0, g1, crop, conf) in enumerate(goo):
        n_cover = sum(overlap_d(g0, g1, d0, d1) >= C.MIN_MATCH_OVERLAP_D for d0, d1 in det)
        row = {"field_id": fid, "g_start": g0, "g_end": g1, "crop": crop, "conf_1": conf,
               "n_detected_covering": n_cover, "matched": gi in match, "iou": 0.0,
               "d_start": pd.NaT, "d_end": pd.NaT}
        if gi in match:
            di, iou = match[gi]
            row.update(iou=iou, d_start=det[di][0], d_end=det[di][1])
        rows.append(row)
    extra = [det[i] for i in range(len(det)) if i not in used_d]
    return rows, extra


def benchmark(series: dict, seasons: pd.DataFrame, sample: pd.DataFrame, min_len_d: int = 0):
    goo = seasons[seasons["field_id"].isin(series) &
                  (seasons["season_end"] >= W0) & (seasons["season_start"] <= W1)].copy()
    goo["g0"], goo["g1"] = goo["season_start"].clip(lower=W0), goo["season_end"].clip(upper=W1)
    rows, extras, detected = [], [], []
    for fid, ts in series.items():
        det = detect_seasons(ts["smooth"], min_len_d)
        detected += [{"field_id": fid, "start": a, "end": b} for a, b in det]
        g = goo[goo["field_id"] == fid].sort_values("g0")
        gl = list(zip(g["g0"], g["g1"], g["crop_1"], g["conf_1"],
                      g["season_start"], g["season_end"]))
        r, ex = compare_field(fid, det, [x[:4] for x in gl])
        extras += [{"field_id": fid, "start": a, "end": b} for a, b in ex]
        for row, x in zip(r, gl):
            row["g_start_true"], row["g_end_true"] = x[4], x[5]
        rows += r
    res = pd.DataFrame(rows).merge(
        sample[["field_id", "shard", "size_class", "tier_real", "area_ha"]], on="field_id", how="left")

    # start/end errors only where Google's date is a real date inside the window (not clipped)
    res["start_err_d"] = (res["d_start"] - res["g_start"]).dt.days
    res["end_err_d"] = (res["d_end"] - res["g_end"]).dt.days
    res.loc[res["g_start_true"] < W0 + pd.Timedelta(days=C.EDGE_D), "start_err_d"] = np.nan
    res.loc[res["g_end_true"] >= W1 - pd.Timedelta(days=C.CENSOR_TOL_D), "end_err_d"] = np.nan
    res["missed"] = res["n_detected_covering"] == 0
    res["over_split"] = res["n_detected_covering"] >= 2
    extras = pd.DataFrame(extras, columns=["field_id", "start", "end"])
    for col in ("start", "end"):
        extras[col] = pd.to_datetime(extras[col])
    # the 5-day grid never lands on 1 Jan 2024, so start == W0 means "clipped at the window edge"
    extras["edge_stub"] = extras["start"] == W0
    extras["dur_d"] = (extras["end"] - extras["start"]).dt.days
    return res, extras, pd.DataFrame(detected)


def metrics(df, extras=None):
    m = {
        "google_seasons": len(df),
        "start_MAE_d": float(round(df["start_err_d"].abs().mean(), 1)),
        "end_MAE_d": float(round(df["end_err_d"].abs().mean(), 1)),
        "start_bias_d": float(round(df["start_err_d"].mean(), 1)),        # + = we start later than Google
        "end_bias_d": float(round(df["end_err_d"].mean(), 1)),
        "mean_tIoU": float(round(df["iou"].mean(), 3)),
        "mean_tIoU_matched": round(df.loc[df["matched"], "iou"].mean(), 3),
        "missed_pct": round(100 * df["missed"].mean(), 1),
        "over_split_pct": round(100 * df["over_split"].mean(), 1),
    }
    if extras is not None:
        m["extra_detections"] = int((~extras["edge_stub"]).sum())
        m["edge_stubs_2024_01_01"] = int(extras["edge_stub"].sum())
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in m.items()}


# ======================================================================= plots
def plot_field(fid, ts, res, title, name, s1=None, note="", detected=None):
    g = res[res["field_id"] == fid]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.scatter(ts.index, ts["raw"], s=10, c="grey", alpha=0.6, label="S2 NDVI (clear obs)")
    ax.plot(ts.index, ts["smooth"], c="#2E7D32", lw=2, label="5-day interp + 20-day MA")
    ax.axhline(C.NDVI_THRESH, c="black", ls=":", lw=1, label="NDVI 0.4")
    matched = set(zip(g["d_start"].dropna(), g["d_end"].dropna()))
    for a, b in matched:
        ax.axvspan(a, b, color="#66BB6A", alpha=0.18)
    if detected is not None:                       # our seasons with no one-to-one Google match
        for a, b in detected.loc[detected["field_id"] == fid, ["start", "end"]].itertuples(index=False):
            if (a, b) not in matched:
                ax.axvspan(a, b, facecolor="none", edgecolor="#2E7D32", hatch="///", lw=0, alpha=0.5)
    for _, r in g.iterrows():
        ax.plot([r["g_start"], r["g_end"]], [-0.05, -0.05], c="#C62828", lw=5, solid_capstyle="butt")
        ax.text(r["g_start"], -0.13, f"{r['crop'][:10]} ({r['conf_1']:.2f})", fontsize=7, c="#C62828")
    ax.set_ylim(-0.18, 1.0)
    ax.set_xlim(W0 - pd.Timedelta(days=20), W1)
    ax.set_ylabel("NDVI")
    if s1 is not None and len(s1):
        ax2 = ax.twinx()
        ax2.plot(s1.index, s1.values, c="#1565C0", lw=1, alpha=0.7, label="S1 VH (dB)")
        ax2.set_ylabel("VH backscatter (dB)", color="#1565C0")
        ax2.legend(loc="upper right", fontsize=7)
    ax.set_title(f"{title}\nfield {fid} | green = our seasons (hatched = no 1-to-1 Google match), red = Google {note}",
                 fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    C.FIG_DIR_T2.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR_T2 / f"{name}.png", dpi=150)
    plt.close(fig)


def monsoon_gap(obs):
    """Longest gap (days) between clear S2 observations in Jun–Sep 2024/2025."""
    gaps = []
    for y in (2024, 2025):
        d = obs.loc[(obs["date"] >= f"{y}-06-01") & (obs["date"] <= f"{y}-09-30"), "date"].sort_values()
        d = pd.concat([pd.Series([pd.Timestamp(f"{y}-06-01")]), d, pd.Series([pd.Timestamp(f"{y}-09-30")])])
        gaps.append(d.diff().dt.days.max())
    return max(gaps)


def s1_series(s1, fid):
    if s1 is None:
        return None
    d = s1[s1["field_id"] == fid]
    if d.empty:
        return None
    return d.groupby("date")["VH"].median().sort_index().rolling(3, center=True, min_periods=1).median()


# ======================================================================= main
def main():
    s2 = pd.read_parquet(C.DATA_DIR / "task2_s2_timeseries.parquet")
    s2 = s2[s2["NDVI"].between(-1, 1)]
    s1_path = C.DATA_DIR / "task2_s1_timeseries.parquet"
    s1 = pd.read_parquet(s1_path) if s1_path.exists() else None
    sample = pd.DataFrame(gpd.read_file(C.DATA_DIR / "task2_sample_fields.geojson").drop(columns="geometry"))

    print(f"S2: {len(s2):,} rows, {s2['field_id'].nunique()} fields")
    obs_by_field = {fid: d for fid, d in s2.groupby("field_id")}
    series = {fid: field_series(d) for fid, d in obs_by_field.items()}

    seasons = load_seasons()
    res, extras, detected = benchmark(series, seasons, sample)

    C.TAB_DIR_T2.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.TAB_DIR_T2 / "season_matches.csv", index=False)
    detected.to_csv(C.TAB_DIR_T2 / "detected_seasons.csv", index=False)

    extras.to_csv(C.TAB_DIR_T2 / "extra_detections.csv", index=False)
    overall = metrics(res, extras)
    print("\nOVERALL:", overall)
    tables = {"overall": pd.DataFrame([overall], index=["all"])}
    res["is_sugarcane"] = np.where(res["crop"] == "SUGARCANE", "SUGARCANE", "other crops")
    for col in ["tier_real", "size_class", "is_sugarcane", "shard"]:
        t = pd.DataFrame({k: metrics(g) for k, g in res.groupby(col)}).T
        tables[col] = t
        print(f"\nBy {col}:\n{t.to_string()}")
    pd.concat(tables, names=["breakdown", "group"]).to_csv(C.TAB_DIR_T2 / "benchmark_metrics.csv")

    # sensitivity: what if short "seasons" (weeds / monsoon greening) were filtered out?
    sens = {}
    for L in C.MIN_SEASON_SENSITIVITY_D:
        r_L, ex_L, _ = benchmark(series, seasons, sample, min_len_d=L)
        sens[f"min_len_{L}d"] = metrics(r_L, ex_L)
    sens = pd.DataFrame(sens).T
    sens.to_csv(C.TAB_DIR_T2 / "sensitivity_min_season_length.csv")
    print(f"\nSensitivity to a minimum season length (0 d = faithful AMED Appendix B):\n{sens.to_string()}")

    # data-availability diagnostic: clear observations per field
    nobs = s2.groupby("field_id")["date"].nunique()
    gap = pd.Series({fid: monsoon_gap(d) for fid, d in obs_by_field.items()}, name="monsoon_gap_d")
    diag = pd.DataFrame({"n_clear_dates": nobs}).join(gap)
    diag.to_csv(C.TAB_DIR_T2 / "observation_diagnostics.csv")
    print(f"\nClear S2 dates per field: median {nobs.median():.0f}; "
          f"longest Jun–Sep gap: median {gap.median():.0f} d")

    # --------------- pick diagnostic examples automatically
    fs = res.groupby("field_id").agg(iou=("iou", "mean"), over=("over_split", "any"),
                                     miss=("missed", "any"), sugar=("crop", lambda x: (x == "SUGARCANE").any()),
                                     n=("iou", "size")).join(sample.set_index("field_id")[["area_ha"]]).join(gap)
    picks = []
    good = fs[(fs["n"] >= 2)].sort_values("iou", ascending=False)
    if len(good):
        picks.append((good.index[0], "Clean match", "1_clean_match"))
    mons = fs[(fs["iou"] < 0.6)].sort_values("monsoon_gap_d", ascending=False)
    if len(mons):
        picks.append((mons.index[0], f"Monsoon cloud gap ({mons['monsoon_gap_d'].iloc[0]:.0f} d without a clear "
                      "S2 image)", "2_monsoon_gap"))
    sug = fs[fs["sugar"]].sort_values(["over", "iou"], ascending=[False, True])
    if len(sug):
        picks.append((sug.index[0], "Sugarcane / perennial failure", "3_sugarcane"))
    tiny = fs[fs["area_ha"] < C.SMALL_FIELD_HA].sort_values("iou")
    if len(tiny):
        picks.append((tiny.index[0], f"Tiny field ({tiny['area_ha'].iloc[0]:.3f} ha)", "4_tiny_field"))
    for fid, title, name in picks:
        plot_field(fid, series[fid], res, title, name, s1_series(s1, fid), detected=detected)
    print(f"\nSaved {len(picks)} diagnostic plots -> {C.FIG_DIR_T2}")
    print(f"Tables -> {C.TAB_DIR_T2}")


if __name__ == "__main__":
    main()
