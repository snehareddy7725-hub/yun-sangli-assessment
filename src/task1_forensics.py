"""Task 1 — Full-district Sangli data forensics ("What did Google actually produce?").

Run from the project root:
    python src/task1_forensics.py

Outputs:
    outputs/figures/task1/*.png      charts for the report
    outputs/tables/task1/*.csv       tables for the report
    outputs/task1_summary.json       every headline number
    outputs/task1_findings.md        auto-written findings (edit before pasting into REPORT.md)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from load_data import load_fields, load_seasons, validate


# ======================================================================= helpers
def savefig(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


def savetab(df, name, index=True):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=index)


def pct(x):
    return round(100 * float(x), 2)


# ======================================================================= PART 1
def part1_geometry(fields, S):
    """Field size, compactness, and collapse under the AMED inward buffer."""
    g = fields.to_crs(C.UTM_CRS)
    geom = g.geometry.copy()

    invalid = ~geom.is_valid
    S["p1_invalid_geometries"] = int(invalid.sum())
    if invalid.any():
        geom.loc[invalid] = geom.loc[invalid].make_valid()

    area_m2 = geom.area
    perim_m = geom.length.replace(0, np.nan)
    px_area = C.S2_PIXEL_M ** 2

    df = pd.DataFrame({
        "field_id": g["field_id"].values,
        "shard": g["shard"].values,
        "type": g["type"].values if "type" in g else "field",
        "area_ha": g["area_ha"].values,
        "area_ha_calc": (area_m2 / 1e4).values,
        "compactness": (4 * np.pi * area_m2 / perim_m ** 2).values,   # Polsby-Popper: 1 = circle
        "boundary_conf": g["boundary_conf"].values,
    })
    df["size_bin"] = pd.cut(df["area_ha"], C.SIZE_BINS, labels=C.SIZE_LABELS, right=False)

    for b in C.BUFFERS_M:
        inner = geom.buffer(-b)
        inner_area = inner.area.fillna(0).values
        df[f"inner_px_b{b}"] = inner_area / px_area
        df[f"empty_b{b}"] = inner.is_empty.values
        df[f"collapse_b{b}"] = inner_area < C.MIN_PIXELS * px_area   # empty or < MIN_PIXELS pixel

    # Fallback cascade proposed for Task 2: 10 m -> 5 m -> no buffer -> centroid / area-weighted
    df["fallback_tier"] = np.select(
        [~df["collapse_b10"], ~df["collapse_b5"], df["area_ha_calc"] * 1e4 >= C.MIN_PIXELS * px_area],
        ["buffer_10m", "buffer_5m", "no_buffer"],
        default="centroid_or_weighted",
    )

    # ---------------- numbers
    small = df["area_ha"] < C.SMALL_FIELD_HA
    S["p1_n_polygons"] = len(df)
    S["p1_type_counts"] = df["type"].value_counts().to_dict()
    S["p1_median_area_ha"] = round(float(df["area_ha"].median()), 4)
    S["p1_pct_lt_015ha"] = pct(small.mean())
    S["p1_median_compactness"] = round(float(df["compactness"].median()), 3)
    S["p1_area_ha_vs_calc_median_abs_pct_diff"] = pct(
        ((df["area_ha_calc"] - df["area_ha"]).abs() / df["area_ha"]).median())
    for b in C.BUFFERS_M:
        S[f"p1_pct_empty_b{b}"] = pct(df[f"empty_b{b}"].mean())
        S[f"p1_pct_collapse_b{b}"] = pct(df[f"collapse_b{b}"].mean())
        S[f"p1_pct_collapse_b{b}_among_small"] = pct(df.loc[small, f"collapse_b{b}"].mean())
    S["p1_fallback_tier_pct"] = {k: pct(v) for k, v in
                                 df["fallback_tier"].value_counts(normalize=True).items()}

    # ---------------- tables
    by_bin = df.groupby("size_bin", observed=False).agg(
        n=("field_id", "size"),
        median_compactness=("compactness", "median"),
        median_boundary_conf=("boundary_conf", "median"),
        pct_empty_b10=("empty_b10", "mean"),
        pct_collapse_b10=("collapse_b10", "mean"),
        pct_empty_b5=("empty_b5", "mean"),
        pct_collapse_b5=("collapse_b5", "mean"),
    )
    by_bin["pct_of_fields"] = by_bin["n"] / by_bin["n"].sum()
    for c in [c for c in by_bin if c.startswith("pct_")]:
        by_bin[c] = (100 * by_bin[c]).round(2)
    savetab(by_bin, "p1_buffer_collapse_by_size_bin")

    by_shard = df.groupby("shard").agg(
        n=("field_id", "size"),
        median_area_ha=("area_ha", "median"),
        pct_lt_015ha=("area_ha", lambda a: 100 * (a < C.SMALL_FIELD_HA).mean()),
        pct_collapse_b10=("collapse_b10", lambda x: 100 * x.mean()),
    ).round(2)
    savetab(by_shard, "p1_geometry_by_shard")
    savetab(df["fallback_tier"].value_counts().rename("n").to_frame(), "p1_fallback_tiers")
    df.drop(columns=["size_bin"]).to_parquet(C.CACHE_DIR / "field_geometry_stats.parquet", index=False)

    # ---------------- figures
    a = df["area_ha"].clip(lower=1e-3)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(a, bins=np.logspace(np.log10(a.min()), np.log10(a.max()), 70), color="#4C72B0")
    ax.axvline(C.SMALL_FIELD_HA, color="crimson", ls="--", label=f"{C.SMALL_FIELD_HA} ha")
    ax.set_xscale("log")
    ax.set(xlabel="Field area (ha, log scale)", ylabel="Number of fields",
           title=f"Sangli field sizes — {S['p1_pct_lt_015ha']}% of fields < {C.SMALL_FIELD_HA} ha")
    ax.legend()
    savefig(fig, "p1_area_hist")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(by_bin))
    ax.bar(x - 0.2, by_bin["pct_collapse_b10"], 0.4, label="10 m inward buffer (AMED)")
    ax.bar(x + 0.2, by_bin["pct_collapse_b5"], 0.4, label="5 m inward buffer")
    ax.set_xticks(x, by_bin.index.astype(str))
    ax.set(xlabel="Field size (ha)", ylabel=f"% fields with < {C.MIN_PIXELS} pixel left",
           title="Fields that lose all usable interior pixels after buffering")
    ax.legend()
    savefig(fig, "p1_buffer_collapse_by_size")

    sample = df.sample(min(len(df), 30_000), random_state=0)
    fig, ax = plt.subplots(figsize=(7, 5))
    for flag, color, lab in [(False, "#4C72B0", "survives 10 m buffer"),
                             (True, "crimson", "collapses under 10 m buffer")]:
        d = sample[sample["collapse_b10"] == flag]
        ax.scatter(d["area_ha"].clip(lower=1e-3), d["compactness"], s=2, alpha=0.35, c=color, label=lab)
    ax.set_xscale("log")
    ax.set(xlabel="Field area (ha, log)", ylabel="Compactness (4πA/P²)",
           title="Small AND elongated fields are the ones that collapse")
    ax.legend(markerscale=6)
    savefig(fig, "p1_area_vs_compactness")
    return df


# ======================================================================= PART 2
def part2_seasons(seasons, S):
    """Season durations, gaps, overlaps, perennial behaviour, timing."""
    s = seasons.sort_values(["field_id", "season_start"]).copy()
    s["duration_d"] = (s["season_end"] - s["season_start"]).dt.days
    grp = s.groupby("field_id")
    s["prev_end"] = grp["season_end"].shift()
    s["prev_crop"] = grp["crop_1"].shift()
    s["gap_d"] = (s["season_start"] - s["prev_end"]).dt.days

    end_max, start_min = s["season_end"].max(), s["season_start"].min()
    tol = pd.Timedelta(days=C.CENSOR_TOL_D)
    s["right_censored"] = s["season_end"] >= end_max - tol
    s["left_censored"] = s["season_start"] <= start_min + tol
    complete = s[~s["right_censored"] & ~s["left_censored"]]

    S["p2_date_range"] = [str(start_min.date()), str(end_max.date())]
    S["p2_pct_right_censored"] = pct(s["right_censored"].mean())
    S["p2_pct_left_censored"] = pct(s["left_censored"].mean())
    S["p2_seasons_per_field_median"] = float(grp.size().median())
    S["p2_pct_negative_duration"] = pct((s["duration_d"] <= 0).mean())

    gaps = s["gap_d"].dropna()
    S["p2_pct_overlapping"] = pct((gaps < 0).mean())
    S["p2_pct_gap_lt_merge"] = pct(gaps.between(0, C.MERGE_GAP_D - 1).mean())
    S["p2_median_gap_d"] = float(gaps.median())

    # ---------------- durations per crop (complete seasons only)
    def q(p):
        return lambda x: x.quantile(p)
    dur = complete.groupby("crop_1")["duration_d"].agg(
        n="size", p10=q(0.10), median="median", p90=q(0.90), max="max",
        pct_gt_365=lambda x: 100 * (x > 365).mean(),
        pct_gt_500=lambda x: 100 * (x > 500).mean(),
        pct_lt_60=lambda x: 100 * (x < 60).mean(),
    ).round(1).sort_values("n", ascending=False)
    savetab(dur, "p2_duration_by_crop")

    # ---------------- perennial fragmentation: same crop restarting soon after it ended
    s["same_crop_restart"] = (s["crop_1"] == s["prev_crop"]) & s["gap_d"].between(0, C.FRAG_GAP_D)
    per = {}
    for crop in C.PERENNIAL_CROPS:
        d = s[s["crop_1"] == crop]
        dc = complete[complete["crop_1"] == crop]
        if len(d) == 0:
            continue
        per[crop] = {
            "n_seasons": int(len(d)),
            "median_duration_d": float(dc["duration_d"].median()) if len(dc) else None,
            "pct_gt_365d": pct((dc["duration_d"] > 365).mean()) if len(dc) else None,
            "pct_lt_240d": pct((dc["duration_d"] < 240).mean()) if len(dc) else None,
            "pct_same_crop_restart_within_60d": pct(d["same_crop_restart"].mean()),
        }
    S["p2_perennial"] = per
    savetab(pd.DataFrame(per).T, "p2_perennial_behaviour")

    # seasons per year, grouped by each field's dominant crop
    span_y = ((grp["season_end"].max() - grp["season_start"].min()).dt.days / 365.25).clip(lower=0.5)
    fstats = pd.DataFrame({
        "n_seasons": grp.size(),
        "span_years": span_y,
        "dominant_crop": grp["crop_1"].agg(lambda x: x.value_counts().idxmax()),
    })
    fstats["seasons_per_year"] = fstats["n_seasons"] / fstats["span_years"]
    spy = fstats.groupby("dominant_crop")["seasons_per_year"].describe()[["count", "25%", "50%", "75%"]].round(2)
    savetab(spy.sort_values("count", ascending=False), "p2_seasons_per_year_by_dominant_crop")

    # ---------------- figures
    big = dur[dur["n"] >= C.MIN_CLASS_N].sort_values("median").index.tolist()
    if big:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.boxplot([complete.loc[complete["crop_1"] == c, "duration_d"] for c in big],
                   tick_labels=big, whis=(5, 95), showfliers=False)
        for y, lab in [(120, "~4 months"), (365, "1 year")]:
            ax.axhline(y, ls="--", lw=1, color="grey")
            ax.text(0.6, y + 8, lab, color="grey", fontsize=8)
        ax.set(ylabel="Season duration (days)",
               title="Season duration by crop (complete seasons; whiskers = 5th–95th pct)")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        savefig(fig, "p2_duration_by_crop")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(gaps.clip(-100, 400), bins=100, color="#55A868")
    ax.axvline(0, color="crimson", ls="--", label="0 d (overlap to the left)")
    ax.axvline(C.MERGE_GAP_D, color="orange", ls="--", label=f"{C.MERGE_GAP_D} d merge rule")
    ax.set(xlabel="Gap between consecutive seasons of a field (days, clipped)", ylabel="Count",
           title=f"Inter-season gaps — {S['p2_pct_overlapping']}% overlap, "
                 f"{S['p2_pct_gap_lt_merge']}% below the 30 d merge rule")
    ax.legend()
    savefig(fig, "p2_gap_hist")

    top = s["crop_1"].value_counts()
    top = top[top >= C.MIN_CLASS_N].index
    heat = pd.crosstab(s.loc[s["crop_1"].isin(top), "crop_1"],
                       s.loc[s["crop_1"].isin(top), "season_start"].dt.month, normalize="index")
    heat = heat.reindex(columns=range(1, 13), fill_value=0)
    savetab((100 * heat).round(1), "p2_start_month_by_crop")
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(heat) + 1.5))
    im = ax.imshow(heat.values, aspect="auto", cmap="YlGn")
    ax.set_xticks(range(12), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_yticks(range(len(heat)), heat.index)
    ax.set(xlabel="Season start month", title="When each crop's season starts (row-normalised)")
    fig.colorbar(im, ax=ax, label="share of seasons")
    savefig(fig, "p2_start_month_heatmap")

    yr = s["season_start"].dt.year.value_counts().sort_index()
    savetab(yr.rename("n_seasons").to_frame(), "p2_seasons_per_start_year")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(yr.index.astype(str), yr.values, color="#8172B2")
    ax.set(xlabel="Season start year", ylabel="Seasons",
           title="Seasons per start year (2020 and 2026 are partial years)")
    savefig(fig, "p2_seasons_per_year")
    return s


# ======================================================================= PART 3
def part3_labels(seasons, S):
    """Confidence, top-1/top-2 margin, UNKNOWN_CROP, and label vocabulary vs the paper."""
    s = seasons.copy()
    s["margin"] = s["conf_1"] - s["conf_2"].fillna(0)
    s["is_unknown"] = s["crop_1"] == C.UNKNOWN

    S["p3_median_conf_1"] = round(float(s["conf_1"].median()), 3)
    S["p3_pct_conf_lt_low"] = pct((s["conf_1"] < C.LOW_CONF).mean())
    S["p3_pct_margin_lt_low"] = pct((s["margin"] < C.LOW_MARGIN).mean())
    S["p3_pct_unknown"] = pct(s["is_unknown"].mean())

    per_crop = s.groupby("crop_1").agg(
        n=("conf_1", "size"),
        median_conf_1=("conf_1", "median"),
        pct_conf_lt_05=("conf_1", lambda x: 100 * (x < C.LOW_CONF).mean()),
        median_margin=("margin", "median"),
        pct_margin_lt_01=("margin", lambda x: 100 * (x < C.LOW_MARGIN).mean()),
    ).round(3).sort_values("n", ascending=False)
    per_crop["pct_of_seasons"] = (100 * per_crop["n"] / per_crop["n"].sum()).round(2)
    savetab(per_crop, "p3_confidence_by_crop")

    low = s[s["margin"] < C.LOW_MARGIN]
    pairs = (low.groupby(["crop_1", "crop_2"]).size().sort_values(ascending=False)
             .head(15).rename("n").to_frame())
    savetab(pairs, "p3_low_margin_top_confusions")

    # UNKNOWN_CROP by shard, year and field size
    unk_shard = (100 * s.groupby("shard")["is_unknown"].mean()).round(2)
    unk_year = (100 * s.groupby(s["season_start"].dt.year)["is_unknown"].mean()).round(2)
    unk_size = (100 * s.groupby(pd.cut(s["area_ha"], C.SIZE_BINS, labels=C.SIZE_LABELS, right=False),
                                observed=False)["is_unknown"].mean()).round(2)
    savetab(unk_shard.rename("pct_unknown").to_frame(), "p3_unknown_by_shard")
    savetab(unk_year.rename("pct_unknown").to_frame(), "p3_unknown_by_year")
    savetab(unk_size.rename("pct_unknown").to_frame(), "p3_unknown_by_size_bin")
    S["p3_unknown_by_shard_range"] = [float(unk_shard.min()), float(unk_shard.max())]
    S["p3_unknown_by_size_bin"] = unk_size.to_dict()

    # Label vocabulary vs the paper
    label_cols = [c for c in ["crop_1", "crop_2", "crop_3", "new_crop"] if c in s]
    vocab = sorted(set(pd.concat([s[c] for c in label_cols]).dropna().astype(str)))
    vt = pd.DataFrame(index=pd.Index(vocab, name="label"))
    vt["n_as_crop_1"] = s["crop_1"].value_counts().reindex(vt.index).fillna(0).astype(int)
    if "new_crop" in s:
        vt["n_as_new_crop"] = s["new_crop"].value_counts().reindex(vt.index).fillna(0).astype(int)
    vt["in_paper"] = [("yes" if l in C.PAPER_CROPS else "no") if C.PAPER_CROPS else "FILL config.PAPER_CROPS"
                      for l in vt.index]
    vt["flagged_in_brief_as_not_in_paper"] = vt.index.isin(C.BRIEF_EXTRA_CROPS)
    savetab(vt.sort_values("n_as_crop_1", ascending=False), "p3_label_vocabulary_vs_paper")
    S["p3_n_distinct_labels"] = len(vocab)
    S["p3_labels"] = vocab

    if "new_crop" in s:
        S["p3_pct_rows_with_new_crop"] = pct(s["new_crop"].notna().mean())
        nc = pd.crosstab(s["crop_1"], s["new_crop"])
        savetab(nc, "p3_crop1_vs_new_crop")

    # ---------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(s["conf_1"], bins=50, color="#4C72B0")
    axes[0].axvline(C.LOW_CONF, color="crimson", ls="--")
    axes[0].set(xlabel="conf_1 (top-1 probability)", ylabel="Seasons",
                title=f"{S['p3_pct_conf_lt_low']}% of labels have conf_1 < {C.LOW_CONF}")
    axes[1].hist(s["margin"], bins=50, color="#DD8452")
    axes[1].axvline(C.LOW_MARGIN, color="crimson", ls="--")
    axes[1].set(xlabel="conf_1 − conf_2 (margin)", ylabel="Seasons",
                title=f"{S['p3_pct_margin_lt_low']}% have margin < {C.LOW_MARGIN}")
    savefig(fig, "p3_conf_and_margin")

    order = per_crop[per_crop["n"] >= C.MIN_CLASS_N].index[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(order) + 1.5))
    data = [s.loc[s["crop_1"] == c, "conf_1"] for c in order]
    try:                                   # matplotlib >= 3.10
        ax.boxplot(data, tick_labels=order, orientation="horizontal", showfliers=False)
    except TypeError:                      # older matplotlib
        ax.boxplot(data, tick_labels=order, vert=False, showfliers=False)
    ax.set(xlabel="conf_1", title="Label confidence by crop")
    savefig(fig, "p3_conf_by_crop")

    fig, ax = plt.subplots(figsize=(7, 6))
    hb = ax.hexbin(s["lon"], s["lat"], C=s["is_unknown"].astype(float), reduce_C_function=np.mean,
                   gridsize=60, mincnt=20, cmap="magma_r")
    fig.colorbar(hb, ax=ax, label="share of seasons labelled UNKNOWN_CROP")
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title="Where UNKNOWN_CROP is concentrated (west = irrigated Krishna valley)")
    ax.set_aspect("equal")
    savefig(fig, "p3_unknown_map")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(unk_shard.index, unk_shard.values, color="#C44E52")
    ax.set(xlabel="Shard", ylabel="% seasons UNKNOWN_CROP", title="UNKNOWN_CROP share by shard")
    savefig(fig, "p3_unknown_by_shard")
    return s


# ======================================================================= summary
def write_findings(S):
    p1, b10 = S, S.get("p1_pct_collapse_b10")
    lines = [
        "# Task 1 — Sangli data forensics: key numbers (auto-generated, edit before use)\n",
        "## Data integrity",
        f"- {S['integrity']['unique_field_ids']:,} unique fields, {S['integrity']['season_rows']:,} field-seasons "
        f"({S['integrity']['duplicate_season_rows']:,} duplicate rows, "
        f"{S['integrity']['fields_without_seasons']:,} fields with no season).",
        f"- Seasons span {S['p2_date_range'][0]} → {S['p2_date_range'][1]}.\n",
        "## 1. Smallholder geometry & buffer collapse",
        f"- Median field area {p1['p1_median_area_ha']} ha; {p1['p1_pct_lt_015ha']}% of fields < {C.SMALL_FIELD_HA} ha.",
        f"- Under AMED's 10 m inward buffer, {S['p1_pct_empty_b10']}% of fields become empty and {b10}% keep "
        f"< {C.MIN_PIXELS} pixel of interior ({S['p1_pct_collapse_b10_among_small']}% among fields < {C.SMALL_FIELD_HA} ha).",
        f"- A 5 m buffer reduces collapse to {S['p1_pct_collapse_b5']}%.",
        f"- Proposed fallback cascade coverage: {S['p1_fallback_tier_pct']}.\n",
        "## 2. Season & temporal anomalies",
        f"- {S['p2_pct_overlapping']}% of consecutive seasons overlap; {S['p2_pct_gap_lt_merge']}% are separated by "
        f"less than the 30 d merge gap (should be ~0 if AMED's merge rule were applied as written).",
        f"- {S['p2_pct_right_censored']}% of seasons end at the data cut-off (still running), "
        f"{S['p2_pct_left_censored']}% start at the data start — exclude these from duration stats.",
    ]
    for crop, d in S.get("p2_perennial", {}).items():
        lines.append(f"- {crop}: median {d['median_duration_d']} d, {d['pct_gt_365d']}% > 365 d, "
                     f"{d['pct_lt_240d']}% < 240 d, {d['pct_same_crop_restart_within_60d']}% restart as the "
                     f"same crop within {C.FRAG_GAP_D} d (fragmentation).")
    lines += [
        "",
        "## 3. Label & paper discrepancies",
        f"- Median conf_1 = {S['p3_median_conf_1']}; {S['p3_pct_conf_lt_low']}% of labels < {C.LOW_CONF}; "
        f"{S['p3_pct_margin_lt_low']}% have top-1/top-2 margin < {C.LOW_MARGIN}.",
        f"- UNKNOWN_CROP = {S['p3_pct_unknown']}% of seasons; ranges {S['p3_unknown_by_shard_range'][0]}–"
        f"{S['p3_unknown_by_shard_range'][1]}% across shards.",
        f"- {S['p3_n_distinct_labels']} distinct labels in the CSVs: {', '.join(S['p3_labels'])}.",
    ]
    if "p3_pct_rows_with_new_crop" in S:
        lines.append(f"- new_crop is filled on {S['p3_pct_rows_with_new_crop']}% of rows.")
    (C.OUT_DIR / "task1_findings.md").write_text("\n".join(lines) + "\n")


def main():
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading shards ...")
    fields, seasons = load_fields(), load_seasons()
    S = {"integrity": validate(fields, seasons)}

    print("Part 1: geometry & buffer collapse ...")
    part1_geometry(fields, S)
    print("Part 2: season anomalies ...")
    part2_seasons(seasons, S)
    print("Part 3: labels & paper discrepancies ...")
    part3_labels(seasons, S)

    (C.OUT_DIR / "task1_summary.json").write_text(json.dumps(S, indent=2, default=str))
    write_findings(S)
    print(f"Done. Figures -> {C.FIG_DIR}\nTables  -> {C.TAB_DIR}\nSummary -> {C.OUT_DIR / 'task1_findings.md'}")


if __name__ == "__main__":
    main()
