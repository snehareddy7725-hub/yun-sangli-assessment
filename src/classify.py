"""Task 3 — farm-level multi-crop classification (S1 + S2) and blind submission.

Pipeline
  1. Stage 1 on every field: our AMED season detection (season_detect.segment) on S2 NDVI.
  2. Labels: each detected season inherits Google's crop_1 if it overlaps a Google season
     with temporal IoU >= 0.3 (labels cleaned: ONION->ONIONS; conf_1 >= 0.5; 10 target crops).
     Training seasons are anchored on OUR detected start date, exactly as on the blind fields.
  3. Features = median composites in fixed time bins relative to t_start:
       in-season : 15-day bins from -30 to +60 d   (hard cutoff: no observation after day 60)
       full      : 30-day bins from -30 to +360 d, stopped at the detected season end
     S2: B2..B12, NDVI, EVI, NDWI, NDRE, LSWI.  S1: VV, VH, VH−VV (dB), RVI.
     + start day-of-year (sin/cos). No lat/lon/field_id/Plus Code/area/shard/buffer tier.
     Bins are filled only from observations inside the window: no interpolation or smoothing
     crosses the cutoff, and tree models need no scaling.
  4. Spatial CV: GroupKFold by shard -> fields never appear in train and validation.
  5. Ablation: {S2, S1+S2} x {in-season 60 d, full season}, metrics overall + Kharif + Rabi.
  6. Blind: Stage 1 + Stage 2 on the 297 blind fields -> outputs/blind_predictions.csv

Run:  python src/classify.py
"""
import json

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold

import config as C
from load_data import load_seasons
from season_detect import field_series, segment, tiou

S2_VARS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
           "NDVI", "EVI", "NDWI", "NDRE", "LSWI"]
S1_VARS = ["VV", "VH", "VH_VV", "RVI"]


# ======================================================================= data
def _read(sensor, tags):
    parts = []
    for tag in tags:
        p = C.DATA_DIR / f"task2_{sensor}_timeseries{'_' + tag if tag else ''}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p))
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    return d


def daily_s2(d):
    d = d[d["NDVI"].between(-1, 1)]
    bands = [b for b in S2_VARS[:10] if b in d]
    g = d.groupby(["field_id", "date"])[bands].median().reset_index()
    B2, B3, B4, B5, B8, B11 = (g[b] for b in ["B2", "B3", "B4", "B5", "B8", "B11"])
    g["NDVI"] = (B8 - B4) / (B8 + B4)
    g["EVI"] = (2.5 * (B8 - B4) / (B8 + 6 * B4 - 7.5 * B2 + 1)).clip(-1, 1)
    g["NDWI"] = (B3 - B8) / (B3 + B8)
    g["NDRE"] = (B8 - B5) / (B8 + B5)
    g["LSWI"] = (B8 - B11) / (B8 + B11)
    return g.replace([np.inf, -np.inf], np.nan)


def daily_s1(d):
    if d is None:
        return None
    g = d.groupby(["field_id", "date"])[["VV", "VH"]].median().reset_index()
    vv, vh = 10 ** (g["VV"] / 10), 10 ** (g["VH"] / 10)
    g["VH_VV"] = g["VH"] - g["VV"]
    g["RVI"] = 4 * vh / (vv + vh)
    return g


# ======================================================================= Stage 1 on any period
def detect_all(s2d, start, end):
    """Our AMED seasons per field over [start, end], unclipped."""
    rows = []
    for fid, d in s2d.groupby("field_id"):
        ts = field_series(d[["date", "NDVI"]], start=start, end=end)
        for a, b in segment(ts["smooth"]):
            rows.append({"field_id": fid, "t_start": a, "t_end": b})
    return pd.DataFrame(rows)


def season_type(t_start):
    m = t_start.month
    return "Kharif" if m in (6, 7, 8, 9) else "Rabi" if m in (10, 11, 12, 1) else "Summer"


def attach_labels(det, seasons):
    """Greedy one-to-one match (by tIoU) of our seasons to Google seasons, per field."""
    g = seasons[seasons["field_id"].isin(det["field_id"].unique())].copy()
    g["crop"] = g["crop_1"].replace(C.LABEL_FIX)
    out = []
    for fid, d in det.groupby("field_id"):
        gg = g[g["field_id"] == fid]
        pairs = sorted(((tiou(a, b, gs, ge), i, j) for i, (a, b) in enumerate(zip(d["t_start"], d["t_end"]))
                        for j, (gs, ge) in enumerate(zip(gg["season_start"], gg["season_end"]))), reverse=True)
        used_i, used_j, lab = set(), set(), {}
        for iou, i, j in pairs:
            if iou >= C.MATCH_IOU and i not in used_i and j not in used_j:
                lab[i] = (j, iou)
                used_i.add(i)
                used_j.add(j)
        for i, r in enumerate(d.itertuples(index=False)):
            row = r._asdict()
            if i in lab:
                j, iou = lab[i]
                row.update(crop=gg["crop"].iloc[j], conf_1=gg["conf_1"].iloc[j], match_iou=iou)
            out.append(row)
    return pd.DataFrame(out)


# ======================================================================= features (causal)
def composite(obs, cols, t0, lo_d, hi_d, bin_d, cutoff, prefix):
    """Median of each variable in bins [t0+lo, t0+hi), using ONLY observations <= cutoff."""
    feats = {}
    w = obs[(obs["date"] >= t0 + pd.Timedelta(days=lo_d)) & (obs["date"] <= cutoff)]
    rel = (w["date"] - t0).dt.days
    edges = list(range(lo_d, hi_d, bin_d))
    for e in edges:
        sel = w[(rel >= e) & (rel < e + bin_d)]
        for c in cols:
            feats[f"{prefix}{c}_d{e:+d}"] = sel[c].median() if len(sel) else np.nan
    feats[f"{prefix}n_obs"] = len(w)
    return feats


def season_features(s2f, s1f, t0, t_end, mode, sensors):
    if mode == "in60":
        cutoff = t0 + pd.Timedelta(days=C.INSEASON_D)
        lo, hi, bd = -C.PRE_D, C.INSEASON_D + 1, C.BIN_D_IN
    else:
        cutoff = min(t_end, t0 + pd.Timedelta(days=C.FULL_MAX_D))
        lo, hi, bd = -C.PRE_D, C.FULL_MAX_D, C.BIN_D_FULL
    doy = t0.day_of_year
    f = {"start_doy_sin": np.sin(2 * np.pi * doy / 365.25), "start_doy_cos": np.cos(2 * np.pi * doy / 365.25)}
    f.update(composite(s2f, S2_VARS, t0, lo, hi, bd, cutoff, "s2_"))
    if mode == "full":
        w = s2f[(s2f["date"] >= t0) & (s2f["date"] <= cutoff)]
        f["duration_d"] = (cutoff - t0).days
        f["ndvi_max"] = w["NDVI"].max() if len(w) else np.nan
        f["ndvi_peak_rel"] = ((w.loc[w["NDVI"].idxmax(), "date"] - t0).days / max(f["duration_d"], 1)
                              if len(w) else np.nan)
    if "s1" in sensors and s1f is not None:
        f.update(composite(s1f, S1_VARS, t0, lo, hi, bd, cutoff, "s1_"))
    return f


def build_matrix(samples, s2d, s1d, mode, sensors):
    s2g = dict(tuple(s2d.groupby("field_id")))
    s1g = dict(tuple(s1d.groupby("field_id"))) if s1d is not None else {}
    rows = [season_features(s2g.get(r.field_id, s2d.iloc[:0]), s1g.get(r.field_id), r.t_start, r.t_end,
                            mode, sensors) for r in samples.itertuples(index=False)]
    X = pd.DataFrame(rows, index=samples.index)
    bad = [c for c in X.columns if any(c == f or c.startswith(f + "_") for f in C.FORBIDDEN_FEATURES)]
    assert not bad, f"forbidden features present: {bad}"
    return X


def save_features(X, meta, name):
    """Cached feature table: identifiers/labels kept beside (not inside) the model features."""
    keep = [c for c in ["field_id", "shard", "t_start", "t_end", "season_type", "crop", "conf_1"] if c in meta]
    C.FEAT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([meta[keep].reset_index(drop=True), X.reset_index(drop=True)], axis=1).to_parquet(
        C.FEAT_DIR / f"{name}.parquet", index=False)


# ======================================================================= model + CV
def make_model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight="balanced",
                                          random_state=C.SEED)


def spatial_cv(X, y, groups):
    oof = pd.Series(index=X.index, dtype=object)
    oof_conf = pd.Series(index=X.index, dtype=float)
    n_splits = min(C.N_FOLDS, groups.nunique())
    for k, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        assert not set(groups.iloc[tr]) & set(groups.iloc[va]), "shard leak between train and validation"
        m = make_model().fit(X.iloc[tr], y.iloc[tr])
        proba = m.predict_proba(X.iloc[va])
        oof.iloc[va] = m.classes_[proba.argmax(1)]
        oof_conf.iloc[va] = proba.max(1)
    return oof, oof_conf


def score(y, p):
    return {"n": int(len(y)),
            "macro_F1": round(f1_score(y, p, average="macro", zero_division=0), 3),
            "weighted_F1": round(f1_score(y, p, average="weighted", zero_division=0), 3),
            "accuracy": round(float((y == p).mean()), 3)}


def plot_cm(y, p, labels, title, name):
    cm = confusion_matrix(y, p, labels=labels)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set(xlabel="Predicted", ylabel="Google label (validation)", title=title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row share (recall)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR_T3 / f"{name}.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(C.TAB_DIR_T3 / f"{name}.csv")


# ======================================================================= leakage audit
def audit_causality(samples, s2d, s1d, n=25):
    """In-season features must not change when everything after day 60 is replaced by noise."""
    rng = np.random.default_rng(C.SEED)
    sub = samples.sample(min(n, len(samples)), random_state=C.SEED)
    for r in sub.itertuples(index=False):
        a2 = s2d[s2d["field_id"] == r.field_id]
        a1 = s1d[s1d["field_id"] == r.field_id] if s1d is not None else None
        cut = r.t_start + pd.Timedelta(days=C.INSEASON_D)
        f_ref = season_features(a2, a1, r.t_start, r.t_end, "in60", ("s2", "s1"))
        b2 = a2.copy()
        late = b2["date"] > cut
        b2.loc[late, S2_VARS] = rng.random((late.sum(), len(S2_VARS)))
        b1 = None
        if a1 is not None:
            b1 = a1.copy()
            l1 = b1["date"] > cut
            b1.loc[l1, S1_VARS] = rng.random((l1.sum(), len(S1_VARS)))
        f_new = season_features(b2, b1, r.t_start, r.t_end, "in60", ("s2", "s1"))
        same = all((np.isnan(f_ref[k]) and np.isnan(f_new[k])) or f_ref[k] == f_new[k] for k in f_ref)
        assert same, f"causality violated for {r.field_id} {r.t_start.date()}"
    return len(sub)


# ======================================================================= blind (Stage 1 + 2)
def blind_seasons(s2d):
    w0, w1 = pd.Timestamp(C.BLIND_EVAL_START), pd.Timestamp(C.BLIND_EVAL_END)
    rows = []
    for fid, d in s2d.groupby("field_id"):
        ts = field_series(d[["date", "NDVI"]], start=C.BLIND_START, end=C.BLIND_EVAL_END)
        cands = [(a, b) for a, b in segment(ts["smooth"]) if b >= w0 and a <= w1]
        method = "amed_0.4"
        if not cands:   # tiny/low-amplitude fields: relative threshold (Task 2 finding)
            s = ts["smooth"][ts.index >= w0]
            amp = s.max() - s.min()
            if amp >= 0.1:
                cands = [(a, b) for a, b in segment(ts["smooth"], thresh=s.min() + 0.5 * amp)
                         if b >= w0 and a <= w1]
                method = "relative_50pct"
        if not cands:   # nothing green: centre a 120-day window on the NDVI peak
            s = ts["smooth"][ts.index >= w0]
            pk = s.idxmax()
            cands = [(max(pk - pd.Timedelta(days=60), w0), min(pk + pd.Timedelta(days=60), w1))]
            method = "peak_window"
        a, b = max(cands, key=lambda x: x[0])           # latest active season in the window
        rows.append({"field_id": fid, "t_start": a, "t_end": min(b, w1), "stage1_method": method})
    return pd.DataFrame(rows)


# ======================================================================= main
def main():
    for d in (C.FIG_DIR_T3, C.TAB_DIR_T3):
        d.mkdir(parents=True, exist_ok=True)
    seasons = load_seasons()
    sample = pd.DataFrame(gpd.read_file(C.DATA_DIR / "task2_sample_fields.geojson").drop(columns="geometry"))
    s2d = daily_s2(_read("s2", ["hist", ""]))
    s1d = daily_s1(_read("s1", ["hist", ""]))
    data_start, data_end = s2d["date"].min().normalize(), s2d["date"].max().normalize()
    print(f"Training series: {s2d['field_id'].nunique()} fields, {data_start.date()} → {data_end.date()}, "
          f"S1 {'yes' if s1d is not None else 'NO'}")

    # ---- Stage 1 + labels
    det = detect_all(s2d, data_start, data_end)
    lab = attach_labels(det, seasons).merge(sample[["field_id", "shard"]], on="field_id")
    lab["season_type"] = lab["t_start"].apply(season_type)
    n_det = len(lab)
    lab = lab[lab["crop"].isin(C.TARGET_CROPS) & (lab["conf_1"] >= C.LABEL_MIN_CONF)]
    edge_ok_in = lab["t_start"] - pd.Timedelta(days=C.PRE_D) >= data_start
    lab = lab[edge_ok_in].reset_index(drop=True)
    print(f"Detected seasons: {n_det:,} -> labelled, clean, target crops: {len(lab):,}")
    print(lab["crop"].value_counts().to_string())
    lab.to_csv(C.TAB_DIR_T3 / "training_seasons.csv", index=False)

    # ---- leakage audit
    n_aud = audit_causality(lab, s2d, s1d)
    audit = {"forbidden_features_checked": C.FORBIDDEN_FEATURES,
             "causal_check_seasons": n_aud, "causal_check": "passed",
             "split": f"GroupKFold by shard ({min(C.N_FOLDS, lab['shard'].nunique())} folds)",
             "fields_in_multiple_shards": int((lab.groupby("field_id")["shard"].nunique() > 1).sum())}
    assert audit["fields_in_multiple_shards"] == 0

    # ---- ablation
    results, per_class, best = [], [], {}
    for mode in ("in60", "full"):
        data = lab if mode == "in60" else lab[lab["t_end"] < data_end - pd.Timedelta(days=C.CENSOR_TOL_D)]
        for sensors in (("s2",), ("s2", "s1")):
            if "s1" in sensors and s1d is None:
                continue
            name = f"{mode}_{'+'.join(sensors)}"
            X = build_matrix(data, s2d, s1d, mode, sensors)
            y, groups = data["crop"], data["shard"]
            save_features(X, data, f"features_{name}")
            oof, conf = spatial_cv(X, y, groups)
            for st in ("all", "Kharif", "Rabi"):
                m = data["season_type"] == st if st != "all" else np.ones(len(data), bool)
                if m.sum():
                    results.append({"model": name, "mode": mode, "sensors": "+".join(sensors).upper(),
                                    "season": st, **score(y[m], oof[m])})
            labels = [c for c in C.TARGET_CROPS if c in set(y)]
            p, r, f, s = precision_recall_fscore_support(y, oof, labels=labels, zero_division=0)
            per_class += [{"model": name, "crop": c, "precision": round(pp, 3), "recall": round(rr, 3),
                           "F1": round(ff, 3), "support": int(ss)} for c, pp, rr, ff, ss in zip(labels, p, r, f, s)]
            plot_cm(y, oof, labels, f"{name}: spatial CV (by shard)", f"cm_{name}")
            (C.TAB_DIR_T3 / f"report_{name}.txt").write_text(
                classification_report(y, oof, labels=labels, zero_division=0))
            mf1 = f1_score(y, oof, average="macro", zero_division=0)
            if mf1 > best.get(mode, ("", -1))[1]:
                best[mode] = (sensors, mf1)
            print(f"{name:12s} macro-F1 {mf1:.3f}  ({len(y)} seasons)")

    res = pd.DataFrame(results)
    res.to_csv(C.TAB_DIR_T3 / "ablation_metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(C.TAB_DIR_T3 / "per_class_metrics.csv", index=False)
    print("\n", res.pivot_table(index=["mode", "sensors"], columns="season", values="macro_F1").to_string())

    # ---- blind submission
    b2 = _read("s2", ["blind"])
    if b2 is None:
        print("\nNo blind time series yet (data/task2_s2_timeseries_blind.parquet). Skipping submission.")
    else:
        b2d, b1d = daily_s2(b2), daily_s1(_read("s1", ["blind"]))
        bs = blind_seasons(b2d)
        out = bs[["field_id"]].copy()
        out["pred_season_start"] = bs["t_start"].dt.strftime("%Y-%m-%d")
        out["pred_season_end"] = bs["t_end"].dt.strftime("%Y-%m-%d")
        for mode, col in (("in60", "60d"), ("full", "full")):
            sensors = best[mode][0]
            data = lab if mode == "in60" else lab[lab["t_end"] < data_end - pd.Timedelta(days=C.CENSOR_TOL_D)]
            Xtr = build_matrix(data, s2d, s1d, mode, sensors)
            model = make_model().fit(Xtr, data["crop"])
            Xb = build_matrix(bs, b2d, b1d, mode, sensors).reindex(columns=Xtr.columns)
            save_features(Xb, bs, f"features_blind_{mode}_{'+'.join(sensors)}")
            proba = model.predict_proba(Xb)
            out[f"pred_crop_{col}"] = model.classes_[proba.argmax(1)]
            out[f"conf_{col}"] = proba.max(1).round(3)
        sub = pd.read_csv(C.DATA_DIR / "sample_submission.csv")
        blind_ids = gpd.read_file(C.DATA_DIR / "blind_test_fields.geojson")["field_id"]
        out = pd.DataFrame({"field_id": blind_ids}).merge(out, on="field_id", how="left")
        missing = out["pred_crop_full"].isna().sum()
        if missing:
            print(f"WARNING: {missing} blind fields had no satellite data -> UNKNOWN_CROP")
            out = out.fillna({"pred_crop_60d": "UNKNOWN_CROP", "pred_crop_full": "UNKNOWN_CROP",
                              "conf_60d": 0.0, "conf_full": 0.0,
                              "pred_season_start": C.BLIND_EVAL_START, "pred_season_end": C.BLIND_EVAL_END})
        out = out[sub.columns]
        out.to_csv(C.OUT_DIR / "blind_predictions.csv", index=False)
        bs.to_csv(C.TAB_DIR_T3 / "blind_stage1.csv", index=False)
        audit["blind_stage1_methods"] = bs["stage1_method"].value_counts().to_dict()
        audit["blind_models"] = {m: "+".join(v[0]).upper() for m, v in best.items()}
        print(f"\nBlind predictions: {len(out)} fields -> {C.OUT_DIR / 'blind_predictions.csv'}")
        print("Stage 1 method:", audit["blind_stage1_methods"])
        print("Predicted crops (full):", out["pred_crop_full"].value_counts().to_dict())

    (C.TAB_DIR_T3 / "leakage_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(f"\nLeakage audit passed -> {C.TAB_DIR_T3 / 'leakage_audit.json'}")


if __name__ == "__main__":
    main()
