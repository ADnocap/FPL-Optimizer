#!/usr/bin/env python3
"""Should a goalkeeper or defender ever be captained on a small lead? (11 Dec 2026)

Evidence behind ``fpl_optimizer.live.captain`` (the captain guard), written after
gameweek 14 of 2026-27, when a defender was captained ahead of Haaland and scored 1.

Two steps (the predictions are cached)::

    python scripts/experiment_captain_guard.py predict \
        --features runs/retrain_2026-10-23/features_v3.parquet \
        --out runs/captain_guard_holdout_preds.parquet
    python scripts/experiment_captain_guard.py report \
        --preds runs/captain_guard_holdout_preds.parquet --live

``predict`` trains the production recipe on the two evaluation folds of
``train_predictor.py`` (train <= 2024-25 -> 2025-26, train <= 2023-24 -> 2024-25)
and keeps every holdout row's prediction (about 3 minutes). Any feature cache of
the current pipeline version will do: only complete seasons are read.

``report`` prints, out of sample:

1. calibration by position at the top end (mean predicted v mean actual);
2. every same-gameweek (defender, attacker) pair in which the defender is rated
   higher, by the size of the lead: does he outscore the attacker?
3. the guard on random XIs (1 GK, 4 DEF, 4 MID, 2 FWD drawn from the best-rated
   players at each position): mean captain score at each margin;
4. with ``--live``: the model of record on the live gameweeks after its training
   data, by position (the season's feature rows are rebuilt from ``data/``).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

GROUP = {"GK": "GK", "DEF": "DEF", "MID": "ATT", "FWD": "ATT"}
XI_SHAPE = {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}
XI_DEPTH = {"GK": 12, "DEF": 30, "MID": 35, "FWD": 18}  # players per position an XI is drawn from
MARGINS = [0.0, 0.5, 1.0, 1.5, 2.0, float("inf")]
PAIR_FLOOR = 4.5  # both players of a pair are rated at least this (captain range)


def cmd_predict(args: argparse.Namespace) -> None:
    import train_predictor as tp
    from fpl_optimizer.prediction.minutes import OOF_KEY, expanding_minutes_oof

    t0 = time.time()
    df = pd.read_parquet(args.features)
    df = df[df["season"].isin(tp.COMPLETE_SEASONS)]
    gmax = df.groupby(["season", "GW"])["target"].transform("max")
    df = df[(gmax > 0) & df["position"].notna()].reset_index(drop=True)
    recipe = tp.resolve_recipe(None)
    df, _ = tp.apply_exclusions(df, recipe)
    if "fpl_xp" in df.columns:
        raise SystemExit("the feature cache carries the leaky same-GW fpl_xp: rebuild it")
    minutes_oof = pd.concat([df[OOF_KEY], expanding_minutes_oof(df, recipe["mm_rounds"])], axis=1)
    keep = ["season", "GW", "element", "position", "value", "target", "min_total"]
    parts = []
    for train_seasons, holdout in ((tp.EVAL_TRAIN_SEASONS, tp.EVAL_HOLDOUT),
                                   (tp.FOLD2_TRAIN_SEASONS, tp.FOLD2_HOLDOUT)):
        train_df, val_df = tp._split_val(df, train_seasons)
        hold = df[df["season"] == holdout]
        model = tp.fit_model(recipe, train_df, val_df, minutes_oof)
        res = hold[keep].copy()
        res["pred"] = model.predict(hold)
        parts.append(res)
        mae = float(np.nanmean(np.abs(res["pred"] - res["target"])))
        print(f"{holdout}: {len(res)} rows, MAE {mae:.4f} ({time.time() - t0:.0f}s)", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.attrs = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out)
    print(f"saved {len(out)} rows -> {args.out}")


def _gw_groups(p: pd.DataFrame):
    return p.groupby(["season", "GW"] if "season" in p.columns else ["GW"])


def top_end_calibration(p: pd.DataFrame, floors=(4.5, 5.5)) -> None:
    for floor in floors:
        t = p[p["pred"] >= floor]
        g = t.groupby("position").agg(n=("target", "size"), predicted=("pred", "mean"),
                                      actual=("target", "mean"), sd=("target", "std"))
        g["se"] = g["sd"] / np.sqrt(g["n"])
        print(f"   rated {floor} or more:")
        print("   " + g.drop(columns="sd").round(2).to_string().replace("\n", "\n   "))


def pair_table(p: pd.DataFrame) -> None:
    """(defender, attacker) pairs of one gameweek, defender rated higher, both >= PAIR_FLOOR."""
    for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (0.0, 1.5), (1.5, np.inf)):
        rows = []
        for _, g in _gw_groups(p[p["pred"] >= PAIR_FLOOR]):
            d = g[g["grp"] == "DEF"][["pred", "target"]].to_numpy()
            a = g[g["grp"] == "ATT"][["pred", "target"]].to_numpy()
            if not len(d) or not len(a):
                continue
            lead = d[:, None, 0] - a[None, :, 0]
            actual = d[:, None, 1] - a[None, :, 1]
            sel = (lead > lo) & (lead <= hi)
            if sel.any():
                rows.append((lead[sel].mean(), actual[sel].mean(), sel.sum()))
        if not rows:
            continue
        r = np.array(rows)
        hi_txt = "more" if np.isinf(hi) else f"{hi:.1f}"
        print(f"   lead {lo:.1f} to {hi_txt:<4}: {int(r[:, 2].sum()):>5} pairs in {len(r):>2} GWs | "
              f"predicted gap {r[:, 0].mean():+.2f} | actual gap {r[:, 1].mean():+.2f} "
              f"(se across GWs {r[:, 1].std() / np.sqrt(len(r)):.2f})")


def guard_simulation(p: pd.DataFrame, n_xi: int, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    score = {m: [] for m in MARGINS}
    moved = {m: [] for m in MARGINS}
    for _, g in _gw_groups(p):
        pools = {pos: g[g["position"] == pos].nlargest(XI_DEPTH[pos], "pred")[["pred", "target"]].to_numpy()
                 for pos in XI_SHAPE}
        if any(len(v) < XI_SHAPE[k] for k, v in pools.items()):
            continue
        pts = {m: 0.0 for m in MARGINS}
        chg = {m: 0 for m in MARGINS}
        for _ in range(n_xi):
            xi = {pos: pools[pos][rng.choice(len(pools[pos]), XI_SHAPE[pos], replace=False)]
                  for pos in XI_SHAPE}
            att = np.vstack([xi["MID"], xi["FWD"]])
            oth = np.vstack([xi["GK"], xi["DEF"]])
            a, o = att[att[:, 0].argmax()], oth[oth[:, 0].argmax()]
            for m in MARGINS:
                # margin 0 = the plain argmax; otherwise a GK/DEF needs a lead of m
                keeps = o[0] > a[0] if m == 0 else o[0] - a[0] >= m
                pts[m] += o[1] if keeps else a[1]
                chg[m] += (o[0] > a[0]) and not keeps
        for m in MARGINS:
            score[m].append(pts[m] / n_xi)
            moved[m].append(chg[m] / n_xi)
    base = np.array(score[0.0])
    print(f"   {len(base)} gameweeks, {n_xi} random XIs each; captain score = his actual points, not doubled")
    for m in MARGINS:
        v = np.array(score[m])
        d = v - base
        name = ("plain argmax (no guard)" if m == 0 else
                "attackers only" if np.isinf(m) else f"guard, margin {m:.1f}")
        print(f"   {name:<24} {v.mean():.3f} | v no guard {d.mean():+.3f} (se {d.std() / np.sqrt(len(d)):.3f}) "
              f"| armband moved in {100 * np.mean(moved[m]):.1f}% of XIs")


def live_frame(data_dir: Path, model_dir: Path) -> pd.DataFrame:
    """The model of record on every played 2026-27 gameweek after its training data."""
    import json

    from fpl_optimizer.prediction.feature_pipeline import FeaturePipeline
    from fpl_optimizer.prediction.id_resolver import IDResolver
    from fpl_optimizer.prediction.minutes import load_predictor
    from fpl_optimizer.utils.constants import CURRENT_SEASON

    df = FeaturePipeline(data_dir, IDResolver(data_dir), [CURRENT_SEASON]).build()
    df = df[df["position"].notna()].copy()
    df["pred"] = load_predictor(model_dir).predict(df)
    gmax = df.groupby("GW")["target"].transform("max")
    trained = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8")).get(
        "current_season_gws") or [0]
    df = df[(gmax > 0) & (df["GW"] > max(trained))]
    return df[["GW", "element", "position", "value", "target", "min_total", "pred"]].copy()


def cmd_report(args: argparse.Namespace) -> None:
    p = pd.read_parquet(args.preds)
    p = p[p["target"].notna()].copy()
    p["grp"] = p["position"].map(GROUP)
    print(f"HOLDOUTS {sorted(p['season'].unique())}: {len(p)} rows, {_gw_groups(p).ngroups} gameweeks, out of sample")
    print("\n1. top-end calibration by position")
    top_end_calibration(p)
    print(f"\n2. defender rated above a midfielder or forward (same gameweek, both {PAIR_FLOOR}+)")
    pair_table(p)
    print("\n3. the guard on random XIs")
    guard_simulation(p, args.n_xi)
    for season in sorted(p["season"].unique()):
        print(f"   -- {season}")
        guard_simulation(p[p["season"] == season], args.n_xi)
    if args.live:
        logging.disable(logging.WARNING)
        live = live_frame(args.data_dir, args.model_dir)
        live["grp"] = live["position"].map(GROUP)
        gws = sorted(int(g) for g in live["GW"].unique())
        print(f"\n4. LIVE, model of record, gameweeks {gws[0]}-{gws[-1]} (after its training data): {len(live)} rows")
        top_end_calibration(live)
        guard_simulation(live, args.n_xi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--features", type=Path, required=True)
    pr.add_argument("--out", type=Path, required=True)
    pr.set_defaults(func=cmd_predict)
    rp = sub.add_parser("report")
    rp.add_argument("--preds", type=Path, required=True)
    rp.add_argument("--n-xi", type=int, default=3000)
    rp.add_argument("--live", action="store_true")
    rp.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    rp.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models" / "prod_2026-27")
    rp.set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
