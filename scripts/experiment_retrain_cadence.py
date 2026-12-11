#!/usr/bin/env python3
"""Is retraining during the season worth it, and how often? (11 Dec 2026)

Walk-forward on a season S with the production recipe: a model trained on the
seasons before S only (what a model that is never retrained would be), against
models that also train on S's gameweeks 1..k, each scored on the gameweeks
after its own k. Run once per season (about 8 minutes each)::

    python scripts/experiment_retrain_cadence.py predict --season 2025-26 \
        --features runs/retrain_2026-12-11/features_v3.parquet
    python scripts/experiment_retrain_cadence.py predict --season 2024-25 --features ...
    python scripts/experiment_retrain_cadence.py predict --season 2026-27 --cuts 5 9 --features ...
    python scripts/experiment_retrain_cadence.py report

``report`` assembles three policies from the saved predictions (never retrain;
retrain every 10 gameweeks; every 5: each gameweek is predicted by the latest
model its policy allows) and prints per-gameweek Spearman, MAE and the mean
actual points of the ten best-rated players, with the paired difference to
"never" and its standard error across gameweeks. It also prints, for every
model, the top-end calibration by position on the gameweeks it did not train on
(does training on the current season push one position up?).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

OUT_DIR = REPO_ROOT / "runs" / "retrain_cadence"
POLICIES = {"never": [], "every 10 GWs": [10, 20, 30], "every 5 GWs": [5, 10, 15, 20, 25, 30]}


def cmd_predict(args: argparse.Namespace) -> None:
    import train_predictor as tp
    from fpl_optimizer.prediction.minutes import OOF_KEY, expanding_minutes_oof

    t0 = time.time()
    season = args.season
    all_seasons = tp.ALL_SEASONS
    before = all_seasons[:all_seasons.index(season)]
    df = pd.read_parquet(args.features)
    df = df[df["season"].isin(before + [season])]
    gmax = df.groupby(["season", "GW"])["target"].transform("max")
    df = df[(gmax > 0) & df["position"].notna()].reset_index(drop=True)
    recipe = tp.resolve_recipe(None)
    df, _ = tp.apply_exclusions(df, recipe)
    if "fpl_xp" in df.columns:
        raise SystemExit("the feature cache carries the leaky same-GW fpl_xp: rebuild it")
    minutes_oof = pd.concat([df[OOF_KEY], expanding_minutes_oof(df, recipe["mm_rounds"])], axis=1)
    base_train, val_df = tp._split_val(df, before)
    target = df[df["season"] == season]
    last_gw = int(target["GW"].max())
    keep = ["season", "GW", "element", "position", "value", "target"]
    parts = []
    for k in [0] + sorted(args.cuts):
        if k >= last_gw:
            continue
        train_df = base_train if k == 0 else pd.concat([base_train, target[target["GW"] <= k]])
        model = tp.fit_model(recipe, train_df, val_df, minutes_oof)
        test = target[target["GW"] > k]
        res = test[keep].copy()
        res["cut"] = k
        res["pred"] = model.predict(test)
        parts.append(res)
        print(f"{season} cut {k}: trained on {len(train_df)} rows, scored GW{k + 1}-{last_gw} "
              f"({time.time() - t0:.0f}s)", flush=True)
        del model
    out = pd.concat(parts, ignore_index=True)
    out.attrs = {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"preds_{season}.parquet"
    out.to_parquet(path)
    print(f"saved {len(out)} rows -> {path}")


def _per_gw(g: pd.DataFrame) -> dict:
    y, p = g["target"].to_numpy(float), g["pred"].to_numpy(float)
    order = np.argsort(-p)
    return {"spearman": float(pd.Series(p).corr(pd.Series(y), method="spearman")),
            "mae": float(np.mean(np.abs(p - y))),
            "top10": float(np.mean(y[order[:10]])),
            "top10_pred": float(np.mean(p[order[:10]]))}


def _policy_frame(p: pd.DataFrame, cuts: list[int]) -> pd.DataFrame:
    """Each gameweek predicted by the latest model whose cut is in *cuts* and before it."""
    have = sorted(set(p["cut"].unique()) & set([0] + cuts))
    chosen = p["GW"].map(lambda gw: max(c for c in have if c < gw))
    return p[p["cut"] == chosen]


def _top_end(p: pd.DataFrame, floor: float = 4.5) -> str:
    t = p[p["pred"] >= floor]
    g = t.groupby("position").agg(n=("target", "size"), pred=("pred", "mean"), actual=("target", "mean"))
    return "  ".join(f"{pos} {r.pred:.2f}>{r.actual:.2f} (n={int(r.n)})" for pos, r in g.iterrows())


def _paired_top_end(p: pd.DataFrame, k: int, floor: float = 4.5) -> str:
    """The never-retrained model and the one retrained at *k*, on the same player-gameweeks."""
    key = ["GW", "element"]
    a = p[(p["cut"] == 0) & (p["GW"] > k)][key + ["position", "target", "pred"]]
    b = p[p["cut"] == k][key + ["pred"]].rename(columns={"pred": "pred_k"})
    m = a.merge(b, on=key)
    m = m[(m["pred"] >= floor) | (m["pred_k"] >= floor)]
    g = m.groupby("position").agg(n=("target", "size"), never=("pred", "mean"),
                                  retrained=("pred_k", "mean"), actual=("target", "mean"))
    return "  ".join(f"{pos} {r.never:.2f}>{r.retrained:.2f}>{r.actual:.2f} (n={int(r.n)})"
                     for pos, r in g.iterrows())


def cmd_report(args: argparse.Namespace) -> None:
    files = sorted(OUT_DIR.glob("preds_*.parquet"))
    if not files:
        raise SystemExit(f"no predictions in {OUT_DIR}: run predict first")
    for f in files:
        p = pd.read_parquet(f)
        p = p[p["target"].notna()]
        season = p["season"].iloc[0]
        cuts = sorted(int(c) for c in p["cut"].unique())
        first = min(c for c in cuts if c > 0) + 1 if len(cuts) > 1 else 1
        print(f"\n=== {season}: models with cuts {cuts}; policies scored on GW{first}-{int(p['GW'].max())} ===")
        scope = p[p["GW"] >= first]
        base = None
        for name, pol_cuts in POLICIES.items():
            usable = [c for c in pol_cuts if c in cuts]
            if name != "never" and not usable:
                continue
            fr = _policy_frame(scope, usable)
            m = pd.DataFrame([{"GW": gw, **_per_gw(g)} for gw, g in fr.groupby("GW")]).set_index("GW")
            line = (f"  {name:<13} (cuts {usable or '-'}): Spearman {m['spearman'].mean():.4f}  "
                    f"MAE {m['mae'].mean():.4f}  top-10 {m['top10'].mean():.3f}")
            if base is None:
                base = m
            else:
                d = m - base
                n = len(d)
                line += (f"  | v never: Spearman {d['spearman'].mean():+.4f} (se {d['spearman'].std() / np.sqrt(n):.4f}, "
                         f"better in {(d['spearman'] > 0).sum()}/{n} GWs)  MAE {d['mae'].mean():+.4f} "
                         f"(se {d['mae'].std() / np.sqrt(n):.4f})  top-10 {d['top10'].mean():+.3f} "
                         f"(se {d['top10'].std() / np.sqrt(n):.3f})")
            print(line)
        print("  each retrained model against the never-retrained one, on the gameweeks after its cut:")
        for k in [c for c in cuts if c > 0]:
            a = p[(p["cut"] == k)]
            b = p[(p["cut"] == 0) & (p["GW"] > k)]
            ma = pd.DataFrame([{"GW": gw, **_per_gw(g)} for gw, g in a.groupby("GW")]).set_index("GW")
            mb = pd.DataFrame([{"GW": gw, **_per_gw(g)} for gw, g in b.groupby("GW")]).set_index("GW")
            d = ma - mb
            print(f"    cut {k:>2} on GW{k + 1}+ ({len(d)} GWs): Spearman {d['spearman'].mean():+.4f} "
                  f"(se {d['spearman'].std() / np.sqrt(len(d)):.4f})  MAE {d['mae'].mean():+.4f}  "
                  f"first 5 GWs after the cut: {d['spearman'].head(5).mean():+.4f}")
        print("  same rows, rated 4.5+ by either model (never-retrained > retrained > actual):")
        for k in [c for c in cuts if c > 0]:
            print(f"    cut {k:>2} on GW{k + 1}+: {_paired_top_end(p, k)}")
        print("  top-end calibration (rated 4.5+: predicted>actual) on unseen gameweeks:")
        for k in cuts:
            a = p[p["cut"] == k]
            if args.calib_from:
                a = a[a["GW"] >= args.calib_from]
            print(f"    cut {k:>2}: {_top_end(a)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--season", required=True)
    pr.add_argument("--features", type=Path, required=True)
    pr.add_argument("--cuts", type=int, nargs="+", default=[5, 10, 15, 20, 25, 30])
    pr.set_defaults(func=cmd_predict)
    rp = sub.add_parser("report")
    rp.add_argument("--calib-from", type=int, default=None,
                    help="restrict the calibration lines to gameweeks from this one on")
    rp.set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
