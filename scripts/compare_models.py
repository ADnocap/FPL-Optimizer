#!/usr/bin/env python3
"""A retrained candidate against the model of record, before any promotion.

The promotion gate in the retrain skill (holdout Spearman, the LIVE check) tests
the *recipe*: both come from models that never see the current season, so they
are the same for any candidate. This script looks at the model that would
actually be promoted, on the upcoming gameweek's players::

    python scripts/compare_models.py --new models/retrain_<date> \
        --features runs/retrain_<date>/features_v3.parquet

It prints the mean rating by position among players either model rates 3.0+
(a candidate that lifts one position by half a point is changing who gets
bought and captained, with no out-of-sample evidence behind it), the rank
agreement, both top-15 lists and the biggest moves.

It exits 1 when one position moves by 0.25 or more: the stand-in model a cloud
session trained for GW14 rated defenders 0.96 above the model of record that
way, and the defender it captained scored 1. A smaller shift still needs the
walk-forward (scripts/experiment_retrain_cadence.py): on 11 Dec 2026 a candidate
trained through GW14 lifted defenders +0.11 and forwards +0.21, the walk-forward
showed no gain from training on the season's gameweeks, and it was not promoted.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

SHIFT_WARN = 0.25  # mean rating shift of one position that calls for a second look


def position_shift(cur: pd.DataFrame, floor: float = 3.0) -> pd.DataFrame:
    """Mean old/new rating and their difference by position, players rated *floor*+ by either."""
    rel = cur[(cur["old"] >= floor) | (cur["new"] >= floor)]
    out = rel.assign(diff=rel["new"] - rel["old"]).groupby("position").agg(
        n=("diff", "size"), old=("old", "mean"), new=("new", "mean"), diff=("diff", "mean"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", type=Path, default=REPO_ROOT / "models" / "prod_2026-27")
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True,
                        help="feature cache that holds the upcoming gameweek's rows")
    parser.add_argument("--season", default="2026-27")
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    pd.set_option("display.width", 220)
    from fpl_optimizer.prediction.minutes import load_predictor

    df = pd.read_parquet(args.features, filters=[("season", "==", args.season)])
    df = df[df["position"].notna()]
    gw = int(df["GW"].max())
    cur = df[df["GW"] == gw].copy()
    cur["old"] = load_predictor(args.old).predict(cur)
    cur["new"] = load_predictor(args.new).predict(cur)
    cur["diff"] = cur["new"] - cur["old"]
    cur["name"] = cur["element"].astype(str)
    snap = REPO_ROOT / "data" / "live" / args.season / "snapshots" / f"gw{gw}_bootstrap.json"
    if snap.exists():
        boot = json.loads(snap.read_text(encoding="utf-8"))
        teams = {t["id"]: t["short_name"] for t in boot["teams"]}
        names = {e["id"]: f"{e['web_name']} ({teams[e['team']]})" for e in boot["elements"]}
        cur["name"] = cur["element"].map(lambda e: names.get(e, str(e)))

    shift = position_shift(cur)
    print(f"GW{gw}: {len(cur)} players; rated 3.0+ by either model: {int(shift['n'].sum())}")
    print(shift.round(2).to_string())
    rel = cur[(cur["old"] >= 3) | (cur["new"] >= 3)]
    print(f"rank correlation old v new: 3.0+ {rel['old'].corr(rel['new'], method='spearman'):.3f}, "
          f"all players {cur['old'].corr(cur['new'], method='spearman'):.3f}")
    cols = ["name", "position", "old", "new", "diff"]
    print("\nnew model's top 15:")
    print(cur.nlargest(15, "new")[cols].round(2).to_string(index=False))
    print("\nold model's top 15:")
    print(cur.nlargest(15, "old")[cols].round(2).to_string(index=False))
    print("\nbiggest moves (3.0+):")
    print(rel.reindex(rel["diff"].abs().sort_values(ascending=False).index).head(14)[cols]
          .round(2).to_string(index=False))
    moved = shift[shift["diff"].abs() >= SHIFT_WARN]
    if len(moved):
        print(f"\n!!! position shift of {SHIFT_WARN}+ in {list(moved.index)}: do not promote on the "
              "holdout gate alone; run scripts/experiment_retrain_cadence.py for the current season.")
        sys.exit(1)
    print(f"\nNo position moved by {SHIFT_WARN}+.")


if __name__ == "__main__":
    main()
