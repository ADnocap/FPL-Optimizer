---
name: retrain
description: Retrain the FPL point-prediction model of record with the latest data, evaluate it honestly, and promote it for live use. Use mid-season (e.g. after ~GW8, at the January window, or when prediction quality degrades) or when the user asks to retrain/improve the model.
---

# Retrain the point predictor

## Steps

1. **Refresh current-season data** (needs all completed GWs on disk, final
   scores: 09:00 UK the day after the GW's last match):
   ```
   python scripts/gameweek.py --fresh-squad   # cheap way to rebuild 2026-27 files
   ```
   Understat per-match is NOT needed: those features are excluded from the
   model (never servable live, and worthless once the same-day leak was fixed).

2. **Retrain into a candidate directory** (eval + live check + production fit; about
   6 minutes once the cache is built). Never straight into `models/prod_2026-27`:
   that promotes on the spot, before the checks of step 3.
   ```
   python scripts/train_predictor.py --out models/retrain_<date> \
       --features-cache runs/retrain_<date>/features_v3.parquet --rebuild-cache --second-fold
   ```
   - On a PC the `data/` folder sits in OneDrive: make sure it is on disk first
     (`attrib -U +P data\* /S /D`, then wait for the sync). On 11 Dec 2026 four seasons
     failed with `Errno 22` on files that were online-only; the loader now refuses to
     write or load a cache with a season missing (`IncompleteFeatureBuild`).
   - The recipe is `RECIPE` in the script (override with `--recipe '<json>'`):
     minutes-blend predictor, huber + min_child_samples 50, calibration on
     the val split, EXCLUDED_FEATURES (unservable + h2h odds + reconstructed
     team strengths) left out, and the current season's
     completed GWs added to TRAIN automatically (`include_current_season`;
     early stopping stays on the last 8 GWs of 2025-26 — never extend
     PROD_SEASONS with the in-progress season).
   - `--rebuild-cache` is required whenever GWs were played since the cache
     was built or the feature pipeline changed (a version mismatch is refused).
   - EVAL holds out 2025-26 (and 2024-25 with `--second-fold`); compare per-GW
     Spearman, top-10 and captain against the previous training_report.json
     before promoting. The "without xP" split is the honest view of GWs where
     fpl_xp_lag is missing (2025-26 after GW5).

3. **Check the candidate, then promote by hand.** Three checks, all of them:
   ```
   # a) the promotion gate below, from the candidate's training_report.json
   # b) what the candidate changes on the upcoming gameweek, by position
   python scripts/compare_models.py --new models/retrain_<date> \
       --features runs/retrain_<date>/features_v3.parquet
   # c) the walk-forward on the current season: do models that train on its
   #    gameweeks beat one that does not, on the gameweeks that follow?
   python scripts/experiment_retrain_cadence.py predict --season 2026-27 \
       --cuts 5 9 --features runs/retrain_<date>/features_v3.parquet
   python scripts/experiment_retrain_cadence.py report
   ```
   Promote only when (a) passes, (b) shows no position lifted, and (c) shows the
   retrained models at least level with the never-retrained one. To promote, move
   `models/prod_2026-27` to `models/prod_2026-27.prev` and the candidate to
   `models/prod_2026-27` (any model dir loads through
   `fpl_optimizer.prediction.minutes.load_predictor`, which dispatches on metadata
   `kind`). A candidate that is not promoted is deleted; its logs stay in `runs/`.

4. **Publish, every time a model is promoted** (his word 11 Dec 2026: "you can
   publish a new model ... as soon as we retrain uptoyou"):
   ```
   python scripts/model_release.py publish      # GitHub release model-<date> + MODEL_OF_RECORD.json
   git add MODEL_OF_RECORD.json && git commit && git push
   ```
   A cloud session or a fresh clone then runs `python scripts/model_release.py fetch`
   and predicts with the model of record, never with a stand-in trained on the spot.
   `gameweek.py` prints a `Model:` line under the data health and says so when the
   model on disk is not the published one.

**When to retrain** (his word 11 Dec 2026: "you can also retrain as often as you want
... if retraining more is better"): Claude's call, no need to ask. It was measured that
evening and retraining more often is NOT better: the numbers and the rule in force are in
SEASON_GUIDE.md ("Data & retraining"). In short: before GW1, when the scoring rules or the
feature pipeline change, and otherwise only when check (c) shows a gain.

## Quality bars (history — only compare like-for-like)

- Models trained on vaastav's same-GW `fpl_xp` (every model before 2026-09-25,
  now in `models/archive/`): leak-inflated — never compare against them. Served
  as they run live they scored per-GW Spearman ~0.67-0.69 on holdouts.
- **Model of record v5 (2026-09-25, `models/prod_2026-27`)**, full params,
  121 features (minutes blend + huber + calibration; understat/FBref-only/legacy,
  h2h odds and reconstructed strengths excluded; 2026-27 GW1-5 in TRAIN):
  per-GW Spearman **0.742** (holdout 2025-26), **0.732** (2024-25, `--second-fold`),
  **0.711** live 2026-27 GW1-5 (model trained on complete seasons only);
  MAE 0.949 / 0.988; hauler MAE ~4.9 (the known weakness).
- Rollback `models/prod_2026-27.prev`: same recipe with the 3 strength features
  (124 features), 0.742 / 0.732 / 0.708.

**Promotion gate** (the new training_report.json vs the current model's):
per-GW Spearman on 2025-26 and 2024-25 within -0.003 of the current model or
better, AND the LIVE check (current-season completed GWs) not worse by more than
0.01 (few GWs = noisy). A retrain that only adds new 2026-27 rows should move
these by less than ±0.005. Anything outside that: investigate before promoting
(look at the data-health block of a dry `gameweek.py` run with the new model).

**What this gate cannot see (found 11 Dec 2026).** Both holdout folds and the LIVE
check are fitted without the current season, so they come out the same for every
candidate (0.7417 / 0.7320 that day against 0.7417 / 0.7321): they test the recipe,
not the model that gets promoted. The only out-of-sample test of "train on this
season's gameweeks" is check (c). On 11 Dec 2026 it said: per-GW Spearman -0.0011
(se 0.0006) and MAE +0.0025 for the model trained through GW5 against one that saw no
2026-27 gameweek, on GW6-14; and the retrained model rated its top defenders 5.19
against 4.72 on the same 55 rows, which scored 4.05. The candidate trained through
GW14 lifted defenders and forwards again (+0.11, +0.21 among players rated 3.0+) and
was not promoted.

## Rules that bite

- `fpl_xp` (vaastav's same-GW xP) is a LEAK; only `fpl_xp_lag` is a feature.
- Per-group rolling only (shift+groupby per element) — never global rolling.
- Minutes labels (`min_total`, `min_max`, `mcls`) are the row's own GW
  outcome: they are in `_NON_FEATURE_COLS` and must stay there.
- 2025-26+ includes DEFCON scoring — keep 2025-26 and the current season in
  the training set (uniform weights; upweighting the new era lost in tests).
