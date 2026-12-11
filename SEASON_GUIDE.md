# 2026-27 Season Operations Guide

The repo runs live this season. This is the operational handbook.

## Weekly loop (before every deadline — calendar events are already set)

```bash
# The weekly run: 3-GW planner, only this GW's moves are executed
python scripts/gameweek.py --team-id <YOUR_ENTRY_ID> --horizon 3 --chip-plan "tc:16"
# Cross-check: single-GW optimizer
python scripts/gameweek.py --team-id <YOUR_ENTRY_ID> --skip-refresh
# Apply (plans on the authenticated my-team state; commits in one go):
python scripts/gameweek.py --team-id <YOUR_ENTRY_ID> --horizon 3 --chip-plan "tc:16" --skip-refresh --apply --yes
```

`--chip-plan` lists only chips already decided that fall inside the next three
GWs (the planner plays around them: TC ×3, BB bench counts, WC/FH free moves, FH
revert). In a chip week the applied run plays the planned chip; with the
single-GW run pass `--chip <name>` instead.

Every run prints, in order:
1. **DATA HEALTH** — features the model will see empty/constant vs its training
   reference. Any line = fix the data first (or read the plan with that caveat).
   Expected before props are quoted (Odds API player props appear ~2 days before a
   weekend): the six `props_*` lines.
2. Team state (bank, FTs), the multi-GW plan, transfers, XI, bench.
3. **Captaincy view** — model xPts vs FPL's EP vs bookmaker P(goal). The call is yours.
4. The decision-log path (`data/live/2026-27/decisions/`).

Timing: run it the evening before the deadline (post-press-conference flags),
again 1-2 h before. **Read the deadline from the API every time** (`events[].deadline_time`):
TV picks move deadlines after the calendar was built. Found 6 Nov 2026: GW10 had moved
from Sat 7 Nov 14:30 to Fri 6 Nov 18:30 London, and GW11-14, 16-20 had all moved too
(GW11 11:00 not 14:30; GW12 Fri 27 Nov; GW13 Tue 1 Dec; GW18 Tue 29 Dec; GW19 Fri 1 Jan;
GW20 Tue 5 Jan). The calendar events for GW10-12 were corrected that day and GW13-23 on
27 Nov 2026 (GW21 and GW23 had moved to 11:00 in between); GW24-38 matched the API on 27 Nov. `--skip-refresh` is refused until the summaries postdate the
last GW's final scores (09:00 UK the day after its last match).

Flags: availability enters once, as a calibrated multiplier (75% flag → 0.40×,
50% → 0.25×, 25% → 0.10×; a 75% flag meant ~25% chance of playing in GW1-5).

### Why the planner is the default

Season replays (evaluation model trained only on earlier seasons, every
GW through the rules engine, `scripts/backtest_horizon.py`), net points:

| | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| `--horizon 3` (hit margin 4) | **2,293** | **2,467** | **2,129** |
| single-GW, max 1 transfer | 2,208 | 2,342 | 2,048 |
| single-GW (4-pt hit rule) | 2,144 | 2,333 | 2,069 |

- The planner won every season (+60 to +149 vs single-GW). A 6-GW horizon did
  not help; neither did a hit margin in the single-GW run.
- Chip schedules in replays (TC7/BB12/FH18; a GW11 Wildcard) moved season totals
  by -145 to +84 and average ~0: within single-replay noise, and replays have no
  injury flags, so they cannot credit a Wildcard's real job (clearing unavailable
  starters). Chip timing stays the plan below, checked with
  `python scripts/chip_eval.py --team-id <ID>` at each decision point
  (its calibrated columns: 2025-26 realised/predicted ratios, split by season half).
- `--wc-move-cost C` makes each Wildcard-week move clear C planned points (off by
  default — no evidence either way yet); worth considering when building WC1.

## One-time setup remaining (you)

1. **Your FPL team ID**: after GW1, from the Points page URL
   (`/entry/<ID>/event/1`). Put it in `.env` as `FPL_TEAM_ID=<id>` for reference.
2. **API write access** (so you never open the app): log in at
   fantasy.premierleague.com, DevTools Console:
   ```js
   copy(JSON.parse(localStorage.getItem(Object.keys(localStorage).find(k=>k.startsWith('oidc.user:')))).refresh_token)
   ```
   Paste into `.env` as `FPL_REFRESH_TOKEN=...`. Token rotation is handled
   automatically (`src/fpl_optimizer/live/auth.py`). If refresh ever 400/401s,
   re-extract from a fresh browser login.
   *Caveat: PL competition T&Cs void "script-generated entries" (prize
   eligibility, not bans — no documented ban for automating your own account).
   Keep volumes tiny; the site UI always shows what was submitted.*
3. **(Optional) Player props**: The Odds API key in `.env` (`ODDS_API_KEY`) with a
   prop-capable plan (~40 credits/GW). Props are a small input; if they are missing
   the model degrades gracefully and the data-health block says so. The office
   Zscaler network blocks the API — run from home. h2h match odds are NOT needed.

## Data & retraining

- **Model of record**: `models/prod_2026-27` — minutes-blend v5 (121 features),
  trained by `scripts/train_predictor.py` on 2016-17..2025-26 + 2026-27 GW1-5.
  Per-GW Spearman 0.742 / 0.732 on the 2025-26 / 2024-25 holdouts, 0.711 live GW1-5.
  Rollback: `models/prod_2026-27.prev`. Pre-v5 models (trained on the leaky
  same-GW xP) are in `models/archive/` and refused by the live leak guard.
  **Published** since 11 Dec 2026 as the GitHub release `model-2026-09-25`
  (`MODEL_OF_RECORD.json` names it, with its SHA-256): `python scripts/model_release.py
  fetch` installs it in a cloud session or a fresh clone; `publish` runs after every
  promotion. The driver prints a `Model:` line and says so when the model on disk is
  not the published one.
- **Retrain: not on a schedule** (the GW10 / GW19 / GW30 plan is retired; measured
  11 Dec 2026 with `scripts/experiment_retrain_cadence.py`, log in
  `runs/retrain_cadence/`). Walk-forward: a model that never sees the season's
  gameweeks against models retrained every 10 or every 5 gameweeks, each scored only
  on the gameweeks after its cut.

  | Season | Per-GW Spearman, every 5 v never | Top-10 actual points | What it did to top defenders |
  |---|---|---|---|
  | 2024-25 (GW6-38) | +0.0002 (se 0.0003) | +0.19 (se 0.13) | nothing (5.25 v 5.38, scored 4.79) |
  | 2025-26 (GW6-38) | +0.0032 (se 0.0006) | +0.27 (se 0.18) | lifted them from 4.02 to 5.18 on rows that scored 4.71: the season DEFCON points arrived, the one case where retraining was right |
  | 2026-27 (GW6-14) | -0.0011 (se 0.0006) | -0.10 (se 0.23) | lifted them from 4.72 to 5.19 on rows that scored 4.05 |

  Every 10 gameweeks gives the same picture (+0.0001, +0.0029). So retraining more
  often buys no ranking, and this season it over-rates the defenders the optimiser then
  buys. A candidate trained through GW14 was built on 11 Dec and **not promoted**.
  Retrain (a) before GW1, when a complete season joins the training set; (b) when the
  scoring rules or the feature pipeline change; (c) otherwise only when the walk-forward
  on the current season shows a gain. The procedure and the three checks a candidate
  must pass are in `.claude/skills/retrain/SKILL.md`. Nothing beyond the FPL API is needed.
- **Open question from the same test:** goalkeepers the model rates 4.5+ score about 0.8
  less than rated in every season and every cut (5.02 v 4.05, 5.16 v 4.28, 4.62 v 3.00),
  and this season's top defenders about 0.7 less even without retraining. The pooled
  calibration curve stretches the top end for every position alike; a per-position
  curve is the next thing to test. Until then the captain guard covers the armband.
- **Lockdown rule**: GW scores are final 09:00 UK the morning after the GW's
  last match — never rebuild training data before that.

## 2026/27 rules (verified against bootstrap + official articles)

- Scoring **unchanged** from 2025/26, incl. DEFCON (+2: DEF ≥10 CBIT; MID/FWD
  ≥12 CBIRT; GK never; capped at 2/match).
- **BPS internals changed** (bonus only): tackled −1 removed, CBI 1-per-3,
  GK saves 2 + inside-box +1 + big-chance +1, pen save 8→7. Bonus-sensitive
  historical patterns from ≤2025/26 are slightly off — retraining absorbs most.
- Chips 4×2: **WC/FH not playable GW1** (start GW2); BB/TC from GW1; one chip
  per GW; first set **expires at GW19 deadline (Fri 1 Jan 2027, 18:30 UTC —
  re-read from the API 2026-09-18)**; FH in GW19 blocks FH in GW20.
- FTs: bank to 5; on a WC/FH week the banked count carries **unchanged**;
  hits −4; max 20 transfers/GW (no cap on WC/FH). Sell = purchase +
  floor(appreciation/2). No AFCON FT top-up this season.
- Prices: locked until GW1 deadline, then ±£0.1m/day at 00:00 UK; NEW official
  Price Change Predictor page (updates every 15 min) — useful before buying.

## Chip plan (approved 2026-09-18, after GW5; re-cut 2026-10-23 after the missed GW7; GW9 missed too, so WC1 was PLAYED in GW10 on 6 Nov 2026, with TC1 GW11 and BB1 GW12 accepted the same day; GW11 was MISSED, so TC1 was still unused; BB1 was PLAYED in GW12 on 27 Nov 2026; TC1 was PLAYED in GW13 on 1 Dec 2026; Free Hit 1 was PLAYED in GW15 on 11 Dec 2026, so the first set is used up)

Facts behind it: **no blank or double GW anywhere in GW1-19** (0 unscheduled
fixtures on 2026-09-18), so first-half chips are single-GW plays worth roughly
TC +8, BB +10-15, WC +15-25 — the second set is where the season is decided.
Haaland's soft home fixtures: GW7 IPS, GW9 BHA, GW11 FUL, GW13 LEE, GW16 HUL.
Decision points are in Google Calendar (green events, like the deadlines).

**Who decides, since 1 Dec 2026: Claude.** His words that afternoon: "yes the chip choice is yours, the goal for this project is for me to have almost no input".
Each chip decision goes into the table below with its numbers and its reasons, for and
against; he supplies the login token and can overrule in a word.

| Chip | Plan | Decision point |
|------|------|----------------|
| Triple Captain 1 | **PLAYED GW13 (Tue 1 Dec 2026, deadline 18:30 London) on Haaland, home v Leeds.** Applied 17:19 UTC with `--chip-plan "tc:13" --skip-refresh --apply --yes` after two re-runs that afternoon (16:06 and 17:19 UTC) gave the same plan and no new flag, and verified on my-team (3xc active, Haaland C, Hall V, 1 transfer made: Calafiori > Hall, bank 1.2m); planned 59.4 with the chip, 52.9 without. Decided by Claude: he delegated the call that night ("I leave the chip choice to you after some research and all this"). Why now and not GW16 v Hull: chip_eval 1 Dec has TC at 6.89 raw / **6.40 cal** in GW13 against 7.76 raw / 4.19 cal in GW16 and 3.8-4.5 cal in every other week; the raw gap to the Hull game is under a point because City are not dominant (winless in five league games, 4/6 at home to Leeds); and holding it needs the Sat 19 Dec 11:00 deadline to be met with Haaland fit, where GW7 and GW11, the two weeks the chip was planned for, were both MISSED (waiting only pays above about a 70% chance of a clean GW16). Against: Leeds have the joint-best defence (9 conceded in 12) and the bookmakers give Haaland 44% to score, his highest in any logged run this season (42% at Villa and at Forest) but no banker. Haaland: unflagged, no yellow cards, first on penalties, 10 goals in 12, in every predicted XI of 30 Nov | Done (GW13). The second Triple Captain is a spring double-gameweek play |
| Wildcard 1 | **PLAYED GW10 (Fri 6 Nov, 18:30 London)**, his choice from three options at 14:00. GW9 (the 23 Oct re-cut) was MISSED: no run, no transfers. chip_eval 6 Nov ranked GW10 > GW11 > GW12 (raw +20.1 / +15.9 / +11.6; cal +4.4 / +3.5 / +2.5). 11 moves, kept Haaland (C), Rice, Calafiori, Van Hecke; in Pickford, Kinsky, Gabriel (V), Virgil, De Cuyper, Groß, Tavernier, Rayan, Ndiaye, Kostoulas, McBurnie; bank 0.0m; planned 57.4 vs 52.4 without the chip. Applied 14:02 UTC with `--skip-refresh --apply --yes`, verified on my-team | done |
| Bench Boost 1 | **PLAYED GW12 (Fri 27 Nov, 18:30 London)**, as accepted on 6 Nov and confirmed at the prep: all four bench players had played 90 minutes in GW11 and none of the 15 was flagged. chip_eval 27 Nov: +9.71 raw / +6.99 cal at GW12 (bench xP 13.3) against 6.4-7.4 raw / 1.9-2.2 cal in GW13-19. With the 3 FTs: Gabriel > Justin (LEE DEF), Ndiaye > Rogers (CHE MID), Kostoulas > Calvert-Lewin (LEE FWD); Haaland (C, market pick, 24% anytime at Arsenal; the model had Rogers 4.9 v 4.2), Rogers (V); bank 0.6m; planned 65.2 vs 51.9 without the chip. Applied 15:30 UTC with `--chip-plan "bb:12" --captain Haaland --vice Rogers --skip-refresh --apply --yes`, verified on my-team (bboost active) | done |
| Free Hit 1 | **PLAYED in GW15 (deadline Sat 12 Dec 2026, 13:30 London): decided by Claude on Fri 11 Dec, submitted that evening at 21:53 UTC when he pasted the token ("ok just do the team now"), read back from my-team with the chip active.** chip_eval 11 Dec: Free Hit against the no-chip plan is +8.27 raw / **7.22 cal** in GW15 and 3.60 / 2.83 / 2.12 cal in GW16-18 (GW19 is barred: it blocks FH2 in GW20). Why this week: the squad is at its worst (Rayan, Tavernier and Silva away at Arsenal; Calvert-Lewin and Justin away at Liverpool; Rogers away at Man City; Virgil 50%, knee) and back to normal in GW16 (Haaland v Hull, Bournemouth v Coventry, Leeds v Fulham, all at home), which is the case a Free Hit exists for. The planner's XI is 46.9 without the chip (Rayan > Gomez with the free transfer) and 54.8 with it. Against: the gain is ten upgrades of about a point each read off the model, where an optimiser over-promises (the calibrated column already takes 13% off), and two of the buys are short of minutes (Mbeumo 21, 45, 45 and 75 in his last four; Thiago one start since three games out). Holding for the GW18 fallback would trade 7.2 for 2.1 on today's numbers and needs a Tuesday 18:00 deadline to be met; GW7, GW9 and GW11, each with a chip planned, were all missed. Free Hit squad: Raya, Kinsky; Gabriel, De Cuyper, Hall, Robertson (TOT), O'Shea (IPS); Groß, Barnes, Mbeumo, Szoboszlai, Gomez (BHA MID); Haaland (C), Thiago, Mateta; Barnes vice (the captain guard moved it off Gabriel). As submitted: 3-4-3, Mateta in the XI and Gomez first substitute (3.77 against 3.76 after Mateta's goal odds moved that evening; the 20:33 run had them the other way round), bench Kinsky, Gomez, Robertson, O'Shea, 54.8 planned. The squad reverts for GW16 with 1 free transfer and 1.1m in the bank. Logs: runs/chip_eval_gw15_2026-12-11.log, runs/gw15_fh_rec_2026-12-11.log, runs/gw15_fh_apply_2026-12-11.log | Done 11 Dec |
| Second set (GW20-38) | Hold all four for the spring BGW/DGW map, revealed by the FA Cup R5 draw (~mid-Feb): WC2 the GW before the big DGW, BB on it, TC on a Haaland DGW, FH on the big BGW | mid-Feb 2027 |

Rules that shaped it: one chip per GW (so TC GW7 and BB cannot share a week);
WC/FH keep the banked FT count unchanged (rolling into a WC week is free);
first-half chips die at the GW19 deadline.

## Meta notes for 2026/27

- **Salah has left Liverpool.** Haaland (£15.5m, ~70% owned) is the one
  near-mandatory premium; skipping him is a large rank-risk. Our model agrees:
  he's its highest-rated player (8.66 xPts GW1).
- Template GW1: Haaland + Bruno Fernandes + João Pedro; promoted teams
  (Coventry, Hull, Ipswich): attacking picks only (Leif Davis £4.0m the
  standout), never trust their clean sheets.
- Early season: no hits GW1-4, bank FTs, act after press conferences.

## Known gaps (next build targets)

1. **Chip scheduler**: chip weeks were a human decision until 1 Dec 2026 and are
   Claude's since (see the chip plan); `chip_eval.py` prices them, the planner plays
   around a given schedule. The schedule itself is still chosen by reading the numbers,
   not by an optimiser.
2. **Haulers**: every model under-predicts 5+ point returns (~3 predicted vs ~7.8
   actual); captaincy relies on the captaincy view, not the point estimate alone.
3. **Bonus/BPS module** and **price-change planning**: not modelled.
4. **Unattended weekly run** (his goal, 1 Dec 2026: "almost no input"): two inputs are
   left, the login token and someone starting the session. The stored token has only ever
   died after the FPL site was opened in a browser (the browser's copy rotates it), so if
   the team is read from the tracker on the portfolio site instead, the token should keep
   rotating by itself and a scheduled run could plan and submit alone. Not built, and not
   known: whether a refresh token also expires by age. It needs his yes first, because it
   means submitting with nobody watching.
