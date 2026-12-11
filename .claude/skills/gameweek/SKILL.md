---
name: gameweek
description: Run the weekly FPL pre-deadline routine — refresh live data, predict the upcoming GW, optimize transfers/lineup/captain for the user's real team, and present the recommendation. Use before each GW deadline or when the user asks "what should I do this gameweek".
---

# Weekly gameweek routine (live 2026-27 season)

## Who decides (his word, 1 Dec 2026)

"yes the chip choice is yours, the goal for this project is for me to have almost no input".
So Claude decides and he is told, not asked. Chips: explicit, and for good (Free Hit 1, the
second set). Transfers and captain: Claude's reading of the goal he stated, not his words; he
can overrule in a word. Never hand him options to choose from: decide, give the plan and the
two or three numbers behind it, say plainly when a call is close. His one input is the fresh
token, and pasting it means "submit the plan as presented" (the protocol since GW12). Nothing
is ever submitted without a token he pasted for this gameweek. Every decision is written down
with its numbers (the SEASON_GUIDE.md chip table, the live-season log) so the reasons can be
read afterwards.

## Steps

1. **Check the deadline first.** `GET https://fantasy.premierleague.com/api/bootstrap-static/`
   → events → the `is_next` event's `deadline_time`. Tell the user how long is left.
   Run the evening before (post-press-conference flags) AND again 1-2 h before the
   deadline; snapshots taken far from the deadline carry stale ownership/flags.
   `--skip-refresh` only if the element summaries were refreshed after the last GW's
   results (the driver refuses stale summaries).

2. **Run the driver** (`FPL_TEAM_ID` = entry 8737706 is in `.env`):
   ```
   python scripts/gameweek.py --team-id 8737706 --horizon 3 --chip-plan "<decided chips>"
   python scripts/gameweek.py --team-id 8737706 --skip-refresh          # single-GW cross-check
   ```
   The 3-GW planner is the primary recommendation: it beat the single-GW
   optimizer in every leak-free season replay (2023-24..2025-26, +60 to +149).
   `--chip-plan` = chips from SEASON_GUIDE.md that are decided and fall within
   the next 3 GWs (e.g. `"tc:7"` from GW5-7). The chip schedule is Claude's to set and to
   change since 1 Dec 2026 (Who decides): write every change into SEASON_GUIDE.md with the
   numbers, in the same turn.
   - Chip decision points: `python scripts/chip_eval.py --team-id 8737706` (the
     calibrated columns are the ones to trust; replays can't credit clearing
     injured players, so weigh the squad's actual problems).
   - Sanity check: `--ep` runs the single-GW optimizer on FPL's own EP.

3. **Read the output before presenting**:
   - **DATA HEALTH block**: any line there means the model is seeing a feature
     empty/constant that it had in training (the silent failure that wrecked
     GW1-5 2026-27). Fix the data first (usually a failed odds/props/understat
     refresh or a missing snapshot) or present the plan with that caveat.
   - **Hits**: the single-GW optimizer takes a hit when it promises > 4 points
     (`--hit-margin`, default 0 — a margin of 2 lost in all three model-v5 season
     replays); the planner uses 4 + 4. Still mention every hit explicitly and
     compare with `--max-transfers <FTs>`.
   - **Captaincy view**: model xPts vs FPL EP vs bookmaker P(goal). The call was the
     user's until 1 Dec 2026 and is Claude's since (Who decides). Use all three
     columns: in GW1-5 the human/market captain beat the (then leaky) model's every
     time, so a model captain that both FPL EP and the bookmakers rank lower needs a
     stated reason, and `--captain X --vice Y` takes the market pick instead. Never
     captain a flagged player.
   - **Captain guard (in the driver since 11 Dec 2026, `live/captain.py`)**: a goalkeeper
     or defender keeps the armband, or the vice armband, only when the model has him 1.5
     or more above the XI's best midfielder or forward; otherwise it goes to that attacker
     and the output says so on a `Captain guard:` line. Built after GW14, when Silva (BOU
     DEF) was captained ahead of Haaland and scored 1. On the two holdout seasons a
     defender rated above an attacker by less than 1.5 did not outscore him (671 pairs:
     0.0 actual on +0.3 predicted) and the guard cost nothing on random XIs (+0.04 a
     gameweek, se 0.03); `scripts/experiment_captain_guard.py` has the numbers.
     `--captain-margin 0` turns it off, `--captain X` overrides it.
   - **Flags**: availability enters once, through the pool's calibrated
     multiplier (75% flag → 0.40x, 50% → 0.25x, 25% → 0.10x; in 2026-27 a 75%
     flag meant ~25% chance of playing). Point out flagged starters and whether
     the bench can cover them (0-minute bench players = no auto-sub).
   - DGW/BGW: fixture counts in `data/raw/2026-27/fixtures.csv`.

4. **Present**: transfers (out→in with prices), XI + formation, captain/vice,
   bench order, expected points, hit cost if any, the data-health status, and the
   decision-log path. Apply once he has pasted a fresh token (that is his go: Who
   decides), after a re-run on that hour's flags, with the SAME flags as the
   recommended run: `python scripts/gameweek.py --team-id 8737706 --horizon 3
   --chip-plan "<chips>" --apply --yes` (the planned chip for this GW is played; with
   the single-GW run pass `--chip <name>` in a chip week). It plans on the
   authenticated my-team state and refuses if transfers were already made on the
   site or a different chip is active there. Auth is `FPL_REFRESH_TOKEN` in `.env` (single-use rotating
   token — see the live-season memory for re-extraction; close the site tab after).
   **Add `--skip-refresh` to the apply run when the recommendation run refreshed the
   summaries in the same session**: without it the apply re-downloads all ~670 element
   summaries (~11 min at 1 req/s), which nearly missed the GW6 deadline on 2026-10-10.
   The plan is unchanged (same snapshot, same model); the driver still refuses stale
   summaries. **Expect the token to be dead** whenever he has opened the site since the
   last apply (the browser's copy rotates it): run the auth check early, not at T-20 min,
   and have him re-extract before the recommendation is presented.
   When recommending players by name, ALWAYS disambiguate with club + position
   (two Palmers exist: Cole Palmer CHE MID vs Alex Palmer IPS GK).

5. **After the run**: the decision log is at
   `data/live/2026-27/decisions/gw{N}_*.json` (predictions, plan, overrides, data
   health). Keep it — post-mortems depend on it.

## Failure modes

- Model predictions empty → season files not rebuilt; run without `--skip-build`.
- `element-summary refresh incomplete` → network hiccup; re-run (old files kept).
- `--skip-refresh but the element summaries predate GW n` → run without it.
- A run stopped mid-download (killed, PC short of memory) → just re-run within the hour: staged files
  younger than an hour that parse are reused and only the missing players are fetched
  (`refresh_element_summaries(resume=True)`; the refresh is stamped with the oldest reused file).
- On the second PC (16 GB; OneDrive, Chrome, VS Code open) Claude Code stops a BACKGROUND run when
  memory is low and the session is idle: twice at about 9 minutes into the download (30 Nov and
  1 Dec 2026, the second time with 3.4 GB free). Run every step as an attended foreground command
  (each is well under 10 minutes now that the download resumes), never as a background job.
- `PermissionError ... 2026-27.staging` at the start → OneDrive holding the folder of a stopped run;
  fixed 1 Dec 2026 (an empty locked directory is tolerated).
- Understat/odds refresh WARNING → the data-health block will show the gap;
  odds come from football-data.co.uk (upcoming fixtures appear ~2 days before
  the weekend), props from The Odds API (paid plan; office Zscaler blocks it).
- After the GW completes, scores are final 09:00 UK the NEXT day (2026-27
  lockdown rule) — don't rebuild training data before that.

## From a cloud session (first done for GW14, 5 Dec 2026)

`data/`, `models/` and `.env` are gitignored and exist only on his PCs, so a cloud container
starts with none of them. Everything except the token can be rebuilt in about 30 minutes:

1. **Network**: the personal cloud environment `fpl-optimizer` allows `fantasy.premierleague.com`,
   `account.premierleague.com` (the login behind `--apply`) and `data.fotmob.com`; the Default
   environment refuses all three. GitHub raw (the vaastav history) is reachable in both. The Odds
   API is not allowed and there is no `ODDS_API_KEY`: no props, no bookmaker column.
2. **Install**: `pip install -e ".[dev]" pyarrow tqdm`. Not the `[data]` extra (pip backtracks for
   minutes on it). pulp is pinned below 4 since that day: PuLP 4 breaks every MILP.
3. **History** (2.5 min): `fpl_optimizer.data.downloader.download_season(s)` for 2016-17..2025-26,
   then `FotMobCollector().collect_all(seasons=AVAILABLE_SEASONS[:-1])`.
4. **Live season** (11 min): `python scripts/gameweek.py --team-id 8737706 --ep` takes the snapshot,
   downloads the summaries and builds the season files; it needs no model and prints the EP plan.
5. **Model: fetch the model of record, do not train one** (since 11 Dec 2026):
   `python scripts/model_release.py fetch` downloads the published model (public GitHub
   release named in `MODEL_OF_RECORD.json`, SHA-256 checked) into `models/prod_2026-27`; the
   driver's `Model:` line must end "= the published model of record". Only if the fetch is
   impossible: a stand-in (12.5 min on 4 cores, all phases), the `/retrain` command with a scratch
   `--features-cache`, and then the stand-in rule below applies. On 5 Dec 2026 it gave 0.7418 / 0.7319 per-GW Spearman on the 2025-26 /
   2024-25 holdouts (model of record: 0.742 / 0.732), 0.727 LIVE on GW1-13, 121 features. It is a
   stand-in, not the model of record: the container has no props history, and 2026-27 `xP` only
   for the GW whose snapshot it took itself (the PCs hold the snapshots of GW1-13).
   **The holdout gate does not prove a stand-in is safe at the deadline (found 11 Dec 2026).**
   The GW14 stand-in matched the model of record on both holdouts and still rated that week's
   defenders about a point higher than the model of record did (0.96 on average over the 39
   defenders either model had at 3.0 or more; its six best players were all defenders, Haaland
   seventh). Its buy (Van Hecke > Silva) and its captain (Silva 6.78 v Haaland 5.48; the model
   of record, run on the same week from a PC: Silva 4.84, Haaland 5.28) both came from that,
   and Silva scored 1. The line used to defend the pick ("over 51 gameweeks the model's top
   pick and its best attacker scored the same") was a whole-pool figure in which the top pick
   is an attacker 74 times in 76, so it said nothing about a defender against Haaland. So, on
   a stand-in: no chip, the free transfer is rolled unless a starter is flagged or out, and
   the captain is a midfielder or forward (the captain guard now does that part in code).
   The fix, in place since 11 Dec 2026 (his yes that evening): the model of record is published
   after every retrain and fetched here (step 5), so no stand-in is needed. What a cloud run still
   lacks is the bookmaker column: the Odds API key is a secret and its host is not on the cloud
   environment's allow-list (both are his to add in the environment's settings).
6. The usual runs with `--skip-refresh`, then the token as below (he pastes it in the chat; it is
   written to the container's `.env`; extracting it needs a desktop browser).
7. **Before the container is reclaimed**: `git add -f` the GW's files in
   `data/live/2026-27/snapshots/` and `data/live/2026-27/decisions/` and push. The snapshot's
   `ep_this` (the previous GW's xP) cannot be fetched after the deadline; a PC that took no
   snapshot of its own for that GW needs these files copied into its `data/`.
8. **What he enters by hand cannot be checked before the deadline.** The public API hides a GW's
   transfers and picks until that GW's deadline: on 5 Dec 2026 `entry/{id}/transfers/` listed
   nothing for GW14 at 08:53 UTC although he had confirmed the transfer at 06:24 UTC, and he was
   wrongly told (with a push notification) that it was missing. Without a token, do not report on
   the state of his team; verify afterwards with `entry/{id}/event/{gw}/picks/`.

## Weekly cadence (already in the user's Google Calendar, green events)

Deadlines vary: Fri 19:30, Sat 11:00-15:30, some midweek — always read
`deadline_time` from the API, never assume.
