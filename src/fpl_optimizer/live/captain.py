"""Captain guard for the live season.

The optimizers give the armband to the highest predicted player of the XI. When
that player is a goalkeeper or a defender, the lead over the best midfielder or
forward is usually a fraction of a point, and the evidence says such a lead is
not worth acting on:

- Two out-of-sample holdout seasons (2024-25, 2025-26; 76 gameweeks). Over
  every same-gameweek pair in which a defender was rated above a midfielder or
  forward (both 4.5 or more), the defender did not outscore him when the lead
  was under 1.5 (actual gap 0.0, se 0.6, on a predicted gap of +0.3; 671 pairs
  in 38 gameweeks), and did when it was 1.5 or more (+1.7, se 0.7, on +2.8).
- Same holdouts, 3,000 random XIs per gameweek drawn from the best-rated
  players at each position: moving the armband to the best attacker unless the
  goalkeeper or defender leads by 1.5 scored +0.04 points per gameweek against
  the plain argmax (se 0.03; positive in both seasons and at every margin from
  0.5 to 2.0). Never captaining a defender at all kept less than half of that.
- Live 2026-27, gameweeks 6 to 14, model of record: defenders rated 5.5 or more
  averaged 3.3 points (10 cases), forwards rated 5.5 or more averaged 6.5 (6).
- Gameweek 14 of 2026-27: a stand-in model retrained in a cloud container rated
  defenders about a point higher than the model of record (its six best players
  were all defenders), and Silva (BOU DEF) was captained on a lead of 1.3 over
  Haaland. He scored 1, Haaland 6.

``scripts/experiment_captain_guard.py`` reproduces the first three.
"""

from __future__ import annotations

import dataclasses

from fpl_optimizer.optimizer.types import OptimizerResult

#: FPL ``element_type`` of midfielders and forwards.
ATTACKER_TYPES = (3, 4)

#: A goalkeeper or defender keeps the armband only with at least this lead (in
#: predicted points) over the best midfielder or forward of the XI.
CAPTAIN_GUARD_MARGIN = 1.5

_POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def apply_captain_guard(
    result: OptimizerResult,
    element_types: dict[int, int],
    xpts: dict[int, float],
    margin: float = CAPTAIN_GUARD_MARGIN,
    captain_multiplier: int = 2,
    names: dict[int, str] | None = None,
) -> tuple[OptimizerResult, str | None]:
    """Move the armband off a goalkeeper or defender who does not lead clearly.

    The captain is checked against the best midfielder or forward of the XI, then
    the vice-captain (who inherits the armband when the captain does not play)
    against the best one who is not the captain.

    Args:
        result: the optimizer's plan (XI, captain, vice).
        element_types: element id -> FPL ``element_type`` (1 GK .. 4 FWD).
        xpts: element id -> predicted points this gameweek, as the optimizer saw them.
        margin: lead a goalkeeper or defender needs to keep the armband or the vice
            armband; ``<= 0`` turns the guard off.
        captain_multiplier: 2, or 3 in a Triple Captain week (for the planned points).
        names: element id -> display name, for the note.

    Returns:
        The plan (a copy when anything changed; a displaced captain becomes vice, and
        the planned points are lowered by the predicted points given up) and a note,
        or ``None`` when captain and vice are midfielders or forwards anyway.
    """
    if margin <= 0:
        return result, None
    attackers = sorted(
        (e for e in result.lineup_element_ids if element_types.get(e) in ATTACKER_TYPES),
        key=lambda e: -xpts.get(e, 0.0),
    )
    if not attackers:
        return result, None

    def label(eid: int) -> str:
        name = (names or {}).get(eid, str(eid))
        return f"{name} ({_POSITION.get(element_types.get(eid), '?')}, {xpts.get(eid, 0.0):.2f})"

    def lead_over(holder: int, rival: int) -> float:
        return xpts.get(holder, 0.0) - xpts.get(rival, 0.0)

    cap, vice = result.captain_id, result.vice_captain_id
    objective = result.objective_value
    notes: list[str] = []

    if element_types.get(cap) not in ATTACKER_TYPES:
        best = attackers[0]
        lead = lead_over(cap, best)
        if lead >= margin:
            notes.append(f"{label(cap)} keeps the armband, {lead:.2f} ahead of the best attacker "
                         f"{label(best)} (needs {margin:.1f}).")
        else:
            notes.append(f"armband moved from {label(cap)} to {label(best)}; a goalkeeper or defender "
                         f"needs a lead of {margin:.1f}, this one had {lead:.2f}.")
            objective -= (captain_multiplier - 1) * max(lead, 0.0)
            cap, vice = best, cap

    others = [e for e in attackers if e != cap]
    if others and element_types.get(vice) not in ATTACKER_TYPES:
        lead = lead_over(vice, others[0])
        if lead < margin:
            notes.append(f"vice moved from {label(vice)} to {label(others[0])} (lead {lead:.2f}).")
            vice = others[0]

    note = ("Captain guard: " + " ".join(notes)) if notes else None
    if cap == result.captain_id and vice == result.vice_captain_id:
        return result, note
    return dataclasses.replace(result, captain_id=cap, vice_captain_id=vice,
                               objective_value=objective), note
