"""Captain guard: a goalkeeper or defender keeps the armband only with a clear lead."""

from __future__ import annotations

import pytest

from fpl_optimizer.live.captain import CAPTAIN_GUARD_MARGIN, apply_captain_guard
from fpl_optimizer.optimizer.types import OptimizerResult

# XI: 1 GK, 4 DEF, 4 MID, 2 FWD (element ids 1..11), bench 12..15
TYPES = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 3, 10: 4, 11: 4,
         12: 1, 13: 2, 14: 3, 15: 4}
NAMES = {2: "Silva", 10: "Haaland", 6: "Tavernier"}


def _plan(captain: int, vice: int, objective: float = 60.0) -> OptimizerResult:
    return OptimizerResult(
        squad_element_ids=list(range(1, 16)),
        lineup_element_ids=list(range(1, 12)),
        bench_element_ids=[12, 13, 14, 15],
        captain_id=captain,
        vice_captain_id=vice,
        objective_value=objective,
    )


def _xpts(**over: float) -> dict[int, float]:
    base = {e: 3.0 for e in range(1, 16)}
    base.update({int(k[1:]): v for k, v in over.items()})
    return base


class TestCaptainGuard:
    def test_attacker_captain_is_left_alone(self):
        plan = _plan(captain=10, vice=2)
        out, note = apply_captain_guard(plan, TYPES, _xpts(e10=5.5, e2=5.4))
        assert out is plan
        assert note is None

    def test_gw14_case_defender_with_a_small_lead_loses_the_armband(self):
        # GW14 2026-27: Silva (DEF) 6.78 v Haaland 5.48 under the stand-in model
        plan = _plan(captain=2, vice=10, objective=61.26)
        out, note = apply_captain_guard(plan, TYPES, _xpts(e2=6.78, e10=5.48), names=NAMES)
        assert out.captain_id == 10
        assert out.vice_captain_id == 2
        assert out.objective_value == pytest.approx(61.26 - (6.78 - 5.48))
        assert "moved from Silva (DEF, 6.78) to Haaland (FWD, 5.48)" in note
        assert plan.captain_id == 2  # the input plan is not mutated

    def test_best_attacker_is_chosen_not_the_old_vice(self):
        plan = _plan(captain=3, vice=4)
        out, _ = apply_captain_guard(plan, TYPES, _xpts(e3=5.0, e4=4.9, e6=4.6, e10=4.5))
        assert out.captain_id == 6
        # the displaced defender leads the next attacker by 0.5 only: vice goes to him
        assert out.vice_captain_id == 10

    def test_vice_defender_with_a_small_lead_gives_way(self):
        # GW15 2026-27 Free Hit plan: Haaland C 5.74, Gabriel (DEF) V 5.15, Barnes 4.88
        plan = _plan(captain=10, vice=2, objective=54.8)
        out, note = apply_captain_guard(plan, TYPES, _xpts(e10=5.74, e2=5.15, e6=4.88))
        assert out.captain_id == 10
        assert out.vice_captain_id == 6
        assert out.objective_value == pytest.approx(54.8)
        assert "vice moved" in note

    def test_vice_defender_with_a_clear_lead_stays(self):
        plan = _plan(captain=10, vice=2)
        out, note = apply_captain_guard(plan, TYPES, _xpts(e10=7.0, e2=6.0, e6=4.0))
        assert out is plan
        assert note is None

    def test_defender_with_a_clear_lead_keeps_it(self):
        # a double-gameweek defender
        plan = _plan(captain=2, vice=10)
        out, note = apply_captain_guard(plan, TYPES, _xpts(e2=8.2, e10=5.5), names=NAMES)
        assert out is plan
        assert "keeps the armband" in note

    def test_lead_equal_to_the_margin_keeps_it(self):
        plan = _plan(captain=2, vice=10)
        out, _ = apply_captain_guard(plan, TYPES, _xpts(e2=7.0, e10=5.5), margin=1.5)
        assert out.captain_id == 2

    def test_goalkeeper_is_guarded_too(self):
        plan = _plan(captain=1, vice=10)
        out, _ = apply_captain_guard(plan, TYPES, _xpts(e1=5.2, e10=5.0))
        assert out.captain_id == 10
        assert out.vice_captain_id == 1

    def test_margin_zero_turns_it_off(self):
        plan = _plan(captain=2, vice=10)
        out, note = apply_captain_guard(plan, TYPES, _xpts(e2=5.1, e10=5.0), margin=0.0)
        assert out is plan
        assert note is None

    def test_triple_captain_lowers_planned_points_twice(self):
        plan = _plan(captain=2, vice=10, objective=70.0)
        out, _ = apply_captain_guard(plan, TYPES, _xpts(e2=6.0, e10=5.5), captain_multiplier=3)
        assert out.objective_value == pytest.approx(70.0 - 2 * 0.5)

    def test_bench_attackers_are_not_candidates(self):
        plan = _plan(captain=2, vice=10)
        out, _ = apply_captain_guard(plan, TYPES, _xpts(e2=5.5, e10=5.0, e15=9.0))
        assert out.captain_id == 10

    def test_default_margin(self):
        assert CAPTAIN_GUARD_MARGIN == 1.5
