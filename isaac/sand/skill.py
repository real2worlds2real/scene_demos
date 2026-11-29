"""The sand skill: carve a letter into the bed with straight scraper strokes, one decision per stroke.

Loop (one call of :meth:`SandSkill.step` per control tick)::

    start -> decide -> exec (transit, stroke) -> settle -> decide -> ... -> done | failed

* ``decide``: read the real grains (height field), take the next straight pass ``a -> b`` of the letter; after the last
  pass spend up to ``repairs`` extra passes on the pass with the most sand left, then judge: success when the hard Dice
  of the carved area and the letter is at least ``success_dice`` and every pass is at least
  ``1 - success_stroke_residual`` cleared.
* ``exec``: a *transit* (lift to the hover height, travel with the yaw swing, descend over the start of the stroke; the
  hover height is the planner's or the real top of the sand plus ``hover_margin``, whichever is higher) and then the
  *stroke timeline* (hover 0.15 s, plunge 0.4 s, cut along the stroke at ``v``, lift 0.3 s).  The arm lags its
  targets, so the clock STOPS at three gates until the plate really is where the plan has it: before the plunge, before
  the cut and before the lift.
* ``settle``: wait until the sand has come to rest (the height field of consecutive polls hardly changes).

The planner here is the scripted one: every stroke gets the same parameters ``(d, e0, e1, v)`` = lateral offset,
start / end overshoot, cutting speed.

**The blade frame.**  The controlled link is ``scraper_tip``: its position is the BOTTOM-CENTRE of the plate, its axes
are the hand's (plate thin along tool x, wide along tool y).  A scraper pose is ``(x, y, z_bottom, yaw)``: ``z_bottom``
metres above the tray floor, yaw of the plate normal = the direction the scraper moves in.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import sand_bed as sb
from . import sand_shape as ss


@dataclasses.dataclass
class SandSkillParams:
    floor_z: float = 1.01  # tray floor, top face
    base_xy: Tuple[float, float] = (0.0, 0.0)  # robot base: the wrist-range azimuths are seen from here
    ee_quat: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)  # wxyz: tool down, plate normal along +x
    hand_yaw_offset: float = 0.0
    stroke_width: float = 0.035  # cleared width of a stroke: the letter mask (the plate is wider)
    stroke_min_len: float = 0.03
    cut_clearance: float = 0.0015  # plate bottom above the floor while cutting
    hover_margin: float = 0.006  # plate bottom above the real top of the sand while travelling, at least
    transit_scale: float = 1.0
    cut_scale: float = 1.0
    target_step: float = 0.001  # a new target is sent after this much motion [m] ...
    yaw_step: float = 0.004  # ... or this much yaw [rad]
    pose_tol: float = 0.006  # gates: xy ...
    z_tol: float = 0.004  # ... height ...
    yaw_tol: float = 0.08  # ... yaw
    gate_timeout_s: float = 3.0
    repairs: int = 2
    repair_thresh: float = 0.25
    repair_margin: float = 0.01
    success_dice: float = 0.7
    success_stroke_residual: float = 0.35
    settle_poll_ticks: int = 10
    at_rest_change: float = 0.002
    at_rest_polls: int = 2
    start_ticks: int = 60
    max_prims: int = 12
    settle_min_ticks: int = 30
    settle_timeout_ticks: int = 240


@dataclasses.dataclass
class StrokePlan:
    action: np.ndarray  # (d, e0, e1, v)
    cost_pred: float
    z_clear: float


class OpenLoopSandPlanner:
    """Every stroke gets the same parameters; the prediction is the current cost minus ``gain``."""

    def __init__(self, bed_h: float, params=(0.0, 0.015, 0.015, 0.12), gain: float = 0.05):
        self.bed_h, self.params, self.gain = float(bed_h), tuple(params), float(gain)

    def plan(self, heights: np.ndarray, mask: np.ndarray) -> StrokePlan:
        cost_now = ss.sand_cost(heights, mask, self.bed_h)
        return StrokePlan(
            np.asarray(self.params, dtype=np.float64),
            max(0.0, cost_now - self.gain),
            max(self.bed_h + 0.012, float(heights.max()) + 0.006),
        )


@dataclasses.dataclass
class StrokePrim:
    seg_id: int
    tag: str  # "stroke" | "repair"
    a: np.ndarray
    b: np.ndarray
    params: np.ndarray
    yaw: float  # blade yaw [rad], continuous
    z_clear: float
    transit: np.ndarray  # (n, 7) sand_shape.pose7 rows
    times: Tuple[float, float, float, float]
    stage: str = "transit"
    k: int = 0
    t: float = 0.0
    gates: set = dataclasses.field(default_factory=set)
    gate_ticks: int = 0


class SandSkill:
    def __init__(self, robot, read_bed: Callable[[], sb.BedReading], job: sb.LetterJob, grid: sb.SandGrid,
                 params: SandSkillParams, planner, dt: float, log: Callable[[str], None] = print):  # fmt: skip
        self.robot, self.read_bed, self.job, self.grid = robot, read_bed, job, grid
        self.params, self.planner, self.dt, self.log = params, planner, dt, log
        self.phase = "start"
        self.verdict_text = ""
        self.prim_count = 0
        self.history: List[dict] = []
        self.prim: Optional[StrokePrim] = None
        self.score: Optional[sb.Score] = None
        self._phase_ticks = 0
        self._awaiting = False
        self._last: Optional[np.ndarray] = None
        self._last_sent: Optional[np.ndarray] = None
        self._obs: Optional[Dict] = None
        self._rest_prev: Optional[np.ndarray] = None
        self._quiet = 0
        self._yaw_cont: Optional[float] = None
        self._pending = [(i, a, b, "stroke") for i, (a, b) in enumerate(job.segments)]
        self._repairs_left, self._repairs_done = params.repairs, 0
        self._cost = float("nan")

    # ------------------------------------------------------------------ geometry
    def _blade_now(self):
        return sb.eef7_to_blade(self.robot.hand_pose7(), self.params.floor_z, self.params.hand_yaw_offset)

    def _eef7(self, x, y, z_bottom, yaw) -> np.ndarray:
        p = self.params
        return sb.blade_to_eef7(x, y, max(z_bottom, 0.0), yaw, p.floor_z, p.ee_quat, p.hand_yaw_offset)

    def _timeline(self, prim: StrokePrim, t: float) -> np.ndarray:
        return ss.blade_position(t, prim.a, prim.b, prim.params, 0.0, prim.z_clear, self.params.cut_clearance)

    # ------------------------------------------------------------------ commands
    def _hold(self) -> None:
        if self._last is None:
            self._last = self.robot.hand_pose7()
        self.robot.set_target7(self._last, True)

    def _send(self, eef7: np.ndarray) -> None:
        """Send a target - or the last one again while the plan has not moved ``target_step`` / ``yaw_step`` past it."""
        p, last = self.params, self._last_sent
        if last is not None:
            if float(np.dot(eef7[3:7], last[3:7])) < 0.0:
                eef7 = np.concatenate([eef7[:3], -eef7[3:7]])
            dpos = float(np.linalg.norm(eef7[:3] - last[:3]))
            dyaw = abs(sb.wrap(sb.yaw_of_wxyz(eef7[3:7]) - sb.yaw_of_wxyz(last[3:7])))
            if dpos < p.target_step and dyaw < p.yaw_step:
                eef7 = last
        self._last_sent = eef7.copy()
        self._last = eef7.copy()
        self.robot.set_target7(eef7, True)

    def _set_phase(self, phase: str) -> None:
        self.phase, self._phase_ticks = phase, 0

    def _finish(self, verdict: str) -> None:
        self.verdict_text = verdict
        self._set_phase("done" if verdict.startswith("success") else "failed")
        self.log(f"[sand] {verdict}")

    @property
    def finished(self) -> bool:
        return self.phase in ("done", "failed")

    # ------------------------------------------------------------------ the loop
    def _observe(self) -> Dict:
        """While the sand settles the grains are read every ``settle_poll_ticks`` ticks only."""
        p = self.params
        settling = self.phase == "settle"
        if settling and self._obs is not None and self._phase_ticks % max(1, p.settle_poll_ticks):
            return self._obs
        r = self.read_bed()
        h = r.heights
        self._obs = {"heights": h, "top": float(r.top)}
        if settling:
            prev = self._rest_prev
            if prev is not None and prev.shape == h.shape:
                self._quiet = self._quiet + 1 if sb.bed_change(h, prev) < p.at_rest_change else 0
            else:
                self._quiet = 0
            self._rest_prev = h
        return self._obs

    def step(self) -> None:
        p = self.params
        if self.phase == "start":
            if self._phase_ticks >= p.start_ticks:
                self._set_phase("decide")
            self._hold()
        elif self.phase == "decide":
            self._decide()
        elif self.phase == "exec":
            self._exec()
        elif self.phase == "settle":
            self._observe()
            if self._phase_ticks >= p.settle_min_ticks and (
                self._quiet >= p.at_rest_polls or self._phase_ticks >= p.settle_timeout_ticks
            ):
                self._set_phase("decide")
            self._hold()
        else:
            self._hold()
        self._phase_ticks += 1

    def _final(self, score: sb.Score, note: str = "") -> str:
        n = len(self.job.segments)
        what = f"{n} strokes" + (
            f" + {self._repairs_done} repair" + ("s" if self._repairs_done != 1 else "") if self._repairs_done else ""
        )
        if score.ok:
            return f"success: carved {self.job.name} ({score.why}, {what}){note}"
        return f"failed: {self.job.name} not carved ({score.why}; {what}){note}"

    def _decide(self) -> None:
        p = self.params
        self._hold()
        state = self._observe()
        cost = ss.sand_cost(state["heights"], self.job.mask, self.grid.bed_h)
        self._cost = cost
        if self._awaiting:
            self._awaiting = False
            h = self.history[-1]
            h["cost_after"] = cost
            self.log(f"[sand] {h['tag']} {self.prim_count} gave cost {cost:.3f} (predicted {h['pred']:.3f}, before {h['cost_before']:.3f})")
        over = self.prim_count >= p.max_prims
        if self._pending:
            if over:
                return self._finish(f"failed: primitive budget exhausted (cost {cost:.4f})")
            nxt = self._pending.pop(0)
        else:  # every stroke has been done: repair the one with the most sand left, or judge
            score = sb.score_bed(state["heights"], self.job, self.grid, p.success_dice, p.success_stroke_residual)
            self.score = score
            worst = int(np.argmax(score.residuals))
            if self._repairs_left > 0 and float(score.residuals[worst]) > p.repair_thresh:
                if over:
                    return self._finish(f"failed: primitive budget exhausted (cost {cost:.4f})")
                a, b = self.job.segments[worst]
                self._repairs_left -= 1
                nxt = (worst, a, b, "repair")
            else:
                return self._finish(self._final(score))
        seg_id, a, b, tag = nxt
        if self._yaw_cont is None:  # the first stroke: continue from the yaw the plate has
            self._yaw_cont = self._blade_now()[3]
        yaw = sb.pick_blade_yaw(a, b, self._yaw_cont, p.hand_yaw_offset, p.base_xy)
        plan = self.planner.plan(state["heights"], self.job.mask)
        pred = float(plan.cost_pred)
        if tag == "repair" and pred > cost - p.repair_margin:
            return self._finish(self._final(self.score, f" [repair of stroke {seg_id} skipped: predicted {pred:.3f} vs {cost:.3f}]"))
        best = np.asarray(plan.action, dtype=np.float64).reshape(4)
        if tag == "repair":
            self._repairs_done += 1
        z_clear = max(float(plan.z_clear), float(state["top"]) + p.hover_margin)
        times = ss.stroke_time(a, b, best)[:4]
        x0, y0, zb0, _ = self._blade_now()
        y_from = self._yaw_cont
        start = ss.blade_position(0.0, a, b, best, 0.0, z_clear, p.cut_clearance)
        p0, p1 = ss.pose7((x0, y0, max(zb0, 0.0)), y_from), ss.pose7(start, yaw)
        n = int(math.ceil(ss.transit_frames(p0, p1, y_from, yaw, 1.0 / self.dt) * max(p.transit_scale, 1e-3)))
        self.prim = StrokePrim(seg_id, tag, np.asarray(a, float), np.asarray(b, float), best, yaw, z_clear,
                               ss.transit(p0, p1, n, y_from, yaw), times)  # fmt: skip
        self._yaw_cont = yaw
        self.history.append({"stroke": seg_id, "tag": tag, "params": best.tolist(), "cost_before": cost, "pred": pred})
        self.log(
            f"[sand] {tag} {self.prim_count + 1} (stroke {seg_id} of {self.job.name}): d={1e3 * best[0]:+.1f} mm "
            f"e0={1e3 * best[1]:.1f} e1={1e3 * best[2]:.1f} v={best[3]:.3f} m/s, predicted cost {pred:.3f} from "
            f"{cost:.3f}, hover {1e3 * z_clear:.1f} mm"
        )
        self.prim_count += 1
        self._set_phase("exec")
        self._exec()

    # ------------------------------------------------------------------ execution
    def _gate_time(self, prim: StrokePrim, name: str) -> float:
        t1, t2, t3, _ = prim.times
        return {"hover": t1, "plunged": t2, "cut_end": t3}[name]

    def _gate_ok(self, prim: StrokePrim, name: str) -> bool:
        p = self.params
        want = self._timeline(prim, self._gate_time(prim, name))
        x, y, zb, yaw = self._blade_now()
        return (
            math.hypot(x - float(want[0]), y - float(want[1])) < p.pose_tol
            and abs(zb - float(want[2])) < p.z_tol
            and abs(sb.wrap(yaw - prim.yaw)) < p.yaw_tol
        )

    def _send_at(self, prim: StrokePrim, t: float) -> None:
        x, y, zb = self._timeline(prim, t)
        self._send(self._eef7(float(x), float(y), float(zb), prim.yaw))

    def _exec(self) -> None:
        p, prim = self.params, self.prim
        if prim.stage == "transit":
            if prim.k < len(prim.transit):
                row = prim.transit[prim.k]
                prim.k += 1
                return self._send(self._eef7(float(row[0]), float(row[1]), float(row[2]), ss.yaw_of(row)))
            prim.stage = "stroke"
        gate = next(
            (g for g in ("hover", "plunged", "cut_end") if g not in prim.gates and prim.t >= self._gate_time(prim, g) - 1e-9),
            None,
        )
        if gate is not None:
            ok = self._gate_ok(prim, gate)
            prim.gate_ticks += 1
            if ok or prim.gate_ticks * self.dt > p.gate_timeout_s:
                if not ok:
                    self.log(f"[sand] gate {gate!r} of stroke {prim.seg_id} timed out")
                prim.gates.add(gate)
                prim.gate_ticks = 0
            else:
                return self._send_at(prim, self._gate_time(prim, gate))  # wait there
        prim.t += self.dt / max(p.cut_scale, 1e-6)
        if prim.t >= prim.times[3]:  # over: the sand is read afresh and judged for rest from here
            self._obs, self._rest_prev, self._quiet = None, None, 0
            self._awaiting = True
            self._set_phase("settle")
            return self._hold()
        self._send_at(prim, prim.t)
