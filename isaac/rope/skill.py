"""The rope skill: shape the rope into a letter with pick-and-place primitives, one planner decision at a time.

Loop (one call of :meth:`RopeSkill.step` per control tick)::

    start -> decide -> exec -> settle -> decide -> ... -> done | failed

* ``decide``: read the real rope, cost it against the letter, stop on success / budget, else ask the planner for the
  next primitive ``(s, gx, gy)``: pinch the rope at arc-length fraction ``s``, put that point down at ``(gx, gy)``.
* ``exec``: the primitive's timeline (``rope_shape.primitive_state``: approach, descend, close, hold, lift,
  transport, lower, open, retract, settle) streamed as hand targets, with GATES where the real arm / gripper lag the
  timeline: the clock stops before closing until the hand has reached the descended pose, before lifting until the
  fingers have settled, after the lift until the ROPE HAS COME UP with the hand (in PhysX the fingers close all the
  way on a rope that is stuck in them, so the opening of the gripper says nothing; a pickup that fails aborts the
  primitive and the next attempt squeezes ``grasp_tcp_step`` lower), and after releasing until the gripper is open.
* ``settle``: wait for the rope to come to rest.

Frames: world, z up; the table top at ``table_z``; the planner works in the table-plane frame (same xy, table top at
z = 0).  The controlled link is the Franka hand; the fingertip centre (TCP) is ``tcp_offset`` below it along the tool
axis and the timeline's finger-pair centre sits ``-finger_center_dz`` above the TCP.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable, List, Optional

import numpy as np

from common import sim as S
from . import rope_shape as rs


@dataclasses.dataclass
class RopeSkillParams:
    table_z: float = 1.0
    n_seg: int = 27
    seg_len: float = 0.02
    radius: float = 0.005
    tcp_offset: float = 0.1034  # hand origin -> fingertip centre along the tool axis [m]
    finger_center_dz: float = -0.011  # TCP minus the timeline's finger-pair centre, along z [m]
    ee_quat: tuple = (0.0, 1.0, 0.0, 0.0)  # wxyz: tool pointing straight down, hand x along +x
    timeline: rs.RopeTimeline = dataclasses.field(
        default_factory=lambda: rs.RopeTimeline(z_hover=0.075, z_grasp=0.022, z_lift=0.072, open_clear=0.035, squeeze=0.001)
    )
    time_scale: float = 1.0  # > 1 slows the timeline down
    tol: float = 0.008  # stop when the shape cost is below this [m]
    success_cost: float = 0.02  # ... and count it as a success when it is below this
    margin: float = 0.002  # a primitive must promise this much improvement [m]
    max_misses: int = 2  # consecutive grasps on nothing before the skill gives up
    pose_tol: float = 0.004  # gate: the hand is this close to the commanded pose [m]
    yaw_tol: float = 0.15  # gate: ... and this close in yaw [rad]
    closed_max_width: float = 0.07  # gate: the fingers have settled and the opening is below this [m]
    open_width: float = 0.03  # gate: the gripper is open again above this
    still_speed: float = 0.0001  # the hand stands still below this [m per tick] ...
    still_ticks: int = 8  # ... for this many ticks: it opens where it stopped
    pickup_min_rise: float = 0.02  # a grasp counts when some rope node near the hand is this far above its rest height
    pickup_max_dist: float = 0.035
    grasp_tcp: float = 0.008  # fingertip-centre height above the table while the fingers squeeze [m]
    grasp_tcp_step: float = 0.002  # every miss lowers it by this much ...
    grasp_tcp_min: float = 0.004  # ... down to this
    gate_timeout_s: float = 3.0
    at_rest_speed: float = 0.0004  # the rope is at rest when no node moved more than this per tick [m]
    at_rest_ticks: int = 8
    start_ticks: int = 30  # hold before the first decision
    max_prims: int = 10  # primitive budget per skill run
    settle_min_ticks: int = 10
    settle_timeout_ticks: int = 300


@dataclasses.dataclass
class RopePrimitive:
    params: np.ndarray  # s, gx, gy
    pick_xy: np.ndarray
    pick_yaw: float
    start_pos: np.ndarray  # finger-pair centre when the primitive starts (planner frame)
    start_yaw: float
    tl: rs.RopeTimeline


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _yaw_of(q) -> float:
    """Yaw of the hand (angle of its x axis about z) of a wxyz quaternion."""
    R = S.quat_to_mat(q)
    return math.atan2(R[1, 0], R[0, 0])


class RopeSkill:
    #: the fingertip height a pinch needs is a property of the physics: kept across skill runs
    _grasp_tcp: Optional[float] = None

    def __init__(self, robot, rope, target: np.ndarray, params: RopeSkillParams, planner, dt: float,
                 log: Callable[[str], None] = print):  # fmt: skip
        self.robot, self.rope, self.params, self.planner, self.dt, self.log = robot, rope, params, planner, dt, log
        self.target = np.asarray(target, dtype=np.float64)
        self.phase = "start"
        self.verdict_text = ""
        self.prim_count = 0
        self.history: List[dict] = []
        self.prim: Optional[RopePrimitive] = None
        self.misses = 0
        self._phase_ticks = 0
        self._awaiting_result = False
        self._last: Optional[tuple] = None  # (hand pose7, gripper closed)
        self._state: Optional[dict] = None
        self._cost = float("nan")
        self._prev_nodes: Optional[np.ndarray] = None
        self._quiet = 0
        self._ctx: Optional[dict] = None

    # ------------------------------------------------------------------ geometry
    def _eef(self) -> np.ndarray:
        return self.robot.hand_pose7()

    def _ctr_from_eef(self, eef7: np.ndarray):
        """Finger-pair centre (planner frame) and hand yaw of a hand pose."""
        p = self.params
        R = S.quat_to_mat(eef7[3:7])
        tcp = eef7[:3] + R @ np.array([0.0, 0.0, p.tcp_offset])  # the tool axis points down
        return np.array([tcp[0], tcp[1], tcp[2] - p.table_z - p.finger_center_dz]), math.atan2(R[1, 0], R[0, 0])

    def _eef7_from_ctr(self, ctr: np.ndarray, yaw: float, extra_dz: float = 0.0) -> np.ndarray:
        """Hand pose that puts the finger-pair centre at ``ctr`` with the fingers across yaw ``yaw``."""
        p = self.params
        hand = [ctr[0], ctr[1], ctr[2] + p.finger_center_dz + extra_dz + p.tcp_offset + p.table_z]
        c, s = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        return np.array([*hand, *S.quat_mul((c, 0.0, 0.0, s), p.ee_quat)])  # Rz(yaw) * q0

    # ------------------------------------------------------------------ the grasp height
    @property
    def grasp_tcp(self) -> float:
        return self.params.grasp_tcp if RopeSkill._grasp_tcp is None else RopeSkill._grasp_tcp

    def _lower_grasp(self) -> float:
        RopeSkill._grasp_tcp = max(self.grasp_tcp - self.params.grasp_tcp_step, self.params.grasp_tcp_min)
        return RopeSkill._grasp_tcp

    def _grasp_extra_dz(self, t: float) -> float:
        """How much lower than the timeline's grasp the hand is commanded: the full offset from the end of the descent
        to the start of the lift, ramped in during the descent and out during the lift."""
        pe = self.prim.tl.phase_end
        full = self.grasp_tcp - (self.prim.tl.z_grasp + self.params.finger_center_dz)
        if t <= pe[1] or t >= pe[5]:
            return 0.0
        if t < pe[2]:
            return full * (t - pe[1]) / (pe[2] - pe[1])
        if t <= pe[4]:
            return full
        return full * (pe[5] - t) / (pe[5] - pe[4])

    def _picked(self) -> bool:
        """Some rope node near the hand is up: the rope came with the hand through the lift."""
        p = self.params
        nodes = self.rope.nodes3()
        near = np.linalg.norm(nodes[:, :2] - self._eef()[None, :2], axis=1) < p.pickup_max_dist
        if not near.any():
            return False
        return float(nodes[near, 2].max() - (p.table_z + p.radius)) >= p.pickup_min_rise

    # ------------------------------------------------------------------ commands
    def _emit(self, eef7: np.ndarray, closed: bool) -> None:
        self._last = (np.asarray(eef7, dtype=np.float64), bool(closed))
        self.robot.set_target7(eef7, closed)

    def _hold(self) -> None:
        if self._last is None:
            self._last = (self._eef(), False)
        self.robot.set_target7(*self._last)

    def _set_phase(self, phase: str) -> None:
        self.phase, self._phase_ticks = phase, 0

    def _finish(self, verdict: str) -> None:
        self.verdict_text = verdict
        self._set_phase("done" if verdict.startswith("success") else "failed")
        self.log(f"[rope] {verdict} after {self.prim_count} primitives")

    @property
    def finished(self) -> bool:
        return self.phase in ("done", "failed")

    @property
    def cost(self) -> float:
        return self._cost

    # ------------------------------------------------------------------ the loop
    def observe(self) -> dict:
        return {"nodes": self.rope.nodes3()[:, :2].copy(), "eef": self._eef(), "width": self.robot.gripper_width()}

    def step(self) -> None:
        phase = self.phase
        if phase == "start":
            if self._phase_ticks >= self.params.start_ticks:
                self._set_phase("decide")
            self._hold()
        elif phase == "decide":
            self._decide()
        elif phase == "exec":
            self._exec()
        elif phase == "settle":
            state = self.observe()
            if self._phase_ticks >= self.params.settle_min_ticks and (
                self._at_rest(state) or self._phase_ticks >= self.params.settle_timeout_ticks
            ):
                self._set_phase("decide")
            self._hold()
        else:
            self._hold()
        self._phase_ticks += 1

    def _decide(self) -> None:
        p = self.params
        state = self.observe()
        cost = rs.rope_cost(state["nodes"], self.target)[0]
        self._state, self._cost = state, cost
        if self._awaiting_result:
            self._awaiting_result = False
            ctx, self._ctx = self._ctx, None
            if ctx is not None:
                self.history[-1]["cost_after"] = cost
                self.log(
                    f"[rope] primitive {ctx['prim'] + 1} gave {100 * cost:.2f} cm "
                    f"(predicted {100 * ctx['pred']:.2f}, before {100 * ctx['cost_before']:.2f})"
                )
        self._hold()
        if cost <= p.tol:
            return self._finish(f"success: shape within {100 * p.tol:.1f} cm ({100 * cost:.2f} cm)")
        if self.misses >= p.max_misses:
            return self._finish(f"failed: {self.misses} grasps on nothing (cost {cost:.4f})")
        if self.prim_count >= p.max_prims:
            if cost <= p.success_cost:
                return self._finish(
                    f"success: primitive budget used up at {100 * cost:.2f} cm (within {100 * p.success_cost:.1f} cm)"
                )
            return self._finish(f"failed: primitive budget exhausted (cost {cost:.4f})")
        plan = self.planner.plan(state["nodes"], self.target)
        if plan.cost_pred > cost - p.margin:  # nothing the model promises to improve
            if cost <= p.success_cost:
                return self._finish(f"success: converged at {100 * cost:.2f} cm")
            return self._finish(
                f"failed: converged above the {100 * p.success_cost:.1f} cm bar "
                f"({100 * cost:.2f} cm, best prediction {100 * plan.cost_pred:.2f} cm)"
            )
        s, gx, gy = (float(v) for v in plan.action)
        pick_xy, pick_yaw = rs.latch_pick(state["nodes"], s)
        start_ctr, start_yaw = self._ctr_from_eef(state["eef"])
        self.prim = RopePrimitive(np.array([s, gx, gy]), pick_xy, pick_yaw, start_ctr, start_yaw, p.timeline)
        self.t_exec = 0.0
        self._gates, self._gate_ticks, self._aborting, self._abort_ticks = set(), 0, False, 0
        self._still_ref, self._still_ticks = None, 0
        self._last_width = 0.0
        self._gate_err = (0.0, 0.0, 0.0)
        self.history.append({"params": [s, gx, gy], "cost_before": cost, "pred": plan.cost_pred})
        self._ctx = {"prim": self.prim_count, "pred": plan.cost_pred, "cost_before": cost}
        self.log(
            f"[rope] primitive {self.prim_count + 1}: s={s:.2f} place=({gx:.3f}, {gy:.3f}) "
            f"predicted {100 * plan.cost_pred:.2f} cm from {100 * cost:.2f} cm"
        )
        self.prim_count += 1
        self._set_phase("exec")
        self._exec()

    # ------------------------------------------------------------------ execution
    def _gate(self, t: float) -> Optional[str]:
        pe = self.prim.tl.phase_end
        for name, at in (("pre_close", pe[2]), ("closed", pe[3]), ("lifted", pe[5]), ("pre_open", pe[7]), ("opened", pe[8])):
            if name not in self._gates and t >= at - 1e-9:
                return name
        return None

    def _gate_passed(self, name: str) -> Optional[bool]:
        """True: go on; False: wait; None: the grasp missed."""
        p = self.params
        w = self.robot.gripper_width()
        if name in ("pre_close", "pre_open"):  # the hand has reached the pose it was told to (it lags the command)
            want, eef = self._last[0], self._eef()
            dxy = float(np.linalg.norm(eef[:2] - want[:2]))
            dz = float(eef[2] - want[2])
            dyaw = _wrap(_yaw_of(eef[3:7]) - _yaw_of(want[3:7]))
            dyaw = (dyaw + math.pi / 2) % math.pi - math.pi / 2  # the two fingers are identical
            self._gate_err = (dxy, dz, dyaw)
            # squeezing lower than the fingertips can go presses them on the table: the hand rests ABOVE the commanded
            # pose by up to the grasp offset, which counts as arrived
            room = abs(self._grasp_extra_dz(self.t_exec)) if name == "pre_close" else 0.0
            arrived = dxy < p.pose_tol and -p.pose_tol < dz < p.pose_tol + room and abs(dyaw) < p.yaw_tol
            if name != "pre_open":
                return arrived
            # the release: a hand that has stopped (the rope it carries pressed against the table) opens where it is
            moved = float(np.linalg.norm(eef[:3] - self._still_ref)) if self._still_ref is not None else 1.0
            self._still_ticks = self._still_ticks + 1 if moved < p.still_speed else 0
            self._still_ref = eef[:3].copy()
            return arrived or self._still_ticks >= p.still_ticks
        if name == "closed":
            settled = abs(w - self._last_width) < 2e-5
            self._last_width = w
            return settled and w < p.closed_max_width
        if name == "lifted":
            return True if self._picked() else None
        return w > p.open_width  # opened

    def _exec(self) -> None:
        p, prim = self.params, self.prim
        tl, pe = prim.tl, prim.tl.phase_end
        if self._aborting:
            return self._abort_tick()
        gate = self._gate(self.t_exec)
        if gate is not None:
            res = self._gate_passed(gate)
            self._gate_ticks += 1
            if res is None:  # a grasp on nothing: back off and let the next decision try again, a little lower
                self.misses += 1
                self._aborting, self._abort_ticks = True, 0
                lowered = self._lower_grasp()
                self.log(
                    f"[rope] the rope did not come up with the hand; the next grasp squeezes at "
                    f"{1e3 * lowered:.1f} mm above the table"
                )
                return self._abort_tick()
            if res or self._gate_ticks * self.dt > p.gate_timeout_s:
                if not res:
                    e = self._gate_err
                    how = (
                        f" (hand {1e3 * e[0]:.1f} mm off in xy, {1e3 * e[1]:+.1f} mm in z, {e[2]:+.2f} rad in yaw)"
                        if gate in ("pre_close", "pre_open")
                        else ""
                    )
                    self.log(f"[rope] gate {gate!r} timed out{how}")
                self._gates.add(gate)
                self._gate_ticks = 0
                self._last_width = self.robot.gripper_width()
            else:
                return self._hold()
        self.t_exec += self.dt / max(p.time_scale, 1e-6)
        if self.t_exec >= tl.t_total:
            if "lifted" in self._gates:
                self.misses = 0
            return self._end_primitive()
        ctr, yaw, _ = rs.primitive_state(
            self.t_exec, prim.params, prim.pick_xy, prim.pick_yaw, prim.start_pos, prim.start_yaw, tl
        )
        close = "pre_close" in self._gates and pe[2] <= self.t_exec < pe[7]
        self._emit(self._eef7_from_ctr(ctr, yaw, self._grasp_extra_dz(self.t_exec)), close)

    def _abort_tick(self) -> None:
        """Open the gripper and rise to the hover height, then end the primitive."""
        p = self.params
        self._abort_ticks += 1
        eef7 = self._last[0].copy()
        eef7[2] = min(eef7[2] + 0.12 * self.dt, p.table_z + p.timeline.z_hover + p.finger_center_dz + p.tcp_offset)
        if self._abort_ticks * self.dt > 1.0:
            return self._end_primitive()
        self._emit(eef7, False)

    def _end_primitive(self) -> None:
        self._awaiting_result = True
        self._prev_nodes, self._quiet = None, 0
        self._set_phase("settle")
        self._hold()

    def _at_rest(self, state: dict) -> bool:
        prev, nodes = self._prev_nodes, state["nodes"]
        self._prev_nodes = nodes
        if prev is None or prev.shape != nodes.shape:
            return False
        self._quiet = self._quiet + 1 if float(np.abs(nodes - prev).max()) < self.params.at_rest_speed else 0
        return self._quiet >= self.params.at_rest_ticks and state["width"] > self.params.open_width * 0.5
