"""Rope-to-letter geometry: the pick-and-place primitive timeline and the shape cost (pure numpy).

Everything here is a numpy port of what the astraharness Newton demos (``rope_letters/rope_world.py``, Apache-2.0)
do inside Warp kernels: the timeline the arm executes and the shape cost the demo judges by.

* :class:`RopeTimeline` / :func:`primitive_state` - one pick-and-place *primitive* ``(s, gx, gy)``: pinch the rope at
  the arc-length fraction ``s`` and put that point down at the table point ``(gx, gy)``.  The finger pair moves on a
  smooth-step timeline (approach, descend, close, hold, lift, transport, lower, open, retract, settle).  ``s`` and
  the place point are the only decision variables; the pick point and the rope tangent there are latched from the
  resting rope when the primitive starts (:func:`latch_pick`).
* :func:`rope_cost` - shape cost [m] = arc-length matched distance (min over rope orientation) + ``w_chamfer`` x
  bidirectional Chamfer distance to the letter polyline.
* :func:`nodes_from_capsule_centers` - the rope centreline (``n + 1`` nodes) from the centres of ``n`` links.

Frames: table-plane frame, z up, the table top at z = 0, x forward of the robot base, which is at the origin.
Only numpy is imported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Comfortable top-down workspace of the Franka on the table (x_min, x_max, y_min, y_max) and reach radius [m]: picks and
# places outside it need near-base or fully stretched arm poses where differential IK runs into its joint limits.
WORKSPACE = (0.36, 0.72, -0.34, 0.34)
REACH_MAX = 0.72
#: finger midpoint between primitives (the arm returns to a similar pose)
HOME = (0.40, 0.0, 0.10)


def sstep(t: float, a: float, b: float) -> float:
    """Smooth step 0 -> 1 over ``[a, b]``."""
    s = min(max((t - a) / (b - a), 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


@dataclass(frozen=True)
class RopeTimeline:
    """Timing and heights of one pick-and-place primitive (the Newton demo's values by default).

    ``z_*`` are heights of the finger-pair centre above the table top.  ``finger_half`` is the half extent of one
    finger box (along the rope, thickness, height); ``open_clear`` the clearance to the rope of the open fingers and
    ``squeeze`` how far the closed fingers press into the rope (per finger).
    """

    phase_end: tuple = (0.0, 0.9, 1.15, 1.4, 1.5, 1.9, 2.7, 3.0, 3.2, 3.5, 4.0)
    z_hover: float = 0.075
    z_grasp: float = 0.022
    z_lift: float = 0.072
    finger_half: tuple = (0.010, 0.005, 0.020)
    open_clear: float = 0.015
    squeeze: float = 0.001
    radius: float = 0.005  # rope radius

    @property
    def t_total(self) -> float:
        return self.phase_end[-1]

    @property
    def open_off(self) -> float:
        """Distance of a finger centre from the finger-pair centre, open."""
        return self.radius + self.finger_half[1] + self.open_clear

    @property
    def closed_off(self) -> float:
        """... and closed on the rope."""
        return self.radius + self.finger_half[1] - self.squeeze


def latch_pick(nodes_xy: np.ndarray, s: float) -> tuple[np.ndarray, float]:
    """Pick point (xy) and rope tangent yaw of the segment at arc-length fraction ``s`` of a resting rope.

    Like the Newton world: the rope has ``n`` segments, segment ``k = clamp(int(s n), 0, n - 1)`` is picked at its
    centre, the tangent is the segment axis (node ``k`` -> node ``k + 1``)."""
    nodes = np.asarray(nodes_xy, dtype=np.float64)
    n = len(nodes) - 1
    k = min(max(int(s * n), 0), n - 1)
    a, b = nodes[k], nodes[k + 1]
    tan = b - a
    return 0.5 * (a + b), float(np.arctan2(tan[1], tan[0]))


def _wrap(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def grasp_yaw(pick_xy: np.ndarray, pick_yaw: float, start_yaw: float) -> float:
    """Finger yaw to pinch across a rope whose tangent has yaw ``pick_yaw``.

    The two fingers are identical, so yaw and yaw + pi are equivalent grasps: rotate by at most 90 degrees from the
    current yaw, then among the equivalent grasps (yaw + k pi) keep the wrist joint (q7 ~ 0.785 - (yaw - azimuth of
    the hand)) away from its limits (+-2.9 rad): prefer the yaw closest to the middle of its range, a swing of at most
    100 degrees from the current yaw, and never a yaw outside +-2.4 rad of q7 (a hand yaw past the limit flips the
    IK branch).  Returns the absolute target yaw (continuous with ``start_yaw``, not wrapped)."""
    dyaw = _wrap(pick_yaw - start_yaw)
    if dyaw > np.pi / 2:
        dyaw -= np.pi
    elif dyaw < -np.pi / 2:
        dyaw += np.pi
    az = float(np.arctan2(pick_xy[1], pick_xy[0]))
    centre = 0.7853982 + az
    cy = start_yaw + dyaw
    best_y, best_s = cy, 1.0e9
    for k in (-1, 0, 1):
        yk = cy + k * np.pi
        sc = abs(yk - centre)
        if abs(yk - start_yaw) > 1.75:
            sc += 10.0
        if yk < centre - 2.4 or yk > centre + 2.4:
            sc += 100.0
        if sc < best_s:
            best_s, best_y = sc, yk
    return float(best_y)


def primitive_state(
    t: float,
    params: np.ndarray,
    pick_xy: np.ndarray,
    pick_yaw: float,
    start_pos: np.ndarray,
    start_yaw: float,
    tl: RopeTimeline = RopeTimeline(),
) -> tuple[np.ndarray, float, float]:
    """Finger-pair centre ``(3,)``, finger yaw and finger half gap (centre -> finger centre) at primitive time ``t``.

    ``params = (s, gx, gy)``; ``pick_xy`` / ``pick_yaw`` come from :func:`latch_pick`; ``start_pos`` / ``start_yaw`` are
    the finger pair's pose when the primitive starts (the approach begins there).  The fingers sit at
    ``centre -+ half_gap * perp`` with ``perp = (-sin yaw, cos yaw)``."""
    pe = tl.phase_end
    s_ap = sstep(t, pe[0], pe[1])
    s_de = sstep(t, pe[1], pe[2])
    s_cl = sstep(t, pe[2], pe[3])
    s_li = sstep(t, pe[4], pe[5])
    s_tr = sstep(t, pe[5], pe[6])
    s_lo = sstep(t, pe[6], pe[7])
    s_op = sstep(t, pe[7], pe[8])
    s_re = sstep(t, pe[8], pe[9])
    pp = np.asarray(pick_xy, dtype=np.float64)
    hp = np.asarray(start_pos, dtype=np.float64)
    gx, gy = float(params[1]), float(params[2])
    x = hp[0] + (pp[0] - hp[0]) * s_ap + (gx - pp[0]) * s_tr
    y = hp[1] + (pp[1] - hp[1]) * s_ap + (gy - pp[1]) * s_tr
    z = (
        hp[2]
        + (tl.z_hover - hp[2]) * s_ap
        + (tl.z_grasp - tl.z_hover) * s_de
        + (tl.z_lift - tl.z_grasp) * s_li
    )
    z += (tl.z_grasp - tl.z_lift) * s_lo + (tl.z_hover - tl.z_grasp) * s_re
    off = tl.open_off + (tl.closed_off - tl.open_off) * (s_cl - s_op)
    yaw_t = start_yaw + (grasp_yaw(pp, pick_yaw, start_yaw) - start_yaw) * sstep(
        t, pe[0], pe[2]
    )  # spread over approach + descend (joint-7 velocity limit)
    return np.array([x, y, z]), float(yaw_t), float(off)


def closing_fraction(t: float, tl: RopeTimeline = RopeTimeline()) -> float:
    """0 = fingers open, 1 = closed on the rope, at primitive time ``t``."""
    pe = tl.phase_end
    return sstep(t, pe[2], pe[3]) - sstep(t, pe[7], pe[8])


def pick_reachable(
    pick_xy: np.ndarray, workspace=WORKSPACE, r_max: float = REACH_MAX
) -> bool:
    x0, x1, y0, y1 = workspace
    p = np.asarray(pick_xy, dtype=np.float64)
    return bool(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and np.hypot(p[0], p[1]) <= r_max)


# ----------------------------------------------------------------------------- rope state


def nodes_from_capsule_centers(centers: np.ndarray) -> np.ndarray:
    """Centreline nodes ``(n + 1, dim)`` of a chain of ``n`` equal links from the link centres ``(n, dim)``.

    Interior nodes are the midpoints of consecutive centres (where the joints are); the two ends are extrapolated by half
    a link."""
    c = np.asarray(centers, dtype=np.float64)
    if len(c) < 2:
        raise ValueError("a rope needs at least two links")
    mid = 0.5 * (c[1:] + c[:-1])
    first = c[0] - 0.5 * (c[1] - c[0])
    last = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.vstack([first[None], mid, last[None]])


def turning_angles(nodes: np.ndarray) -> np.ndarray:
    """Turning angle [rad] at every interior node of a polyline ``(n + 1, 2)``: 0 straight, pi folded back onto itself."""
    p = np.asarray(nodes, dtype=np.float64)[:, :2]
    d = np.diff(p, axis=0)
    d = d[:, :] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    dot = (d[:-1] * d[1:]).sum(axis=1)
    return np.abs(np.arctan2(cross, dot))


def regularize_nodes(
    nodes: np.ndarray, max_turn: float = 2.6, iters: int = 60, step: float = 0.35
) -> np.ndarray:
    """The rope polyline with every fold sharper than ``max_turn`` [rad] opened up a little (a copy; nodes of a gentler rope come back
    unchanged).  A limp rod folded flat onto itself (a turning angle of pi) has no defined bending axis: the rod model of the planner
    can blow up (NaN) from such a state.  The PhysX rope cannot fold that sharply (its joints stop at 110 degrees) but a polyline
    made from its links in the table plane can, where links are stacked in a kink.  Each pass moves the offending node towards the
    midpoint of its neighbours."""
    p = np.array(nodes, dtype=np.float64, copy=True)
    for _ in range(iters):
        bad = np.where(turning_angles(p) > max_turn)[0] + 1
        if len(bad) == 0:
            break
        for i in bad:
            p[i] += step * (0.5 * (p[i - 1] + p[i + 1]) - p[i])
    return p


def resample_polyline(poly: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to n points equally spaced in arc length."""
    poly = np.asarray(poly, dtype=np.float64)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, poly[:, k]) for k in range(poly.shape[1])], axis=1)


def rope_length(nodes: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(np.asarray(nodes), axis=0), axis=1).sum())


def rope_cost(
    nodes_xy: np.ndarray,
    target_xy: np.ndarray,
    n_pts: int = 64,
    w_chamfer: float = 0.3,
) -> tuple[float, float, float]:
    """Shape cost [m] of a rope against a letter polyline: ``(cost, matched, chamfer)``.

    The rope and the target are resampled to ``n_pts`` points equally spaced in arc length.  ``matched`` is the mean
    distance between corresponding points, the smaller of the two rope orientations (the rope has no front end);
    ``chamfer`` the mean of the two directed mean nearest-point distances; ``cost = matched + w_chamfer chamfer``."""
    res = resample_polyline(np.asarray(nodes_xy, dtype=np.float64)[:, :2], n_pts)
    tgt = resample_polyline(np.asarray(target_xy, dtype=np.float64)[:, :2], n_pts)
    d = np.linalg.norm(res[:, None, :] - tgt[None, :, :], axis=2)
    chamfer = 0.5 * (d.min(axis=1).sum() + d.min(axis=0).sum()) / n_pts
    fwd = np.linalg.norm(res - tgt, axis=1).sum()
    rev = np.linalg.norm(res[::-1] - tgt, axis=1).sum()
    matched = min(fwd, rev) / n_pts
    return float(matched + w_chamfer * chamfer), float(matched), float(chamfer)


# ----------------------------------------------------------------------------- scenes for tests / random starts


def in_workspace(
    pts: np.ndarray, margin: float = 0.0, workspace=WORKSPACE, r_max: float = REACH_MAX
) -> bool:
    x0, x1, y0, y1 = workspace
    pts = np.asarray(pts)
    return bool(
        np.all(
            (pts[:, 0] > x0 + margin)
            & (pts[:, 0] < x1 - margin)
            & (pts[:, 1] > y0 + margin)
            & (pts[:, 1] < y1 - margin)
            & (np.hypot(pts[:, 0], pts[:, 1]) < r_max - margin)
        )
    )


def straight_rope(
    n_seg: int, seg_len: float, center: tuple[float, float], yaw: float = np.pi / 2
) -> np.ndarray:
    """A straight rope of ``n_seg`` segments centred on ``center`` along the direction ``yaw`` (default +y: across
    the workspace, so both ends stay reachable)."""
    s = (np.arange(n_seg + 1) - 0.5 * n_seg) * seg_len
    return np.stack([center[0] + s * np.cos(yaw), center[1] + s * np.sin(yaw)], axis=1)


def random_rope(
    n_seg: int,
    seg_len: float,
    center: tuple[float, float],
    rng: np.random.Generator,
    wiggle: float = 0.25,
    workspace=WORKSPACE,
    r_max: float = REACH_MAX,
) -> np.ndarray:
    """Smooth random planar curve of ``n_seg`` segments centred on ``center``, inside the workspace."""
    for _ in range(200):
        ang = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0.0, wiggle, n_seg))
        pts = np.vstack(
            [
                [0.0, 0.0],
                np.cumsum(
                    seg_len * np.stack([np.cos(ang), np.sin(ang)], axis=1), axis=0
                ),
            ]
        )
        pts = pts - pts.mean(axis=0) + np.asarray(center)
        if in_workspace(pts, 0.02, workspace, r_max):
            return pts
    raise RuntimeError("could not sample a random rope inside the workspace")
