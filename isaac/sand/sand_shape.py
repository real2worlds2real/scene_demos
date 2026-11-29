"""Sand-to-letter geometry (pure numpy).

The grains are real PhysX particles; what the task measures is
the *height field* of the bed: a ``(nx, ny)`` map of column-integrated sand height [m] on a grid of cell size ``dx``
(the bed's lower corner ``lo_xy``).  This file holds what both sides need:

* :func:`heights_from_points` / :func:`calibrate_grain_height` - height field of a point cloud of grains;
* :func:`soft_dice` - the cost: 1 - soft Dice between the soft "cleared" indicator of a height field and the letter mask;
* :func:`sample_points_from_heights` - ``n`` grains whose height field is a given one (the planner restarts from the
  real sand every decision);
* the scraper stroke: :func:`split_strokes`, :func:`blade_position` (one stroke ``(d, e0, e1, v)`` as a timeline),
  :func:`transit` (lift, travel, lower between two strokes) and :func:`pick_stroke_yaw`.

The stroke timeline and the transit are numpy ports of the astraharness Newton demos (``sand_letters/sand_world.py``,
``mpc_sand.py``, Apache-2.0).  Frames: table-plane frame, z up, the tray floor at z = 0.  Only numpy is imported.
"""

from __future__ import annotations

import numpy as np

# Scraper plate: half thickness along the motion, half height [m] (the demo's values; width is per task)
BLADE_HX = 0.002
BLADE_HZ = 0.02
#: blade bottom above the tray floor while cutting [m]
CUT_CLEARANCE = 0.0015
#: timeline of one stroke [s]: approach hover, plunge, (cut: length / v), lift, settle
T_APPROACH, T_PLUNGE, T_LIFT, T_SETTLE = 0.15, 0.4, 0.3, 0.5


def sstep(t, a: float, b: float):
    s = np.clip((np.asarray(t, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


# ----------------------------------------------------------------------------- height fields


def height_grid(
    center: tuple[float, float], bed_xy: tuple[float, float], dx: float
) -> tuple[tuple[float, float], int, int, np.ndarray, np.ndarray]:
    """The planner's height grid for a bed: ``(lo_xy, nx, ny, xs, ys)`` with cell centres ``xs`` / ``ys``.  Same rule as the
    Newton sand world, so a letter mask built on it fits the planner without asking the sidecar."""
    lo = (center[0] - 0.5 * bed_xy[0], center[1] - 0.5 * bed_xy[1])
    nx, ny = int(round(bed_xy[0] / dx)), int(round(bed_xy[1] / dx))
    xs = lo[0] + (np.arange(nx) + 0.5) * dx
    ys = lo[1] + (np.arange(ny) + 0.5) * dx
    return lo, nx, ny, xs, ys


def _gauss_kernel(sigma_cells: float) -> np.ndarray:
    r = max(1, int(np.ceil(3.0 * sigma_cells)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_cells) ** 2)
    return k / k.sum()


def smooth(field: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Separable Gaussian blur with zero-flux (edge replicated) borders."""
    if sigma_cells <= 0:
        return field
    k = _gauss_kernel(sigma_cells)
    r = len(k) // 2
    out = field.astype(np.float64)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        out = sum(
            k[i] * np.take(p, np.arange(i, i + out.shape[axis]), axis=axis)
            for i in range(len(k))
        )
    return out


def heights_from_points(
    points: np.ndarray,
    lo_xy: tuple[float, float],
    dx: float,
    nx: int,
    ny: int,
    grain_height: float,
    sigma_cells: float = 0.0,
) -> np.ndarray:
    """Column-integrated sand height [m] ``(nx, ny)`` of a point cloud ``(n, 3)``.

    Every grain adds ``grain_height`` (its volume / ``dx`` ^ 2) to its column; ``sigma_cells`` blurs the map (grains
    a few times smaller than the cell still leave a noisy map: blur by about the grain spacing)."""
    p = np.asarray(points, dtype=np.float64)
    ix = np.floor((p[:, 0] - lo_xy[0]) / dx).astype(int)
    iy = np.floor((p[:, 1] - lo_xy[1]) / dx).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cnt = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(cnt, (ix[ok], iy[ok]), 1.0)
    return smooth(cnt * grain_height, sigma_cells)


def calibrate_grain_height(
    points: np.ndarray,
    lo_xy: tuple[float, float],
    bed_xy: tuple[float, float],
    bed_h: float,
    dx: float,
) -> float:
    """``grain_height`` (grain volume / ``dx`` ^ 2) that makes a flat bed of ``bed_h`` out of the grains currently inside
    the bed rectangle: the bed's volume shared by its grains."""
    p = np.asarray(points, dtype=np.float64)
    inside = (
        (p[:, 0] >= lo_xy[0])
        & (p[:, 0] <= lo_xy[0] + bed_xy[0])
        & (p[:, 1] >= lo_xy[1])
        & (p[:, 1] <= lo_xy[1] + bed_xy[1])
    )
    n = max(int(inside.sum()), 1)
    return float(bed_h * bed_xy[0] * bed_xy[1] / (n * dx * dx))


def soft_dice(
    h: np.ndarray,
    target: np.ndarray,
    h0: float,
    lo: float = 0.25,
    hi: float = 0.6,
) -> float:
    """Dice between the soft 'cleared' indicator of a height map and a binary target mask.

    A column is fully cleared below ``lo h0`` and not at all above ``hi h0`` of the initial bed height ``h0``."""
    c = np.clip((hi * h0 - h) / ((hi - lo) * h0), 0.0, 1.0)
    inter = float((c * target).sum())
    tot = float(c.sum() + target.sum())
    return 1.0 if tot == 0 else 2.0 * inter / tot


def sand_cost(h: np.ndarray, target: np.ndarray, h0: float) -> float:
    return 1.0 - soft_dice(h, target, h0)


def hard_dice(h: np.ndarray, target: np.ndarray, h0: float) -> float:
    """Dice of the carved area (column below half the bed height) and the letter mask: the score reported at the end."""
    carved = h < 0.5 * h0
    return float(2.0 * (carved & target).sum() / max(carved.sum() + target.sum(), 1))


def residual_per_stroke(
    h: np.ndarray, seg_masks: list[np.ndarray], h0: float
) -> np.ndarray:
    """Fraction of each stroke's area that is still not cleared (used to pick the stroke to repeat)."""
    c = np.clip((0.6 * h0 - h) / (0.35 * h0), 0.0, 1.0)
    return np.array([1.0 - float(c[m].mean()) for m in seg_masks])


def sample_points_from_heights(
    h: np.ndarray,
    lo_xy: tuple[float, float],
    dx: float,
    n: int,
    grain_volume: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """``n`` grains ``(n, 3)`` (z from the floor up) of volume ``grain_volume`` each whose height field is ``h``.

    If ``h`` holds more or less sand than ``n`` grains it is rescaled to that volume (a few percent, e.g. grains that
    left the bed).  Grains are dealt to the columns in proportion to their volume by systematic resampling, stacked
    evenly up to the column height and jittered inside the cell."""
    v = np.clip(np.asarray(h, dtype=np.float64), 0.0, None)
    tot = float(v.sum())
    if tot <= 0:
        raise ValueError("an empty height field has no grains")
    heights = (
        v * (n * grain_volume / (tot * dx * dx))
    ).ravel()  # rescaled column heights
    expect = heights * dx * dx / grain_volume  # grains per column, sums to n
    cum = np.cumsum(expect)
    counts = np.diff(
        np.concatenate([[0.0], np.floor(cum + rng.uniform(0.0, 1.0))])
    ).astype(int)
    short = n - int(counts.sum())
    if short > 0:  # round-off: give the rest to the tallest columns
        counts[np.argsort(-expect)[:short]] += 1
    elif short < 0:
        counts[np.argsort(-counts)[:-short]] -= 1
    ny = v.shape[1]
    pts = np.empty((n, 3), dtype=np.float64)
    i0 = 0
    for c in np.nonzero(counts)[0]:
        m = int(counts[c])
        ix, iy = divmod(int(c), ny)
        pts[i0 : i0 + m, 0] = lo_xy[0] + (ix + rng.uniform(0.0, 1.0, m)) * dx
        pts[i0 : i0 + m, 1] = lo_xy[1] + (iy + rng.uniform(0.0, 1.0, m)) * dx
        pts[i0 : i0 + m, 2] = (np.arange(m) + rng.uniform(0.1, 0.9, m)) / m * heights[c]
        i0 += m
    return pts


# ----------------------------------------------------------------------------- strokes


def split_strokes(
    strokes: list[np.ndarray], min_len: float = 0.03
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every straight piece of every stroke polyline (at least ``min_len`` long) is one scraper pass ``(a, b)``."""
    return [
        (a, b)
        for poly in strokes
        for a, b in zip(poly[:-1], poly[1:])
        if np.linalg.norm(b - a) >= min_len
    ]


def stroke_time(
    a: np.ndarray, b: np.ndarray, prm: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Stroke timeline breakpoints ``(t1, t2, t3, t4, t_cut)`` for ``prm = (d, e0, e1, v)``: hover until ``t1``, plunge
    until ``t2``, cut until ``t3``, lift until ``t4``."""
    length = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
    cut_len = length + float(prm[1]) + float(prm[2])
    t_cut = cut_len / float(prm[3])
    t1 = T_APPROACH
    t2 = t1 + T_PLUNGE
    t3 = t2 + t_cut
    t4 = t3 + T_LIFT
    return t1, t2, t3, t4, t_cut


def stroke_total_time(a: np.ndarray, b: np.ndarray, prm: np.ndarray) -> float:
    """Duration of the whole stroke including the settle time [s] (the planner's rollout length)."""
    return stroke_time(a, b, prm)[3] + T_SETTLE


def blade_position(
    t: float,
    a: np.ndarray,
    b: np.ndarray,
    prm: np.ndarray,
    hz: float,
    z_clear: float,
    z_cut: float,
) -> np.ndarray:
    """Blade centre ``(3,)`` at stroke time ``t`` for the stroke ``a -> b`` with ``prm = (d, e0, e1, v)`` (lateral offset,
    start / end overshoot, cutting speed): hover over the start, plunge, cut along the stroke, lift.  ``z_clear`` /
    ``z_cut`` are the blade's bottom heights while travelling / cutting."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    length = float(np.linalg.norm(ab))
    u = ab / max(length, 1.0e-6)
    n = np.array([-u[1], u[0]])
    a2 = a - prm[1] * u + prm[0] * n
    b2 = b + prm[2] * u + prm[0] * n
    t1, t2, t3, t4, t_cut = stroke_time(a, b, prm)
    s_pl = float(sstep(t, t1, t2))
    s_li = float(sstep(t, t3, t4))
    xy = a2 + (b2 - a2) * float(np.clip((t - t2) / max(t_cut, 1.0e-6), 0.0, 1.0))
    z_bottom = z_clear + (z_cut - z_clear) * s_pl + (z_clear - z_cut) * s_li
    return np.array([xy[0], xy[1], z_bottom + hz])


def pose7(xyz, yaw: float) -> np.ndarray:
    """``[x y z qx qy qz qw]`` of a pose with the given yaw about z (the demo's blade pose layout)."""
    return np.array(
        [xyz[0], xyz[1], xyz[2], 0.0, 0.0, np.sin(0.5 * yaw), np.cos(0.5 * yaw)],
        dtype=np.float64,
    )


def yaw_of(q7: np.ndarray) -> float:
    return float(2.0 * np.arctan2(q7[5], q7[6]))


def pick_stroke_yaw(a: np.ndarray, b: np.ndarray, yaw_cont: float) -> float:
    """Blade yaw for the stroke ``a -> b``.  The plate is symmetric under a 180 degree turn, so any phi + k pi works; take
    the one nearest to the current (continuous) yaw whose hand yaw stays inside the wrist's comfortable range:
    q7 ~ 0.785 - (hand yaw - azimuth of the hand) must stay within +-2.4 rad, i.e. hand yaw - azimuth in [-1.6, 3.19]."""
    phi = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
    azs = [float(np.arctan2(p[1], p[0])) for p in (a, b)]
    lo, hi = max(azs) - 1.6, min(azs) + 3.19
    centre = 0.785 + 0.5 * (azs[0] + azs[1])
    best, best_cost = None, 0.0
    for k in range(-4, 5):
        y1 = phi + k * np.pi
        if lo <= y1 + 0.5 * np.pi <= hi:
            cost = abs(y1 - yaw_cont) + 0.25 * abs(
                y1 + 0.5 * np.pi - centre
            )  # small pull towards the middle of the wrist range
            if best is None or cost < best_cost:
                best, best_cost = y1, cost
    return phi if best is None else best


def transit_frames(
    p0: np.ndarray, p1: np.ndarray, y0: float, y1: float, fps: float = 60.0
) -> int:
    """Transit length [frames]: long enough for the wrist (yaw swing y0 -> y1) and the arm (distance) to stay under the
    Franka's speed limits.  The yaw swing happens in the middle half of the transit with a smoothstep profile (peak =
    1.5 x mean): 3 dyaw / T <= 1.8 rad/s."""
    dyaw = abs(y1 - y0)
    dist = float(np.linalg.norm(np.asarray(p1[:3]) - np.asarray(p0[:3])))
    return int(np.ceil(max(0.9, 1.7 * dyaw + 0.3, dist / 0.30 + 0.2) * fps))


def transit(p0: np.ndarray, p1: np.ndarray, n: int, y0: float, y1: float) -> np.ndarray:
    """Blade poses ``(n, 7)`` from ``p0`` to ``p1`` (both :func:`pose7`): rise to the higher of the two hover heights,
    travel there while the yaw turns from y0 to y1 (continuous yaws, not wrapped), descend.  Both hover heights clear the
    sand of the stroke that follows, so the scraper never passes through a pile."""
    z_safe = max(float(p0[2]), float(p1[2]))
    n_up = max(6, int(round(0.25 * n)))
    n_dn = max(6, int(round(0.25 * n)))
    n_mid = max(n - n_up - n_dn, 6)

    def ease(m):
        s_ = np.linspace(0.0, 1.0, m + 1)[1:]
        return s_ * s_ * (3.0 - 2.0 * s_)

    up = [np.array([p0[0], p0[1], p0[2] + e * (z_safe - p0[2])]) for e in ease(n_up)]
    mid = [
        np.array([p0[0] + e * (p1[0] - p0[0]), p0[1] + e * (p1[1] - p0[1]), z_safe])
        for e in ease(n_mid)
    ]
    dn = [np.array([p1[0], p1[1], z_safe + e * (p1[2] - z_safe)]) for e in ease(n_dn)]
    yaws = [y0] * n_up + [y0 + e * (y1 - y0) for e in ease(n_mid)] + [y1] * n_dn
    return np.stack([pose7(xyz, yw) for xyz, yw in zip(up + mid + dn, yaws)])
