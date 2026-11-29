"""The sand bed of the sand-shaping demo: letters on a tray, grains -> height field, scoring, blade frames (pure numpy).

Frames and units: world, metres, z up (the robot base is at ``(0, 0)``).  The *height field* of a bed is a ``(nx, ny)``
array of column-integrated sand height [m] on a grid of cell size ``dx`` over the bed rectangle (``SandGrid``); index
``[ix, iy]`` is the cell whose centre is ``(xs[ix], ys[iy])``.  ``BedReader`` calibrates the grain -> height factor once
from the settled bed, so a flat bed has height ``bed_h`` whatever the grain size and packing.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common import letters
from . import sand_shape as ss

#: hand yaw - arm azimuth must stay inside this window for the wrist (joint 7 within +-2.4 rad of its ready value 0.785)
WRIST_LO, WRIST_HI, WRIST_READY = -1.6, 3.19, 0.785


# ----------------------------------------------------------------------------- grid and letters
@dataclasses.dataclass(frozen=True)
class SandGrid:
    """The bed's height grid: ``bed_xy`` metres around ``center`` in cells of ``dx`` (same rule as the Newton planner)."""

    center: Tuple[float, float]  # tray centre xy [m]
    bed_xy: Tuple[float, float]  # bed size [m]
    dx: float  # height-map cell size [m]
    bed_h: float  # nominal bed depth [m]: flat-bed height, reference of the cost

    def __post_init__(self):
        if self.dx <= 0 or self.bed_h <= 0 or min(self.bed_xy) <= 0:
            raise ValueError(f"bad sand grid {self}")
        for size in self.bed_xy:
            cells = size / self.dx
            if abs(cells - round(cells)) > 1e-6:
                raise ValueError(
                    f"bed size {size} m is not a whole number of cells of {self.dx} m"
                )

    @property
    def lo(self) -> Tuple[float, float]:
        return ss.height_grid(self.center, self.bed_xy, self.dx)[0]

    @property
    def shape(self) -> Tuple[int, int]:
        g = ss.height_grid(self.center, self.bed_xy, self.dx)
        return g[1], g[2]

    @property
    def xs(self) -> np.ndarray:
        return ss.height_grid(self.center, self.bed_xy, self.dx)[3]

    @property
    def ys(self) -> np.ndarray:
        return ss.height_grid(self.center, self.bed_xy, self.dx)[4]

    def describe(self) -> Dict[str, Any]:
        """The same dict as the planner's ``grid`` (``SandPlannerClient.grid``: ``nx``, ``ny``, ``dx``, ``lo``)."""
        nx, ny = self.shape
        return {
            "nx": nx,
            "ny": ny,
            "dx": float(self.dx),
            "lo": [float(self.lo[0]), float(self.lo[1])],
        }

    def mismatch(self, other: Dict[str, Any]) -> Optional[str]:
        """``None`` if ``other`` (a planner's / env's grid dict) is this grid, else what differs."""
        mine = self.describe()
        bad = []
        if (int(other["nx"]), int(other["ny"])) != (mine["nx"], mine["ny"]):
            bad.append(
                f"shape {(other['nx'], other['ny'])} != {(mine['nx'], mine['ny'])}"
            )
        if abs(float(other["dx"]) - mine["dx"]) > 1e-9:
            bad.append(f"cell {other['dx']} != {mine['dx']}")
        if max(abs(float(a) - b) for a, b in zip(other["lo"], mine["lo"])) > 1e-6:
            bad.append(f"lower corner {list(other['lo'])} != {mine['lo']}")
        return "; ".join(bad) if bad else None


@dataclasses.dataclass
class LetterJob:
    """A letter on the bed: what the scraper has to carve."""

    name: str
    height: float  # letter height [m]
    yaw: float  # rotation of the letter about z [rad]
    stroke_width: float  # cleared width of a stroke [m]
    strokes: List[np.ndarray]  # placed polylines (k, 2), env-local xy
    segments: List[Tuple[np.ndarray, np.ndarray]]  # straight passes (a, b)
    mask: np.ndarray  # (nx, ny) bool: the cells that must be cleared
    seg_masks: List[np.ndarray]  # one (nx, ny) bool mask per pass


def job_from_strokes(
    name: str,
    strokes: Sequence[np.ndarray],
    grid: SandGrid,
    stroke_width: float,
    min_len: float = 0.03,
    height: float = 0.0,
    yaw: float = 0.0,
) -> LetterJob:
    """The job of already placed ``strokes`` (polylines, env-local xy): its straight passes
    (``sand_shape.split_strokes``: pieces of at least ``min_len``) and the masks.  The target is the union of the passes
    dilated to ``stroke_width``, so the mask never contains a piece that no pass will carve; strokes with no such piece
    (the curved letters are made of tiny segments) are an error.  The env builds its job with :func:`make_letter_job`, the
    skill rebuilds it from the env's strokes with this - the same function, so the two agree."""
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes]
    segments = ss.split_strokes(strokes, min_len)
    if not segments:
        raise ValueError(
            f"letter {name!r} has no straight stroke of at least {min_len} m (curved letters are not supported)"
        )
    pieces = [np.stack([a, b]) for a, b in segments]
    xs, ys = grid.xs, grid.ys
    return LetterJob(
        name=name,
        height=float(height),
        yaw=float(yaw),
        stroke_width=float(stroke_width),
        strokes=strokes,
        segments=[
            (np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
            for a, b in segments
        ],
        mask=letters.stroke_mask(pieces, stroke_width, xs, ys),
        seg_masks=[letters.stroke_mask([p], stroke_width, xs, ys) for p in pieces],
    )


def make_letter_job(
    name: str,
    grid: SandGrid,
    height: float,
    stroke_width: float,
    yaw: float = 0.0,
    min_len: float = 0.03,
) -> LetterJob:
    """Place the sand letter ``name`` (unit box -> ``height`` metres, centred on the bed, turned by ``yaw``) and build its
    job (:func:`job_from_strokes`)."""
    if name not in letters.SAND_LETTERS:
        raise KeyError(f"unknown sand letter {name!r}: {sorted(letters.SAND_LETTERS)}")
    strokes = letters.place(letters.SAND_LETTERS[name], grid.center, height, yaw)
    return job_from_strokes(name, strokes, grid, stroke_width, min_len, height, yaw)


def polyline_letters(height: float = 0.20, min_len: float = 0.03) -> List[str]:
    """Names of the sand letters made only of straight pieces (every segment of every stroke at least ``min_len`` long at
    ``height`` metres): the ones a scraper can carve pass by pass.  The curved letters (C, S, U) are built from many tiny
    segments and are not among them."""
    out = []
    for name, strokes in letters.SAND_LETTERS.items():
        scale = height / float(np.ptp(np.vstack(strokes)[:, 1]))
        if all(
            float(np.linalg.norm(b - a)) * scale >= min_len
            for st in strokes
            for a, b in zip(st[:-1], st[1:])
        ):
            out.append(name)
    return out


# ----------------------------------------------------------------------------- grains -> height field
@dataclasses.dataclass
class BedReading:
    """One look at the grains."""

    heights: np.ndarray  # (nx, ny) calibrated column heights [m]
    top: float  # physical top of the sand above the tray floor [m] (highest grains, 99.9 percentile)
    n: int  # finite grains
    n_out: int  # grains outside the tray (beyond the leak margin, below the floor, far above it)
    n_bad: int  # non-finite grains
    grain_height: float  # the calibration: height one grain adds to its column [m]


class BedReader:
    """Env-local grain positions -> :class:`BedReading`, calibrated on the first reading after :meth:`reset`.

    ``grain_height`` makes a flat bed of ``grid.bed_h`` out of the grains inside the bed rectangle at the first reading
    (``sand_shape.calibrate_grain_height``); the same factor serves the whole episode, so the heights stay comparable
    while grains move.  Only the xy cell of a grain counts, so the calibration does not depend on how far the grains have
    settled vertically.  ``sigma_cells`` blurs the map (grains a few times smaller than a cell leave a noisy count)."""

    def __init__(
        self,
        grid: SandGrid,
        floor_z: float,
        grain_radius: float,
        sigma_cells: float = 1.0,
        leak_margin: float = 0.02,
    ):
        self.grid = grid
        self.floor_z = float(floor_z)
        self.grain_radius = float(grain_radius)
        self.sigma_cells = float(sigma_cells)
        self.leak_margin = float(leak_margin)
        self.grain_height: Optional[float] = None
        self.n_total = 0

    def reset(self) -> None:
        """A new episode: calibrate again at the next reading."""
        self.grain_height = None
        self.n_total = 0

    def read(self, points) -> BedReading:
        g = self.grid
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        finite = np.isfinite(p).all(axis=1)
        n_bad = int(p.shape[0] - int(finite.sum()))
        p = p[finite]
        if p.shape[0] == 0:
            raise ValueError("no grains to read")
        if self.grain_height is None:
            self.grain_height = ss.calibrate_grain_height(
                p, g.lo, g.bed_xy, g.bed_h, g.dx
            )
            self.n_total = int(p.shape[0])
        nx, ny = g.shape
        h = ss.heights_from_points(
            p, g.lo, g.dx, nx, ny, self.grain_height, self.sigma_cells
        )
        m = self.leak_margin
        lo, bed = g.lo, g.bed_xy
        out = (
            (p[:, 0] < lo[0] - m)
            | (p[:, 0] > lo[0] + bed[0] + m)
            | (p[:, 1] < lo[1] - m)
            | (p[:, 1] > lo[1] + bed[1] + m)
            | (p[:, 2] < self.floor_z - 0.01)
            | (p[:, 2] > self.floor_z + 0.25)
        )
        inside_z = p[~out, 2]
        top = (
            float(np.percentile(inside_z, 99.9)) + self.grain_radius - self.floor_z
            if inside_z.size
            else 0.0
        )
        return BedReading(
            heights=h,
            top=max(top, 0.0),
            n=int(p.shape[0]),
            n_out=int(out.sum()),
            n_bad=n_bad,
            grain_height=float(self.grain_height),
        )


def bed_change(h: np.ndarray, prev: np.ndarray) -> float:
    """Fraction of the sand that is in another column than in ``prev`` (total-variation distance of the two height fields,
    0 = unchanged): the bed is *at rest* when this stays small between two readings."""
    total = float(np.abs(prev).sum())
    return (
        0.5 * float(np.abs(np.asarray(h) - np.asarray(prev)).sum()) / max(total, 1e-12)
    )


@dataclasses.dataclass
class Score:
    hard_dice: float  # carved area (column below half the bed height) vs the letter
    soft_cost: float  # 1 - soft Dice: what the planner minimises
    residuals: np.ndarray  # per pass: fraction of its area that is still not cleared
    ok: bool  # hard Dice >= success_dice and every pass cleared to at least 1 - success_stroke_residual
    why: str  # one line


def score_bed(
    h: np.ndarray,
    job: LetterJob,
    grid: SandGrid,
    success_dice: float,
    success_stroke_residual: float,
) -> Score:
    """Judge a height field against a letter.  A hard Dice of 0.7 alone lets a missing stroke pass (one of four equal
    strokes absent still gives 0.86), and the plates of the neighbouring strokes clear a good part of it (the missing
    vertical bar of an E is still ~60% cleared), so every pass must also be cleared: its residual must not exceed
    ``success_stroke_residual`` (a pass that was carved has ~0.05; 1.0 switches the test off)."""
    hard = ss.hard_dice(h, job.mask, grid.bed_h)
    soft = ss.sand_cost(h, job.mask, grid.bed_h)
    res = ss.residual_per_stroke(h, job.seg_masks, grid.bed_h)
    worst = int(np.argmax(res))
    ok = hard >= success_dice and float(res[worst]) <= success_stroke_residual
    if hard < success_dice:
        why = f"hard Dice {hard:.2f} < {success_dice:.2f}"
    elif float(res[worst]) > success_stroke_residual:
        why = f"stroke {worst} is {100 * (1 - float(res[worst])):.0f}% cleared"
    else:
        why = f"hard Dice {hard:.2f}"
    return Score(hard, soft, res, ok, why)


# ----------------------------------------------------------------------------- yaw, frames
def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def rot_from_wxyz(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def yaw_of_wxyz(q: Sequence[float]) -> float:
    """Yaw (angle of the x axis about z) of a wxyz quaternion."""
    r = rot_from_wxyz(q)
    return math.atan2(r[1, 0], r[0, 0])


def quat_with_yaw(ee_quat: Sequence[float], yaw: float) -> np.ndarray:
    """wxyz of ``Rz(yaw) * ee_quat`` (the base orientation turned about the world z axis)."""
    c, s = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w0, x0, y0, z0 = (float(v) for v in ee_quat)
    return np.array(
        [c * w0 - s * z0, c * x0 - s * y0, c * y0 + s * x0, c * z0 + s * w0]
    )


def blade_to_eef7(
    x: float,
    y: float,
    z_bottom: float,
    yaw: float,
    floor_z: float,
    ee_quat: Sequence[float],
    hand_yaw_offset: float = 0.0,
) -> np.ndarray:
    """Controlled end-effector pose ``[x y z qw qx qy qz]`` (env-local) of a scraper whose bottom-centre is at
    ``(x, y)``, ``z_bottom`` metres above the tray floor, with blade yaw ``yaw`` (the direction of the plate's thin axis
    = the stroke direction).  The end effector IS the scraper tip link (``FrankaScraper``): the position is the
    bottom-centre of the plate, the orientation the hand's, i.e. ``ee_quat`` turned by ``yaw + hand_yaw_offset``."""
    q = quat_with_yaw(ee_quat, yaw + hand_yaw_offset)
    return np.array([x, y, floor_z + z_bottom, *q], dtype=np.float64)


def eef7_to_blade(
    eef7: Sequence[float],
    floor_z: float,
    hand_yaw_offset: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Inverse of :func:`blade_to_eef7`: ``(x, y, z_bottom, yaw)`` of a controlled end-effector pose (yaw wrapped)."""
    e = np.asarray(eef7, dtype=np.float64).reshape(-1)
    return (
        float(e[0]),
        float(e[1]),
        float(e[2]) - floor_z,
        wrap(yaw_of_wxyz(e[3:7]) - hand_yaw_offset),
    )


def pick_blade_yaw(
    a: Sequence[float],
    b: Sequence[float],
    yaw_cont: float,
    hand_yaw_offset: float = 0.0,
    base_xy: Sequence[float] = (0.0, 0.0),
) -> float:
    """Blade yaw for the stroke ``a -> b``.  The plate is symmetric under a half turn, so any ``phi + k pi`` (``phi`` the
    stroke direction) works: take the one nearest to the current (continuous) yaw ``yaw_cont`` whose *hand* yaw
    (``blade yaw + hand_yaw_offset``) keeps the wrist inside its range: joint 7 ~ 0.785 - (hand yaw - azimuth of the arm)
    within +-2.4 rad, i.e. hand yaw - azimuth in [-1.6, 3.19] at both ends of the stroke (azimuth seen from ``base_xy``).
    Same rule as ``sand_shape.pick_stroke_yaw`` of the demo, whose plate sits at a quarter turn to the hand
    (``hand_yaw_offset = pi / 2``); the scraper of ``FrankaScraper`` has the plate normal along the hand x axis (0)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    bx, by = float(base_xy[0]), float(base_xy[1])
    phi = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
    azs = [float(np.arctan2(p[1] - by, p[0] - bx)) for p in (a, b)]
    lo, hi = max(azs) + WRIST_LO, min(azs) + WRIST_HI
    centre = WRIST_READY + 0.5 * (azs[0] + azs[1])
    best, best_cost = None, 0.0
    for k in range(-4, 5):
        y1 = phi + k * math.pi
        hand = y1 + hand_yaw_offset
        if lo <= hand <= hi:
            cost = abs(y1 - yaw_cont) + 0.25 * abs(hand - centre)
            if best is None or cost < best_cost:
                best, best_cost = y1, cost
    return phi if best is None else best


# ----------------------------------------------------------------------------- misc
def apply_matrix(points: np.ndarray, m) -> np.ndarray:
    """``(n, 3)`` points through a 4x4 matrix in the USD (row-vector) convention, ``Gf.Matrix4d(...)`` or the array of it:
    ``p' = p M[:3, :3] + M[3, :3]`` - the instancer-local grain positions to the world frame in one vectorised step."""
    mat = np.asarray(m, dtype=np.float64).reshape(4, 4)
    return (
        np.asarray(points, dtype=np.float64).reshape(-1, 3) @ mat[:3, :3] + mat[3, :3]
    )


def sample_range(rng: np.random.Generator, spec) -> float:
    """A number or a ``[lo, hi]`` range (uniform) from a config value."""
    if isinstance(spec, (list, tuple)):
        if len(spec) != 2:
            raise ValueError(f"expected a number or [lo, hi], got {spec!r}")
        lo, hi = float(spec[0]), float(spec[1])
        return lo if lo == hi else float(rng.uniform(lo, hi))
    return float(spec)
