"""Letter targets for the rope and sand shaping demos (pure numpy).

Ported from the astraharness Newton demos (``common/letters.py``, Apache-2.0).  Each letter is a list of
strokes; a stroke is a polyline in a unit box (x right, y up, height 1, width <= 1).

* Rope letters: single-stroke letters only (:data:`ROPE_LETTERS`); the target is the arc-length resampled
  polyline, scaled so that its length is the rope's length (:func:`rope_target`).
* Sand letters: any stroke set (:data:`SAND_LETTERS`); the target is the union of the strokes dilated by half
  the cleared width, and every straight piece of a stroke is one scraper pass (:func:`stroke_mask`).

"""

from __future__ import annotations

import numpy as np


def _spline(points: list[tuple[float, float]], n: int = 60) -> np.ndarray:
    """Catmull-Rom spline through ``points`` (endpoints duplicated), sampled with n points per span."""
    p = np.asarray(points, dtype=np.float64)
    p = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(
            0.5
            * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    out.append(p[-2][None])
    return np.vstack(out)


def _arc(
    cx: float, cy: float, a: float, b: float, t0: float, t1: float, n: int = 48
) -> np.ndarray:
    th = np.radians(np.linspace(t0, t1, n))
    return np.stack([cx + a * np.cos(th), cy + b * np.sin(th)], axis=1)


def _u() -> np.ndarray:
    left = np.array([[0.0, 1.0], [0.0, 0.5]])
    bottom = _arc(0.5, 0.5, 0.5, 0.5, 180.0, 360.0)
    right = np.array([[1.0, 0.5], [1.0, 1.0]])
    return np.vstack([left, bottom[1:-1], right])


ROPE_LETTERS: dict[str, list[np.ndarray]] = {
    "L": [np.array([[0.0, 1.0], [0.0, 0.0], [0.75, 0.0]])],
    "V": [np.array([[0.0, 1.0], [0.5, 0.0], [1.0, 1.0]])],
    "N": [np.array([[0.0, 0.0], [0.0, 1.0], [0.8, 0.0], [0.8, 1.0]])],
    "Z": [np.array([[0.0, 1.0], [0.8, 1.0], [0.0, 0.0], [0.8, 0.0]])],
    "W": [np.array([[0.0, 1.0], [0.25, 0.0], [0.5, 0.65], [0.75, 0.0], [1.0, 1.0]])],
    "U": [_u()],
    "C": [_arc(0.5, 0.5, 0.42, 0.5, 45.0, 315.0)],
    "S": [
        _spline(
            [
                (0.85, 0.85),
                (0.5, 1.0),
                (0.12, 0.78),
                (0.5, 0.5),
                (0.88, 0.22),
                (0.5, 0.0),
                (0.12, 0.15),
            ]
        )
    ],
}

SAND_LETTERS: dict[str, list[np.ndarray]] = {
    **ROPE_LETTERS,
    "E": [
        np.array([[0.8, 1.0], [0.0, 1.0], [0.0, 0.0], [0.8, 0.0]]),
        np.array([[0.0, 0.5], [0.65, 0.5]]),
    ],
    "T": [np.array([[0.0, 1.0], [0.9, 1.0]]), np.array([[0.45, 1.0], [0.45, 0.0]])],
    "H": [
        np.array([[0.0, 1.0], [0.0, 0.0]]),
        np.array([[0.8, 1.0], [0.8, 0.0]]),
        np.array([[0.0, 0.5], [0.8, 0.5]]),
    ],
    "I": [np.array([[0.5, 1.0], [0.5, 0.0]])],
}


def letter_width(strokes: list[np.ndarray]) -> float:
    pts = np.vstack(strokes)
    return float(pts[:, 0].max() - pts[:, 0].min())


def place(
    strokes: list[np.ndarray],
    center_xy: tuple[float, float],
    height: float,
    yaw: float = 0.0,
) -> list[np.ndarray]:
    """Scale the unit-box strokes to ``height`` [m], centre the bounding box on ``center_xy``, rotate by ``yaw`` [rad]."""
    pts = np.vstack(strokes)
    mid = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return [((st - mid) * height) @ rot.T + np.asarray(center_xy) for st in strokes]


def resample(poly: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to n points equally spaced in arc length."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, poly[:, k]) for k in range(poly.shape[1])], axis=1)


def polyline_length(poly: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())


def rope_target(
    letter: str,
    center_xy: tuple[float, float],
    rope_length: float,
    yaw: float = 0.0,
) -> np.ndarray:
    """Target polyline of a rope letter: the letter scaled so that its arc length is exactly ``rope_length`` [m]
    (the rope has to lie along it end to end), centred on ``center_xy`` and rotated by ``yaw``."""
    base = place(ROPE_LETTERS[letter], center_xy, 1.0, yaw)[0]
    scale = rope_length / polyline_length(base)
    return place(ROPE_LETTERS[letter], center_xy, scale, yaw)[0]


def stroke_mask(
    strokes: list[np.ndarray], width: float, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    """Boolean mask (len(xs), len(ys)): grid cell centres within width/2 of any stroke (capsule union)."""
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    best = np.full(len(pts), np.inf)
    for st in strokes:
        for a, b in zip(st[:-1], st[1:]):
            ab = b - a
            t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
            d = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
            best = np.minimum(best, d)
    return (best <= 0.5 * width).reshape(gx.shape)


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    tot = float(mask_a.sum() + mask_b.sum())
    return 1.0 if tot == 0 else 2.0 * inter / tot
