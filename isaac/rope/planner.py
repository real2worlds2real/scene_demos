"""A planner for the rope demo that needs no physics engine: search in a quasi-static chain model of the rope.

The model (:func:`drag_batch`): the rope is a chain of links of maximal length ``seg`` lying on a table with friction.
The pinched segment is carried along the straight line from the pick point to the place point in small steps; a
node moves only when its link to the neighbour nearer the hand is pulled taut, and then by the least it has to
(follow-the-leader).  A rope pulled by one point trails behind it; a rope end swung about a corner leaves the corner
where it is; a link that is pushed goes slack instead of pushing its neighbour.

The search (:class:`ScriptedRopePlanner`): every segment of the rope x a set of place points (the point of the letter
that segment belongs to, for both orientations of the rope, and points along the letter), judged by the shape cost
after one primitive and, for the best few, after the best follow-up primitive (two-step lookahead: some letters need
a move that pays off only with the next one).  Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from . import rope_shape as rs


def drag_batch(nodes: np.ndarray, ks: np.ndarray, goals: np.ndarray, seg: float, step: float = 0.004) -> np.ndarray:
    """``C`` candidates at once: carry segment ``ks[c]`` (nodes k, k+1) of the rope ``nodes`` ``(n + 1, 2)`` so that its
    centre ends at ``goals[c]``; returns the ropes ``(C, n + 1, 2)`` after the move."""
    nodes = np.asarray(nodes, dtype=np.float64)
    ks = np.asarray(ks, dtype=np.int64)
    C, n1 = len(ks), len(nodes)
    P = np.repeat(nodes[None], C, axis=0)
    rows = np.arange(C)
    mid = 0.5 * (P[rows, ks] + P[rows, ks + 1])
    delta = np.asarray(goals, dtype=np.float64) - mid
    steps = max(1, int(np.ceil(np.linalg.norm(delta, axis=1).max() / step)))
    d = delta / steps
    for _ in range(steps):
        P[rows, ks] += d
        P[rows, ks + 1] += d
        for j in range(1, n1):  # outwards from the hand, both ways
            for sign, base in ((1, ks + 1), (-1, ks)):
                idx = base + sign * j
                ok = (idx >= 0) & (idx < n1)
                if not ok.any():
                    continue
                r, i = rows[ok], idx[ok]
                prev = P[r, i - sign]
                v = P[r, i] - prev
                dist = np.linalg.norm(v, axis=1)
                taut = dist > seg
                if taut.any():
                    P[r[taut], i[taut]] = prev[taut] + seg * v[taut] / dist[taut, None]
    return P


def costs(ropes: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.array([rs.rope_cost(r, target)[0] for r in ropes])


@dataclass
class Plan:
    action: np.ndarray  # (s, gx, gy): pinch at arc-length fraction s, put that point down at (gx, gy)
    cost_pred: float  # the model's shape cost after the primitive (and its best follow-up) [m]
    cost_now: float
    pred_nodes: np.ndarray


class ScriptedRopePlanner:
    def __init__(self, seg: float = 0.02, n_goals: int = 24, beam: int = 8, min_move: float = 0.015):
        self.seg, self.n_goals, self.beam, self.min_move = seg, n_goals, beam, min_move

    def candidates(self, nodes: np.ndarray, target: np.ndarray, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Pick segments and place points ``(ks (C,), goals (C, 2))``, reachable ones only."""
        n = len(nodes) - 1
        along = rs.resample_polyline(target, self.n_goals)
        own = rs.resample_polyline(target, n + 1)  # node i of a finished rope lies on own[i] (or own[n - i])
        ks, goals = [], []
        for k in range(0, n, stride):
            mid = 0.5 * (nodes[k] + nodes[k + 1])
            if not rs.pick_reachable(mid):
                continue
            for g in (0.5 * (own[k] + own[k + 1]), 0.5 * (own[n - k] + own[n - k - 1]), *along):
                if rs.pick_reachable(g) and np.linalg.norm(g - mid) > self.min_move:
                    ks.append(k)
                    goals.append(g)
        return np.array(ks, dtype=np.int64), np.array(goals, dtype=np.float64).reshape(-1, 2)

    def plan(self, nodes: np.ndarray, target: np.ndarray) -> Plan:
        nodes, target = np.asarray(nodes, dtype=np.float64), np.asarray(target, dtype=np.float64)
        cost_now = rs.rope_cost(nodes, target)[0]
        n = len(nodes) - 1
        ks, goals = self.candidates(nodes, target)
        if len(ks) == 0:  # a rope out of reach everywhere: nothing to propose
            return Plan(np.array([0.5, 0.55, 0.0]), float("inf"), float(cost_now), nodes)
        ropes = drag_batch(nodes, ks, goals, self.seg)
        c1 = costs(ropes, target)
        best = None
        for i in np.argsort(c1)[: self.beam]:
            ks2, goals2 = self.candidates(ropes[i], target, stride=2)
            c2 = float(c1[i])
            if len(ks2):
                c2 = min(c2, float(costs(drag_batch(ropes[i], ks2, goals2, self.seg), target).min()))
            score = 0.5 * (float(c1[i]) + c2)  # the follow-up counts, but a gain now is worth more than a promise
            if best is None or score < best[0]:
                best = (score, int(i))
        score, i = best
        return Plan(np.array([(ks[i] + 0.5) / n, goals[i][0], goals[i][1]]), float(score), float(cost_now), ropes[i])
