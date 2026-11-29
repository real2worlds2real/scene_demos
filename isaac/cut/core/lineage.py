"""Cut → pieces, and pieces ← lineage (Kit-free).

A piece is fully described by its source body's render geometry plus the
sequence of cuts that produced it. Each lineage step records the plane in the
frame of the body that was cut, which side and which (deterministically
ordered) component was kept, and the offset that re-centred the piece on its
centroid. Replaying the steps re-creates the exact geometry, so snapshots
store a few numbers per piece instead of meshes.
"""

from __future__ import annotations

from typing import List, Mapping, Sequence, Tuple

import numpy as np

from .mesh import MeshPart, body_volume_com, split_components
from .slicer import slice_parts


def split_side(
    side_parts: Sequence[MeshPart], split: bool = True
) -> List[Tuple[List[MeshPart], float, np.ndarray]]:
    """One side of a cut → ``(parts, volume, com)`` pieces, ordered by centroid."""
    if not side_parts:
        return []
    if split:
        span = float(
            np.ptp(np.concatenate([p.points for p in side_parts]), axis=0).max()
        )
        groups = split_components(side_parts, tol=1e-6 * max(span, 1e-3))
    else:
        groups = [list(side_parts)]
    out = []
    for group in groups:
        volume, com, _ = body_volume_com(group)
        out.append((group, volume, com))
    out.sort(key=lambda g: tuple(np.round(g[2], 6)))
    return out


def cut_body(
    parts: Sequence[MeshPart], origin, normal, cfg: Mapping
) -> Tuple[List[Tuple[int, int, List[MeshPart], float, np.ndarray]], object]:
    """Slice ``parts`` and split both sides into pieces.

    Returns ``(pieces, slice_result)`` with pieces as
    ``(side, component, parts, volume, com)``: side +1 lies on the normal's side.
    """
    result = slice_parts(
        parts, origin, normal, cap=True, cap_fallback=cfg.get("cap_fallback", "hull")
    )
    pieces = []
    if result.is_cut:
        for side, side_parts in ((1, result.positive), (-1, result.negative)):
            for component, (group, volume, com) in enumerate(
                split_side(side_parts, cfg.get("split_components", True))
            ):
                pieces.append((side, component, group, volume, com))
    return pieces, result


def lineage_step(origin, normal, side: int, component: int, com) -> dict:
    return {
        "origin": [float(v) for v in np.asarray(origin).reshape(3)],
        "normal": [float(v) for v in np.asarray(normal).reshape(3)],
        "side": int(side),
        "component": int(component),
        "offset": [float(v) for v in np.asarray(com).reshape(3)],
    }


def replay_lineage(
    parts: Sequence[MeshPart], lineage: Sequence[Mapping], cfg: Mapping
) -> List[MeshPart]:
    """Re-create a piece (in its own centroid frame) from the source geometry."""
    current = list(parts)
    for step in lineage:
        result = slice_parts(
            current,
            step["origin"],
            step["normal"],
            cap=True,
            cap_fallback=cfg.get("cap_fallback", "hull"),
        )
        side_parts = result.positive if step["side"] > 0 else result.negative
        groups = split_side(side_parts, cfg.get("split_components", True))
        if not groups:
            return []
        group = groups[min(int(step.get("component", 0)), len(groups) - 1)][0]
        offset = np.asarray(step["offset"], dtype=np.float64)
        current = [p.transformed(np.eye(3), -offset) for p in group]
    return current
