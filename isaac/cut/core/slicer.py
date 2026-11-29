"""Plane slicing of a multi-part triangle mesh, with capped cross-sections.

``slice_parts(parts, origin, normal)`` splits every :class:`MeshPart` of a body
into its positive side (``(p - origin)·n > 0``) and negative side, closes each
side with a cap on the cut plane, and returns the two lists. It is exact for
triangles that straddle the plane, handles vertices lying *on* the plane
(tessellated primitives cut through a vertex row), interpolates face-corner
UV / normal / colour along cut edges, and marks cap faces (``part.cap``).

Caps come from the section segments: they are chained into closed loops,
nested with the even–odd rule (a ring cross-section keeps its hole) and
triangulated with earcut (via trimesh / shapely). An open mesh whose section
does not close falls back to the convex hull of the section points
(``cap_fallback="hull"``) or stays open (``"none"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mesh import MeshPart


@dataclass
class SliceResult:
    positive: List[MeshPart] = field(default_factory=list)
    negative: List[MeshPart] = field(default_factory=list)
    # Number of closed section loops over all parts (0 → open section).
    loops: int = 0
    # False when some part's section could not be closed and was hull-capped
    # (or left open with cap_fallback="none").
    closed: bool = True

    @property
    def is_cut(self) -> bool:
        return bool(self.positive) and bool(self.negative)


def plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal ``(e1, e2)`` with ``e1 × e2 = n``."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(helper, n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def slice_parts(
    parts: Sequence[MeshPart],
    origin,
    normal,
    *,
    cap: bool = True,
    cap_fallback: str = "hull",
    eps: Optional[float] = None,
) -> SliceResult:
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    normal = np.asarray(normal, dtype=np.float64).reshape(3)
    normal = normal / np.linalg.norm(normal)
    if eps is None:
        # Relative to the body size: snaps float noise on tessellated grids.
        span = max(
            (float(np.ptp(p.points, axis=0).max()) for p in parts if len(p.points)),
            default=1.0,
        )
        eps = 1e-7 * max(span, 1e-3)
    result = SliceResult()
    for part in parts:
        pos, neg, loops, closed = _slice_part(
            part, origin, normal, eps, cap, cap_fallback
        )
        if pos is not None:
            result.positive.append(pos)
        if neg is not None:
            result.negative.append(neg)
        result.loops += loops
        result.closed = result.closed and closed
    return result


# ── per part ──────────────────────────────────────────────────────────────


class _Builder:
    """Accumulates one side's triangles with per-corner attributes."""

    def __init__(self, attr_names):
        self.faces: List[Tuple[int, int, int]] = []
        self.attrs: Dict[str, list] = {name: [] for name in attr_names}
        self.cap: List[bool] = []

    def add(self, tri, corner_attrs, is_cap=False):
        self.faces.append(tri)
        for name, value in corner_attrs.items():
            self.attrs[name].append(value)
        self.cap.append(is_cap)


def _slice_part(part: MeshPart, origin, normal, eps, cap, cap_fallback):
    points = part.points
    faces = part.faces
    attrs = part.corner_attrs()
    if len(faces) == 0:
        return None, None, 0, True

    dist = (points - origin) @ normal
    dist = np.where(np.abs(dist) <= eps, 0.0, dist)
    sign = np.sign(dist).astype(np.int8)
    fs = sign[faces]  # (F, 3)
    has_pos = (fs > 0).any(axis=1)
    has_neg = (fs < 0).any(axis=1)
    straddle = has_pos & has_neg
    coplanar = ~has_pos & ~has_neg
    if coplanar.any():
        # A face lying in the plane bounds the side opposite its normal.
        tri = points[faces[coplanar]]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ normal
        cop_idx = np.nonzero(coplanar)[0]
        has_neg[cop_idx[fn > 0]] = True
        has_pos[cop_idx[fn <= 0]] = True
    whole_pos = has_pos & ~has_neg
    whole_neg = has_neg & ~has_pos

    # Section segments from faces that only touch the plane along an edge
    # (two on-plane corners, third off-plane). Taken from the positive side
    # only so each shared edge is counted once.
    segments: List[Tuple[int, int]] = []
    edge_touch = whole_pos & ((fs == 0).sum(axis=1) == 2)
    for f in np.nonzero(edge_touch)[0]:
        on = faces[f][fs[f] == 0]
        segments.append((int(on[0]), int(on[1])))

    # New vertices on straddling edges, deduplicated by undirected edge.
    new_points: List[np.ndarray] = []
    edge_vid: Dict[Tuple[int, int], int] = {}
    n_orig = len(points)

    def cut_vertex(i: int, j: int) -> int:
        key = (i, j) if i < j else (j, i)
        vid = edge_vid.get(key)
        if vid is None:
            a, b = key
            t = dist[a] / (dist[a] - dist[b])
            new_points.append(points[a] + t * (points[b] - points[a]))
            vid = n_orig + len(new_points) - 1
            edge_vid[key] = vid
        return vid

    names = list(attrs.keys())
    pos_b, neg_b = _Builder(names), _Builder(names)
    # Section vertex id → an attribute sample (for cap attribute smearing).
    section_attr: Dict[int, dict] = {}

    for f in np.nonzero(straddle)[0]:
        tri = faces[f]
        corner = [{name: attrs[name][f, k] for name in names} for k in range(3)]
        poly = []  # (vertex id, side sign, attrs)
        for k in range(3):
            a, b = k, (k + 1) % 3
            va, vb = int(tri[a]), int(tri[b])
            sa, sb = int(fs[f, a]), int(fs[f, b])
            poly.append((va, sa, corner[a]))
            if sa * sb < 0:
                vid = cut_vertex(va, vb)
                t = dist[va] / (dist[va] - dist[vb])
                mid = {
                    name: corner[a][name] + t * (corner[b][name] - corner[a][name])
                    for name in names
                }
                if "normals" in mid:
                    norm = np.linalg.norm(mid["normals"])
                    if norm > 0:
                        mid["normals"] = mid["normals"] / norm
                poly.append((vid, 0, mid))
        on_plane = [(vid, at) for vid, s, at in poly if s == 0]
        for vid, at in on_plane:
            section_attr.setdefault(vid, at)
        if len(on_plane) >= 2:
            segments.append((on_plane[0][0], on_plane[1][0]))
        for builder, keep in ((pos_b, 1), (neg_b, -1)):
            sub = [(vid, at) for vid, s, at in poly if s == 0 or s == keep]
            for k in range(1, len(sub) - 1):
                trio = (sub[0], sub[k], sub[k + 1])
                ids = tuple(v for v, _ in trio)
                if len(set(ids)) < 3:
                    continue
                builder.add(
                    ids,
                    {name: np.stack([at[name] for _, at in trio]) for name in names},
                )

    # On-plane vertices of edge-touching faces also seed cap attributes.
    for f in np.nonzero(edge_touch)[0]:
        for k in range(3):
            if fs[f, k] == 0:
                vid = int(faces[f, k])
                section_attr.setdefault(
                    vid, {name: attrs[name][f, k] for name in names}
                )

    all_points = np.concatenate([points, np.asarray(new_points).reshape(-1, 3)])

    loops, closed = 0, True
    caps = (None, None)
    if cap and segments:
        caps, loops, closed = _build_caps(
            all_points, segments, section_attr, origin, normal, names, cap_fallback
        )

    out = []
    for side, whole, builder, cap_mesh in (
        (1, whole_pos, pos_b, caps[0]),
        (-1, whole_neg, neg_b, caps[1]),
    ):
        tri_list = [faces[whole]]
        attr_list = {name: [attrs[name][whole]] for name in names}
        cap_list = [part.cap[whole]]
        if builder.faces:
            tri_list.append(np.asarray(builder.faces, dtype=np.int64))
            for name in names:
                attr_list[name].append(np.asarray(builder.attrs[name]))
            cap_list.append(np.asarray(builder.cap, dtype=bool))
        side_points = all_points
        if cap_mesh is not None:
            cap_pts, cap_tris, cap_attrs = cap_mesh
            offset = len(side_points)
            side_points = np.concatenate([side_points, cap_pts])
            tri_list.append(cap_tris + offset)
            for name in names:
                attr_list[name].append(cap_attrs[name])
            cap_list.append(np.ones(len(cap_tris), dtype=bool))
        tris = np.concatenate(tri_list)
        if len(tris) == 0:
            out.append(None)
            continue
        merged = MeshPart(
            points=side_points,
            faces=tris,
            cap=np.concatenate(cap_list),
            material=part.material,
            name=part.name,
            extra=dict(part.extra),
            **{name: np.concatenate(attr_list[name]) for name in names},
        )
        out.append(merged.subset(np.ones(len(tris), dtype=bool)))
    return out[0], out[1], loops, closed


# ── caps ──────────────────────────────────────────────────────────────────


def _build_caps(points, segments, section_attr, origin, normal, names, cap_fallback):
    """Triangulate the section on the plane; returns ((pos_cap, neg_cap), loops, closed)."""
    e1, e2 = plane_basis(normal)
    seg = np.asarray(segments, dtype=np.int64)
    rel = points - origin
    xy = np.stack([rel @ e1, rel @ e2], axis=1)
    polygons = _section_polygons(xy[seg])
    closed = bool(polygons)
    cap_xy, cap_tris = [], []
    offset = 0
    for poly in polygons:
        verts, tris = _triangulate(poly)
        if len(tris) == 0:
            continue
        cap_xy.append(verts)
        cap_tris.append(tris + offset)
        offset += len(verts)
    if not cap_tris and cap_fallback == "hull":
        verts, tris = _hull_cap(xy[np.unique(seg)])
        if len(tris):
            cap_xy, cap_tris = [verts], [tris]
    if not cap_tris:
        return (None, None), 0, False
    cap_xy = np.concatenate(cap_xy)
    cap_tris = np.concatenate(cap_tris)
    # Orient every triangle CCW in (e1, e2) ⇒ its normal is +n.
    a, b, c = (cap_xy[cap_tris[:, k]] for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    cap_tris[area < 0] = cap_tris[area < 0][:, ::-1]
    cap_pts = origin + cap_xy[:, :1] * e1 + cap_xy[:, 1:2] * e2

    # Cap corner attributes: smear the nearest section vertex's sample
    # (skin colour / texture continues inward); normals face out of each side.
    sec_ids = np.array(sorted(section_attr.keys()), dtype=np.int64)
    attrs_pos, attrs_neg = {}, {}
    if len(sec_ids):
        from scipy.spatial import cKDTree

        nearest = cKDTree(xy[sec_ids]).query(cap_xy)[1]
        for name in names:
            if name == "normals":
                continue
            sample = np.stack([section_attr[int(v)][name] for v in sec_ids])
            per_vertex = sample[nearest]
            attrs_pos[name] = per_vertex[cap_tris[:, ::-1]]
            attrs_neg[name] = per_vertex[cap_tris]
    if "normals" in names:
        attrs_pos["normals"] = np.broadcast_to(-normal, (len(cap_tris), 3, 3)).copy()
        attrs_neg["normals"] = np.broadcast_to(normal, (len(cap_tris), 3, 3)).copy()
    for name in names:
        if name not in attrs_pos:  # no section samples at all
            width = 2 if name == "uv" else 3
            attrs_pos[name] = np.zeros((len(cap_tris), 3, width))
            attrs_neg[name] = np.zeros((len(cap_tris), 3, width))
    # Positive side lies on +n: its cap faces -n (reverse winding).
    pos_cap = (cap_pts, cap_tris[:, ::-1].copy(), attrs_pos)
    neg_cap = (cap_pts, cap_tris.copy(), attrs_neg)
    return (pos_cap, neg_cap), len(polygons), closed


def _section_polygons(segments_xy: np.ndarray):
    """Closed section loops → shapely polygons with holes (even–odd nesting)."""
    import trimesh

    if len(segments_xy) < 3:
        return []
    try:
        path = trimesh.load_path(segments_xy)
        polys = list(path.polygons_full)
    except Exception:  # noqa: BLE001 — degenerate linework: treat as open
        return []
    return [p for p in polys if p is not None and p.is_valid and p.area > 0]


def _triangulate(polygon):
    import trimesh

    try:
        verts, tris = trimesh.creation.triangulate_polygon(polygon, engine="earcut")
    except Exception:  # noqa: BLE001
        try:
            verts, tris = trimesh.creation.triangulate_polygon(polygon)
        except Exception:  # noqa: BLE001
            return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def _hull_cap(xy: np.ndarray):
    from scipy.spatial import ConvexHull, QhullError

    if len(xy) < 3:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    ring = xy[hull.vertices]  # CCW
    tris = np.array([[0, k, k + 1] for k in range(1, len(ring) - 1)], dtype=np.int64)
    return ring, tris
