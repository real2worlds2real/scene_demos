"""Triangle meshes for cutting (Kit-free: numpy / scipy only).

A cuttable body is a list of :class:`MeshPart` — one per render mesh (or per
material subset) — expressed in the body's physics frame: unscaled, origin at
the rigid-body prim. Face-corner attributes (UV, normal, displayColor) are
stored per corner, ``(F, 3, k)``, so seams and hard edges survive slicing
without any vertex bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

CORNER_ATTRS = ("uv", "normals", "colors")


@dataclass
class MeshPart:
    """One triangulated render mesh of a cuttable body, in the body frame."""

    points: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int64
    uv: Optional[np.ndarray] = None  # (F, 3, 2) per-corner
    normals: Optional[np.ndarray] = None  # (F, 3, 3) per-corner
    colors: Optional[np.ndarray] = None  # (F, 3, 3) per-corner displayColor
    cap: Optional[np.ndarray] = None  # (F,) bool — True for faces a cut created
    material: Optional[str] = None  # bound render material prim path
    name: str = "mesh"
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        n_faces = len(self.faces)
        for name, width in (("uv", 2), ("normals", 3), ("colors", 3)):
            value = getattr(self, name)
            if value is not None:
                setattr(
                    self,
                    name,
                    np.asarray(value, dtype=np.float64).reshape(n_faces, 3, width),
                )
        if self.cap is None:
            self.cap = np.zeros(n_faces, dtype=bool)
        else:
            self.cap = np.asarray(self.cap, dtype=bool).reshape(n_faces)

    @property
    def num_faces(self) -> int:
        return int(len(self.faces))

    def corner_attrs(self) -> dict:
        return {
            name: getattr(self, name)
            for name in CORNER_ATTRS
            if getattr(self, name) is not None
        }

    def subset(self, face_mask: np.ndarray) -> "MeshPart":
        """Keep the masked faces; points are compacted to the ones still used."""
        face_mask = np.asarray(face_mask, dtype=bool)
        faces = self.faces[face_mask]
        used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
        return MeshPart(
            points=self.points[used],
            faces=inverse.reshape(-1, 3),
            cap=self.cap[face_mask],
            material=self.material,
            name=self.name,
            extra=dict(self.extra),
            **{k: v[face_mask] for k, v in self.corner_attrs().items()},
        )

    def transformed(self, rot: np.ndarray, trans: np.ndarray) -> "MeshPart":
        """Rigidly move the part: ``p' = R p + t`` (normals rotate with R)."""
        rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
        trans = np.asarray(trans, dtype=np.float64).reshape(3)
        attrs = self.corner_attrs()
        if "normals" in attrs:
            attrs["normals"] = attrs["normals"] @ rot.T
        return MeshPart(
            points=self.points @ rot.T + trans,
            faces=self.faces.copy(),
            cap=self.cap.copy(),
            material=self.material,
            name=self.name,
            extra=dict(self.extra),
            **attrs,
        )


# ── whole-body helpers ────────────────────────────────────────────────────


def concat_parts(parts: Sequence[MeshPart]) -> Tuple[np.ndarray, np.ndarray]:
    """Stack every part into one (points, faces) soup (vertices not merged)."""
    points, faces, offset = [], [], 0
    for part in parts:
        points.append(part.points)
        faces.append(part.faces + offset)
        offset += len(part.points)
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(points), np.concatenate(faces)


def signed_volume_com(
    points: np.ndarray, faces: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Volume and centroid of a closed, outward-wound triangle mesh.

    Divergence theorem over tetrahedra (origin, a, b, c). An open mesh gives a
    meaningless value; callers compare it against the convex hull.
    """
    if len(faces) == 0:
        return 0.0, np.zeros(3)
    tri = points[faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vols = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volume = float(vols.sum())
    if abs(volume) < 1e-15:
        return 0.0, tri.reshape(-1, 3).mean(axis=0)
    com = ((a + b + c) * vols[:, None]).sum(axis=0) / (4.0 * volume)
    return volume, com


def convex_hull(points: np.ndarray):
    """``(hull_points, hull_faces, volume, centroid)``; flat sets get joggled."""
    from scipy.spatial import ConvexHull, QhullError

    pts = np.unique(np.round(np.asarray(points, dtype=np.float64), 9), axis=0)
    if len(pts) < 4:
        return pts, np.zeros((0, 3), dtype=np.int64), 0.0, pts.mean(axis=0)
    try:
        hull = ConvexHull(pts)
    except QhullError:
        hull = ConvexHull(pts, qhull_options="QJ")
    used, inverse = np.unique(hull.simplices.reshape(-1), return_inverse=True)
    hull_pts = pts[used]
    hull_faces = inverse.reshape(-1, 3)
    # qhull simplices are unoriented: wind them outward from the centroid.
    centroid = hull_pts.mean(axis=0)
    tri = hull_pts[hull_faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", normal, tri[:, 0] - centroid) < 0
    hull_faces[flip] = hull_faces[flip][:, ::-1]
    volume, com = signed_volume_com(hull_pts, hull_faces)
    return hull_pts, hull_faces, float(abs(volume)), com


def unique_edges(faces: np.ndarray) -> np.ndarray:
    """Undirected edges ``(E, 2)`` of a triangle list."""
    if len(faces) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def body_volume_com(parts: Sequence[MeshPart]) -> Tuple[float, np.ndarray, bool]:
    """``(volume, com, closed)`` of a body; falls back to its convex hull.

    ``closed`` is False when the signed volume is not credible (open scan,
    flipped normals…), in which case the hull volume / centroid are used.
    """
    points, faces = concat_parts(parts)
    if len(faces) == 0:
        return 0.0, np.zeros(3), False
    volume, com = signed_volume_com(points, faces)
    _, _, hull_volume, hull_com = convex_hull(points)
    credible = volume > 0 and (hull_volume <= 0 or volume <= hull_volume * 1.02)
    if credible:
        return volume, com, True
    return hull_volume, hull_com, False


def split_components(parts: Sequence[MeshPart], tol: float) -> List[List[MeshPart]]:
    """Split a side of a cut into physically separate pieces.

    Faces are connected through shared (merged, ``tol``) vertex positions;
    components whose AABBs overlap are merged back, so a mug handle that only
    interpenetrates the body stays one piece while two prongs of a U split.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points, faces = concat_parts(parts)
    if len(faces) == 0:
        return []
    keys = np.round(points / max(tol, 1e-12)).astype(np.int64)
    _, vid = np.unique(keys, axis=0, return_inverse=True)
    vid = vid.reshape(-1)
    tri = vid[faces]
    n_vert = int(vid.max()) + 1
    rows = np.concatenate([tri[:, 0], tri[:, 1]])
    cols = np.concatenate([tri[:, 1], tri[:, 2]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_vert, n_vert))
    _, labels = connected_components(graph, directed=False)
    face_label = labels[tri[:, 0]]

    # AABB-overlap merge (union-find over component ids).
    comp_ids = np.unique(face_label)
    lo = {
        c: points[faces[face_label == c]].reshape(-1, 3).min(axis=0) for c in comp_ids
    }
    hi = {
        c: points[faces[face_label == c]].reshape(-1, 3).max(axis=0) for c in comp_ids
    }
    parent = {c: c for c in comp_ids}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for i, ci in enumerate(comp_ids):
        for cj in comp_ids[i + 1 :]:
            if np.all(lo[ci] <= hi[cj] + tol) and np.all(lo[cj] <= hi[ci] + tol):
                parent[find(ci)] = find(cj)
    root_of_face = np.array([find(c) for c in face_label])

    pieces: List[List[MeshPart]] = []
    offsets = np.cumsum([0] + [p.num_faces for p in parts])
    for root in np.unique(root_of_face):
        piece = []
        for k, part in enumerate(parts):
            mask = root_of_face[offsets[k] : offsets[k + 1]] == root
            if mask.any():
                piece.append(part.subset(mask))
        pieces.append(piece)
    return pieces


def triangulate_polygons(
    counts: Sequence[int], indices: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Fan-triangulate a USD polygon mesh.

    Returns ``(triangles (T,3) of point ids, corner_ids (T,3))`` where
    ``corner_ids`` index the original face-vertex (faceVarying) array, so
    per-corner primvars can be gathered with ``values[corner_ids]``.
    """
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris, corners = [], []
    for n in np.unique(counts):
        if n < 3:
            continue
        sel = starts[counts == n]
        for k in range(1, n - 1):
            c = np.stack([sel, sel + k, sel + k + 1], axis=1)
            corners.append(c)
    if not corners:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
    corner_ids = np.concatenate(corners)
    # Keep faces in their original order (stable across USD round trips).
    order = np.argsort(corner_ids[:, 0], kind="stable")
    corner_ids = corner_ids[order]
    tris = indices[corner_ids]
    return tris, corner_ids


def hull_subset(
    points: np.ndarray, max_vertices: int = 60
) -> Tuple[np.ndarray, np.ndarray]:
    """Convex hull of at most ``max_vertices`` of ``points`` (outward faces).

    PhysX cooks a convex collider with ≤ 64 vertices by *plane shifting*,
    which inflates the hull by millimetres — enough for the two halves of a
    cut to overlap across the kerf and blast apart. The hull of a subset of a
    piece's own points is contained in the piece, so it can never cross the
    cut plane; with ≤ 64 vertices PhysX takes it as is. Vertices are picked by
    farthest-point sampling over the hull, seeded with the 6 axis extremes.
    """
    hull_pts, hull_faces, _, _ = convex_hull(points)
    if len(hull_pts) <= max_vertices:
        return hull_pts, hull_faces
    chosen = []
    for axis in range(3):
        chosen += [int(np.argmin(hull_pts[:, axis])), int(np.argmax(hull_pts[:, axis]))]
    chosen = list(dict.fromkeys(chosen))
    dist = np.min(
        np.linalg.norm(hull_pts[:, None, :] - hull_pts[chosen][None, :, :], axis=-1),
        axis=1,
    )
    while len(chosen) < max_vertices:
        k = int(np.argmax(dist))
        if dist[k] <= 0:
            break
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(hull_pts - hull_pts[k], axis=1))
    sub_pts, sub_faces, _, _ = convex_hull(hull_pts[chosen])
    return sub_pts, sub_faces
