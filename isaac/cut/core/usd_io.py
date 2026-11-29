"""USD ↔ cut meshes (plain pxr, no Kit — unit-testable with an in-memory stage).

``read_body_parts`` turns the render geometry under a rigid body into
:class:`MeshPart` s in the body's physics frame (unscaled, origin at the body
prim): polygons are fan-triangulated, GeomSubsets become separate parts with
their own material, face-corner primvars (``st``, normals, displayColor) are
flattened per corner, instance proxies are traversed, and implicit gprims
(Cube, Sphere, Cylinder, Cone, Capsule) are tessellated.

``write_piece`` authors one cut piece as a rigid body: an Xform at the piece
pose with RigidBodyAPI / MassAPI / initial velocity, one Mesh per part with
convex-hull collision, the source render + physics materials, contact
offsets, FilteredPairsAPI to the blade colliders and the semantic labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from .mesh import MeshPart, hull_subset, triangulate_polygons

_UV_NAMES = ("st", "st0", "UVMap", "uv", "map1")


# ── transforms ────────────────────────────────────────────────────────────


def matrix_to_np(mat: Gf.Matrix4d) -> np.ndarray:
    """Gf (row-vector, p' = p M) → numpy 4x4 column-vector convention."""
    return np.array(mat, dtype=np.float64).reshape(4, 4).T


def rigid_frame(world: np.ndarray) -> np.ndarray:
    """Strip scale / shear: the physics frame of a body prim."""
    out = np.eye(4)
    rot = world[:3, :3]
    u, _, vt = np.linalg.svd(rot)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    out[:3, :3] = r
    out[:3, 3] = world[:3, 3]
    return out


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    quat = Gf.Matrix3d(*rot.T.reshape(-1).tolist()).ExtractRotation().GetQuat()
    img = quat.GetImaginary()
    return np.array([quat.GetReal(), img[0], img[1], img[2]], dtype=np.float64)


# ── reading ───────────────────────────────────────────────────────────────


def _render_visible(prim: Usd.Prim, time) -> bool:
    img = UsdGeom.Imageable(prim)
    if not img:
        return True
    if img.ComputeVisibility(time) == UsdGeom.Tokens.invisible:
        return False
    return img.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


def _per_corner(
    values, interp, n_points, corner_ids, tris, face_of_tri
) -> Optional[np.ndarray]:
    """Expand a flattened primvar to ``(T, 3, k)`` per triangle corner."""
    if values is None or len(values) == 0:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if interp == UsdGeom.Tokens.constant:
        return np.broadcast_to(arr[0], (len(tris), 3, arr.shape[1])).copy()
    if interp == UsdGeom.Tokens.uniform:
        if len(arr) <= face_of_tri.max(initial=0):
            return None
        return np.repeat(arr[face_of_tri][:, None, :], 3, axis=1)
    if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        if len(arr) < n_points:
            return None
        return arr[tris]
    if interp == UsdGeom.Tokens.faceVarying:
        if len(arr) <= corner_ids.max(initial=0):
            return None
        return arr[corner_ids]
    return None


def _material_path(
    prim: Usd.Prim, purpose: str = UsdShade.Tokens.allPurpose
) -> Optional[str]:
    try:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)
    except Exception:  # noqa: BLE001
        return None
    return str(mat.GetPath()) if mat else None


def _mesh_parts(prim: Usd.Prim, to_body: np.ndarray, time) -> List[MeshPart]:
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get(time)
    counts = mesh.GetFaceVertexCountsAttr().Get(time)
    indices = mesh.GetFaceVertexIndicesAttr().Get(time)
    if not points or not counts or not indices:
        return []
    pts = np.asarray(points, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    tris, corner_ids = triangulate_polygons(counts, indices)
    if len(tris) == 0:
        return []
    # triangle → source polygon index (uniform primvars, GeomSubsets)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    face_of_tri = np.searchsorted(starts, corner_ids[:, 0], side="right") - 1
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        tris = tris[:, ::-1]
        corner_ids = corner_ids[:, ::-1]

    rot, trans = to_body[:3, :3], to_body[:3, 3]
    body_pts = pts @ rot.T + trans
    normal_mat = np.linalg.inv(rot).T  # handles non-uniform scale
    pv_api = UsdGeom.PrimvarsAPI(prim)

    uv = None
    for name in _UV_NAMES:
        pv = pv_api.GetPrimvar(name)
        if pv and pv.HasValue():
            uv = _per_corner(
                pv.ComputeFlattened(time),
                pv.GetInterpolation(),
                len(pts),
                corner_ids,
                tris,
                face_of_tri,
            )
            if uv is not None:
                break
    normals = None
    pv = pv_api.GetPrimvar("normals")
    if pv and pv.HasValue():
        normals = _per_corner(
            pv.ComputeFlattened(time),
            pv.GetInterpolation(),
            len(pts),
            corner_ids,
            tris,
            face_of_tri,
        )
    elif mesh.GetNormalsAttr().HasAuthoredValue():
        normals = _per_corner(
            mesh.GetNormalsAttr().Get(time),
            mesh.GetNormalsInterpolation(),
            len(pts),
            corner_ids,
            tris,
            face_of_tri,
        )
    if normals is not None:
        normals = normals @ normal_mat.T
        norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = normals / np.where(norm > 0, norm, 1.0)
    colors = None
    pv = pv_api.GetPrimvar("displayColor")
    if pv and pv.HasValue():
        colors = _per_corner(
            pv.ComputeFlattened(time),
            pv.GetInterpolation(),
            len(pts),
            corner_ids,
            tris,
            face_of_tri,
        )

    base_material = _material_path(prim)
    base = MeshPart(
        points=body_pts,
        faces=tris,
        uv=uv,
        normals=normals,
        colors=colors,
        material=base_material,
        name=prim.GetName(),
    )
    subsets = [
        s
        for s in UsdGeom.Subset.GetAllGeomSubsets(mesh)
        if s.GetElementTypeAttr().Get() == UsdGeom.Tokens.face
        and s.GetIndicesAttr().Get()
    ]
    if not subsets:
        return [base]
    parts, covered = [], np.zeros(len(tris), dtype=bool)
    for subset in subsets:
        ids = np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int64)
        mask = np.isin(face_of_tri, ids) & ~covered
        if not mask.any():
            continue
        covered |= mask
        part = base.subset(mask)
        part.material = _material_path(subset.GetPrim()) or base_material
        part.name = f"{prim.GetName()}_{subset.GetPrim().GetName()}"
        parts.append(part)
    if (~covered).any():
        parts.append(base.subset(~covered))
    return parts


def _implicit_part(prim: Usd.Prim, to_body: np.ndarray, time) -> Optional[MeshPart]:
    import trimesh

    tmesh = None
    axis = "Z"
    if prim.IsA(UsdGeom.Cube):
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get(time) or 2.0)
        tmesh = trimesh.creation.box(extents=(size, size, size))
    elif prim.IsA(UsdGeom.Sphere):
        radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get(time) or 1.0)
        tmesh = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    elif prim.IsA(UsdGeom.Cylinder):
        g = UsdGeom.Cylinder(prim)
        tmesh = trimesh.creation.cylinder(
            radius=float(g.GetRadiusAttr().Get(time) or 1.0),
            height=float(g.GetHeightAttr().Get(time) or 2.0),
            sections=48,
        )
        axis = g.GetAxisAttr().Get(time) or "Z"
    elif prim.IsA(UsdGeom.Cone):
        g = UsdGeom.Cone(prim)
        height = float(g.GetHeightAttr().Get(time) or 2.0)
        tmesh = trimesh.creation.cone(
            radius=float(g.GetRadiusAttr().Get(time) or 1.0), height=height, sections=48
        )
        tmesh.apply_translation([0.0, 0.0, -0.5 * height])  # USD cones are centred
        axis = g.GetAxisAttr().Get(time) or "Z"
    elif prim.IsA(UsdGeom.Capsule):
        g = UsdGeom.Capsule(prim)
        tmesh = trimesh.creation.capsule(
            height=float(g.GetHeightAttr().Get(time) or 1.0),
            radius=float(g.GetRadiusAttr().Get(time) or 0.5),
            count=[24, 24],
        )
        axis = g.GetAxisAttr().Get(time) or "Z"
    if tmesh is None:
        return None
    if axis == "X":
        tmesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        )
    elif axis == "Y":
        tmesh.apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        )
    rot, trans = to_body[:3, :3], to_body[:3, 3]
    colors = None
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
    if pv and pv.HasValue():
        value = np.asarray(pv.ComputeFlattened(time), dtype=np.float64).reshape(-1, 3)
        colors = np.broadcast_to(value[0], (len(tmesh.faces), 3, 3)).copy()
    return MeshPart(
        points=np.asarray(tmesh.vertices) @ rot.T + trans,
        faces=np.asarray(tmesh.faces),
        colors=colors,
        material=_material_path(prim),
        name=prim.GetName(),
    )


def read_body_parts(
    stage: Usd.Stage,
    body_path: str,
    geometry_root: Optional[str] = None,
    time=Usd.TimeCode.Default(),
    include_invisible: bool = False,
) -> Tuple[List[MeshPart], np.ndarray]:
    """Render geometry under ``geometry_root`` (default: the body) in the body frame.

    Returns ``(parts, body_world)`` where ``body_world`` is the body's physics
    frame (4x4, column-vector) as currently authored in USD — only the
    *relative* mesh→body transforms are used, so a stale USD body pose (GPU /
    Fabric) does not matter.
    """
    body = stage.GetPrimAtPath(body_path)
    if not body or not body.IsValid():
        raise ValueError(f"no prim at {body_path!r}")
    cache = UsdGeom.XformCache(time)
    body_world = rigid_frame(matrix_to_np(cache.GetLocalToWorldTransform(body)))
    inv_body = np.linalg.inv(body_world)
    root = stage.GetPrimAtPath(geometry_root) if geometry_root else body
    parts: List[MeshPart] = []
    it = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    for prim in it:
        if not include_invisible and not _render_visible(prim, time):
            it.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        to_body = inv_body @ matrix_to_np(cache.GetLocalToWorldTransform(prim))
        if prim.IsA(UsdGeom.Mesh):
            parts.extend(_mesh_parts(prim, to_body, time))
        else:
            part = _implicit_part(prim, to_body, time)
            if part is not None:
                parts.append(part)
    return parts, body_world


def collider_paths(stage: Usd.Stage, body_path: str) -> List[str]:
    return [
        str(p.GetPath())
        for p in Usd.PrimRange(
            stage.GetPrimAtPath(body_path), Usd.TraverseInstanceProxies()
        )
        if p.HasAPI(UsdPhysics.CollisionAPI)
    ]


def collider_physics(stage: Usd.Stage, body_path: str) -> dict:
    """Physics material + contact/rest offset of the first collider under a body."""
    info = {"physics_material": None, "contact_offset": None, "rest_offset": None}
    for path in collider_paths(stage, body_path):
        prim = stage.GetPrimAtPath(path)
        if info["physics_material"] is None:
            info["physics_material"] = _material_path(prim, "physics")
        # PhysxSchema lives in Kit only: read the attributes by name.
        for key, name in (
            ("contact_offset", "physxCollision:contactOffset"),
            ("rest_offset", "physxCollision:restOffset"),
        ):
            attr = prim.GetAttribute(name)
            if info[key] is None and attr and attr.HasAuthoredValue():
                info[key] = float(attr.Get())
    if info["physics_material"] is None:
        info["physics_material"] = _material_path(
            stage.GetPrimAtPath(body_path), "physics"
        )
    return info


def collider_boxes(
    stage: Usd.Stage, body_path: str
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Every collider under a body as a solid box (its bound), in the body's
    rigid frame: ``[(center, axes (3x3, columns), half extents)]``."""
    body = stage.GetPrimAtPath(body_path)
    xcache = UsdGeom.XformCache()
    inv_body = np.linalg.inv(
        rigid_frame(matrix_to_np(xcache.GetLocalToWorldTransform(body)))
    )
    purposes = [
        UsdGeom.Tokens.default_,
        UsdGeom.Tokens.render,
        UsdGeom.Tokens.proxy,
        UsdGeom.Tokens.guide,  # colliders are usually guides
    ]
    bcache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
    boxes = []
    for path in collider_paths(stage, body_path):
        prim = stage.GetPrimAtPath(path)
        rng = bcache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            continue
        lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
        to_body = inv_body @ matrix_to_np(xcache.GetLocalToWorldTransform(prim))
        cols = to_body[:3, :3]
        scale = np.linalg.norm(cols, axis=0)
        boxes.append(
            (
                cols @ (0.5 * (lo + hi)) + to_body[:3, 3],
                cols / scale,
                0.5 * (hi - lo) * scale,
            )
        )
    return boxes


def box_mass_properties(
    boxes: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], mass: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform-density mass properties of a union of boxes:
    ``(com, principal moments, principal axes as wxyz)``."""
    vols = [8.0 * float(np.prod(h)) for _, _, h in boxes]
    total = sum(vols)
    com = sum(v * c for v, (c, _, _) in zip(vols, boxes)) / total
    inertia = np.zeros((3, 3))
    for v, (c, axes, h) in zip(vols, boxes):
        m = mass * v / total
        hx, hy, hz = h
        own = m / 3.0 * np.diag([hy**2 + hz**2, hx**2 + hz**2, hx**2 + hy**2])
        d = c - com
        inertia += axes @ own @ axes.T + m * (d @ d * np.eye(3) - np.outer(d, d))
    moments, vecs = np.linalg.eigh(inertia)
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] *= -1.0
    return com, moments, matrix_to_quat_wxyz(vecs)


def freeze_mass_properties(
    stage: Usd.Stage, body_path: str, default_density: float = 1000.0
) -> Optional[Tuple[float, np.ndarray]]:
    """Author a body's mass, centre of mass and inertia as they follow from
    all of its colliders (each approximated by its box bound, exact for box
    colliders), so a collider can then be removed without changing how the
    body moves. Returns ``(mass, com in the rigid frame)``."""
    boxes = collider_boxes(stage, body_path)
    if not boxes:
        return None
    body = stage.GetPrimAtPath(body_path)
    api = UsdPhysics.MassAPI.Apply(body)
    mass = api.GetMassAttr().Get() if api.GetMassAttr() else None
    if not mass or mass <= 0:
        density = (api.GetDensityAttr().Get() if api.GetDensityAttr() else None) or (
            default_density
        )
        mass = float(density) * sum(8.0 * float(np.prod(h)) for _, _, h in boxes)
        api.CreateMassAttr(float(mass))
    com, moments, axes = box_mass_properties(boxes, float(mass))
    world = matrix_to_np(UsdGeom.XformCache().GetLocalToWorldTransform(body))
    com_local = np.linalg.inv(world) @ (rigid_frame(world) @ np.append(com, 1.0))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*[float(v) for v in com_local[:3]]))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in moments]))
    api.CreatePrincipalAxesAttr(
        Gf.Quatf(float(axes[0]), Gf.Vec3f(*[float(v) for v in axes[1:]]))
    )
    return float(mass), com


def semantic_labels(prim: Usd.Prim) -> dict:
    """``{instance: [labels]}`` of every UsdSemantics.LabelsAPI on the prim."""
    out = {}
    try:
        from pxr import UsdSemantics
    except ImportError:
        return out
    for schema in prim.GetAppliedSchemas():
        if schema.startswith("SemanticsLabelsAPI:"):
            name = schema.split(":", 1)[1]
            attr = UsdSemantics.LabelsAPI(prim, name).GetLabelsAttr()
            if attr and attr.HasValue():
                out[name] = list(attr.Get())
    return out


# ── writing ───────────────────────────────────────────────────────────────


@dataclass
class PieceWrite:
    """Everything ``write_piece`` needs; points are in the piece frame."""

    path: str
    parts: Sequence[MeshPart]
    pos_parent: np.ndarray  # translation in the parent prim's frame
    quat_parent: np.ndarray  # wxyz in the parent prim's frame
    mass: float
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity_deg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    collision_approximation: str = "convexHull"
    hull_vertex_limit: int = 60  # explicit subset hulls (see mesh.hull_subset)
    physics_material: Optional[str] = None
    contact_offset: Optional[float] = None
    rest_offset: Optional[float] = None
    filtered_pairs: Sequence[str] = ()
    semantic_labels: Optional[dict] = None
    interior_material: Optional[str] = None
    dynamic: bool = True  # False → static collider pieces (no RigidBodyAPI)
    max_depenetration_velocity: Optional[float] = None
    angular_damping: Optional[float] = None
    linear_damping: Optional[float] = None
    custom: Optional[dict] = None  # extra attributes written as customData


def _vt_vec3f(arr: np.ndarray) -> Vt.Vec3fArray:
    return Vt.Vec3fArray.FromNumpy(
        np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 3)
    )


def _vt_vec2f(arr: np.ndarray) -> Vt.Vec2fArray:
    return Vt.Vec2fArray.FromNumpy(
        np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 2)
    )


def write_piece(stage: Usd.Stage, spec: PieceWrite) -> Usd.Prim:
    xform = UsdGeom.Xform.Define(stage, spec.path)
    prim = xform.GetPrim()
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(*[float(v) for v in spec.pos_parent])
    )
    q = [float(v) for v in spec.quat_parent]
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(q[0], q[1], q[2], q[3])
    )
    xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))

    if spec.dynamic:
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb.CreateVelocityAttr(Gf.Vec3f(*[float(v) for v in spec.linear_velocity]))
        rb.CreateAngularVelocityAttr(
            Gf.Vec3f(*[float(v) for v in spec.angular_velocity_deg])
        )
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(max(spec.mass, 1e-6)))
        physx_rb = {
            "physxRigidBody:maxDepenetrationVelocity": spec.max_depenetration_velocity,
            "physxRigidBody:angularDamping": spec.angular_damping,
            "physxRigidBody:linearDamping": spec.linear_damping,
        }
        if any(v is not None for v in physx_rb.values()):
            prim.AddAppliedSchema("PhysxRigidBodyAPI")
            for name, value in physx_rb.items():
                if value is not None:
                    prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(
                        float(value)
                    )
    if spec.filtered_pairs:
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(
            [Sdf.Path(p) for p in spec.filtered_pairs]
        )
    if spec.semantic_labels:
        try:
            from pxr import UsdSemantics

            for name, labels in spec.semantic_labels.items():
                UsdSemantics.LabelsAPI.Apply(prim, name).CreateLabelsAttr().Set(labels)
        except ImportError:
            pass
    if spec.custom:
        for key, value in spec.custom.items():
            prim.SetCustomDataByKey(f"magicsim:cut:{key}", value)

    phys_mat = (
        UsdShade.Material(stage.GetPrimAtPath(spec.physics_material))
        if spec.physics_material
        else None
    )
    interior = (
        UsdShade.Material(stage.GetPrimAtPath(spec.interior_material))
        if spec.interior_material
        else None
    )
    for k, part in enumerate(spec.parts):
        mesh = UsdGeom.Mesh.Define(stage, f"{spec.path}/geom_{k}")
        mprim = mesh.GetPrim()
        mesh.CreatePointsAttr(_vt_vec3f(part.points))
        mesh.CreateFaceVertexCountsAttr(
            Vt.IntArray.FromNumpy(np.full(part.num_faces, 3, dtype=np.int32))
        )
        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(part.faces.reshape(-1).astype(np.int32))
        )
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        lo, hi = part.points.min(axis=0), part.points.max(axis=0)
        mesh.CreateExtentAttr(
            Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())])
        )
        pv_api = UsdGeom.PrimvarsAPI(mprim)
        if part.normals is not None:
            mesh.CreateNormalsAttr(_vt_vec3f(part.normals))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if part.uv is not None:
            pv_api.CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            ).Set(_vt_vec2f(part.uv))
        if part.colors is not None:
            pv_api.CreatePrimvar(
                "displayColor",
                Sdf.ValueTypeNames.Color3fArray,
                UsdGeom.Tokens.faceVarying,
            ).Set(_vt_vec3f(part.colors))
        if part.material:
            mat_prim = stage.GetPrimAtPath(part.material)
            if mat_prim and mat_prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(mprim).Bind(
                    UsdShade.Material(mat_prim)
                )
        if interior and part.cap.any():
            subset = UsdGeom.Subset.CreateGeomSubset(
                mesh,
                "interior",
                UsdGeom.Tokens.face,
                Vt.IntArray.FromNumpy(np.nonzero(part.cap)[0].astype(np.int32)),
                familyName=UsdShade.Tokens.materialBind,
            )
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(interior)
        if spec.collision_approximation == "convexHull":
            # Separate, invisible collider: the exact hull of <= 60 of the
            # part's own points (PhysX would otherwise inflate a big hull).
            hull_pts, hull_faces = hull_subset(part.points, spec.hull_vertex_limit)
            col = UsdGeom.Mesh.Define(stage, f"{spec.path}/collider_{k}")
            col.CreatePointsAttr(_vt_vec3f(hull_pts))
            col.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(len(hull_faces), 3, dtype=np.int32))
            )
            col.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(hull_faces.reshape(-1).astype(np.int32))
            )
            col.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdGeom.Imageable(col).MakeInvisible()
            cprim = col.GetPrim()
            cprim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
            cprim.CreateAttribute(
                "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int
            ).Set(64)
        else:
            cprim = mprim
        UsdPhysics.CollisionAPI.Apply(cprim)
        UsdPhysics.MeshCollisionAPI.Apply(cprim).CreateApproximationAttr(
            spec.collision_approximation
        )
        if spec.contact_offset is not None or spec.rest_offset is not None:
            cprim.AddAppliedSchema("PhysxCollisionAPI")
            for name, value in (
                ("physxCollision:contactOffset", spec.contact_offset),
                ("physxCollision:restOffset", spec.rest_offset),
            ):
                if value is not None:
                    cprim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(
                        float(value)
                    )
        if phys_mat:
            UsdShade.MaterialBindingAPI.Apply(cprim).Bind(
                phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
    return prim


def ensure_color_material(
    stage: Usd.Stage, path: str, color: Iterable[float], roughness: float = 0.6
) -> str:
    """A UsdPreviewSurface material (created once) for cut interiors."""
    prim = stage.GetPrimAtPath(path)
    if prim and prim.IsValid():
        return path
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*[float(c) for c in color])
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return path
