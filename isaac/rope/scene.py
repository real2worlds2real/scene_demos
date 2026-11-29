"""The rope scene: a PhysX capsule-chain rope on a table, its goal marker, and how the rope is read.

The rope is ``num_links`` rigid capsules (a ``PointInstancer`` of one capsule prototype) joined by D6 joints (a
``PhysxPhysicsJointInstancer``): translations and twist locked, the two swing axes limited to ``cone_angle_limit`` with a
(weak) damping drive.  CPU PhysX only, no Fabric: the physics writes the capsule positions back to the instancer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from common import letters
from . import rope_shape as rs

MARKER_COLOR = (0.10, 0.75, 0.25)


@dataclass
class RopeCfg:
    rope_length: float = 0.675  # num_links * (seg_len + link_radius): NOT the length of the centreline
    num_links: int = 27
    link_radius: float = 0.005
    cone_angle_limit: float = 110.0  # deg
    stiffness: float = 0.0  # limp: no bend spring
    damping: float = 1.0e-6
    density: float = 1000.0  # kg/m^3: 1.5 g per capsule (a 0.15 g link is flung out of the fingers)
    contact_offset: float = 0.003
    static_friction: float = 1.0
    dynamic_friction: float = 1.0
    restitution: float = 0.0
    color: Tuple[float, float, float] = (0.93, 0.42, 0.12)

    @property
    def half_length(self) -> float:
        return 0.5 * self.rope_length / self.num_links

    @property
    def radius(self) -> float:
        return min(self.link_radius, 0.9 * self.half_length)

    @property
    def separation(self) -> float:
        """Distance between consecutive capsule centres = the segment length of the centreline."""
        return 2.0 * self.half_length - self.radius


class ChainRope:
    def __init__(self, stage, prim_path: str, cfg: RopeCfg):
        self.stage, self.prim_path, self.cfg = stage, prim_path, cfg
        self.instancer_path = f"{prim_path}/rigidBodyInstancer"
        self.joint_path = f"{prim_path}/jointInstancer"

    def build(self, pos: Sequence[float], yaw_deg: float) -> None:
        """(Re)build the chain lying straight through ``pos`` along the direction ``yaw_deg`` (about z)."""
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        from common import sim as S

        stage, cfg = self.stage, self.cfg
        for path in (self.instancer_path, self.joint_path):
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)
        UsdGeom.Xform.Define(stage, self.prim_path)
        n, half, radius, sep = cfg.num_links, cfg.half_length, cfg.radius, cfg.separation
        inst = UsdGeom.PointInstancer.Define(stage, self.instancer_path)
        yaw = np.radians(yaw_deg)
        S.set_pose(inst.GetPrim(), pos, (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)), (1.0, 1.0, 1.0))

        # the capsule prototype: visual, collider, rigid body, mass
        cap_path = f"{self.instancer_path}/capsulePrototype"
        cap = UsdGeom.Capsule.Define(stage, cap_path)
        cap.CreateHeightAttr(half)
        cap.CreateRadiusAttr(radius)
        cap.CreateAxisAttr("X")
        prim = cap.GetPrim()
        mat = S.make_color_material(stage, f"{cap_path}/Looks/color_material", cfg.color)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr().Set(float(cfg.density))
        col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        col.CreateRestOffsetAttr().Set(0.0)
        col.CreateContactOffsetAttr().Set(float(cfg.contact_offset))
        pm_path = f"{self.prim_path}/PhysicsMaterial"
        if not stage.GetPrimAtPath(pm_path).IsValid():
            S.make_physics_material(stage, pm_path, cfg.static_friction, cfg.dynamic_friction, cfg.restitution)
        S.bind_physics_material(prim, UsdShade.Material(stage.GetPrimAtPath(pm_path)))

        x0 = -n * sep * 0.5
        inst.GetPrototypesRel().AddTarget(cap_path)
        inst.GetProtoIndicesAttr().Set([0] * n)
        inst.GetPositionsAttr().Set([Gf.Vec3f(x0 + i * sep, 0, 0) for i in range(n)])
        inst.GetOrientationsAttr().Set([Gf.Quath(1.0, 0.0, 0.0, 0.0)] * n)

        # the joint prototype: a D6 with locked translations and twist, limited swing with a damping drive
        ji = PhysxSchema.PhysxPhysicsJointInstancer.Define(stage, self.joint_path)
        jp_path = f"{self.joint_path}/jointPrototype"
        d6 = UsdPhysics.Joint.Define(stage, jp_path).GetPrim()
        for dof in ("transX", "transY", "transZ", "rotX"):
            lim = UsdPhysics.LimitAPI.Apply(d6, dof)
            lim.CreateLowAttr(1.0)
            lim.CreateHighAttr(-1.0)
        for dof in ("rotY", "rotZ"):
            lim = UsdPhysics.LimitAPI.Apply(d6, dof)
            lim.CreateLowAttr(-cfg.cone_angle_limit)
            lim.CreateHighAttr(cfg.cone_angle_limit)
            drive = UsdPhysics.DriveAPI.Apply(d6, dof)
            drive.CreateTypeAttr("force")
            drive.CreateDampingAttr(cfg.damping)
            drive.CreateStiffnessAttr(cfg.stiffness)
        jx = half - 0.5 * radius
        ji.GetPhysicsPrototypesRel().AddTarget(jp_path)
        ji.GetPhysicsProtoIndicesAttr().Set([0] * (n - 1))
        ji.GetPhysicsBody0sRel().SetTargets([self.instancer_path])
        ji.GetPhysicsBody0IndicesAttr().Set(list(range(n - 1)))
        ji.GetPhysicsLocalPos0sAttr().Set([Gf.Vec3f(jx, 0, 0)] * (n - 1))
        ji.GetPhysicsLocalRot0sAttr().Set([Gf.Quath(1.0)] * (n - 1))
        ji.GetPhysicsBody1sRel().SetTargets([self.instancer_path])
        ji.GetPhysicsBody1IndicesAttr().Set(list(range(1, n)))
        ji.GetPhysicsLocalPos1sAttr().Set([Gf.Vec3f(-jx, 0, 0)] * (n - 1))
        ji.GetPhysicsLocalRot1sAttr().Set([Gf.Quath(1.0)] * (n - 1))

    def capsule_positions(self) -> np.ndarray:
        """World positions ``(num_links, 3)`` of the capsule centres."""
        from pxr import Gf, UsdGeom

        prim = self.stage.GetPrimAtPath(self.instancer_path)
        local = UsdGeom.PointInstancer(prim).GetPositionsAttr().Get()
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        return np.array([list(m.Transform(Gf.Vec3d(*[float(v) for v in p]))) for p in local], dtype=np.float64)

    def nodes3(self) -> np.ndarray:
        """Centreline nodes ``(num_links + 1, 3)``: the midpoints of consecutive capsule centres plus the two ends."""
        centers = self.capsule_positions()
        if len(centers) != self.cfg.num_links:
            raise RuntimeError(f"the rope chain has {len(centers)} capsules, expected {self.cfg.num_links}")
        return rs.nodes_from_capsule_centers(centers)


class RestTracker:
    """At rest: no node moved more than ``speed`` [m] between two consecutive ticks, ``ticks`` ticks in a row."""

    def __init__(self, speed: float, ticks: int):
        self.speed, self.ticks = float(speed), int(ticks)
        self.reset()

    def reset(self) -> None:
        self.prev: Optional[np.ndarray] = None
        self.quiet = 0

    def update(self, nodes: np.ndarray) -> bool:
        nodes = np.asarray(nodes, dtype=np.float64)
        prev, self.prev = self.prev, nodes.copy()
        if prev is None or prev.shape != nodes.shape:
            self.quiet = 0
        else:
            self.quiet = self.quiet + 1 if float(np.abs(nodes - prev).max()) < self.speed else 0
        return self.at_rest

    @property
    def at_rest(self) -> bool:
        return self.quiet >= self.ticks


def make_target(letter: str, center, n_seg: int, seg_len: float, yaw: float) -> np.ndarray:
    """Letter polyline ``(M, 2)`` whose arc length is the rope's ``n_seg * seg_len``, centred on ``center``."""
    return letters.rope_target(letter, (float(center[0]), float(center[1])), n_seg * seg_len, yaw)


def author_marker(stage, path: str, target_xy: np.ndarray, z: float, n_points: int = 96, width: float = 0.014,
                  color=MARKER_COLOR, style: str = "strips") -> None:  # fmt: skip
    """The visual-only goal marker: the letter on the table.  ``curve``: one linear BasisCurves; ``strips``: a thin
    flat box per segment (renders the same in every renderer)."""
    from pxr import Gf, UsdGeom, Vt

    xy = letters.resample(np.asarray(target_xy, dtype=np.float64)[:, :2], int(n_points))
    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)
    if style == "curve":
        pts = np.column_stack([xy, np.full(len(xy), float(z))]).astype(np.float32)
        curves = UsdGeom.BasisCurves.Define(stage, path)
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateCurveVertexCountsAttr(Vt.IntArray([len(pts)]))
        curves.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
        curves.CreateWidthsAttr(Vt.FloatArray([float(width)]))
        curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curves.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*color)])
        return
    UsdGeom.Xform.Define(stage, path)
    thickness = 0.0006
    d = np.diff(xy, axis=0)
    mid, yaw, length = 0.5 * (xy[1:] + xy[:-1]), np.degrees(np.arctan2(d[:, 1], d[:, 0])), np.linalg.norm(d, axis=1)
    for i in range(len(mid)):
        cube = UsdGeom.Cube.Define(stage, f"{path}/seg_{i:03d}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(float(mid[i][0]), float(mid[i][1]), float(z) + 0.5 * thickness))
        cube.AddRotateZOp().Set(float(yaw[i]))
        cube.AddScaleOp().Set(Gf.Vec3f(float(length[i]) + 0.5 * width, float(width), thickness))
        cube.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*color)])
