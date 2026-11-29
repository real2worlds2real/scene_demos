"""The sand scene: a tray of PhysX PBD grains on a table, the goal marker, and how the grains are read.

The bed: ``nx x ny x nz`` grains (75 x 75 x 3 = 16 875) of 3.2 mm diameter on a 4 mm lattice, one PBD particle set
(``fluid=False``, self-colliding) of one particle system; CPU pipeline with GPU dynamics, no Fabric: PhysX writes the
grain positions back to the point instancer.  The tray is a floor plate and four walls, static boxes (bare triangle-mesh
colliders hang the PBD solver, boxes are fine).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np

from common import sim as S
from . import sand_bed as sb

MARKER_COLOR = (0.10, 0.85, 0.25)
SURFACE = (0.9, 0.8, 0.0)  # table / tray friction (static, dynamic, restitution)


@dataclass
class SandCfg:
    center: Tuple[float, float] = (0.53, 0.0)  # tray centre
    floor_z: float = 1.01  # tray floor, top face
    bed_xy: Tuple[float, float] = (0.30, 0.30)
    bed_h: float = 0.012  # nominal bed depth: the reference of the cost
    hmap_dx: float = 0.004  # height-map cell = the lattice spacing
    spacing: float = 0.004
    n_xyz: Tuple[int, int, int] = (75, 75, 3)
    z0: float = 1.013  # centre of the lowest layer: floor + solid rest offset 1.6 mm + 1.4 mm
    particle_radius: float = 0.0016  # the grains drawn
    color: Tuple[float, float, float] = (0.86, 0.74, 0.52)
    # particle system (the verified 8 mm sand with every length x 0.2)
    particle_contact_offset: float = 0.002
    contact_offset: float = 0.003
    rest_offset: float = 0.0016
    fluid_rest_offset: float = 0.0016
    solid_rest_offset: float = 0.0016
    max_velocity: float = 10.0
    # PBD material
    cohesion: float = 0.2
    friction: float = 0.75
    damping: float = 0.1
    adhesion: float = 0.0
    particle_adhesion_scale: float = 0.5
    particle_friction_scale: float = 0.75
    particle_mass: float = 8.0e-6

    @property
    def grid(self) -> sb.SandGrid:
        return sb.SandGrid(center=self.center, bed_xy=self.bed_xy, dx=self.hmap_dx, bed_h=self.bed_h)


def build_tray(stage, path: str, cfg: SandCfg) -> None:
    """Floor 0.42 x 0.42 x 0.01 m (top at ``floor_z``) and four walls: inner faces 1 mm outside the bed, 2 cm thick,
    4 cm above the floor top."""
    cx, cy = cfg.center
    fz = cfg.floor_z
    S.add_box(stage, f"{path}/floor", (0.42, 0.42, 0.01), (cx, cy, fz - 0.005), color=(0.10, 0.10, 0.12), friction=SURFACE)
    wall = (0.30, 0.30, 0.34)
    for i, (dx, dy, sx, sy) in enumerate(
        [(0.161, 0.0, 0.02, 0.342), (-0.161, 0.0, 0.02, 0.342), (0.0, 0.161, 0.302, 0.02), (0.0, -0.161, 0.302, 0.02)]
    ):
        S.add_box(stage, f"{path}/wall_{i}", (sx, sy, 0.04), (cx + dx, cy + dy, fz + 0.02), color=wall, friction=SURFACE)


class SandBed:
    def __init__(self, stage, prim_path: str, cfg: SandCfg):
        self.stage, self.prim_path, self.cfg = stage, prim_path, cfg
        self.instancer_path = f"{prim_path}/particles"
        self.system_path = f"{prim_path}/particle_system"

    def lattice(self) -> np.ndarray:
        """Initial grain positions (world): the lattice centred on the tray in x, y, lowest layer at ``z0``."""
        c = self.cfg
        nx, ny, nz = c.n_xyz
        x = c.center[0] + (np.arange(nx) - 0.5 * (nx - 1)) * c.spacing
        y = c.center[1] + (np.arange(ny) - 0.5 * (ny - 1)) * c.spacing
        z = c.z0 + np.arange(nz) * c.spacing
        g = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
        return g.astype(np.float32)

    def build(self) -> None:
        from omni.physx.scripts import particleUtils, physicsUtils
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdShade, Vt

        stage, c = self.stage, self.cfg
        UsdGeom.Xform.Define(stage, self.prim_path)
        ps = PhysxSchema.PhysxParticleSystem.Define(stage, self.system_path)
        ps.CreateSimulationOwnerRel().SetTargets(["/physicsScene"])
        ps.CreateParticleContactOffsetAttr().Set(c.particle_contact_offset)
        ps.CreateContactOffsetAttr().Set(c.contact_offset)
        ps.CreateRestOffsetAttr().Set(c.rest_offset)
        ps.CreateFluidRestOffsetAttr().Set(c.fluid_rest_offset)
        ps.CreateSolidRestOffsetAttr().Set(c.solid_rest_offset)
        ps.CreateMaxVelocityAttr().Set(c.max_velocity)
        mat_path = Sdf.Path(f"{self.prim_path}/particleMaterial")
        particleUtils.add_pbd_particle_material(
            stage=stage,
            path=mat_path,
            adhesion=c.adhesion,
            cohesion=c.cohesion,
            particle_adhesion_scale=c.particle_adhesion_scale,
            particle_friction_scale=c.particle_friction_scale,
            friction=c.friction,
            damping=c.damping,
            gravity_scale=1.0,
        )
        physicsUtils.add_physics_material_to_prim(stage, ps.GetPrim(), mat_path)
        pts = self.lattice()
        particleUtils.add_physx_particleset_pointinstancer(
            stage=stage,
            path=Sdf.Path(self.instancer_path),
            positions=Vt.Vec3fArray.FromNumpy(pts),
            velocities=Vt.Vec3fArray.FromNumpy(np.zeros_like(pts)),
            particle_system_path=Sdf.Path(self.system_path),
            self_collision=True,
            fluid=False,
            particle_group=0,
            particle_mass=c.particle_mass,
            density=0.0,
        )
        inst = UsdGeom.PointInstancer.Get(stage, self.instancer_path)
        proto_path = Sdf.Path(self.instancer_path).AppendChild("particlePrototype0")
        proto = UsdGeom.Sphere.Get(stage, proto_path)
        if not proto:
            proto = UsdGeom.Sphere.Define(stage, proto_path)
            inst.GetPrototypesRel().SetTargets([proto_path])
            inst.GetProtoIndicesAttr().Set([0] * len(pts))
        proto.CreateRadiusAttr().Set(c.particle_radius)
        mat = S.make_color_material(stage, f"{self.prim_path}/Looks/sand", c.color, roughness=0.9)
        UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
        proto.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*c.color)])

    def points(self) -> np.ndarray:
        """World positions ``(n, 3)`` of the grains."""
        from pxr import UsdGeom

        prim = self.stage.GetPrimAtPath(self.instancer_path)
        local = np.asarray(UsdGeom.PointInstancer(prim).GetPositionsAttr().Get(), dtype=np.float64).reshape(-1, 3)
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        return sb.apply_matrix(local, m)


def author_marker(stage, path: str, strokes: Sequence[np.ndarray], z: float, width: float = 0.003,
                  color=MARKER_COLOR, style: str = "strips") -> None:  # fmt: skip
    """The visual-only goal marker: the centre lines of the strokes just above the sand.  ``curve``: linear BasisCurves
    (the original); ``strips``: a thin flat box per piece (renders the same in every renderer)."""
    from pxr import Gf, UsdGeom, Vt

    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)
    if style == "curve":
        curves = UsdGeom.BasisCurves.Define(stage, path)
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curves.CreateDisplayColorPrimvar("constant").Set([Gf.Vec3f(*color)])
        curves.CreateCurveVertexCountsAttr(Vt.IntArray([len(st) for st in strokes]))
        curves.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for st in strokes for x, y in st]))
        curves.CreateWidthsAttr(Vt.FloatArray([float(width)]))
        return
    UsdGeom.Xform.Define(stage, path)
    k = 0
    for st in strokes:
        for a, b in zip(st[:-1], st[1:]):
            d = np.asarray(b, float) - np.asarray(a, float)
            mid = 0.5 * (np.asarray(a, float) + np.asarray(b, float))
            cube = UsdGeom.Cube.Define(stage, f"{path}/seg_{k:03d}")
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(float(mid[0]), float(mid[1]), float(z)))
            cube.AddRotateZOp().Set(float(np.degrees(np.arctan2(d[1], d[0]))))
            cube.AddScaleOp().Set(Gf.Vec3f(float(np.linalg.norm(d)) + width, float(width), 0.0006))
            cube.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*color)])
            k += 1
