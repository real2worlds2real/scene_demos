"""Isaac Sim 5.1 standalone helpers: app launch, physics scene, stepping, small USD builders.

Only ``isaacsim`` / ``omni`` / ``pxr`` + numpy are used.  Import this module (and call :func:`launch`) before any other
``isaacsim`` / ``pxr`` import: Kit's Python modules exist only once the ``SimulationApp`` is up.

Stepping: one *control tick* = ``decimation`` physics steps (``pre_physics`` callbacks run before each of them: the
place of the differential IK), rendering is asked for explicitly (:meth:`Sim.render`), so the physics never depends on
whether a frame is recorded.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("PURE_DEMOS_ASSETS", ROOT / "assets"))

_APP = None


def launch(headless: bool = True, renderer: str = "RayTracedLighting", width: int = 1280, height: int = 720, gpu: int | None = None):
    """Start Kit.  ``renderer``: ``RayTracedLighting`` (RTX real-time) or ``PathTracing``."""
    global _APP
    if _APP is None:
        from isaacsim import SimulationApp

        settings = {"headless": headless, "renderer": renderer, "width": width,
                    "height": height, "anti_aliasing": 3, "multi_gpu": False}
        if gpu is not None:
            settings.update(active_gpu=gpu, physics_gpu=gpu)
        _APP = SimulationApp(settings)
    return _APP


def app():
    return _APP


# ----------------------------------------------------------------------------- rotations (wxyz, numpy)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(m):
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(np.asarray(m)).as_quat()
    return np.array([w, x, y, z])


def euler_xyz_deg_to_quat(e, intrinsic: bool = False):
    """Euler angles [deg] -> wxyz.  ``intrinsic=False``: rotations about the fixed x, y, z axes in that order
    (Rz Ry Rx); ``True``: about the body's own axes (Rx Ry Rz)."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_euler("XYZ" if intrinsic else "xyz", e, degrees=True).as_quat()
    return np.array([w, x, y, z])


def quat_error_axis_angle(q_des, q_cur):
    """Rotation vector of ``q_des * q_cur^-1`` (the shortest one)."""
    q = quat_mul(q_des, quat_conj(q_cur))
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-9:
        return 2.0 * q[1:]
    return q[1:] / s * (2.0 * math.atan2(s, q[0]))


def slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


# ----------------------------------------------------------------------------- the simulation


class Sim:
    """A stage with one PhysX scene, stepped by hand.

    ``device``: ``cpu`` or ``cuda`` (the GPU pipeline); ``gpu_dynamics``: PhysX GPU dynamics with the CPU pipeline
    (particles need it).  ``physx``: extra ``PhysxSceneAPI`` attributes by their Create... name fragments, e.g.
    ``{"MinPositionIterationCount": 16}``.  ``default_material``: (static, dynamic, restitution) of every collider that
    binds no physics material of its own.
    """

    def __init__(
        self,
        physics_dt: float = 1.0 / 120.0,
        decimation: int = 2,
        device: str = "cpu",
        gpu_dynamics: bool = False,
        solver: str = "TGS",
        enable_ccd: bool = False,
        physx: Optional[dict] = None,
        default_material: Optional[Sequence[float]] = None,
        gravity: float = 9.81,
    ):
        from isaacsim.core.api import World
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        self.physics_dt, self.decimation = float(physics_dt), int(decimation)
        self.control_dt = self.physics_dt * self.decimation
        self.device = device
        self.world = World(
            physics_dt=self.physics_dt,
            rendering_dt=self.control_dt,
            stage_units_in_meters=1.0,
            backend="numpy",
            device="cpu" if device == "cpu" else device,
        )
        self.stage = self.world.stage
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        scene_prim = self.stage.GetPrimAtPath("/physicsScene")
        if not scene_prim.IsValid():
            scene_prim = UsdPhysics.Scene.Define(self.stage, "/physicsScene").GetPrim()
        scene = UsdPhysics.Scene(scene_prim)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(gravity)
        px = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
        px.CreateSolverTypeAttr(solver)
        px.CreateEnableCCDAttr(bool(enable_ccd))
        px.CreateEnableGPUDynamicsAttr(bool(gpu_dynamics or device != "cpu"))
        px.CreateBroadphaseTypeAttr("GPU" if (gpu_dynamics or device != "cpu") else "MBP")
        px.CreateBounceThresholdAttr(0.5)
        px.CreateFrictionOffsetThresholdAttr(0.04)
        px.CreateFrictionCorrelationDistanceAttr(0.025)
        px.CreateEnableStabilizationAttr(False)
        for key, value in (physx or {}).items():
            getattr(px, f"Create{key}Attr")(value)
        self.scene_prim = scene_prim
        if default_material is not None:
            path = "/physicsScene/defaultMaterial"
            UsdShade.Material.Define(self.stage, path)
            mat = UsdPhysics.MaterialAPI.Apply(self.stage.GetPrimAtPath(path))
            mat.CreateStaticFrictionAttr(float(default_material[0]))
            mat.CreateDynamicFrictionAttr(float(default_material[1]))
            mat.CreateRestitutionAttr(float(default_material[2]))
            UsdShade.MaterialBindingAPI.Apply(scene_prim).Bind(
                UsdShade.Material(self.stage.GetPrimAtPath(path)),
                UsdShade.Tokens.weakerThanDescendants,
                "physics",
            )
        self.pre_physics: List[Callable[[], None]] = []
        self.post_physics: List[Callable[[], None]] = []
        self.tick = 0

    def start(self):
        """Play: physics handles exist after this."""
        self.world.reset()

    def step(self):
        """One control tick (``decimation`` physics steps, no rendering)."""
        for _ in range(self.decimation):
            for cb in self.pre_physics:
                cb()
            self.world.step(render=False)
            for cb in self.post_physics:
                cb()
        self.tick += 1

    def render(self):
        self.world.render()

    @property
    def time(self) -> float:
        return self.tick * self.control_dt


# ----------------------------------------------------------------------------- USD builders


def set_pose(prim, pos=None, quat=None, scale=None):
    """Author translate / orient / scale xformOps (wxyz), replacing whatever ops the prim had."""
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    if pos is not None:
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in pos]))
    if quat is not None:
        q = [float(v) for v in quat]
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(q[1], q[2], q[3])))
    if scale is not None:
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in scale]))


def make_color_material(stage, path: str, color, roughness: float = 0.5, metallic: float = 0.0, opacity: float = 1.0):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in color]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if opacity < 1.0:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def make_physics_material(stage, path: str, static_friction: float, dynamic_friction: float, restitution: float = 0.0):
    from pxr import UsdPhysics, UsdShade

    UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(stage.GetPrimAtPath(path))
    api.CreateStaticFrictionAttr(float(static_friction))
    api.CreateDynamicFrictionAttr(float(dynamic_friction))
    api.CreateRestitutionAttr(float(restitution))
    return UsdShade.Material(stage.GetPrimAtPath(path))


def bind_physics_material(prim, material):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def add_box(
    stage,
    path: str,
    size,
    pos,
    quat=(1.0, 0.0, 0.0, 0.0),
    color=None,
    collision: bool = True,
    friction: Optional[Sequence[float]] = None,
    roughness: float = 0.5,
    mass: Optional[float] = None,
):
    """A box of full extents ``size`` centred on ``pos``: static collider by default, a rigid body with ``mass``."""
    from pxr import UsdGeom, UsdPhysics, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    prim = cube.GetPrim()
    set_pose(prim, pos, quat, size)
    if color is not None:
        mat = make_color_material(stage, path + "/Looks/color", color, roughness)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
        if friction is not None:
            bind_physics_material(prim, make_physics_material(stage, path + "/PhysicsMaterial", *friction))
    if mass is not None:
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    return prim


def add_light(stage, path: str, kind: str = "Dome", intensity: float = 1000.0, pos=None, quat=None, **attrs):
    """``kind``: Dome | Rect | Sphere | Distant | Disk.  ``attrs``: e.g. ``width=1.0, height=1.0, texture=...``."""
    from pxr import Sdf, UsdLux

    cls = getattr(UsdLux, f"{kind}Light")
    light = cls.Define(stage, path)
    light.CreateIntensityAttr(float(intensity))
    for key, value in attrs.items():
        if key == "texture":
            light.CreateTextureFileAttr(Sdf.AssetPath(str(value)))
            light.CreateTextureFormatAttr("latlong")
        elif key == "color_temperature":
            light.CreateEnableColorTemperatureAttr(True)
            light.CreateColorTemperatureAttr(float(value))
        else:
            getattr(light, f"Create{key[0].upper() + key[1:]}Attr")(value)
    if pos is not None or quat is not None:
        set_pose(light.GetPrim(), pos, quat)
    return light.GetPrim()


def add_reference(stage, path: str, usd: str, pos=None, quat=None, scale=None):
    from pxr import UsdGeom

    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    prim.GetReferences().AddReference(str(usd))
    if pos is not None or quat is not None or scale is not None:
        set_pose(prim, pos, quat, scale)
    return prim


def add_workbench_frame(stage, path: str, centre=(0.45, 0.0), size=(1.5, 1.2), underside: float = 0.96):
    """Four legs and an apron under a table top (visual only): the tabletop demos' table stands in a room."""
    pieces = []
    for x in (-size[0] / 2 + 0.07, size[0] / 2 - 0.07):
        for y in (-size[1] / 2 + 0.05, size[1] / 2 - 0.05):
            pieces.append(([centre[0] + x, centre[1] + y, underside / 2], [0.055, 0.055, underside], [0.07, 0.075, 0.08]))
    pieces.append(([centre[0], centre[1], underside - 0.045], [size[0] - 0.10, size[1] - 0.06, 0.07], [0.12, 0.13, 0.14]))
    for i, (pos, dims, color) in enumerate(pieces):
        add_box(stage, f"{path}/piece_{i}", dims, pos, color=color, collision=False)


def room_pose(placement: dict, workspace=(0.0, 0.0, 0.0)):
    """Translation and yaw [deg] that bring a room's free-floor anchor under the task workspace."""
    yaw = float(placement.get("yaw_degrees", 0.0))
    if "translation" in placement:
        return [float(v) for v in placement["translation"]], yaw
    anchor = placement["room_anchor"]
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [
        workspace[0] - c * anchor[0] + s * anchor[1],
        workspace[1] - s * anchor[0] - c * anchor[1],
        workspace[2] - anchor[2],
    ], yaw


def add_room(stage, path: str, room_usd: str, placement: dict, workspace=(0.0, 0.0, 0.0), collision: bool = False):
    """Reference a room USD (visual background: its lights and materials come with it) around the task workspace."""
    from pxr import Gf, UsdGeom

    pos, yaw = room_pose(placement, workspace)
    root = UsdGeom.Xform.Define(stage, path)
    root.GetPrim().GetReferences().AddReference(str(Path(room_usd).resolve()))
    xf = UsdGeom.Xformable(root.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddRotateZOp().Set(yaw)
    if not collision:  # the room packages keep their static colliders under <room>/Physics
        physics = stage.GetPrimAtPath(f"{path}/Physics")
        if physics.IsValid():
            physics.SetActive(False)
    return root.GetPrim()
