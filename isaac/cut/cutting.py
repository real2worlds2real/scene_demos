"""Knife cutting for one scene: blade detection, mesh slicing, pieces as new rigid bodies (plain pxr + the cut core).

Per physics step:

* **detect** (post-step): the blade (a thin box in the knife frame, ``Annotation/blade.json``) against every armed
  target's convex hull (``core.blade.blade_section``): ``hit``, ``coverage`` (share of the section's length the blade
  spans), ``depth`` (how far the edge went through the section) and ``clear``.  A target is cut when ``hit``,
  ``coverage >= min_coverage`` and ``depth >= depth`` hold; it is armed only once the blade was clear of it.
* **cut** (pre-step of the next tick): ``core.lineage.cut_body`` slices the target's render meshes in its body frame
  (per-corner UVs / normals carried, caps triangulated), each side is split into connected components, the mass is
  split by volume, and every piece is authored as a rigid body (``core.usd_io.write_piece``: collider = the exact hull
  of <= 60 of the piece's own points, the halves ``kerf`` apart).  The original is parked high above the scene, hidden,
  without gravity (never deleted: other physics handles stay valid).

The blade passes through an UNCUT target (``FilteredPairsAPI`` target body -> blade colliders) but collides with its
pieces (``blade_pushes_pieces``), so the knife can push the halves apart; the kerf is then at least the blade
thickness + 2 mm, so new pieces never overlap the blade still in the cut.

Poses are read from USD: CPU PhysX without Fabric writes every body's transform back each step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .core import usd_io
from .core.blade import BladeSpec, blade_section
from .core.lineage import cut_body
from .core.mesh import MeshPart, body_volume_com, convex_hull, unique_edges


def body_pose(stage, path: str) -> Tuple[np.ndarray, np.ndarray]:
    """World ``(pos, quat wxyz)`` of a prim's rigid frame, from USD."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    world = usd_io.rigid_frame(
        usd_io.matrix_to_np(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    )
    return world[:3, 3].copy(), usd_io.matrix_to_quat_wxyz(world[:3, :3])


def hull_edges(parts: Sequence[MeshPart]) -> np.ndarray:
    points = np.concatenate([p.points for p in parts])
    hull_pts, hull_faces, _, _ = convex_hull(points)
    edges = unique_edges(hull_faces)
    return np.stack([hull_pts[edges[:, 0]], hull_pts[edges[:, 1]]], axis=1)


@dataclass
class Target:
    name: str  # "<object>" or "<object>/piece_<k>"
    source: str
    kind: str  # "object" | "piece"
    prim_path: str
    parts: List[MeshPart]
    hull_edges: np.ndarray  # (E, 2, 3) body frame
    mass: float
    volume: float
    cfg: dict
    armed: bool = False  # the blade has been clear of it


CUTTABLE_DEFAULTS = {
    "kerf": 0.002,
    "min_piece_fraction": 0.005,
    "split_components": True,
    "cap_fallback": "hull",
    "max_depenetration_velocity": 0.5,
    "piece_angular_damping": 0.5,
    "piece_linear_damping": 0.0,
    "blade_pushes_pieces": False,
    "recut": True,
    "interior": None,  # cap look: (r, g, b)
}


class Cutter:
    def __init__(
        self,
        sim,
        knife_path: str,
        blade: dict,
        blade_colliders: Sequence[str],
        depth: float = 0.9,
        min_coverage: float = 0.85,
        rearm_margin: float = 0.005,
        park_height: float = 30.0,
        pieces_root: str = "/World/cut",
        log: Callable[[str], None] = print,
    ):
        self.sim, self.stage, self.log = sim, sim.stage, log
        self.knife_path = knife_path
        self.spec = BladeSpec.from_mapping(blade)
        self.blade_colliders = list(blade_colliders)
        self.depth, self.min_coverage, self.rearm_margin = float(depth), float(min_coverage), float(rearm_margin)
        self.park_height = float(park_height)
        self.pieces_root = pieces_root
        self.targets: Dict[str, Target] = {}
        self.cut_sources: Dict[str, dict] = {}  # object name -> the cut event
        self.readings: Dict[str, dict] = {}
        self._planes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._pending: List[dict] = []
        self._parked: Dict[str, np.ndarray] = {}  # prim path -> park position
        self._serial = 0
        self._steps = 0
        self.events: List[dict] = []
        sim.pre_physics.append(self.apply_pending)
        sim.post_physics.append(self.detect)

    # ------------------------------------------------------------------ setup
    def add_target(self, name: str, body_path: str, mass: float, **cfg) -> Target:
        """Register a rigid body as cuttable (call before the simulation starts: the blade filter is authored)."""
        from pxr import Sdf, UsdPhysics

        full = dict(CUTTABLE_DEFAULTS, **cfg)
        parts, _ = usd_io.read_body_parts(self.stage, body_path)
        if not parts:
            raise ValueError(f"no render geometry under {body_path}")
        volume, _, _ = body_volume_com(parts)
        target = Target(name, name, "object", body_path, parts, hull_edges(parts), float(mass), volume, full)
        self.targets[name] = target
        rel = UsdPhysics.FilteredPairsAPI.Apply(self.stage.GetPrimAtPath(body_path)).CreateFilteredPairsRel()
        rel.SetTargets([Sdf.Path(p) for p in self.blade_colliders])
        return target

    # ------------------------------------------------------------------ queries
    def is_cut(self, name: str) -> bool:
        return name in self.cut_sources

    def pieces(self, source: Optional[str] = None) -> List[Target]:
        return [t for t in self.targets.values() if t.kind == "piece" and (source is None or t.source == source)]

    def piece_poses(self, source: Optional[str] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        return {t.name: body_pose(self.stage, t.prim_path) for t in self.pieces(source)}

    def target_hull(self, name: str) -> Optional[np.ndarray]:
        """World points of a target's hull-edge ends."""
        target = self.targets.get(name)
        if target is None:
            return None
        pos, quat = body_pose(self.stage, target.prim_path)
        pts = target.hull_edges.reshape(-1, 3)
        return pts @ usd_io.quat_wxyz_to_matrix(quat).T + pos

    def request_cut(self, name: str, trigger: str = "command") -> bool:
        """Cut along the blade's current plane (the blade must be in the target)."""
        reading = self.readings.get(name)
        if name not in self.targets or reading is None or not reading["hit"]:
            return False
        self._queue(name, trigger)
        return True

    def _queue(self, name: str, trigger: str) -> None:
        if not any(r["target"] == name for r in self._pending):
            self._pending.append({"target": name, "trigger": trigger})

    # ------------------------------------------------------------------ per physics step
    def detect(self) -> None:
        self.readings = {}
        live = [t for t in self.targets.values() if t.kind == "object" or t.cfg.get("recut", True)]
        if not live:
            return
        kpos, kquat = body_pose(self.stage, self.knife_path)
        f64 = dict(dtype=torch.float64)
        n_edges = max(len(t.hull_edges) for t in live)
        B = len(live)
        ea, eb = torch.zeros((B, n_edges, 3), **f64), torch.zeros((B, n_edges, 3), **f64)
        mask = torch.zeros((B, n_edges), dtype=torch.bool)
        tpos, tquat = torch.zeros((B, 3), **f64), torch.zeros((B, 4), **f64)
        for b, t in enumerate(live):
            e = torch.as_tensor(t.hull_edges, **f64)
            ea[b, : len(e)], eb[b, : len(e)], mask[b, : len(e)] = e[:, 0], e[:, 1], True
            p, q = body_pose(self.stage, t.prim_path)
            tpos[b], tquat[b] = torch.as_tensor(p), torch.as_tensor(q)
        rep = lambda v: torch.as_tensor(np.asarray(v), **f64).unsqueeze(0).repeat(B, *([1] * np.ndim(v)))  # noqa: E731
        out = blade_section(
            rep(kpos), rep(kquat), rep(self.spec.center), rep(self.spec.axes()), rep(self.spec.half_extents),
            tpos, tquat, ea, eb, mask, clear_margin=self.rearm_margin,
        )  # fmt: skip
        for b, t in enumerate(live):
            hit, clear = bool(out["hit"][b]), bool(out["clear"][b])
            reading = {"hit": hit, "clear": clear, "coverage": float(out["coverage"][b]), "depth": float(out["depth"][b])}
            self.readings[t.name] = reading
            self._planes[t.name] = (out["plane_origin"][b].numpy().copy(), out["plane_normal"][b].numpy().copy())
            if clear:
                t.armed = True
            if t.armed and hit and reading["coverage"] >= self.min_coverage and reading["depth"] >= self.depth:
                self._queue(t.name, "auto")

    def apply_pending(self) -> None:
        pending, self._pending = self._pending, []
        for request in pending:
            result = self._execute_cut(request)
            self.events.append(result)
            if result["ok"]:
                self.log(
                    f"[cut] {result['target']} cut ({result['trigger']}): pieces {result['pieces']}, "
                    f"masses {[round(1e3 * m, 1) for m in result['masses']]} g"
                )
            else:
                self.log(f"[cut] cutting {request['target']} failed: {result['reason']}")
        self._steps += 1
        if self._steps % 30 == 0:  # hold the neutralized originals where they are
            for path, park in self._parked.items():
                self._teleport(path, park)

    # ------------------------------------------------------------------ the cut
    def _execute_cut(self, request: dict) -> dict:
        base = {"target": request["target"], "trigger": request["trigger"], "tick": self.sim.tick}
        target = self.targets.get(request["target"])
        if target is None:
            return dict(base, ok=False, reason="gone")
        measured = self._planes.get(target.name)
        if measured is None:
            return dict(base, ok=False, reason="no blade plane")
        origin, normal = (np.asarray(v, dtype=np.float64) for v in measured)
        norm = float(np.linalg.norm(normal))
        if not norm > 1e-9:
            return dict(base, ok=False, reason="degenerate plane")
        normal = normal / norm
        cfg = target.cfg
        pieces, result = cut_body(target.parts, origin, normal, cfg)
        if not result.is_cut:
            return dict(base, ok=False, reason="plane misses the body")
        total = sum(p[3] for p in pieces)
        keep = [p for p in pieces if p[3] >= cfg["min_piece_fraction"] * total]
        if not any(p[0] > 0 for p in keep) or not any(p[0] < 0 for p in keep):
            return dict(base, ok=False, reason="sliver")

        pos_w, quat_w = body_pose(self.stage, target.prim_path)
        rot_w = usd_io.quat_wxyz_to_matrix(quat_w)
        normal_w = rot_w @ normal
        kerf = float(cfg["kerf"])
        pushes = bool(cfg.get("blade_pushes_pieces"))
        if pushes:  # leave 1 mm between each new piece and the blade
            kerf = max(kerf, 2.0 * self.spec.half_extents[1] + 0.002)
        keep_volume = sum(p[3] for p in keep)
        phys = usd_io.collider_physics(self.stage, self.targets[target.source].prim_path if target.source in self.targets
                                       else target.prim_path)  # fmt: skip
        interior = None
        if cfg.get("interior") is not None:
            interior = usd_io.ensure_color_material(
                self.stage, f"{self.pieces_root}/Looks/{target.source}_interior", cfg["interior"]
            )
        created = []
        for side, component, group, volume, com in keep:
            self._serial += 1  # never reuse a prim path: a body re-defined at a deleted path is frozen on CPU
            path = f"{self.pieces_root}/{target.source}/piece_{self._serial}"
            local_parts = [p.transformed(np.eye(3), -com) for p in group]
            center_w = pos_w + rot_w @ com + side * 0.5 * kerf * normal_w
            mass = target.mass * volume / max(keep_volume, 1e-12)
            usd_io.write_piece(
                self.stage,
                usd_io.PieceWrite(
                    path=path,
                    parts=local_parts,
                    pos_parent=center_w,
                    quat_parent=quat_w,
                    mass=mass,
                    physics_material=self._physics_material.get(target.source) or phys["physics_material"],
                    contact_offset=phys["contact_offset"],
                    rest_offset=phys["rest_offset"],
                    filtered_pairs=[] if pushes else self.blade_colliders,
                    interior_material=interior,
                    max_depenetration_velocity=cfg.get("max_depenetration_velocity"),
                    angular_damping=cfg.get("piece_angular_damping"),
                    linear_damping=cfg.get("piece_linear_damping"),
                    custom={"source": target.source},
                ),
            )
            created.append(
                Target(f"{target.source}/piece_{self._serial}", target.source, "piece", path, local_parts,
                       hull_edges(local_parts), mass, volume, cfg)  # fmt: skip
            )
        self._retire(target)
        for piece in created:
            self.targets[piece.name] = piece
        self.cut_sources[target.source] = dict(base, pieces=[p.name for p in created])
        return dict(
            base,
            ok=True,
            pieces=[p.name for p in created],
            masses=[float(p.mass) for p in created],
            origin=(pos_w + rot_w @ origin).tolist(),
            normal=normal_w.tolist(),
        )

    _physics_material: Dict[str, str] = {}

    def set_piece_physics_material(self, source: str, material_path: str) -> None:
        self._physics_material = dict(self._physics_material, **{source: material_path})

    def _retire(self, target: Target) -> None:
        from pxr import UsdGeom

        self.targets.pop(target.name, None)
        self.readings.pop(target.name, None)
        prim = self.stage.GetPrimAtPath(target.prim_path)
        if target.kind == "piece":
            self.stage.RemovePrim(target.prim_path)
            return
        # the original: hidden, weightless, parked high above the scene (never deleted or deactivated)
        UsdGeom.Imageable(prim).MakeInvisible()
        prim.AddAppliedSchema("PhysxRigidBodyAPI")
        from pxr import Sdf

        prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
        park = np.array([0.4 * len(self._parked) - 0.8, 0.0, self.park_height])
        self._parked[target.prim_path] = park
        self._teleport(target.prim_path, park)

    def _teleport(self, path: str, position: np.ndarray) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics

        prim = self.stage.GetPrimAtPath(path)
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(Gf.Vec3d(*[float(v) for v in position]))
                break
        rb = UsdPhysics.RigidBodyAPI(prim)
        rb.CreateVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        rb.CreateAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
