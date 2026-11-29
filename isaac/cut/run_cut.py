"""Cucumber cutting demo: a Franka takes the chef's knife from a rack, cuts the scanned cucumber on the board in two,
pushes the halves apart with the blade and puts the knife into the second rack.

    ./run.sh cut/run_cut.py                 # plain scene, RTX real-time
    ./run.sh cut/run_cut.py --room          # in the green terrazzo kitchen, path traced
    ./run.sh cut/run_cut.py --gui

Scene (world frame, z up): robot base at (0, 0, 1.0), walnut table top at z = 1.01, board at (0.46, 0), the cucumber on
it lying along y, pick rack at (0.30, -0.36), place rack at (0.30, +0.36).  CPU PhysX at 120 Hz, control at 60 Hz.

The cut is real geometry: the blade box is tested against the cucumber's hull every physics step and, once the edge
is 80 % through, the scanned mesh is sliced along the blade plane into two capped halves (UVs kept) that become rigid
bodies (``cut/cutting.py``).  The arm is driven by differential IK through Cartesian waypoints (``common/franka.py``);
the knife is held by finger friction only.

Outputs (``--out``, default ``out/cut[_room]``): ``demo.mp4``, ``final.png``, ``report.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ROOM = {
    "usd": "rooms/green_terrazzo_kitchen/scene.usda",
    "placement": {"room_anchor": [3.6499999761581425, 4.178608465194703, 0.0], "yaw_degrees": 270.0},
    "workspace": [0.0, 0.0, 0.0],
}
CAMERA = {"pos": [1.5, -1.3, 1.88], "euler": [58.392497753751115, 36.99400623340493, 20.319404328573356]}

INIT_Q = {
    "panda_joint1": 0.0, "panda_joint2": -0.785, "panda_joint3": 0.0, "panda_joint4": -2.356, "panda_joint5": 0.0,
    "panda_joint6": 1.571, "panda_joint7": 0.785, "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04,
}  # fmt: skip

CUT = dict(  # the Cut skill's numbers
    hover_clearance=0.07, approach_clearance=0.02, edge_stop=0.004, blade_point=-0.3, cut_offset=0.25,
    yaw_jitter_deg=15.0, elongation=1.3, separate_distance=0.04, approach_speed=0.2, turn_speed=1.2,
    lower_speed=0.06, plunge_speed=0.04, separate_speed=0.03, lift_speed=0.08, settle_steps=15, dwell_steps=20,
    min_ramp_steps=10, drop_tolerance=0.03,
)  # fmt: skip
GRASP = dict(pre_grasp_offset=0.15, retrieval_offset=0.25, speed=0.40, descend_speed=0.15, close_ticks=30)
PLACE = dict(pre_place_offset=0.12, retreat_offset=0.30, release_clearance=0.004, settle=15, speed=0.30, descend_speed=0.08)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--room", action="store_true", help="film inside the kitchen (path traced)")
    ap.add_argument("--room-usd", type=Path, default=None)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--camera", type=Path, help="JSON camera keys, at the 30 fps capture clock.")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--resolution", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--max-ticks", type=int, default=6000, help="control ticks (60 Hz)")
    ap.add_argument("--cut-at", type=float, default=None,
                    help="where along the cucumber to cut, -1 .. 1 of cut_offset x half length (default: as the original draw)")  # fmt: skip
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    out = args.out or ROOT / "out" / f"cut{'_room' if args.room else ''}"
    out.mkdir(parents=True, exist_ok=True)

    from common import sim as S

    app = S.launch(headless=not args.gui, renderer="PathTracing" if args.room else "RayTracedLighting",
                   width=args.resolution[0], height=args.resolution[1], gpu=args.gpu)  # fmt: skip
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    from common import recorder as R
    from common.franka import Franka
    from cut.cutting import Cutter, body_pose

    A = S.ASSETS / "cut"
    sim = S.Sim(physics_dt=1.0 / 120.0, decimation=2, device="cpu", solver="TGS", default_material=(1.0, 1.0, 0.0))
    stage = sim.stage
    dt = sim.control_dt

    # ------------------------------------------------------------------ scene
    def colliders_of(prim):
        return [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]

    def add_object(path, usd, pos, mass=None, friction=(0.5, 0.5, 0.0), approximation="convexHull"):
        """Reference an asset; meshes become colliders unless the asset brings its own; ``mass``: a rigid body."""
        prim = S.add_reference(stage, path, str(usd), pos=pos, quat=(1.0, 0.0, 0.0, 0.0))
        if not colliders_of(prim):
            for p in Usd.PrimRange(prim):
                if p.IsA(UsdGeom.Mesh):
                    UsdPhysics.CollisionAPI.Apply(p)
                    UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(approximation)
        material = S.make_physics_material(stage, f"/World/PhysicsMaterials/{path.split('/')[-1]}", *friction)
        for p in colliders_of(prim):
            S.bind_physics_material(p, material)
        if mass is not None:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
        return prim, str(material.GetPath())

    add_object("/World/table", A / "table/visual.usdc", (0.2, 0.0, 0.0), friction=(1.0, 0.8, 0.0), approximation="none")
    add_object("/World/board", A / "board/visual.usdc", (0.46, 0.0, 1.022), mass=2.0, friction=(0.9, 0.7, 0.0))
    add_object("/World/knife_rack_1", A / "knife_rack/Object.usd", (0.3, -0.36, 1.012), mass=1.5, friction=(1.0, 0.8, 0.0))
    add_object("/World/knife_rack_2", A / "knife_rack/Object.usd", (0.3, 0.36, 1.012), mass=1.5, friction=(1.0, 0.8, 0.0))
    add_object("/World/knife", A / "knife/Object.usdc", (0.215, -0.36, 1.0765), mass=0.15, friction=(1.2, 1.0, 0.0))
    _, cucumber_material = add_object("/World/cucumber", A / "cucumber/visual.usdc", (0.46, 0.0, 1.06), mass=0.12,
                                      friction=(0.9, 0.7, 0.0))  # fmt: skip

    cam_quat = S.euler_xyz_deg_to_quat(CAMERA["euler"], intrinsic=True)
    if args.room:
        R.apply_render_settings(R.ROOM_RENDER_SETTINGS)
        S.add_room(stage, "/World/Room", args.room_usd or S.ASSETS / ROOM["usd"], ROOM["placement"], ROOM["workspace"])
        S.add_light(stage, "/World/Lights/dome", "Dome", 180.0)
    else:
        hdr = S.ASSETS / "hdr" / "kloofendal_48d_partly_cloudy_4k.hdr"
        S.add_light(stage, "/World/Lights/dome", "Dome", 1000.0, **({"texture": hdr} if hdr.exists() else {}))
        S.add_box(stage, "/World/floor", (8.0, 8.0, 0.02), (0.0, 0.0, -0.01), color=(0.35, 0.36, 0.38), collision=False)
    S.add_light(stage, "/World/Lights/key", "Rect", 900.0 if args.room else 2500.0, pos=(0.35, -0.1, 2.35), width=1.2,
                height=1.0, color_temperature=5200.0)  # fmt: skip
    cam = R.add_camera(stage, "/World/Camera", CAMERA["pos"], quat=cam_quat, focal_length=22.0, horizontal_aperture=36.0,
                       vertical_aperture=20.25, clipping=(0.02, 80.0), focus_distance=1.911)  # fmt: skip

    robot = Franka(sim, "/World/Franka", base_pos=(0.0, 0.0, 1.0), init_q=INIT_Q)

    def log(msg):
        print(f"[{sim.tick:5d}] {msg}", flush=True)

    blade = json.loads((A / "knife/Annotation/blade.json").read_text())
    grasp_k = np.array(json.loads((A / "knife/Annotation/grasp_pose.json").read_text())["functional_grasp"]["handle"][0])
    slot_r = np.array(json.loads((A / "knife_rack/Annotation/knife_slot.json").read_text())["knife_pose"])
    cutter = Cutter(sim, "/World/knife", blade, ["/World/knife/collisions/" + c for c in blade["colliders"]],
                    depth=0.8, min_coverage=0.85, log=log)  # fmt: skip
    cutter.add_target("cucumber", "/World/cucumber", mass=0.12, kerf=0.004, interior=(0.85, 0.92, 0.62),
                      blade_pushes_pieces=True, recut=False)  # fmt: skip
    cutter.set_piece_physics_material("cucumber", cucumber_material)

    rec = R.Recorder(sim, str(cam.GetPath()), out / "demo.mp4", args.resolution, fps=30, enabled=not args.no_video, camera_keys=args.camera)
    sim.start()
    robot.initialize()
    robot.hold()
    rec.warmup(180 if args.room else 40)

    # ------------------------------------------------------------------ poses (pos + wxyz, numpy)
    def compose(a, b):
        return np.concatenate([a[:3] + S.quat_to_mat(a[3:7]) @ b[:3], S.quat_mul(a[3:7], b[3:7])])

    def invert(a):
        qi = S.quat_conj(a[3:7])
        return np.concatenate([-(S.quat_to_mat(qi) @ a[:3]), qi])

    def pose7(path):
        p, q = body_pose(stage, path)
        return np.concatenate([p, q])

    def knife_pose():
        return pose7("/World/knife")

    def rack_slot(rack):
        return compose(pose7(rack), slot_r)

    def knife_in_rack(rack, pos_tol=0.02, rot_tol_deg=15.0):
        slot, knife = rack_slot(rack), knife_pose()
        err = float(np.linalg.norm(knife[:3] - slot[:3]))
        ang = math.degrees(2.0 * math.acos(min(1.0, abs(float(knife[3:7] @ slot[3:7])))))
        return err <= pos_tol and ang <= rot_tol_deg, err, ang

    def live_t_e2o():
        return compose(invert(robot.hand_pose7()), knife_pose())

    def smooth(t):
        return t * t * (3.0 - 2.0 * t)

    def ticks(distance, speed, min_steps=10):
        return max(min_steps, int(math.ceil(distance / max(speed, 1e-6) / dt)))

    closed = [False]

    def move_hand(goal, speed, tol=0.004, wait=90):
        """Smooth-step ramp of the hand target to ``goal`` (pose7), then wait until the hand is there."""
        start = np.concatenate([robot.target_pos, robot.target_quat]) if robot.target_pos is not None else robot.hand_pose7()
        n = ticks(float(np.linalg.norm(goal[:3] - start[:3])), speed)
        for i in range(n):
            t = smooth((i + 1) / n)
            robot.set_target(start[:3] + t * (goal[:3] - start[:3]), S.slerp(start[3:7], goal[3:7], t), closed[0])
            yield
        for _ in range(wait):
            if np.linalg.norm(robot.hand_pose()[0] - goal[:3]) < tol:
                break
            yield

    def idle(n):
        for _ in range(n):
            robot.gripper_closed = closed[0]
            yield

    def up(pose, dz):
        out_ = pose.copy()
        out_[2] += dz
        return out_

    # ------------------------------------------------------------------ the task
    state = {"stage": "init", "plan": {}, "fail": None}

    def fail(reason):
        state["fail"] = reason
        log(f"failed: {reason}")

    def grasp():
        """Top-down pinch of the handle at the annotated grasp pose: approach above, descend, close, lift."""
        state["stage"] = "grasp"
        slot_z = rack_slot("/World/knife_rack_1")[2]
        g = compose(knife_pose(), grasp_k)
        closed[0] = False
        yield from move_hand(up(g, GRASP["pre_grasp_offset"]), GRASP["speed"])
        yield from move_hand(g, GRASP["descend_speed"], tol=0.002)
        closed[0] = True
        yield from idle(GRASP["close_ticks"])
        yield from move_hand(up(g, GRASP["retrieval_offset"]), GRASP["descend_speed"])
        state["stage"] = "settle"
        yield from idle(20)
        k = knife_pose()
        if not (k[2] - slot_z >= 0.1 and np.linalg.norm(k[:3] - robot.hand_pose()[0]) < 0.25):
            fail("knife not lifted out of the rack")

    def cut_geometry(name):
        pts = cutter.target_hull(name)
        xy = pts[:, :2]
        mean = xy.mean(axis=0)
        cov = (xy - mean).T @ (xy - mean) / len(xy)
        axis = np.linalg.eigh(cov)[1][:, 1]  # largest spread
        side = np.array([-axis[1], axis[0]])
        along, across = (xy - mean) @ axis, (xy - mean) @ side
        center = mean + axis * 0.5 * (along.max() + along.min()) + side * 0.5 * (across.max() + across.min())
        return {"center": center, "top": float(pts[:, 2].max()), "bottom": float(pts[:, 2].min()), "axis": axis,
                "half_long": 0.5 * float(along.max() - along.min()), "half_short": 0.5 * float(across.max() - across.min())}  # fmt: skip

    def cut(name):
        """Plunge the held knife through the target, push the halves apart, lift.  Knife poses are streamed through the
        live knife-in-hand transform (the grasp is not rigid)."""
        state["stage"] = "cut"
        c = CUT
        geo = cut_geometry(name)
        spec = cutter.spec
        u_k, n_k, e_k = (np.asarray(v) for v in (spec.length_axis, spec.normal, spec.edge_dir))
        hl, _, hh = spec.half_extents
        p_blade = np.asarray(spec.center) + hh * e_k + c["blade_point"] * hl * u_k  # the edge point that cuts, knife frame
        knife0 = knife_pose()
        rng = random.Random(hash((0, round(float(geo["center"][0]), 4), round(float(geo["center"][1]), 4))))
        heading = (S.quat_to_mat(knife0[3:7]) @ u_k)[:2]
        heading = heading / np.linalg.norm(heading)
        center_xy = geo["center"][:2]
        draw = rng.uniform(-1.0, 1.0) if args.cut_at is None else float(args.cut_at)
        if geo["half_long"] > c["elongation"] * max(geo["half_short"], 1e-6):
            axis = geo["axis"]
            u = np.array([-axis[1], axis[0]])  # across the long axis
            if u @ heading < 0:
                u = -u
            offset = axis * draw * c["cut_offset"] * geo["half_long"]
        else:
            yaw = math.atan2(heading[1], heading[0]) + math.radians(rng.uniform(-c["yaw_jitter_deg"], c["yaw_jitter_deg"]))
            u = np.array([math.cos(yaw), math.sin(yaw)])
            offset = np.array([-u[1], u[0]]) * draw * c["cut_offset"] * geo["half_short"]
        cut_xy = center_xy + offset
        up3 = np.array([0.0, 0.0, 1.0])
        u3 = np.array([u[0], u[1], 0.0])
        n3 = np.cross(up3, u3)  # blade normal in the world (horizontal)
        rot = np.stack([u3, n3, -up3], axis=1) @ np.stack([u_k, n_k, e_k], axis=1).T  # blade along u, edge down
        quat = S.mat_to_quat(rot)

        def knife_at(edge):
            return np.concatenate([np.asarray(edge) - rot @ p_blade, quat])

        top, bottom = geo["top"], geo["bottom"]
        side = float((cut_xy - center_xy) @ n3[:2])
        sign = 1.0 if side > 1e-3 else (-1.0 if side < -1e-3 else rng.choice((-1.0, 1.0)))  # toward the smaller piece
        e_hover = np.array([cut_xy[0], cut_xy[1], top + c["hover_clearance"]])
        e_low = np.array([cut_xy[0], cut_xy[1], top + c["approach_clearance"]])
        e_bottom = np.array([cut_xy[0], cut_xy[1], bottom + c["edge_stop"]])
        e_side = e_bottom + sign * c["separate_distance"] * n3
        e_lift = np.array([e_side[0], e_side[1], top + c["hover_clearance"]])
        k_hover, k_low, k_bottom, k_side, k_lift = (knife_at(e) for e in (e_hover, e_low, e_bottom, e_side, e_lift))
        ang0 = 2.0 * math.acos(min(1.0, abs(float(knife0[3:7] @ quat))))
        n_approach = max(ticks(float(np.linalg.norm(k_hover[:3] - knife0[:3])), c["approach_speed"]),
                         ticks(ang0, c["turn_speed"]))  # fmt: skip
        segments = [
            ("approach", knife0, k_hover, n_approach),
            ("lower", k_hover, k_low, ticks(c["hover_clearance"] - c["approach_clearance"], c["lower_speed"])),
            ("settle", k_low, k_low, c["settle_steps"]),
            ("plunge", k_low, k_bottom, ticks(e_low[2] - e_bottom[2], c["plunge_speed"])),
            ("dwell", k_bottom, k_bottom, c["dwell_steps"]),
            ("separate", k_bottom, k_side, ticks(c["separate_distance"], c["separate_speed"])),
            ("lift", k_side, k_lift, ticks(e_lift[2] - e_side[2], c["lift_speed"])),
        ]
        state["plan"] = {"cut_point": [round(float(v), 4) for v in cut_xy], "push_sign": sign,
                         "blade_yaw_deg": round(math.degrees(math.atan2(u[1], u[0])), 1), "top": round(top, 4),
                         "bottom": round(bottom, 4)}  # fmt: skip
        log(f"cut plan {state['plan']}")
        t_e2o0 = live_t_e2o()
        for phase, start, end, n in segments:
            state["stage"] = f"cut/{phase}"
            for i in range(n):
                t = smooth(min(1.0, (i + 1) / max(1, n)))
                target = np.concatenate([start[:3] + t * (end[:3] - start[:3]), S.slerp(start[3:7], end[3:7], t)])
                robot.set_target7(compose(target, invert(live_t_e2o())), True)
                yield
                slip = float(np.linalg.norm(live_t_e2o()[:3] - t_e2o0[:3]))
                if slip > c["drop_tolerance"]:
                    return fail(f"knife left the hand ({1e3 * slip:.0f} mm)")
            if args.debug:
                edge = compose(knife_pose(), np.array([*p_blade, 1, 0, 0, 0]))[:3]
                log(f"{phase} done: edge {np.round(edge, 4).tolist()} reading {cutter.readings.get(name)}")
            if phase == "dwell" and not cutter.is_cut(name):
                # the edge is at the bottom but the automatic cut did not fire: cut along the blade plane
                accepted = cutter.request_cut(name)
                log(f"dwell: cut requested (accepted={accepted})")
                yield from idle(5)
                if not cutter.is_cut(name):
                    return fail("target not cut")
        if not cutter.is_cut(name):
            fail("target not cut")

    def place():
        """Carry the knife over the place rack, lower it into the slot, release, retreat upwards."""
        state["stage"] = "place"
        p = PLACE
        slot = up(rack_slot("/World/knife_rack_2"), p["release_clearance"])
        hand_at = lambda knife: compose(knife, invert(live_t_e2o()))  # noqa: E731
        now = robot.hand_pose7()
        pre = hand_at(up(slot, p["pre_place_offset"]))
        yield from move_hand(np.concatenate([now[:3] + [0, 0, max(0.0, pre[2] - now[2])], now[3:7]]), p["speed"])
        yield from move_hand(pre, p["speed"])
        yield from idle(10)
        yield from move_hand(hand_at(up(slot, p["pre_place_offset"])), p["descend_speed"], tol=0.002)  # re-centre
        yield from move_hand(hand_at(slot), p["descend_speed"], tol=0.002)
        closed[0] = False
        yield from idle(p["settle"] + 15)
        yield from move_hand(up(robot.hand_pose7(), p["retreat_offset"]), p["speed"])

    def task():
        state["stage"] = "init"
        for i in range(600):  # the scene settles; the knife must rest in its rack
            robot.hold() if i == 0 else None
            yield
            if i >= 60 and knife_in_rack("/World/knife_rack_1")[0]:
                break
        else:
            return fail("scene not ready (knife not in its rack)")
        for step in (grasp, lambda: cut("cucumber"), place):
            yield from step()
            if state["fail"]:
                return
        state["stage"] = "verify"
        yield from idle(20)

    def verdict_now():
        ok, err, ang = knife_in_rack("/World/knife_rack_2")
        away = float(np.linalg.norm(knife_pose()[:3] - robot.hand_pose()[0]))
        if not cutter.is_cut("cucumber") or len(cutter.pieces("cucumber")) < 2:
            return "failed: cucumber not cut"
        if not ok:
            return f"failed: knife not in the place rack ({1e3 * err:.0f} mm, {ang:.0f} deg)"
        if away < 0.2:
            return f"failed: the hand has not left the knife ({away:.2f} m)"
        return "success: cut cucumber, knife in the rack"

    t0 = time.time()
    run = task()
    done = False
    last_stage = None
    while app.is_running() and sim.tick < args.max_ticks and not done:
        try:
            next(run)
        except StopIteration:
            done = True
        if state["stage"] != last_stage:
            last_stage = state["stage"]
            log(f"stage {last_stage}")
        sim.step()
        rec.capture()
        if knife_pose()[2] < 0.8:
            fail("the knife fell off the table")
            done = True
    verdict = f"failed: {state['fail']}" if state["fail"] else (verdict_now() if done else "failed: tick budget used up")
    log(verdict)
    for _ in range(45):  # hold the final picture
        sim.step()
        rec.capture()
    rec.save_png(out / "final.png")
    rec.close()
    cut_events = [e for e in cutter.events if e.get("ok")]
    pieces = {n: {"pos": p.round(4).tolist(), "quat": q.round(4).tolist()} for n, (p, q) in cutter.piece_poses().items()}
    ok, err, ang = knife_in_rack("/World/knife_rack_2")
    R.write_report(
        out / "report.json",
        {
            "demo": "cut",
            "verdict": verdict,
            "success": verdict.startswith("success"),
            "physics": "CPU PhysX (TGS) 120 Hz, control 60 Hz; the cut slices the scanned mesh into rigid halves",
            "plan": state["plan"],
            "cut_events": cutter.events,
            "piece_masses_g": [round(1e3 * m, 2) for e in cut_events for m in e["masses"]],
            "pieces": pieces,
            "knife_in_place_rack": {"ok": bool(ok), "pos_err_mm": round(1e3 * err, 2), "angle_err_deg": round(ang, 2)},
            "ticks": sim.tick,
            "sim_seconds": sim.time,
            "wall_seconds": round(time.time() - t0, 1),
            "frames": rec.frames,
            "room": bool(args.room),
        },
    )
    print(json.dumps({"verdict": verdict, "out": str(out)}), flush=True)
    app.close()


if __name__ == "__main__":
    main()
