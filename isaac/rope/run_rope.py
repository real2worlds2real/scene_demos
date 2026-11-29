"""Rope shaping demo: a Franka shapes a PhysX capsule-chain rope into a letter by repeated pick-and-place.

    ./run.sh rope/run_rope.py --letter L                     # plain table, RTX real-time
    ./run.sh rope/run_rope.py --letter L --room              # in the cozy living room, path traced
    ./run.sh rope/run_rope.py --letter V --seed 3 --gui      # watch it

Scene (world frame, z up): robot base at (0, 0, 1.0) on the table, table top at z = 1.0, the letter centred at
(0.55, 0).  The rope: 27 capsules, 2 cm between joints, radius 5 mm, limp, 1.5 g per capsule, CPU PhysX at 120 Hz,
control at 60 Hz.  Every decision the planner (a chain-drag search, ``rope/planner.py``) proposes one primitive
``(s, gx, gy)`` from the rope as it really lies; the arm executes it (``rope/skill.py``) and the loop re-plans.

Outputs (``--out``, default ``out/rope_<letter>``): ``demo.mp4``, ``final.png``, ``report.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ROOM = {  # the room the demo was filmed in, and where the task workspace stands in it
    "usd": "rooms/cozy_living_room/scene.usda",
    "placement": {"room_anchor": [2.1419999556541485, 0.9736324279957045, 0.0], "yaw_degrees": 180.0},
    "workspace": [0.45, 0.0, 0.0],
    "camera": [1.75, -1.9, 2.25],
    "target": [0.35, 0.0, 1.22],
}

INIT_Q = {  # top-down ready posture, fingers open: hand at (0.50, 0, 0.33) above the base, tool straight down
    "panda_joint1": 0.0, "panda_joint2": 0.0, "panda_joint3": 0.0, "panda_joint4": -2.356, "panda_joint5": 0.0,
    "panda_joint6": 2.353, "panda_joint7": 0.785, "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04,
}  # fmt: skip


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--letter", default="L", choices=["L", "V", "U", "C", "N", "Z", "S", "W"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--letter-yaw", type=float, default=None, help="deg; default: drawn from +-20 with --seed")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--room", action="store_true", help="film inside the room (path traced)")
    ap.add_argument("--room-usd", type=Path, default=None)
    ap.add_argument("--exposure", type=float, default=3.0, help="room only: exposure correction in stops")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--camera", type=Path, help="JSON camera keys, at the 30 fps capture clock.")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--resolution", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--max-ticks", type=int, default=9000, help="control ticks (60 Hz)")
    ap.add_argument("--max-restarts", type=int, default=2)
    ap.add_argument("--marker", choices=["strips", "curve", "off"], default="strips")
    return ap.parse_args()


def main():
    args = parse_args()
    out = args.out or ROOT / "out" / f"rope_{args.letter}{'_room' if args.room else ''}"
    out.mkdir(parents=True, exist_ok=True)

    from common import sim as S

    app = S.launch(headless=not args.gui, renderer="PathTracing" if args.room else "RayTracedLighting",
                   width=args.resolution[0], height=args.resolution[1], gpu=args.gpu)  # fmt: skip
    import numpy as np

    from common import recorder as R
    from common.franka import Franka
    from rope import rope_shape as rs
    from rope.planner import ScriptedRopePlanner
    from rope.scene import ChainRope, RestTracker, RopeCfg, author_marker, make_target
    from rope.skill import RopeSkill, RopeSkillParams

    rng = np.random.default_rng(args.seed)
    sim = S.Sim(
        physics_dt=1.0 / 120.0,
        decimation=2,
        device="cpu",
        solver="TGS",
        physx={"MinPositionIterationCount": 16},  # every body, the rope capsules included (4 would be a stretchy chain)
        default_material=(1.0, 1.0, 0.0),  # the finger pads inherit it
    )
    stage = sim.stage
    table_z = 1.0

    # -- scene
    S.add_box(stage, "/World/table", (1.5, 1.2, 0.04), (0.45, 0.0, 0.98), color=(0.80, 0.78, 0.74), friction=(1.0, 1.0, 0.0))
    if args.room:
        R.apply_render_settings(R.ROOM_RENDER_SETTINGS)
        # this room package is lit for a longer exposure than Kit's default (ISO 100): open up by --exposure stops
        R.apply_render_settings({"/rtx/post/tonemap/filmIso": 100.0 * 2.0 ** args.exposure})
        room_usd = args.room_usd or S.ASSETS / ROOM["usd"]
        S.add_room(stage, "/World/Room", room_usd, ROOM["placement"], ROOM["workspace"])
        S.add_workbench_frame(stage, "/World/workbench")
        # (no dome of our own: RTX lights with ONE dome, and the room brings its HDR environment)
        S.add_light(stage, "/World/Lights/work", "Rect", 900.0, pos=(0.45, 0.0, 2.35), width=1.2, height=1.0,
                    color_temperature=5200.0)  # fmt: skip
        cam = R.add_camera(stage, "/World/Camera", ROOM["camera"], target=ROOM["target"], focal_length=24.0,
                           horizontal_aperture=36.0, vertical_aperture=20.25)  # fmt: skip
    else:
        hdr = S.ASSETS / "hdr" / "kloofendal_48d_partly_cloudy_4k.hdr"
        S.add_light(stage, "/World/Lights/dome", "Dome", 1200.0, **({"texture": hdr} if hdr.exists() else {}))
        S.add_light(stage, "/World/Lights/key", "Rect", 3000.0, pos=(0.3, -0.2, 3.0), width=2.0, height=2.0)
        S.add_box(stage, "/World/floor", (8.0, 8.0, 0.02), (0.0, 0.0, -0.01), color=(0.35, 0.36, 0.38), collision=False)
        S.add_workbench_frame(stage, "/World/workbench")
        cam = R.add_camera(stage, "/World/Camera", (1.45, -1.25, 1.95), target=(0.45, 0.0, 1.05), focal_length=24.0,
                           horizontal_aperture=36.0, vertical_aperture=20.25)  # fmt: skip

    robot = Franka(sim, "/World/Franka", base_pos=(0.0, 0.0, table_z), init_q=INIT_Q)

    cfg = RopeCfg()
    n_seg, seg_len = cfg.num_links, cfg.separation
    rope = ChainRope(stage, "/World/rope", cfg)
    # straight across the workspace (along +y) with a small position / yaw spread; z = table top + radius + 0.5 mm
    rope_pos = [rng.uniform(0.53, 0.57), rng.uniform(-0.03, 0.03), table_z + cfg.radius + 0.0005]
    rope_yaw = rng.uniform(75.0, 105.0)
    rope.build(rope_pos, rope_yaw)

    letter_yaw = math.radians(rng.uniform(-20.0, 20.0) if args.letter_yaw is None else args.letter_yaw)
    target = make_target(args.letter, (0.55, 0.0), n_seg, seg_len, letter_yaw)
    if args.marker != "off":
        author_marker(stage, "/World/goal_marker", target, table_z + 0.001, style=args.marker)

    rec = R.Recorder(sim, str(cam.GetPath()), out / "demo.mp4", args.resolution, fps=30, enabled=not args.no_video, camera_keys=args.camera)

    sim.start()
    robot.initialize()
    robot.hold()
    rec.warmup(120 if args.room else 40)

    params = RopeSkillParams(table_z=table_z, n_seg=n_seg, seg_len=seg_len, radius=cfg.radius)
    planner = ScriptedRopePlanner(seg_len)
    rest = RestTracker(params.at_rest_speed, params.at_rest_ticks)

    def log(msg):
        print(f"[{sim.tick:5d}] {msg}", flush=True)

    def formed() -> bool:
        nodes = rope.nodes3()
        return (
            rest.at_rest
            and nodes[:, 2].max() - table_z <= 0.03
            and rs.rope_cost(nodes[:, :2], target)[0] <= params.success_cost
        )

    nodes0 = rope.nodes3()
    log(
        f"letter {args.letter} (yaw {math.degrees(letter_yaw):.0f} deg), rope {rs.rope_length(nodes0):.3f} m "
        f"(nominal {n_seg * seg_len:.3f}), start cost {100 * rs.rope_cost(nodes0[:, :2], target)[0]:.1f} cm"
    )

    # -- the command: let the rope settle, run the skill (restart it when it ends above the letter), verify
    stage_name, stage_ticks, restarts, verdict = "init", 0, 0, None
    skill = None
    t0 = time.time()
    while app.is_running() and sim.tick < args.max_ticks and verdict is None:
        if stage_name == "init":
            robot.hold() if robot.target_pos is None else None
            if stage_ticks >= 30 and (rest.at_rest or stage_ticks >= 300):
                skill = RopeSkill(robot, rope, target, params, planner, sim.control_dt, log)
                stage_name, stage_ticks = "skill", 0
        elif stage_name == "skill":
            skill.step()
            if skill.finished:
                stage_name, stage_ticks = "verify", 0
        elif stage_name == "verify":
            skill.step()  # holds
            ok_skill = skill.phase == "done"
            if ok_skill and formed():
                verdict = f"success: letter {args.letter} formed, {skill.verdict_text.split(': ', 1)[-1]}"
            elif not ok_skill or stage_ticks >= 90:
                if restarts < args.max_restarts:
                    restarts += 1
                    log(f"restart {restarts}/{args.max_restarts}: {skill.verdict_text or 'the letter was not verified'}")
                    skill = RopeSkill(robot, rope, target, params, planner, sim.control_dt, log)
                    stage_name, stage_ticks = "skill", 0
                else:
                    verdict = f"failed: {skill.verdict_text}"
        sim.step()
        rest.update(rope.nodes3())
        stage_ticks += 1
        rec.capture()
    if verdict is None:
        verdict = "failed: tick budget used up"
    log(verdict)
    for _ in range(45):  # hold the final picture for 0.75 s
        sim.step()
        rec.capture()
    nodes = rope.nodes3()
    final_cost = rs.rope_cost(nodes[:, :2], target)[0]
    rec.save_png(out / "final.png")
    rec.close()
    R.write_report(
        out / "report.json",
        {
            "demo": "rope",
            "letter": args.letter,
            "letter_yaw_deg": math.degrees(letter_yaw),
            "seed": args.seed,
            "verdict": verdict,
            "success": verdict.startswith("success"),
            "final_cost_cm": 100 * final_cost,
            "primitives": [h for h in (skill.history if skill else [])],
            "restarts": restarts,
            "ticks": sim.tick,
            "sim_seconds": sim.time,
            "wall_seconds": round(time.time() - t0, 1),
            "frames": rec.frames,
            "room": bool(args.room),
        },
    )
    print(json.dumps({"verdict": verdict, "final_cost_cm": round(100 * final_cost, 2), "out": str(out)}), flush=True)
    app.close()


if __name__ == "__main__":
    main()
