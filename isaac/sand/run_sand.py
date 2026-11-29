"""Sand shaping demo: a Franka holding a thin scraper plate carves a letter into a tray of PhysX PBD sand.

    ./run.sh sand/run_sand.py --letter L                     # plain table, RTX real-time
    ./run.sh sand/run_sand.py --letter L --room              # in the home office, path traced
    ./run.sh sand/run_sand.py --letter T --gui               # watch it

Scene (world frame, z up): robot base at (0, 0, 1.0) on the table, table top z = 1.0, tray floor top z = 1.01, tray
centre (0.53, 0).  The bed: 75 x 75 x 3 grains of 3.2 mm on a 4 mm lattice (16 875 PBD particles), 30 x 30 cm, nominal
depth 12 mm; CPU pipeline with GPU dynamics, 60 Hz physics = 60 Hz control.  The robot is the Franka with a
4 x 55 x 160 mm plate instead of the gripper; the controlled link is the plate's bottom-centre (``scraper_tip``).
Every straight piece of the letter is one stroke with fixed parameters (``sand/skill.py``); after the last one the
worst stroke is repaired (at most twice), then the letter is judged: hard Dice >= 0.7 and every stroke >= 65 % cleared.

Outputs (``--out``, default ``out/sand_<letter>``): ``demo.mp4``, ``final.png``, ``report.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ROOM = {  # the room the demo was filmed in, and where the task workspace stands in it
    "usd": "rooms/home_office/variants/sand_workspace/scene.usda",
    "placement": {"translation": [-0.856803607940674, -5.104172517026436, 0.0], "yaw_degrees": 90.0},
    "workspace": [0.45, 0.0, 0.0],
    "camera": [1.65, -1.8, 2.4],
    "target": [0.40, 0.0, 1.25],
}

INIT_Q = {  # plate bottom edge ~10 cm above the tray at (0.50, 0), tool straight down (plate normal along +x)
    "panda_joint1": 0.0, "panda_joint2": 0.0, "panda_joint3": 0.0, "panda_joint4": -2.356, "panda_joint5": 0.0,
    "panda_joint6": 2.353, "panda_joint7": 0.785, "panda_finger_joint1": 0.0, "panda_finger_joint2": 0.0,
}  # fmt: skip


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--letter", default="L", choices=["L", "T", "E", "H", "I", "V", "N", "Z", "W"])
    ap.add_argument("--letter-height", type=float, default=0.20)
    ap.add_argument("--letter-yaw", type=float, default=0.0, help="deg")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--room", action="store_true", help="film inside the room (path traced)")
    ap.add_argument("--room-usd", type=Path, default=None)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--camera", type=Path, help="JSON camera keys, at the 30 fps capture clock.")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--resolution", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--max-ticks", type=int, default=12000, help="control ticks (60 Hz)")
    ap.add_argument("--marker", choices=["strips", "curve", "off"], default="strips")
    ap.add_argument("--top-view", action="store_true", help="film straight down at the tray instead")
    return ap.parse_args()


def main():
    args = parse_args()
    out = args.out or ROOT / "out" / f"sand_{args.letter}{'_room' if args.room else ''}"
    out.mkdir(parents=True, exist_ok=True)

    from common import sim as S

    app = S.launch(headless=not args.gui, renderer="PathTracing" if args.room else "RayTracedLighting",
                   width=args.resolution[0], height=args.resolution[1], gpu=args.gpu)  # fmt: skip
    import math

    import numpy as np

    from common import recorder as R
    from common.franka import Franka
    from sand import sand_bed as sb
    from sand.scene import SURFACE, SandBed, SandCfg, author_marker, build_tray
    from sand.skill import OpenLoopSandPlanner, SandSkill, SandSkillParams

    sim = S.Sim(physics_dt=1.0 / 60.0, decimation=1, device="cpu", gpu_dynamics=True, solver="TGS")
    stage = sim.stage
    table_z = 1.0
    cfg = SandCfg()
    grid = cfg.grid

    # -- scene
    S.add_box(stage, "/World/table", (1.5, 1.2, 0.04), (0.45, 0.0, 0.98), color=(0.85, 0.83, 0.78), friction=SURFACE)
    build_tray(stage, "/World/tray", cfg)
    S.add_workbench_frame(stage, "/World/workbench")
    if args.room:
        R.apply_render_settings(R.ROOM_RENDER_SETTINGS)
        S.add_room(stage, "/World/Room", args.room_usd or S.ASSETS / ROOM["usd"], ROOM["placement"], ROOM["workspace"])
        S.add_light(stage, "/World/Lights/dome", "Dome", 180.0)
        S.add_light(stage, "/World/Lights/work", "Rect", 900.0, pos=(0.45, 0.0, 2.35), width=1.2, height=1.0,
                    color_temperature=5200.0)  # fmt: skip
    else:
        hdr = S.ASSETS / "hdr" / "kloofendal_48d_partly_cloudy_4k.hdr"
        S.add_light(stage, "/World/Lights/dome", "Dome", 1200.0, **({"texture": hdr} if hdr.exists() else {}))
        S.add_light(stage, "/World/Lights/key", "Rect", 3000.0, pos=(0.3, -0.2, 3.0), width=2.0, height=2.0)
        S.add_box(stage, "/World/floor", (8.0, 8.0, 0.02), (0.0, 0.0, -0.01), color=(0.35, 0.36, 0.38), collision=False)
    if args.top_view:  # straight down from 90 cm: image up = +y, image right = +x, the letter reads upright
        cam = R.add_camera(stage, "/World/Camera", (cfg.center[0], cfg.center[1], 1.91), quat=(1.0, 0.0, 0.0, 0.0),
                           focal_length=36.0, horizontal_aperture=20.955, clipping=(0.01, 100.0))  # fmt: skip
    else:
        cam = R.add_camera(stage, "/World/Camera", ROOM["camera"], target=ROOM["target"], focal_length=24.0,
                           horizontal_aperture=36.0, vertical_aperture=20.25)  # fmt: skip

    robot = Franka(
        sim, "/World/Franka", base_pos=(0.0, 0.0, table_z), init_q=INIT_Q,
        usd=str(S.ASSETS / "franka_scraper" / "franka_scraper.usd"), ee_body="scraper_tip",
        arm_gains=(1000.0, 67.0),  # stiff arm drives: the plate follows its command with a 75 ms lag
        finger_gains=(400.0, 80.0), finger_effort=20.0, finger_open=0.0,  # the fingers are invisible and collision-free
    )  # fmt: skip

    bed = SandBed(stage, "/World/sand", cfg)
    bed.build()

    params = SandSkillParams(floor_z=cfg.floor_z)
    job = sb.make_letter_job(args.letter, grid, args.letter_height, params.stroke_width, math.radians(args.letter_yaw),
                             params.stroke_min_len)  # fmt: skip
    if args.marker != "off":
        author_marker(stage, "/World/goal_marker", job.strokes, cfg.floor_z + cfg.bed_h + 0.0015, style=args.marker)

    rec = R.Recorder(sim, str(cam.GetPath()), out / "demo.mp4", args.resolution, fps=30, enabled=not args.no_video, camera_keys=args.camera)

    sim.start()
    robot.initialize()
    robot.hold()
    rec.warmup(120 if args.room else 40)

    reader = sb.BedReader(grid, cfg.floor_z, cfg.rest_offset, sigma_cells=1.0, leak_margin=0.02)
    last = {}

    def read_bed():
        r = reader.read(bed.points())
        last["r"] = r
        return r

    def log(msg):
        print(f"[{sim.tick:5d}] {msg}", flush=True)

    planner = OpenLoopSandPlanner(grid.bed_h)
    skill = None
    verdict = None
    t0 = time.time()
    while app.is_running() and sim.tick < args.max_ticks and verdict is None:
        if skill is None:
            if sim.tick >= 90:  # the grains have settled
                r = read_bed()
                log(
                    f"letter {args.letter}: {len(job.segments)} strokes; {r.n} grains, {r.n_out} outside, bed top "
                    f"{1e3 * r.top:.1f} mm, grain height {1e3 * r.grain_height:.2f} mm, mean height "
                    f"{1e3 * float(r.heights.mean()):.2f} mm (nominal {1e3 * grid.bed_h:.0f})"
                )
                skill = SandSkill(robot, read_bed, job, grid, params, planner, sim.control_dt, log)
        else:
            skill.step()
            r = last.get("r")
            if r is not None and (r.n_out + r.n_bad) > 0.02 * max(reader.n_total, 1):
                verdict = f"failed: {r.n_out + r.n_bad} of {reader.n_total} grains left the tray"
            elif skill.finished:
                # the command's own verdict: judge the letter again from the grains as they lie
                score = sb.score_bed(read_bed().heights, job, grid, params.success_dice, params.success_stroke_residual)
                if skill.phase == "done" and score.ok:
                    verdict = f"success: carved {args.letter} (hard Dice {score.hard_dice:.2f})"
                elif skill.phase == "done":
                    verdict = f"failed: skill finished but {args.letter} is not carved ({score.why})"
                else:
                    verdict = skill.verdict_text
        sim.step()
        rec.capture()
    if verdict is None:
        verdict = "failed: tick budget used up"
    log(verdict)
    # lift the plate out of the picture's way, then hold the final picture
    pose = robot.hand_pose7()
    for i in range(90):
        tgt = pose.copy()
        tgt[2] = pose[2] + min(i / 45.0, 1.0) * max(0.0, cfg.floor_z + 0.12 - pose[2])
        robot.set_target7(tgt, True)
        sim.step()
        rec.capture()
    score = sb.score_bed(read_bed().heights, job, grid, params.success_dice, params.success_stroke_residual)
    rec.save_png(out / "final.png")
    rec.close()
    R.write_report(
        out / "report.json",
        {
            "demo": "sand",
            "letter": args.letter,
            "verdict": verdict,
            "success": verdict.startswith("success"),
            "hard_dice": score.hard_dice,
            "soft_cost": score.soft_cost,
            "stroke_cleared": [1.0 - float(v) for v in score.residuals],
            "strokes": skill.history if skill else [],
            "grains": reader.n_total,
            "grains_outside": last["r"].n_out if last else None,
            "ticks": sim.tick,
            "sim_seconds": sim.time,
            "wall_seconds": round(time.time() - t0, 1),
            "frames": rec.frames,
            "room": bool(args.room),
        },
    )
    print(json.dumps({"verdict": verdict, "hard_dice": round(score.hard_dice, 3), "out": str(out)}), flush=True)
    app.close()


if __name__ == "__main__":
    main()
