# Scene Demos

Six robot manipulation demonstrations from [Real2Worlds2Real](https://github.com/real2worlds2real/real2worlds2real), each paired with the recovered source code and runtime inputs for the corresponding task.

All six are simulation demonstrations with a Franka arm. They are not real-robot results.

<table>
  <tr>
    <td width="33%" valign="top"><video src="https://github.com/user-attachments/assets/86f26d17-8d71-42b9-97ce-14b3a6071050" controls></video><br><b>1. <a href="#1-cucumber-cutting-and-knife-placement">Cucumber Cutting and Knife Placement</a></b><br><a href="isaac/cut"><code>isaac/cut/</code></a></td>
    <td width="33%" valign="top"><video src="https://github.com/user-attachments/assets/2fb208f8-2a69-4426-b12d-c7fde06a3a1e" controls></video><br><b>2. <a href="#2-robotic-sand-shaping">Robotic Sand Shaping</a></b><br><a href="isaac/sand"><code>isaac/sand/</code></a>, <a href="isaac/sand_replay"><code>isaac/sand_replay/</code></a></td>
    <td width="33%" valign="top"><video src="https://github.com/user-attachments/assets/3dccb9c1-250c-4b47-b4fc-1573cb4e1e6b" controls></video><br><b>3. <a href="#3-robotic-rope-shaping">Robotic Rope Shaping</a></b><br><a href="isaac/rope"><code>isaac/rope/</code></a></td>
  </tr>
  <tr>
    <td width="33%" valign="top"><video src="https://github.com/user-attachments/assets/bbde5ee6-dbc1-4ccd-8f17-95589e0d35bb" controls></video><br><b>4. <a href="#4-viscous-honey-pouring">Viscous Honey Pouring</a></b><br><a href="simulation/honey"><code>simulation/honey/</code></a></td>
    <td width="33%" valign="top"><video src="https://github.com/user-attachments/assets/c4fb0301-8a04-4231-8bc2-870f70017040" controls></video><br><b>5. <a href="#5-cup-lifting-and-impact-fracture">Cup Lifting and Impact Fracture</a></b><br><a href="simulation/cup"><code>simulation/cup/</code></a></td>
    <td width="33%" valign="top"><video src="https://github.com/user-attachments/assets/53b0d2ad-8009-41ac-b5c4-c19b52891721" controls></video><br><b>6. <a href="#6-record-player-cover-operation">Record-Player Cover Operation</a></b><br><a href="simulation/turntable"><code>simulation/turntable/</code></a></td>
  </tr>
</table>

| # | Demo | Code | Physics | Video file |
| --- | --- | --- | --- | --- |
| 1 | [Cucumber Cutting and Knife Placement](#1-cucumber-cutting-and-knife-placement) | [`isaac/cut/`](isaac/cut) | CPU PhysX (TGS) + runtime mesh slicing | [`videos/01-cucumber-cutting.mp4`](videos/01-cucumber-cutting.mp4) |
| 2 | [Robotic Sand Shaping](#2-robotic-sand-shaping) | [`isaac/sand/`](isaac/sand), [`isaac/sand_replay/`](isaac/sand_replay) | PhysX PBD particles | [`videos/02-sand-scraping.mp4`](videos/02-sand-scraping.mp4) |
| 3 | [Robotic Rope Shaping](#3-robotic-rope-shaping) | [`isaac/rope/`](isaac/rope) | CPU PhysX (TGS), 27-link capsule chain | [`videos/03-rope-shaping.mp4`](videos/03-rope-shaping.mp4) |
| 4 | [Viscous Honey Pouring](#4-viscous-honey-pouring) | [`simulation/honey/`](simulation/honey) | Newton 1.7 implicit MPM | [`videos/04-honey-pour.mp4`](videos/04-honey-pour.mp4) |
| 5 | [Cup Lifting and Impact Fracture](#5-cup-lifting-and-impact-fracture) | [`simulation/cup/`](simulation/cup) | CPU PhysX, impact-triggered prefracture | [`videos/05-cup-fracture.mp4`](videos/05-cup-fracture.mp4) |
| 6 | [Record-Player Cover Operation](#6-record-player-cover-operation) | [`simulation/turntable/`](simulation/turntable) | CPU PhysX (TGS), hinges + platter motor | [`videos/06-turntable-operation.mp4`](videos/06-turntable-operation.mp4) |

## Code, Videos, and Assets

| Directory | Contents |
| --- | --- |
| [`videos/`](videos) | Six demonstration videos; file checksums are in [`SHA256SUMS`](SHA256SUMS). |
| [`isaac/`](isaac) | Cutting, sand and rope tasks, shared robot utilities, text USD stages, and the sand presentation replay. |
| [`simulation/`](simulation) | Honey, cup-fracture and turntable simulation and recording code. |
| [`blender/`](blender) | Rendering and scene-preparation scripts for the cached presentations. |

### Asset Setup

Models, textures, editable scenes and recorded motion/simulation caches are available in the [runtime asset Release](https://github.com/real2worlds2real/scene_demos/releases/tag/scene-assets-2026-11-29). From the repository root, use Python 3.11 or later to download and restore both asset packages:

```bash
python tools/restore_assets.py --download
```

Both ZIPs are required. The helper verifies their SHA-256 checksums and restores the files into the paths expected by the scripts. It preserves the tracked source files and refuses to overwrite a different existing file. For manual downloads and the complete file inventory, see [RECOVERY.md](RECOVERY.md).

Install the runtime environments below separately. The source and assets retain their original notices and applicable third-party terms. File integrity has been checked; the simulations and renders have not been rerun as part of this recovery.

## Environments

Each demo names the environment it needs. Install them separately.

| Environment | Used for |
| --- | --- |
| NVIDIA Isaac Sim 5.1 (standalone Python) | demos 1, 2, 3, 6; robot-motion recording for demo 4 |
| Isaac Sim 5.1 + Isaac Lab 2.3 | demo 5 impact solve |
| Newton 1.7 with Warp, NumPy, SciPy | demo 4 material solve |
| Blender 4.5 LTS (Cycles) | final rendering of demos 4, 5, 6 |
| FFmpeg | encoding frame sequences to video |

Exact patch versions and the bundled PhysX SDK version were not recorded.

Run every command from the repository root. In Isaac Sim commands, `python` means Isaac Sim's own Python (`python.sh` / `python.bat`).

---

## 1. Cucumber Cutting and Knife Placement

<video src="https://github.com/user-attachments/assets/86f26d17-8d71-42b9-97ce-14b3a6071050" controls></video>

Video file: [`videos/01-cucumber-cutting.mp4`](videos/01-cucumber-cutting.mp4)

A Franka takes a chef's knife from a rack, cuts a cucumber on a chopping board, pushes the pieces apart, and returns the knife to a second rack, in a furnished kitchen.

| File | Role |
| --- | --- |
| [`isaac/cut/run_cut.py`](isaac/cut/run_cut.py) | entry point: scene, task (grasp → cut → place → verify), recording |
| [`isaac/cut/cutting.py`](isaac/cut/cutting.py) | `Cutter`: blade-vs-hull detection each physics step, the cut, pieces as rigid bodies |
| [`isaac/cut/core/`](isaac/cut/core) | mesh slicing with caps (`slicer.py`, `mesh.py`, `lineage.py`), blade geometry (`blade.py`), USD read/write (`usd_io.py`) |
| [`isaac/common/`](isaac/common) | shared Franka controller, simulation wrapper, recorder |
| [`isaac/stages/kitchen.usda`](isaac/stages/kitchen.usda) | editable scene (with `kitchen-window.usda`, `kitchen-table-material.usda`, `cucumber-initial.usda`, `cucumber-final.usda`) |

```sh
python isaac/cut/run_cut.py --room --gpu 0 --out renders/cucumber
```

Writes `demo.mp4`, `final.png` and `report.json`. The source counts the run as a success when the cucumber is in at least two pieces, the knife rests within 2 cm and 15° of the second rack slot, and the hand has withdrawn at least 20 cm.

Physics runs at 120 Hz with 60 Hz control. The cut is explicit mesh slicing and capping along the blade plane, followed by rigid-body simulation of the pieces. It is not a material-damage model.

**Authors:** Haoran Lu, Jinzhong Gu, Jiakai Chen, Xinyi Cao, Yan Shen, Hangke Sui, Ruihai Wu

## 2. Robotic Sand Shaping

<video src="https://github.com/user-attachments/assets/2fb208f8-2a69-4426-b12d-c7fde06a3a1e" controls></video>

Video file: [`videos/02-sand-scraping.mp4`](videos/02-sand-scraping.mp4)

A Franka with a flat scraper shapes a sand bed on a desk in a furnished study.

There are two separate entry points. The video shows the second one.

| File | Role |
| --- | --- |
| [`isaac/sand/run_sand.py`](isaac/sand/run_sand.py) | native task: carve a target letter with straight strokes, inspect, repair |
| [`isaac/sand/scene.py`](isaac/sand/scene.py), [`sand_bed.py`](isaac/sand/sand_bed.py), [`skill.py`](isaac/sand/skill.py), [`sand_shape.py`](isaac/sand/sand_shape.py) | tray and particle bed, scraping skill, target strokes |
| [`isaac/sand_replay/replay.py`](isaac/sand_replay/replay.py) | final two-stroke presentation: replays recorded motion over a sand surface rebuilt from saved density |
| [`isaac/sand_replay/two_pass.py`](isaac/sand_replay/two_pass.py), [`sand_bed_surface.py`](isaac/sand_replay/sand_bed_surface.py) | stroke timing and surface reconstruction for the replay |
| [`isaac/stages/study.usda`](isaac/stages/study.usda) | editable scene |

```sh
# Native particle simulation
python isaac/sand/run_sand.py --letter L --room --gpu 0 --out renders/sand_resim

# Rerender the two-stroke replay shown in the video (no new particle solve)
python isaac/sand_replay/replay.py isaac/sand_replay/recording renders/sand \
  --density isaac/sand_replay/recording/density.npy --gpu 0 --width 1280 \
  --samples 6 --output-frames 0-479 --camera isaac/example-camera.json
```

The native task writes `demo.mp4`, `final.png` and `report.json`, and passes on hard Dice ≥ 0.70 against the target with no stroke retaining more than 35% of its sand. The replay writes numbered PNG frames and has no task-success check. A fresh native run is not guaranteed to reproduce the edited sequence in the video.

**Authors:** Haoran Lu, Jinzhong Gu, Jiakai Chen, Xinyi Cao, Yan Shen, Hangke Sui, Ruihai Wu

## 3. Robotic Rope Shaping

<video src="https://github.com/user-attachments/assets/3dccb9c1-250c-4b47-b4fc-1573cb4e1e6b" controls></video>

Video file: [`videos/03-rope-shaping.mp4`](videos/03-rope-shaping.mp4)

A Franka reshapes a rope into a target letter by repeated pick-and-place on a table in a furnished living room.

| File | Role |
| --- | --- |
| [`isaac/rope/run_rope.py`](isaac/rope/run_rope.py) | entry point |
| [`isaac/rope/scene.py`](isaac/rope/scene.py) | the rope (27 capsule links joined by D6 constraints), target marker |
| [`isaac/rope/planner.py`](isaac/rope/planner.py), [`rope_shape.py`](isaac/rope/rope_shape.py) | NumPy planner: candidate grasps and placements on a simplified chain-drag model, replanned after each action |
| [`isaac/rope/skill.py`](isaac/rope/skill.py) | pick-and-place execution through differential IK |
| [`isaac/common/letters.py`](isaac/common/letters.py) | letter strokes |
| [`isaac/stages/living-room.usda`](isaac/stages/living-room.usda), [`rope-initial.usda`](isaac/stages/rope-initial.usda) | editable scene and an initial rope stage |

```sh
python isaac/rope/run_rope.py --letter L --room --gpu 0 --out renders/rope
```

Writes `demo.mp4`, `final.png` and `report.json`. Success requires the released rope to settle within 3 cm of the tabletop and match the letter within a 2 cm shape cost. Letters: L, V, U, C, N, Z, S, W.

**Authors:** Shutian Zheng, Jinzhong Gu, Jiakai Chen, Xinyi Cao, Yan Shen, Hangke Sui, Ruihai Wu

## 4. Viscous Honey Pouring

<video src="https://github.com/user-attachments/assets/bbde5ee6-dbc1-4ccd-8f17-95589e0d35bb" controls></video>

Video file: [`videos/04-honey-pour.mp4`](videos/04-honey-pour.mp4)

A Franka tilts a honey-filled vessel over a dish in a coffee-bar scene.

| File | Role |
| --- | --- |
| [`simulation/honey/simulate_metered.py`](simulation/honey/simulate_metered.py) | Newton implicit-MPM solve with a metered moving spout |
| [`simulation/honey/simulate_honey.py`](simulation/honey/simulate_honey.py) | finite-volume variant with a moving pour vessel |
| [`simulation/honey/record_franka.py`](simulation/honey/record_franka.py), [`pour_plan.py`](simulation/honey/pour_plan.py), [`geometry.py`](simulation/honey/geometry.py) | robot and vessel trajectory, recorded in Isaac Sim |
| [`simulation/honey/franka-motion-slow.json`](simulation/honey/franka-motion-slow.json) | the recorded robot trajectory |
| [`simulation/honey/stitch_honey_surface.py`](simulation/honey/stitch_honey_surface.py), [`viscous_spoon.py`](simulation/honey/viscous_spoon.py) | liquid-surface preparation for rendering |
| [`blender/render_operation.py`](blender/render_operation.py) (`-- honey`) | final Cycles render from the cached motion and surfaces |

```sh
# New material solve (Newton environment); choose an output folder that does not exist yet
python simulation/honey/simulate_metered.py renders/honey-metered-new \
  --robot simulation/honey/franka-motion-slow.json

# Record a robot trajectory (Isaac Sim)
python simulation/honey/record_franka.py --gpu 0 --slow --low --output renders/honey-franka-new.json

# Rerender the cached presentation (Blender)
blender -b --python-exit-code 1 -P blender/render_operation.py -- honey \
  --gpu --frames 0-479 --output renders/honey
```

The solve writes per-frame NPZ data and a diagnostic report with deposition and spill figures. There is no single pass/fail threshold. The surface in the video combines the simulated downstream material with reconstructed inlet-side liquid and film.

**Authors:** Shutian Zheng, Jinzhong Gu, Jiakai Chen, Xinyi Cao, Yan Shen, Hangke Sui, Ruihai Wu

## 5. Cup Lifting and Impact Fracture

<video src="https://github.com/user-attachments/assets/c4fb0301-8a04-4231-8bc2-870f70017040" controls></video>

Video file: [`videos/05-cup-fracture.mp4`](videos/05-cup-fracture.mp4)

A Franka lifts and releases a porcelain cup in a ceramics studio; the cup breaks on impact.

| File | Role |
| --- | --- |
| [`simulation/cup/simulate_physx_fracture.py`](simulation/cup/simulate_physx_fracture.py) | native PhysX free fall and impact; a contact-impulse threshold swaps the intact cup for 36 precomputed fragments |
| [`simulation/cup/fracture_math.py`](simulation/cup/fracture_math.py) | handoff and validation maths |
| [`simulation/cup/isaac_physx_compat.py`](simulation/cup/isaac_physx_compat.py) | Isaac Sim / Isaac Lab runtime wrapper |
| [`blender/render_operation.py`](blender/render_operation.py) (`-- cup`) | final Cycles render from the cached fragment states and robot motion |

```sh
# Copy blender/cache/cup into a NEW working directory first, then (Isaac Sim + Isaac Lab):
python simulation/cup/simulate_physx_fracture.py work/cup-fracture-new --headless --frames 192

# Rerender the cached presentation (Blender)
blender -b --python-exit-code 1 -P blender/render_operation.py -- cup \
  --gpu --frames 0-479 --output renders/cup
```

The solver writes `initial_physics.usdc`, `fracture_motion.npz` and `fracture_validation.json`. It covers the fall and the fragments, not the robot grasp: the lifting sequence in the video is replayed from saved robot motion. This is impact-triggered prefracture, not crack propagation.

**Authors:** Shutian Zheng, Jinzhong Gu, Jiakai Chen, Xinyi Cao, Yan Shen, Hangke Sui, Ruihai Wu

## 6. Record-Player Cover Operation

<video src="https://github.com/user-attachments/assets/53b0d2ad-8009-41ac-b5c4-c19b52891721" controls></video>

Video file: [`videos/06-turntable-operation.mp4`](videos/06-turntable-operation.mp4)

A Franka opens a record player's dust cover, holds it while the platter spins, closes it, releases and retreats, in a listening-booth scene.

| File | Role |
| --- | --- |
| [`simulation/turntable/sim_turntable.py`](simulation/turntable/sim_turntable.py) | native PhysX solve: hinged cover, motor-driven platter, releasable fixed grasp constraint |
| [`simulation/turntable/turntable_spec.py`](simulation/turntable/turntable_spec.py) | hinge, mass, limits, target angle, timing, geometry |
| [`isaac/common/franka.py`](isaac/common/franka.py) | shared Franka controller |
| [`isaac/stages/turntable-physics.usda`](isaac/stages/turntable-physics.usda) | physical asset |
| [`blender/render_operation.py`](blender/render_operation.py) (`-- vinyl`) | final Cycles render from the cached mechanism and robot motion |

```sh
# Recompute mechanism and robot motion (Isaac Sim)
python simulation/turntable/sim_turntable.py --gpu 0 --output renders/turntable-native-new

# Rerender the cached presentation (Blender)
blender -b --python-exit-code 1 -P blender/render_operation.py -- vinyl \
  --gpu --frames 0-479 --output renders/vinyl
```

The solver writes `turntable-physics.usda`, `motion.json` and `evidence.json`. Its checks: cover opens beyond 64°, closes to within 2°, hinge-origin error under 5 mm, and platter speed within 2 RPM of 33⅓ RPM. `--hinge-only` tests the mechanism without the robot grasp.

**Authors:** Shutian Zheng, Jinzhong Gu, Jiakai Chen, Xinyi Cao, Yan Shen, Hangke Sui, Ruihai Wu

---

## Shared code

| Path | Used by |
| --- | --- |
| [`isaac/common/`](isaac/common) (`sim.py`, `franka.py`, `recorder.py`, `camera_track.py`, `letters.py`) | demos 1, 2, 3, 6, and the robot recording for demo 4 |
| [`blender/render_operation.py`](blender/render_operation.py) with [`bake_set.py`](blender/bake_set.py), [`render_orbit.py`](blender/render_orbit.py), [`film_model_helpers.py`](blender/film_model_helpers.py), [`orbit-cameras.json`](blender/orbit-cameras.json) | demos 4, 5, 6 |
| [`isaac/example-camera.json`](isaac/example-camera.json), [`blender/example-camera.json`](blender/example-camera.json) | camera keyframe examples for `--camera` |
| [`isaac/render_orbit.py`](isaac/render_orbit.py) | room fly-through renderer; not used by any of the six videos |

## Attribution

The letter strokes, the rope shape and planning geometry, and the sand stroke timeline are NumPy ports from the astraharness Newton demos (Apache-2.0), as noted in the headers of [`isaac/common/letters.py`](isaac/common/letters.py), [`isaac/rope/rope_shape.py`](isaac/rope/rope_shape.py) and [`isaac/sand/sand_shape.py`](isaac/sand/sand_shape.py).
