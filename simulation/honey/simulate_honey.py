"""Newton MPM with a moving pour vessel and retained liquid surface meshes."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pour_plan import CUP_BOXES, DISH_CENTER, DISH_TOP, DURATION, FPS, cup_pose
from geometry import ladle_mesh

ROOT = Path(__file__).resolve().parent
import newton
import warp as wp
from newton.geometry import ParticleSurface
from newton.solvers import SolverImplicitMPM

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--robot', type=Path)
    parser.add_argument('--vessel', choices=('box','ladle'), default='box')
    parser.add_argument('--spout-width', type=float, default=.43)
    parser.add_argument('--raise-lip', type=float, default=0.)
    parser.add_argument('--spacing', type=float, default=.0016)
    parser.add_argument('--viscosity', type=float, default=5.0)
    parser.add_argument('--duration', type=float, default=DURATION)
    parser.add_argument('--friction', type=float, default=.04)
    parser.add_argument('--tensile-pa', type=float, default=0.)
    parser.add_argument('--metrics-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    trajectory = cup_pose
    if args.robot:
        frames = json.loads(args.robot.read_text())['frames']
        times = np.array([f['t'] for f in frames])
        positions = np.array([f['cup'] for f in frames])
        orient = Slerp(times, Rotation.from_quat([f['rotation'] for f in frames]))
        def trajectory(t):
            t = float(np.clip(t, times[0], times[-1]))
            return np.array([np.interp(t, times, p) for p in positions.T]), orient(t)

    wp.init()
    wp.set_device('cuda:0')
    start = time.monotonic()
    builder = newton.ModelBuilder(gravity=(0,0,-9.81))
    builder.particle_max_velocity = 2.0
    SolverImplicitMPM.register_custom_attributes(builder)
    p0, r0 = trajectory(0)
    cup = builder.add_body(xform=wp.transform(p0, r0.as_quat()), is_kinematic=True)
    if args.vessel == 'ladle':
        vertices, faces = ladle_mesh(width=args.spout_width, raise_lip=args.raise_lip)
        shell = newton.Mesh(vertices=vertices, indices=np.asarray(faces).ravel())
        builder.add_shape_mesh(cup, mesh=shell)
    else:
        for center, size in CUP_BOXES:
            builder.add_shape_box(cup, xform=wp.transform(center, wp.quat_identity()),
                                  hx=size[0]/2, hy=size[1]/2, hz=size[2]/2)
    # The horizontal dish interior is represented by one plane. Audit its
    # finite visible footprint independently to catch unwanted spill.
    builder.add_ground_plane(height=DISH_TOP)
    dx = args.spacing
    seed = np.stack(np.meshgrid(np.arange(-.021,.010,dx), np.arange(-.014,.014,dx),
                                  np.arange(.003,.024,dx), indexing='ij'), -1).reshape(-1,3)
    seed = seed[seed[:, 2] < .017 - .45*seed[:, 0]]
    if args.vessel == 'ladle':
        radius = .013 + .012*np.clip(seed[:,2]/.025,0,1)
        inside = (seed[:,0]/radius)**2 + (seed[:,1]/(radius*.88))**2 < .88**2
        seed = seed[inside]
    position = r0.apply(seed)+p0
    builder.add_particles(pos=position.tolist(), vel=np.zeros_like(position).tolist(),
                          mass=[1400*dx**3]*len(position), radius=[dx*.5]*len(position))
    model = builder.finalize()
    model.mpm.viscosity.fill_(args.viscosity)
    model.mpm.friction.fill_(args.friction)
    if args.tensile_pa:
        compression_limit = 10_000.
        model.mpm.yield_pressure.fill_(compression_limit)
        model.mpm.tensile_yield_ratio.fill_(args.tensile_pa / compression_limit)
    config = SolverImplicitMPM.Config()
    config.voxel_size = dx*1.8
    config.grid_type = 'sparse'
    config.grid_padding = 0
    config.collider_basis = 'pic'
    config.max_iterations = 55
    config.tolerance = .0001
    solver = SolverImplicitMPM(model, config=config)
    state, next_state = model.state(), model.state()
    state.mpm.particle_Jp.fill_(1)
    next_state.mpm.particle_Jp.fill_(1)
    surface = ParticleSurface(voxel_size=dx*.49, kernel_radius=dx*3.5, threshold=.25,
                              anisotropic=True, anisotropy_ratio=8.0, anisotropy_min_neighbors=8,
                              anisotropy_scale=1.4, kernel_scale=.6, field_smooth_iterations=1,
                              mesh_smooth_iterations=2, device='cuda:0')
    radii = wp.full(len(position), dx*.5, dtype=float)
    steps_per_frame = 16
    dt = 1/(FPS*steps_per_frame)
    records = []
    for i in range(round(args.duration*FPS)+1):
        seconds = i/FPS
        if i:
            for step in range(steps_per_frame):
                t = (i-1)/FPS + (step+1)*dt
                pos, rot = trajectory(t)
                last_pos,last_rot = trajectory(t-dt)
                velocity = (pos-last_pos)/dt
                angular = (rot*last_rot.inv()).as_rotvec()/dt
                state.body_q.assign(np.array([np.r_[pos,rot.as_quat()]],np.float32))
                state.body_qd.assign(np.array([np.r_[velocity,angular]],np.float32))
                state.clear_forces()
                solver.step(state,next_state,None,None,dt)
                # Project positions using the exact fixture pose of this integration step.
                next_state.body_q.assign(state.body_q)
                next_state.body_qd.assign(state.body_qd)
                solver.project_outside(next_state, next_state, dt)
                state,next_state=next_state,state
        particles = state.particle_q.numpy()
        if not np.isfinite(particles).all():
            raise RuntimeError(f'Nonfinite particles at frame {i}')
        verts, triangles = (), ()
        if not args.metrics_only:
            mesh = surface.extract(state.particle_q, radii)
            vertices, indices, _ = mesh.to_arrays()
            if vertices is None:
                raise RuntimeError(f"No liquid surface at frame {i}")
            verts, triangles = vertices.numpy(), indices.numpy().reshape(-1, 3)
            pos, rot = trajectory(seconds)
            np.savez_compressed(args.output/f'{i:04}.npz', vertices=verts, triangles=triangles,
                                particles=particles, cup=pos, rotation=rot.as_quat())
        landed = (particles[:,2] < DISH_TOP+.010) & (np.abs(particles[:,0]-DISH_CENTER[0])<.076) & (np.abs(particles[:,1]-DISH_CENTER[1])<.065)
        airborne = (particles[:,2] > DISH_TOP+.012) & (particles[:,2] < .047)
        records.append({'time':seconds, 'dish_fraction':float(landed.mean()),
                        'midair_fraction':float(airborne.mean()),
                        'below_dish_count':int(np.sum(particles[:,2] < DISH_TOP-.001)),
                        'out_of_dish_near_floor':int(np.sum((particles[:,2]<DISH_TOP+.002)&~landed)),
                        'min_z':float(particles[:,2].min()),
                        'max_x':float(particles[:,0].max()), 'triangles':len(triangles)})
        if i%10==0:
            print('FRAME',i,records[-1], 'seconds',round(time.monotonic()-start,1),flush=True)
    (args.output/'report.json').write_text(json.dumps({'steps_per_s':FPS*steps_per_frame,'fps':FPS,
        'particle_count':len(position),'vessel':args.vessel,'spout_width':args.spout_width,'raise_lip':args.raise_lip,'viscosity':args.viscosity,'tensile_pa':args.tensile_pa,'friction':args.friction,'robot_motion':bool(args.robot),
        'frames':records},indent=2))
if __name__ == '__main__':
    main()
