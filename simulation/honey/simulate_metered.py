"""Simulate viscous honey from a metered moving spout in the private demo.

The outlet flux is an explicit boundary condition. Newton advances the issued
material and its interaction with the dish. This models the exposed stream,
without inferring the internal free-surface motion of a filled spoon.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from geometry import DISH_CENTER, DISH_TOP, ladle_mesh

ROOT = Path(__file__).resolve().parent
import newton
import warp as wp
from newton.geometry import ParticleSurface
from newton.solvers import SolverImplicitMPM

def aperture(radius, spacing):
    positions = np.arange(-radius, radius+spacing, spacing)
    y,z = np.meshgrid(positions,positions,indexing='ij')
    return np.column_stack([np.zeros(y.size),y.ravel(),z.ravel()])

def emit_plan(start, end, spacing, radius, packet_speed, startup=0.0, shutdown=0.0):
    disc = aperture(radius, spacing)
    length = end-start
    plan = []
    for t in np.arange(start,end,spacing/packet_speed):
        u = (t-start)/length
        if startup:
            progress = np.clip((t-start)/startup, 0., 1.)
            flux = progress**2 * (3-2*progress)
            envelope = min(np.sqrt(flux), .30+4*(1-u))
        else:
            progress = 1.
            envelope = min(1, .48+4*u, .30+4*(1-u))
        if shutdown:
            closing = np.clip((end-t)/shutdown, 0., 1.)
            closing_flux = closing**2 * (3-2*closing)
            envelope = min(envelope, np.sqrt(closing_flux))
            progress = min(progress, closing)
        ring = disc[np.linalg.norm(disc[:,1:],axis=1)<=radius*envelope]
        if len(ring):
            plan.append((t,ring,progress))
    return plan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--robot',type=Path,default=ROOT/'franka-motion-slow.json')
    p.add_argument('--spacing',type=float,default=.00085)
    p.add_argument('--viscosity',type=float,default=12)
    p.add_argument('--tensile-pa',type=float,default=25)
    p.add_argument('--begin',type=float,default=2.00)
    p.add_argument('--end',type=float,default=4.82)
    p.add_argument('--spout-radius',type=float,default=.0035)
    p.add_argument('--speed',type=float,default=.095)
    p.add_argument('--startup',type=float,default=0.)
    p.add_argument('--shutdown',type=float,default=0.)
    p.add_argument('--initial-speed',type=float,default=.008)
    p.add_argument('--packet-speed',type=float)
    p.add_argument('--duration',type=float,default=6.3)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    motion=json.loads(args.robot.read_text())['frames']
    times=np.array([f['t'] for f in motion])
    cup_positions=np.array([f['cup'] for f in motion])
    orientations=Slerp(times,Rotation.from_quat([f['rotation'] for f in motion]))
    def pose(t):
        t=np.clip(t,times[0],times[-1])
        return np.array([np.interp(t,times,col) for col in cup_positions.T]),orientations(t)

    fps=30
    substeps=16
    dt=1/(fps*substeps)
    spacing=args.spacing
    fall_speed=args.speed
    spout_width=.27
    raise_lip=.0017
    lip=np.array([.0416,0,.0050])
    events=emit_plan(args.begin,args.end,spacing,args.spout_radius,args.packet_speed or fall_speed,
                     args.startup,args.shutdown)
    count=sum(len(ring) for _,ring,_ in events)
    print('SOURCE',count,'particles',round(count*spacing**3*1e6,2),'ml',flush=True)
    active_flag=int(newton.ParticleFlags.ACTIVE)
    flags=np.zeros(count,np.int32)
    wp.init()
    wp.set_device('cuda:0')
    builder=newton.ModelBuilder(gravity=(0,0,-9.81))
    builder.particle_max_velocity=2.0
    SolverImplicitMPM.register_custom_attributes(builder)
    p0,r0=pose(0)
    cup=builder.add_body(xform=wp.transform(p0,r0.as_quat()),is_kinematic=True)
    v,f=ladle_mesh(width=spout_width,raise_lip=raise_lip)
    builder.add_shape_mesh(cup,mesh=newton.Mesh(vertices=v,indices=np.asarray(f).ravel()))
    builder.add_ground_plane(height=DISH_TOP)
    untouched=(.52,0,.08)
    volume_per_particle=spacing**3
    builder.add_particles(pos=[untouched]*count,vel=[(0,0,0)]*count,
                          mass=[1400*volume_per_particle]*count,
                          radius=[spacing*.5]*count,flags=flags.tolist())
    model=builder.finalize()
    model.mpm.viscosity.fill_(args.viscosity)
    model.mpm.friction.zero_()
    model.mpm.yield_pressure.fill_(10_000.)
    model.mpm.tensile_yield_ratio.fill_(args.tensile_pa/10_000.)
    config=SolverImplicitMPM.Config()
    config.voxel_size=spacing*1.8
    config.grid_type='sparse'
    config.grid_padding=0
    config.max_iterations=48
    config.tolerance=.0001
    config.collider_basis='pic'
    solver=SolverImplicitMPM(model,config=config)
    state,next_state=model.state(),model.state()
    state.mpm.particle_Jp.fill_(1)
    next_state.mpm.particle_Jp.fill_(1)
    surf=ParticleSurface(voxel_size=spacing*.55,kernel_radius=spacing*3.8,threshold=.235,
                         anisotropic=True,anisotropy_ratio=8.0,anisotropy_min_neighbors=8,
                         anisotropy_scale=1.4,kernel_scale=.6,field_smooth_iterations=1,
                         mesh_smooth_iterations=2,device='cuda:0')
    event_id=0
    emitted=0
    evidence=[]
    for i in range(round(args.duration*fps)+1):
        if i:
            for step in range(substeps):
                t=(i-1)/fps+(step+1)*dt
                pos,rot=pose(t)
                prev_pos, prev_rot=pose(t-dt)
                translation_rate=(pos-prev_pos)/dt
                angular_rate=(rot*prev_rot.inv()).as_rotvec()/dt
                state.body_q.assign(np.array([np.r_[pos,rot.as_quat()]],np.float32))
                state.body_qd.assign(np.array([np.r_[translation_rate,angular_rate]],np.float32))
                if event_id<len(events) and events[event_id][0]<=t:
                    loc=state.particle_q.numpy()
                    vel=state.particle_qd.numpy()
                    while event_id<len(events) and events[event_id][0]<=t:
                        _, ring, progress = events[event_id]
                        stop=emitted+len(ring)
                        loc[emitted:stop]=pos+rot.apply(lip+ring)
                        outlet_rate=translation_rate+np.cross(angular_rate,rot.apply(lip))
                        speed = args.initial_speed + (fall_speed-args.initial_speed)*progress**2
                        vel[emitted:stop]=outlet_rate+rot.apply([speed,0,0])
                        flags[emitted:stop]=active_flag
                        emitted=stop
                        event_id+=1
                    state.particle_q.assign(loc)
                    state.particle_qd.assign(vel)
                    model.particle_flags.assign(flags)
                    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
                if emitted:
                    state.clear_forces()
                    solver.step(state,next_state,None,None,dt)
                    next_state.body_q.assign(state.body_q)
                    next_state.body_qd.assign(state.body_qd)
                    solver.project_outside(next_state,next_state,dt)
                    state,next_state=next_state,state
        pos,rot=pose(i/fps)
        points=state.particle_q.numpy()[:emitted]
        assert np.isfinite(points).all()
        vertices=np.empty((0,3),np.float32)
        faces=np.empty((0,3),np.int32)
        if emitted:
            mesh=surf.extract(wp.array(points,dtype=wp.vec3),wp.full(emitted,spacing*.5,dtype=wp.float32))
            vert,ind,_=mesh.to_arrays()
            if vert is not None:
                vertices=vert.numpy()
                faces=ind.numpy().reshape(-1,3)
        np.savez_compressed(args.output/f'{i:04}.npz',vertices=vertices,triangles=faces,
                            particles=points,cup=pos,rotation=rot.as_quat(),
                            remaining_fraction=1-emitted/count)
        rad=np.linalg.norm(points[:,:2]-DISH_CENTER,axis=1)
        evidence.append({
            't':i/fps,'emitted':emitted,
            'midair':int(np.count_nonzero((points[:,2]>.025)&(points[:,2]<.053))),
            'on_plate':int(np.count_nonzero((points[:,2]<DISH_TOP+.012)&(rad<.069))),
            'below_support':int(np.count_nonzero(points[:,2]<DISH_TOP-.001)),
            'outside_dish':int(np.count_nonzero((points[:,2]<DISH_TOP+.002)&(rad>.069))),
        })
        if i%15==0:
            print('FRAME',i,evidence[-1],flush=True)
    (args.output/'report.json').write_text(json.dumps({
        'vessel':'ladle','spout_width':spout_width,'raise_lip':raise_lip,'fps':fps,
        'solver_hz':fps*substeps,'viscosity':args.viscosity,'tensile_pa':args.tensile_pa,
        'inlet': {'start_s':args.begin,'end_s':args.end,'startup_s':args.startup,'shutdown_s':args.shutdown,
                  'first_packet_s':events[0][0],'last_packet_s':events[-1][0],'exit_speed_m_s':fall_speed,
                  'initial_speed_m_s':args.initial_speed if args.startup else fall_speed},
        'boundary_condition':'Metered outlet in the Franka wrist frame, fully simulated downstream.',
        'total_particles':count,'frames':evidence,
    },indent=2))
if __name__=='__main__':
    main()
