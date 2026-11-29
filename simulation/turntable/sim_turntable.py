"""Native CPU PhysX record-player hinges and an instrumented Franka grasp."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'isaac'))
from turntable_spec import BODY_CENTER,BODY_SIZE,DURATION,GRIP_TIP,HINGE,KNOB,LID_DEPTH,LID_HEIGHT,LID_LIMIT,LID_MASS,LID_WIDTH,RECORD,smooth,target_angle

p=argparse.ArgumentParser()
p.add_argument('--gpu',type=int,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--hinge-only',action='store_true')
args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True)

from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':640,'height':360,'active_gpu':args.gpu,
                   'physics_gpu':args.gpu,'multi_gpu':False})

try:
    from common import sim as S
    from common.franka import Franka
    from pxr import Gf,PhysxSchema,Sdf,Usd,UsdGeom,UsdPhysics

    sim=S.Sim(physics_dt=1/240,decimation=4,device='cpu',default_material=(.85,.68,.06))
    stage=sim.stage
    S.add_box(stage,'/World/Table', (1.69,1.09,.09),(.30,0,-.045))
    S.add_box(stage,'/World/TurntableBase',BODY_SIZE,BODY_CENTER)
    def body(path,location,mass,com=(0.,0.,0.)):
        prim=UsdGeom.Xform.Define(stage,path).GetPrim()
        S.set_pose(prim,pos=location,quat=(1.,0.,0.,0.))
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass_api=UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(mass)
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        ax=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        ax.CreateSolverPositionIterationCountAttr(16)
        ax.CreateSolverVelocityIterationCountAttr(4)
        ax.CreateAngularDampingAttr(.18)
        return prim
    def hinge(path,actor,axis,location,lo=None,hi=None):
        joint=UsdPhysics.RevoluteJoint.Define(stage,path)
        joint.CreateBody1Rel().SetTargets([actor.GetPath()])
        joint.CreateAxisAttr(axis)
        joint.CreateLocalPos0Attr(Gf.Vec3f(*location))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
        if lo is not None:
            joint.CreateLowerLimitAttr(lo)
            joint.CreateUpperLimitAttr(hi)
        return joint
    lid=body('/World/Lid',HINGE,LID_MASS,(.194,0.,.037))
    # Separate glass envelope collision proxies follow the same rigid link.
    for name,size,pos in (
        ('Top',(LID_DEPTH,LID_WIDTH,.0034),(LID_DEPTH/2,0,LID_HEIGHT)),
        ('Left',(LID_DEPTH,.0034,LID_HEIGHT),(LID_DEPTH/2,-LID_WIDTH/2+.002,LID_HEIGHT/2)),
        ('Right',(LID_DEPTH,.0034,LID_HEIGHT),(LID_DEPTH/2,LID_WIDTH/2-.002,LID_HEIGHT/2)),
        ('Front',(.0038,LID_WIDTH,LID_HEIGHT),(LID_DEPTH-.002,0,LID_HEIGHT/2)),
        ('Rear',(.0038,LID_WIDTH,LID_HEIGHT),(.002,0,LID_HEIGHT/2)),
        ('Grip',(.027,.029,.023),tuple(KNOB)),
    ):
        S.add_box(stage,f'/World/Lid/{name}',size,pos)
    lid_joint=hinge('/World/TurntableCoverRevolute',lid,'Y',HINGE,LID_LIMIT,0.0)
    if args.hinge_only:
        lid_drive=UsdPhysics.DriveAPI.Apply(lid_joint.GetPrim(),'angular')
        lid_drive.CreateTypeAttr('force')
        lid_drive.CreateStiffnessAttr(4.)
        lid_drive.CreateDampingAttr(.65)
        lid_drive.CreateMaxForceAttr(30.)
    platter=body('/World/Platter',RECORD,.31)
    cyl=UsdGeom.Cylinder.Define(stage,'/World/Platter/RecordProxy')
    cyl.CreateRadiusAttr(.153)
    cyl.CreateHeightAttr(.012)
    cyl.CreateAxisAttr('Z')
    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    platter_joint=hinge('/World/TurntablePlatterRevolute',platter,'Z',RECORD)
    motor=UsdPhysics.DriveAPI.Apply(platter_joint.GetPrim(),'angular')
    motor.CreateTypeAttr('force')
    motor.CreateStiffnessAttr(0.)
    motor.CreateDampingAttr(.95)
    motor.CreateMaxForceAttr(.16)
    motor.CreateTargetVelocityAttr(0.)

    base_shift=np.array([-.073,0.,0.])
    seq=[0,0,0,-2.356,0,2.353,.785]
    q=dict((f'panda_joint{k+1}',v) for k,v in enumerate(seq))
    q.update(panda_finger_joint1=.028,panda_finger_joint2=.028)
    robot=Franka(sim,base_pos=base_shift,init_q=q,finger_open=.028,arm_gains=(820.,83.),
                 self_collisions=True,solver_iterations=(14,4),max_depenetration_velocity=.9)
    hand_path=Sdf.Path('/World/Franka/panda_hand')
    grasp=UsdPhysics.FixedJoint.Define(stage,'/World/FrankaCoverGrasp')
    grasp.CreateBody0Rel().SetTargets([hand_path])
    grasp.CreateBody1Rel().SetTargets([lid.GetPath()])
    grasp.CreateJointEnabledAttr(False)
    grasp.CreateExcludeFromArticulationAttr(True)
    grasp.CreateCollisionEnabledAttr(False)

    # Finger contacts acknowledge the grip. Their simplified collision proxies
    # are filtered against the glass, while the measured local grasp constraint
    # carries the load. The arm must drive the cover against gravity and stops.
    contact_surfaces=('/World/Lid/Top','/World/Lid/Left','/World/Lid/Right',
                      '/World/Lid/Front','/World/Lid/Rear','/World/Lid/Grip')
    for name in ('panda_leftfinger','panda_rightfinger','panda_hand'):
        parent=stage.GetPrimAtPath('/World/Franka/'+name)
        if parent.IsValid():
            UsdPhysics.FilteredPairsAPI.Apply(parent).CreateFilteredPairsRel().SetTargets(
                [Sdf.Path(path) for path in contact_surfaces])

    stage.GetRootLayer().Export(str(args.output/'turntable-physics.usda'))
    sim.start()
    robot.initialize()
    _,q0=robot.hand_pose()
    grip_at_rest=Rotation.from_quat(q0[[1,2,3,0]])
    links={name:stage.GetPrimAtPath('/World/Franka/'+name) for name in robot.art.body_names}
    assert all(p.IsValid() for p in links.values())
    initial_tip=HINGE+KNOB+np.array([-.091,-.016,.091])

    def command(time):
        angle=target_angle(time)
        cover_r=Rotation.from_euler('Y',angle,degrees=True)
        approach=smooth((time-.35)/2.21)
        retreat=smooth((time-14.72)/2.43)
        tip=initial_tip*(1-approach)+(HINGE+cover_r.apply(KNOB))*approach
        tip+=np.array([-.118,.01,.105])*retreat
        grip=cover_r*grip_at_rest
        pos=tip-grip.apply([0.,0.,GRIP_TIP])
        robot.finger_open=.028-.0138*smooth((time-2.53)/.45)+.0138*smooth((time-14.47)/.31)
        robot.set_target(pos,grip.as_quat()[[3,0,1,2]],False)
        if args.hinge_only:
            lid_drive.GetTargetPositionAttr().Set(angle)
        return pos,tip

    for _ in range(130):
        command(0.)
        sim.step()

    previous=False
    frames=[]
    events=[]
    def world_of(prim,cache):
        return cache.GetLocalToWorldTransform(prim)
    def gquat(quat):
        return Gf.Quatf(float(quat.GetReal()),Gf.Vec3f(*quat.GetImaginary()))
    def do_grasp(time,enabled):
        transform=UsdGeom.XformCache(Usd.TimeCode.Default())
        hand_mat=world_of(links['panda_hand'],transform)
        lid_mat=world_of(lid,transform)
        if enabled:
            anchor=hand_mat*lid_mat.GetInverse()
            grasp.CreateLocalPos0Attr(Gf.Vec3f(0.))
            grasp.CreateLocalRot0Attr(Gf.Quatf(1.0))
            grasp.CreateLocalPos1Attr(Gf.Vec3f(*anchor.ExtractTranslation()))
            grasp.CreateLocalRot1Attr(gquat(anchor.ExtractRotationQuat()))
            hp,hq=robot.hand_pose()
            tip=hp+Rotation.from_quat(hq[[1,2,3,0]]).apply([0,0,GRIP_TIP])
            knob=np.asarray(lid_mat.Transform(Gf.Vec3d(*KNOB)))
            gap=float(np.linalg.norm(tip-knob)*1000)
            events.append({'name':'grasp','time_s':time,'gap_mm':gap,'finger_opening_m':robot.gripper_width()})
            if gap>12:
                raise RuntimeError(f'Unaligned grip: {gap:.2f} mm')
        else:
            events.append({'name':'release','time_s':time})
        grasp.GetJointEnabledAttr().Set(enabled)

    interval=1/60
    for step in range(round(DURATION/interval)+1):
        t=step*interval
        pos,tip=command(t)
        attached=2.98<=t<14.46 and not args.hinge_only
        if attached!=previous:
            do_grasp(t,attached)
            previous=attached
        motor.GetTargetVelocityAttr().Set(200.*smooth((t-6.32)/.59)*(1.-smooth((t-9.86)/.45)))
        sim.step()
        cache=UsdGeom.XformCache(Usd.TimeCode.Default())
        lid_mat=world_of(lid,cache)
        platter_mat=world_of(platter,cache)
        hp,hq=robot.hand_pose()
        gripper_tip=hp+Rotation.from_quat(hq[[1,2,3,0]]).apply([0,0,GRIP_TIP])
        measured_knob=np.asarray(lid_mat.Transform(Gf.Vec3d(*KNOB)))
        m=np.asarray(lid_mat).T
        degrees=float(np.degrees(np.arctan2(-m[2,0],m[0,0])))
        frames.append(dict(t=t,lid=m.tolist(),platter=np.asarray(platter_mat).T.tolist(),
                           links={name:np.asarray(world_of(prim,cache)).T.tolist() for name,prim in links.items()},
                           angle_deg=degrees,target_deg=target_angle(t),
                           hinge_error_mm=1e3*float(np.linalg.norm(m[:3,3]-HINGE)),
                           robot_error_mm=1e3*float(np.linalg.norm(hp-pos)),
                           grip_gap_mm=1e3*float(np.linalg.norm(gripper_tip-measured_knob)),
                           attached=attached))
        if step%60==0:
            print('TURN_TABLE',round(t,2),round(degrees,2),'target',round(target_angle(t),2),
                  'hand',round(frames[-1]['robot_error_mm'],2),'gap',round(frames[-1]['grip_gap_mm'],2),flush=True)

    arrays=np.array([f['angle_deg'] for f in frames])
    platter_arr=np.array([f['platter'] for f in frames])
    rev=np.unwrap(np.arctan2(platter_arr[:,1,0],platter_arr[:,0,0]))
    dt=interval
    middle=np.array([f['t'] for f in frames])
    play=(middle>=7.)&(middle<=9.3)
    tracking=np.array([f['angle_deg']-f['target_deg'] for f in frames])
    data={
       'backend':'Isaac Sim 5.1 native CPU PhysX',
       'hinge_limits_deg':[LID_LIMIT,0.], 'angle_min_deg':float(arrays.min()),
       'angle_max_deg':float(arrays.max()), 'closed_after_release_deg':float(arrays[-1]),
       'hinge_origin_error_mm':max(f['hinge_error_mm'] for f in frames),
       'max_angle_error_deg':float(np.max(np.abs(tracking))),
       'max_grasp_gap_mm':max((f['grip_gap_mm'] for f in frames if f['attached']),default=None),
       'platter_rpm_hold':float(np.median(np.diff(rev[play]))/dt*60/2/np.pi),
       'events':events,
       'held_by':'Native releasable fixed grasp constraint' if not args.hinge_only else 'Direct hinge drive for mechanism check',
    }
    data['ok'] = (arrays.min()<-64 and abs(arrays[-1])<2. and
                  data['hinge_origin_error_mm']<5. and data['max_angle_error_deg']<7. and
                  abs(data['platter_rpm_hold']-33.333)<2.0 and (
                      args.hinge_only or
                       (data['max_grasp_gap_mm']<12 and len(events)==2)))
    (args.output/'motion.json').write_text(json.dumps({'frames':frames,'checks':data}))
    (args.output/'evidence.json').write_text(json.dumps(data,indent=2))
    print('TURN_TABLE_RESULT',json.dumps(data),flush=True)
finally:
    app.close()
