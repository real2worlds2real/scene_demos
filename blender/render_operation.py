"""Render the existing manipulation assets in the approved room lighting."""
from pathlib import Path
import argparse
import json
from math import cos, pi
import sys

import bpy
import bmesh
from mathutils import Matrix, Quaternion, Vector
import numpy as np

root=Path(__file__).resolve().parent
room_stage=root/'scenes'
cache=root/'cache'
honey=cache/'honey'
cup_project=cache/'cup'
vinyl=cache/'turntable'

parser=argparse.ArgumentParser()
parser.add_argument('shot',choices=('honey','cup','vinyl'))
parser.add_argument('--samples',type=int,default=31)
parser.add_argument('--gpu',action='store_true')
parser.add_argument('--preview',action='store_true')
parser.add_argument('--frames')
parser.add_argument('--inspect',action='store_true')
parser.add_argument('--output',type=Path)
parser.add_argument('--camera',type=Path,help='JSON list of frame, eye, target, and focal_mm.')
parser.add_argument('--scene-file',type=Path)
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
shot=args.shot
stage={
    'honey':'coffee-bar.blend',
    'cup':'ceramics-studio.blend',
    'vinyl':'listening-booth.blend',
}[shot]
bpy.ops.wm.open_mainfile(filepath=str(args.scene_file or room_stage/stage))
scene=bpy.context.scene
output=args.output or Path('renders')/f'{shot}-{"preview" if args.preview else "frames"}'
output.mkdir(parents=True,exist_ok=True)
objects=bpy.data.objects
link_names=('panda_link0','panda_link1','panda_link2','panda_link3',
    'panda_link4','panda_link5','panda_link6','panda_link7','panda_hand','panda_leftfinger','panda_rightfinger')
links={obj.name.split('.')[0]:obj for obj in objects['panda'].children
       if obj.name.split('.')[0] in link_names}
assert links.keys()==set(link_names)
cam=scene.camera

def smooth(u):
    p=min(1.,max(0.,u))
    return p*p*(3-2*p)

def sampler(rows,clock,fps):
    index=min(len(rows)-1,max(0,clock*fps))
    i=int(index)
    return rows[i],rows[min(i+1,len(rows)-1)],index-i

def pose_at(obj,a,b,w,delta=Vector((0,0,0))):
    pose=Matrix(a).lerp(Matrix(b),w)
    pose.translation+=delta
    obj.matrix_world=pose

def apply_links(a,b,w,delta=Vector((0,0,0))):
    for name in a['links']:
        pose_at(links[name],a['links'][name],b['links'][name],w,delta)

def set_camera(eye,target,focal):
    cam.location=eye
    cam.rotation_euler=(target-eye).to_track_quat('-Z','Y').to_euler()
    cam.data.lens=focal
    cam.data.dof.use_dof=True
    cam.data.dof.aperture_fstop=11.3
    cam.data.dof.focus_distance=(target-eye).length

if shot=='honey':
    meta=json.loads((honey/'honey-motion.json').read_text())
    script_clock=json.loads((honey/'honey-clock.json').read_text())
    prior=json.loads((honey/'franka-motion-slow-low.json').read_text())['frames']
    flow=objects['Honey · Newton surface']
    cup=objects['Pour cup · recorded hand mount']
    m=bpy.data.materials['Amber honey']
    bsdf=m.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value=.10
    bsdf.inputs['Coat Weight'].default_value=.06
    source=honey/'early-surface'
    settled=honey/'settled-surface'
    evidence=json.loads((settled/'report.json').read_text())['frames']
    last_airborne=max(i for i,f in enumerate(evidence) if f['midair']>0)
    assert last_airborne/30. < meta['turn_at']-.60
    last_surface=-1
    def apply(frame):
        global last_surface
        t=script_clock[frame]
        i=min(len(evidence)-1,round(t*30))
        a,b,w=sampler(meta['frames'],t,60)
        if t<4.90:
            a,b,w=sampler(prior,t,30)
        apply_links(a,b,w)
        if t<4.90:
            pos=Vector(a['cup']).lerp(Vector(b['cup']),w)
        else:
            pos=Vector(a['placement']).lerp(Vector(b['placement']),w)
        q=lambda z:Quaternion((z['rotation'][3],*z['rotation'][:3]))
        cup.location=pos
        cup.rotation_mode='QUATERNION'
        cup.rotation_quaternion=q(a).slerp(q(b),w)
        if i!=last_surface:
            selected=source if i<=155 else settled
            with np.load(selected/f'{i:04}.npz') as data:
                geom=bpy.data.meshes.new(f'Continuous honey replay {i}')
                geom.from_pydata(data['vertices'].tolist(),[],data['triangles'].tolist())
            geom.materials.append(m)
            geom.update()
            for poly in geom.polygons:
                poly.use_smooth=True
            former=flow.data
            flow.data=geom
            bpy.data.meshes.remove(former)
            last_surface=i
        p=smooth(frame/479)
        eye=Vector((1.02,-.454,.345)).lerp(Vector((.91,-.408,.315)),p)
        target=Vector((.520,.015,.097)).lerp(Vector((.518,.022,.069)),p)
        set_camera(eye,target,39.6+1.8*p)
        return f'{t:.4f} {i} {evidence[i]["midair"]}'

elif shot=='cup':
    meta=json.loads((cup_project/'cup-motion.json').read_text())
    cfg=json.loads((cup_project/'fracture_configuration.json').read_text())
    check=json.loads((cup_project/'fracture_validation.json').read_text())
    assert check['ok']
    with np.load(cup_project/'fracture_motion.npz') as cache:
        intact,shards,broken=cache['intact'],cache['pieces'],cache['broken']
    cup=objects[cfg['source_object']]
    pieces=[objects[p['object']] for p in cfg['pieces']]
    center=Vector(cfg['center'])
    correction=Vector((.245,.125,0))
    drop_offset=correction+Vector((.49,0,0))
    initial_matrix=Matrix(cfg['source_matrix'])
    table_start=Vector(meta['rested'])+Vector((0,0,.00055))
    airborne=Vector(meta['airborne'])
    def quat(v):
        return Quaternion((v[3],v[0],v[1],v[2]))
    native_rotation=quat(meta['release_rotation'])
    release=meta['release_at']
    pickup=meta['pick_at']
    def native(rows,t):
        k=min(len(rows)-1,max(0,t*24))
        i=int(k)
        a,b,w=rows[i],rows[min(i+1,len(rows)-1)],k-i
        return Vector(a[:3]).lerp(Vector(b[:3]),w)+drop_offset,quat(a[3:]).slerp(quat(b[3:]),w)
    def apply(frame):
        t=frame/24
        a,b,w=sampler(meta['frames'],t,60)
        apply_links(a,b,w,correction)
        clock=max(0,t-release)
        physics_time=clock*.72
        i=min(len(broken)-1,int(physics_time*24))
        fractured=bool(broken[i])
        cup.hide_render=fractured
        if t<pickup:
            pos,ori=table_start+correction,Quaternion()
        elif t<release:
            pos=Vector(a['placement']).lerp(Vector(b['placement']),w)
            ori=quat(a['rotation']).slerp(quat(b['rotation']),w)
            attach=smooth((t-pickup)/.53)
            pos=table_start.lerp(pos,attach)
            ori=Quaternion().slerp(ori,attach)
            sync=smooth((t-9.00)/(release-9.00))
            pos=pos.lerp(airborne,sync)+correction
            ori=ori.slerp(native_rotation,sync)
        else:
            pos,ori=native(intact,physics_time)
        if not fractured:
            cup.matrix_world=Matrix.Translation(pos)@ori.to_matrix().to_4x4()@Matrix.Translation(-center)@initial_matrix
        for j,obj in enumerate(pieces):
            obj.hide_render=not fractured
            if fractured:
                obj.location,ori=native(shards[:,j],physics_time)
                obj.rotation_mode='QUATERNION'
                obj.rotation_quaternion=ori
        p=smooth(frame/479)
        lift=smooth((t-pickup)/2.49)
        follow=smooth((t-release-.12)/1.37)
        eye=Vector((1.62,.49,.622)).lerp(Vector((1.49,.53,.511)),p)
        target=Vector((.734,.124,.115+.088*lift-.111*follow))
        set_camera(eye,target,37.1+2.2*p)
        return f'{t:.4f} {physics_time:.4f} {int(fractured)}'

else:
    motion=json.loads((vinyl/'motion.json').read_text())
    assert motion['checks']['ok'],motion['checks']
    script=root/'render_orbit.py'
    # Reuse the exact approved dust-cover and pressing materials from the wide shot.
    api=script.read_text()
    api=api[api.index('def shader('):api.index('def hall():')]
    exec(api,globals())
    booth()
    lid=objects['Lid hinge · local +Y']
    platter=objects['Platter rotor · local +Z']
    def apply(frame):
        native_time=frame/24*.900
        a,b,w=sampler(motion['frames'],native_time,60)
        apply_links(a,b,w)
        pose_at(lid,a['lid'],b['lid'],w)
        pose_at(platter,a['platter'],b['platter'],w)
        p=(1-cos(pi*frame/479))*.5
        # Frame the full lid excursion with one continuous dolly.
        opened=.82
        eye=Vector((1.366,-.667,.577)).lerp(Vector((1.18,-.571,.492)),p)
        eye+=Vector((.085,-.04,.061))*opened
        target=Vector((.538,-.013,.199)).lerp(Vector((.528,-.012,.178)),p)
        target.z+=.069*opened
        set_camera(eye,target,39.6+1.3*p-3.7*opened)
        return f'{native_time:.4f} {a["angle_deg"]:.3f}'

if not args.inspect:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from bake_set import bake_set
    animated=set(links.values())
    if shot=='honey':
        animated.update((cup,flow))
    elif shot=='cup':
        animated.update((cup,*pieces))
    else:
        animated.update((lid,platter))
    bake_set(scene,animated)
scene.render.engine='CYCLES'
scene.render.resolution_x=1008 if args.preview else 1280
scene.render.resolution_y=567 if args.preview else 720
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.render.image_settings.compression=12
scene.render.fps=24
scene.render.use_persistent_data=True
scene.cycles.samples=args.samples
scene.cycles.use_denoising=True
scene.cycles.adaptive_threshold=.020
scene.cycles.adaptive_min_samples=10
scene.view_settings.exposure+=.14
if args.gpu:
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='OPTIX'
    prefs.get_devices()
    for device in prefs.devices:
        device.use=device.type=='OPTIX'
    scene.cycles.device='GPU'
    scene.cycles.denoiser='OPTIX'
else:
    scene.cycles.device='CPU'
    scene.cycles.denoiser='OPENIMAGEDENOISE'
if shot=='vinyl':
    scene.cycles.caustics_reflective=False
    scene.cycles.caustics_refractive=True
    scene.cycles.sample_clamp_indirect=7.5
if args.frames:
    indices=[]
    for token in args.frames.split(','):
        limits=[int(v) for v in token.split('-')]
        indices.extend(range(limits[0],limits[-1]+1))
elif args.preview:
    indices={'honey':[0,156,192,211,233,251,277,302,363,479],
        'cup':[0,70,112,130,161,202,224,232,236,247,479],
        'vinyl':[0,105,175,275,399,479]}[shot]
else:
    required=set(range(0,480,2))|{479}
    if shot=='cup':
        required.update(range(218,266))
    if shot=='vinyl':
        required.update(range(284,333))
    if shot=='honey':
        required.update(range(190,246))
    indices=sorted(required)
keyframes = json.loads(args.camera.read_text()) if args.camera else None
for frame in indices:
    state=apply(frame)
    if keyframes:
        time = [key['frame'] for key in keyframes]
        assert all(a < b for a,b in zip(time,time[1:])), 'Camera frame numbers must increase'
        eye = Vector(np.array([np.interp(frame,time,[key['eye'][i] for key in keyframes]) for i in range(3)]))
        target = Vector(np.array([np.interp(frame,time,[key['target'][i] for key in keyframes]) for i in range(3)]))
        focal = np.interp(frame,time,[key['focal_mm'] for key in keyframes])
        set_camera(eye,target,float(focal))
    if args.inspect:
        bpy.context.view_layer.update()
        dep=bpy.context.evaluated_depsgraph_get()
        c=cam.evaluated_get(dep).matrix_world
        print('CAMERA',cam.name,tuple(c.translation),cam.rotation_mode,
              tuple(c.to_quaternion()@Vector((0,0,-1))),cam.data.clip_start,flush=True)
        for dx,dy in ((0,0),(.15,.1),(-.15,-.1),(.23,-.1),(-.23,.1)):
            ray=(c.to_quaternion()@Vector((dx,dy,-1))).normalized()
            hit,at,_,_,obj,_=scene.ray_cast(dep,c.translation,ray,distance=4.)
            print('RAY',dx,dy,obj.name if hit else '',tuple(round(v,4) for v in at),flush=True)
        continue
    scene.render.filepath=str((output/f'{frame:04}.png').resolve())
    bpy.ops.render.render(write_still=True)
    print('CLOSE',shot,frame,state,flush=True)
