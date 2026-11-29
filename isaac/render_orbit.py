import argparse
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator


PATHS={
    'kitchen-wood': {
        'eyes': [(-2.29,-1.59,1.88),(-2.15,-1.32,1.88),(-2.04,-.98,1.83),(-1.96,-.69,1.79)],
        'targets': [(-3.03,.72,1.26),(-3.05,.76,1.25),(-3.02,.76,1.22),(-2.90,.72,1.20)],
        'lens': [22.,23.,25.,28.], 'iso':100.,
    },
    'kitchen': {
        'eyes': [(1.20,-2.02,1.77),(1.57,-1.74,1.77),(1.79,-1.39,1.71),(1.53,-1.08,1.68)],
        'targets': [(-.02,.02,1.22),(.14,.02,1.21),(.37,0.,1.17),(.44,0.,1.11)],
        'lens': [22.,23.,26.,31.], 'iso':100.,
    },
    'study': {
        'eyes': [(1.56,-2.02,2.06),(1.72,-1.72,2.09),(1.81,-1.39,2.03),(1.39,-1.19,1.88)],
        'targets': [(.23,.06,1.34),(.33,.06,1.28),(.43,.02,1.20),(.53,0.,1.12)],
        'lens': [22.,24.,27.,34.], 'iso':102.,
    },
    'living': {
        'eyes': [(.27,-2.11,1.91),(.85,-1.98,1.93),(1.48,-1.72,1.81),(1.14,-1.38,1.65)],
        'targets': [(.94,.79,1.23),(.63,.48,1.25),(.45,.12,1.20),(.51,0.,1.12)],
        'lens': [21.,23.,27.,33.], 'iso':610.,
    },
}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scene',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('kind',choices=PATHS)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--frames',default='0-431')
    parser.add_argument('--spp',type=int,default=3)
    parser.add_argument('--native-aa',action='store_true',help='Render native pixels without temporal upscaling.')
    parser.add_argument('--hold',type=int,help='Render all requested frames at this camera index.')
    parser.add_argument('--preroll',type=int,default=0,help='Prime render histories before the recorded range.')
    parser.add_argument('--opening-left', type=float, default=0.0,
                        help='Move the opening camera left by this many metres, easing back in 5.5 seconds.')
    parser.add_argument('--demo-root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--camera',type=Path,help='JSON camera path with eyes, targets, lens, and iso.')
    args=parser.parse_args()
    if args.camera:
        import json
        PATHS[args.kind]=json.loads(args.camera.read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    from isaacsim import SimulationApp
    height=args.width*9//16
    app=SimulationApp({'headless':True,'renderer':'PathTracing','width':args.width,'height':height,
                       'anti_aliasing':0 if args.native_aa else 3,'active_gpu':args.gpu,
                       'physics_gpu':args.gpu,'multi_gpu':False})
    try:
        import omni.usd
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom, UsdPhysics
        sys.path.insert(0,str(args.demo_root))
        from common import recorder as R, sim as S

        ctx=omni.usd.get_context()
        assert ctx.open_stage(str(args.scene.resolve()))
        app.update()
        stage=ctx.get_stage()
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        for path in ('/World/goal_marker','/World/goal'):
            prim=stage.GetPrimAtPath(path)
            if prim.IsValid():
                UsdGeom.Imageable(prim).MakeInvisible()
        settings=dict(R.ROOM_RENDER_SETTINGS)
        settings.update({'/rtx/pathtracing/spp':args.spp,'/rtx/pathtracing/totalSpp':args.spp,
                         '/rtx/pathtracing/maxBounces':5,'/rtx/post/tonemap/filmIso':PATHS[args.kind]['iso']})
        if args.native_aa:
            settings['/rtx/post/aa/op']=0
            settings['/rtx/pathtracing/fireflyFilter/enabled']=True
        R.apply_render_settings(settings)
        if args.kind=='living':
            position=(2.5,1.35,2.78)
            rotation=R.look_at_quat(position,(2.85,.82,.62))
            S.add_light(stage,'/World/OrbitLoungeFill','Rect',220.,pos=position,quat=rotation,
                        width=1.55,height=1.05,color_temperature=4700.)
        camera=UsdGeom.Camera.Define(stage,'/World/OrbitCamera')
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.025,40.))
        transform=camera.MakeMatrixXform()
        points=PATHS[args.kind]
        plan={key:PchipInterpolator([0.,.27,.65,1.],points[key],axis=0) for key in ('eyes','targets','lens')}

        def set_camera(progress):
            eased=.5-.5*np.cos(np.pi*progress)
            eye=Gf.Vec3d(*plan['eyes'](eased))
            target=Gf.Vec3d(*plan['targets'](eased))
            up = Gf.Vec3d(0., 0., 1.)
            if args.opening_left:
                phase = min(1., progress * 431. / (5.5 * 24.))
                weight = 1. - phase**3 * (10. + phase * (-15. + 6. * phase))
                screen_left = -Gf.Cross(up, eye - target).GetNormalized()
                shift = screen_left * (weight * args.opening_left)
                eye += shift
                target += shift * .68
            transform.Set(Gf.Matrix4d().SetLookAt(eye,target,up).GetInverse())
            camera.GetFocalLengthAttr().Set(float(plan['lens'](eased)))

        set_camera(0.)
        product=rep.create.render_product(str(camera.GetPath()),(args.width,height))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb'); rgb.attach([product])
        rep.orchestrator.set_capture_on_play(False)
        for _ in range(15):
            app.update()
        if args.preview:
            sequence=list(enumerate((0.,.29,.57,.80,1.)))
        else:
            ranges=[tuple(map(int,part.split('-'))) for part in args.frames.split(',')]
            sequence=[(i,i/431.) for start,end in ranges for i in range(start,end+1)]
        started=monotonic()
        previous=None
        for seq_index,(i,u) in enumerate(sequence):
            if args.hold is not None:
                u=args.hold/431.
            if args.preroll and (seq_index==0 or sequence[seq_index-1][0]+1!=i):
                for j in range(i-args.preroll,i):
                    set_camera(max(0,j)/431.)
                    rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=True)
            set_camera(u)
            if args.preview:
                rep.orchestrator.step(rt_subframes=3,delta_time=0.,pause_timeline=True)
            elif args.native_aa:
                rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=True)
            else:
                app.update()
            frame=np.asarray(rgb.get_data())
            if frame.shape[:2]!=(height,args.width):
                rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=True)
                frame=np.asarray(rgb.get_data())
            assert frame.shape[:2]==(height,args.width),(i,frame.shape)
            rgb8=np.ascontiguousarray(frame[...,:3],dtype=np.uint8)
            if previous is not None and not np.any(rgb8!=previous):
                rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=True)
                rgb8=np.ascontiguousarray(np.asarray(rgb.get_data())[...,:3],dtype=np.uint8)
            previous=rgb8.copy()
            Image.fromarray(rgb8).save(args.out/f'{i:04}.png',compress_level=2)
            if i%12==0 or args.preview:
                print('CAMERA',i,round(u,4),round(monotonic()-started,2),flush=True)
        rgb.detach([product.path]);product.destroy()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__=='__main__':
    main()
