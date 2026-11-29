import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation, Slerp
from sand_bed_surface import CELLS, DX, FLOOR, ORIGIN, surface
from two_pass import END_OF_SCRAPE, Lift, scrape_seconds


def sand_textures(out):
    rng = np.random.default_rng(917)
    dim = 768
    raw = rng.normal(size=(dim, dim))
    fine = gaussian_filter(raw, .32, mode='wrap')
    coarse = gaussian_filter(rng.normal(size=(dim, dim)), 2.2, mode='wrap')
    field = .84*fine/fine.std() + .18*coarse/coarse.std()
    speckle = rng.random((dim, dim))
    tones = 13.4*np.clip(field,-2.1,2.1) - 12.*(speckle<.034) + 11.*(speckle>.967)
    pigment = np.array([196.,171.,132.])
    color = np.uint8(np.clip(pigment + tones[...,None],0,255))
    Image.fromarray(color).save(out/'sand-color.png')
    gx = (np.roll(field,-1,axis=1)-np.roll(field,1,axis=1))*.094
    gy = (np.roll(field,-1,axis=0)-np.roll(field,1,axis=0))*.094
    normal = np.stack((-gx,gy,np.ones_like(gx)),axis=-1)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    Image.fromarray(np.uint8(np.clip((normal*.5+.5)*255,0,255))).save(out/'sand-normal.png')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('recording',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--gpu',type=int,default=1)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--freeze-stage',type=Path)
    parser.add_argument('--samples',type=int,default=8)
    parser.add_argument('--density',type=Path,required=True)
    parser.add_argument('--opaque',action='store_true')
    parser.add_argument('--width',type=int,default=1152)
    parser.add_argument('--output-frames',help='Inclusive first and last presentation index, e.g. 0-163.')
    parser.add_argument('--demo-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--camera',type=Path,help='JSON camera keys, at the 24 fps playback clock.')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    sand_textures(args.out)
    from isaacsim import SimulationApp
    width=args.width
    height=width*9//16
    app=SimulationApp({'headless':True,'renderer':'PathTracing','width':width,'height':height,
                       'anti_aliasing':0,'active_gpu':args.gpu,'disable_viewport_updates':True,'physics_gpu':args.gpu,'multi_gpu':False})
    try:
        import carb.settings
        import omni.usd
        import omni.replicator.core as rep
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
        sys.path.insert(0,str(args.demo_root))
        from common import recorder as R, sim as S
        from common.camera_track import CameraTrack
        track = CameraTrack(args.camera) if args.camera else None

        ctx=omni.usd.get_context()
        assert ctx.open_stage(str((args.recording/'scene.usda').resolve()))
        app.update()
        stage=ctx.get_stage()
        for p in stage.Traverse():
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/sand/particles')).MakeInvisible()
        settings=dict(R.ROOM_RENDER_SETTINGS)
        settings.update({'/rtx/pathtracing/spp':args.samples,'/rtx/pathtracing/totalSpp':32,
                          '/rtx/pathtracing/maxBounces':6,'/rtx/post/aa/op':0,
                         '/rtx/pathtracing/fireflyFilter/enabled':True})
        R.apply_render_settings(settings)
        camera=UsdGeom.Camera.Get(stage,'/World/Camera')
        eye=(.984,-.77,1.83)
        target=(.53,0.,1.048)
        S.set_pose(camera.GetPrim(),eye,R.look_at_quat(eye,target))
        camera.GetFocalLengthAttr().Set(43.)

        floor,dx,n,origin=FLOOR,DX,CELLS,ORIGIN
        x,y=np.meshgrid(origin[0]+np.arange(n)*dx,origin[1]+np.arange(n)*dx,indexing='ij')
        ix,iy=np.meshgrid(np.arange(n-1),np.arange(n-1),indexing='ij')
        corner=(ix*n+iy).ravel()
        indices=np.stack((corner,corner+n,corner+n+1,corner+1),axis=-1).ravel().astype(np.int32)
        mesh=UsdGeom.Mesh.Define(stage,'/World/SandSurface')
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        initial=np.stack((x,y,np.full_like(x,floor+.008)),axis=-1).reshape(-1,3).astype(np.float32)
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(initial))
        mesh.CreateExtentAttr().Set([Gf.Vec3f(*map(float,initial.min(axis=0))),Gf.Vec3f(*map(float,initial.max(axis=0)))])
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(corner),4,dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        uv=np.column_stack((x.ravel()-.38,y.ravel()+.15)).astype(np.float32)/.30
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(uv))
        look=UsdShade.Material.Define(stage,'/World/SandLook')
        shader=UsdShade.Shader.Define(stage,'/World/SandLook/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.92)
        shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
        shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.28)
        shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        texcoord=UsdShade.Shader.Define(stage,'/World/SandLook/UV')
        texcoord.CreateIdAttr('UsdPrimvarReader_float2')
        texcoord.CreateInput('varname',Sdf.ValueTypeNames.String).Set('st')
        texcoord.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        for key,input_name in (('color','diffuseColor'),('normal','normal')):
            node=UsdShade.Shader.Define(stage,f'/World/SandLook/{key}')
            node.CreateIdAttr('UsdUVTexture')
            node.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str((args.out/f'sand-{key}.png').resolve())))
            node.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
            node.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
            node.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if key=='color' else 'raw')
            node.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(texcoord.ConnectableAPI(),'result')
            if key=='normal':
                node.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.,2.,2.,1.))
                node.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.,-1.,-1.,0.))
            node.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
            socket=Sdf.ValueTypeNames.Color3f if key=='color' else Sdf.ValueTypeNames.Normal3f
            shader.CreateInput(input_name,socket).ConnectToSource(node.ConnectableAPI(),'rgb')
        coverage_primvar=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            'surfaceCoverage',Sdf.ValueTypeNames.FloatArray,UsdGeom.Tokens.vertex)
        coverage_primvar.Set(Vt.FloatArray.FromNumpy(np.ones(len(initial),np.float32)))
        reader=UsdShade.Shader.Define(stage,'/World/SandLook/Coverage')
        reader.CreateIdAttr('UsdPrimvarReader_float')
        reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set('surfaceCoverage')
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float)
        if not args.opaque:
            shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(reader.ConnectableAPI(),'result')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)

        with np.load(args.recording/'motion.npz') as record:
            bodies=record['transforms']; ticks=record['ticks']; names=record['links']
        heights=np.load(args.density,mmap_mode='r')
        assert heights.shape==(len(ticks),n,n),heights.shape
        rotations=[Slerp(ticks,Rotation.from_matrix(bodies[:,i,:3,:3]))
                   for i in range(bodies.shape[1])]
        lift=Lift(ticks,bodies,names)
        ops=[]
        for name in names:
            link=UsdGeom.Xformable(stage.GetPrimAtPath(name))
            op=link.MakeMatrixXform()
            link.SetResetXformStack(True)
            ops.append(op)
        rgb=rep.AnnotatorRegistry.get_annotator('rgb')
        product=rep.create.render_product('/World/Camera',(width,height))
        rgb.attach([product]); rep.orchestrator.set_capture_on_play(False)
        for _ in range(16):
            app.update()

        rough=np.clip(np.random.default_rng(19).normal(size=(n,n)),-1.6,1.6)
        fps=24
        if args.freeze_stage:
            frames=[438]
        elif args.preview:
            frames=[92,133,157,241,318,359,396,438]
        else:
            ranges=[tuple(map(int,interval.split('-'))) for interval in (args.output_frames or '0-479').split(',')]
            frames=[i for start,end in ranges for i in range(start,end+1)]

        for i in frames:
            presentation_time=i/fps
            if track:
                eye, target, focal = track.pose(i)
                S.set_pose(camera.GetPrim(),eye,R.look_at_quat(eye,target))
                camera.GetFocalLengthAttr().Set(focal)
            seconds=scrape_seconds(presentation_time)
            instant=float(np.clip(seconds*60.,ticks[0],ticks[-1]))
            k=min(len(ticks)-2,max(0,int(np.searchsorted(ticks,instant))-1))
            fraction=(instant-ticks[k])/(ticks[k+1]-ticks[k])
            z,covered=surface(heights[k],heights[k+1],fraction,rough)
            coverage_primvar.Set(Vt.FloatArray.FromNumpy(covered.ravel().astype(np.float32)))
            verts=np.stack((x,y,z),axis=-1).reshape(-1,3).astype(np.float32)
            dzx,dzy=np.gradient(z,dx)
            normal=np.stack((-dzx,-dzy,np.ones_like(z)),axis=-1).reshape(-1,3)
            normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal.astype(np.float32)))
            mesh.GetExtentAttr().Set([Gf.Vec3f(*map(float,verts.min(axis=0))),Gf.Vec3f(*map(float,verts.max(axis=0)))])
            lifted=lift.pose(presentation_time) if presentation_time>END_OF_SCRAPE else None
            for index, op in enumerate(ops):
                if lifted is None:
                    matrix=(1-fraction)*bodies[k,index].astype(float)+fraction*bodies[k+1,index]
                    matrix[:3,:3]=rotations[index](instant).as_matrix()
                else:
                    matrix=lifted[index]
                op.Set(Gf.Matrix4d(matrix.tolist()))
            if args.freeze_stage:
                stage.GetRootLayer().Export(str(args.freeze_stage.resolve()))
                print('FROZEN_SAND_STAGE',args.freeze_stage,flush=True)
                break
            rep.orchestrator.step(rt_subframes=6 if args.preview else 1,delta_time=0.,pause_timeline=True)
            frame=np.asarray(rgb.get_data())
            assert frame.shape[:2]==(height,width),(i,frame.shape)
            Image.fromarray(frame[...,:3]).save(args.out/f'{i:04}.png',compress_level=2)
            if i%12==0 or args.preview:
                print('SHOT',i,'time',round(seconds,3),flush=True)
        rgb.detach([product.path]); product.destroy()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__=='__main__':
    main()
