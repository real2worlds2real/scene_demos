"""Render the revised rightward camera paths with the stabilized scene materials."""
import argparse
import json
from math import cos, pi, sin
from pathlib import Path
import sys

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from film_model_helpers import box, lathe

parser=argparse.ArgumentParser()
parser.add_argument('scene', choices=('cafe','booth','hall'))
parser.add_argument('frames')
parser.add_argument('--samples', type=int, default=36)
parser.add_argument('--preview', action='store_true')
parser.add_argument('--source-frames', type=int, default=240)
parser.add_argument('--output',type=Path)
parser.add_argument('--camera',type=Path,default=ROOT/'orbit-cameras.json')
parser.add_argument('--scene-file',type=Path)
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
old = ROOT/'scenes'
asset = {'cafe':'coffee-bar.blend',
         'hall':'ceramics-studio.blend',
         'booth':'listening-booth.blend'}[args.scene]
bpy.ops.wm.open_mainfile(filepath=str(args.scene_file or old/asset))
scene=bpy.context.scene
camera=scene.camera

def shader(name, **settings):
    node=bpy.data.materials[name].node_tree.nodes.get('Principled BSDF')
    for key, value in settings.items():
        node.inputs[key].default_value=value
    return node

def remove(*prefixes):
    for obj in list(bpy.data.objects):
        if obj.name.startswith(prefixes):
            bpy.data.objects.remove(obj,do_unlink=True)

def cafe():
    objects=bpy.data.objects
    latte=objects['Tall iced latte glass']
    jar=objects['Squared glass honey jar']
    shader('Hand-blown clear drink glass', Roughness=.16, **{'Coat Weight':0.})
    shader('Cold lemon tea', Roughness=.22, **{'Transmission Weight':.32})
    shader('Honey in the pantry jar', Roughness=.22, **{'Transmission Weight':.29})
    shader('Cloudy ice', Roughness=.28, **{'Transmission Weight':.34,'Subsurface Weight':.05})
    for name in ('Lemon tea volume','Amber pantry honey'):
        obj=objects[name]
        obj.scale.x=obj.scale.y=.965
    remove('Latte oat milk','Espresso gradient lower band','Thin floating foam')
    foam=bpy.data.materials['Cold milk and foam'].copy()
    foam.name='Latte milk, coffee and foam in a single body'
    nodes,links=foam.node_tree.nodes,foam.node_tree.links
    bsdf=nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value=.29
    bsdf.inputs['Subsurface Weight'].default_value=.04
    coords=nodes.new('ShaderNodeTexCoord')
    separate=nodes.new('ShaderNodeSeparateXYZ')
    links.new(coords.outputs['Generated'],separate.inputs[0])
    ramp=nodes.new('ShaderNodeValToRGB')
    entries=[
        (0.,(.55,.35,.20,1.)),(.42,(.50,.30,.157,1.)),(.51,(.42,.25,.124,1.)),
        (.61,(.24,.115,.051,1.)),(.76,(.18,.072,.031,1.)),(.87,(.52,.34,.20,1.)),
        (1.,(.63,.445,.29,1.)),
    ]
    for i,(pos,col) in enumerate(entries):
        element=ramp.color_ramp.elements[i] if i<2 else ramp.color_ramp.elements.new(pos)
        element.position=pos
        element.color=col
    links.new(separate.outputs['Z'],ramp.inputs[0])
    links.new(ramp.outputs[0],bsdf.inputs['Base Color'])
    profile=[(.0001,.011),(.032,.011),(.034,.023),(.0355,.057),
             (.0373,.090),(.0375,.105),(.0361,.108),(.0001,.108)]
    lathe('Continuous iced latte volume',profile,foam,latte.location,96,True)
    label=objects['Raw honey label lettering']
    normal=Vector((cos(-.46),sin(-.46),0))
    right=Vector((-normal.y,normal.x,0))
    label.rotation_euler=Matrix((right,Vector((0,0,1)),normal)).transposed().to_euler()
    label.location=jar.location+Vector((0,0,.054))+normal*.0479
    return [objects[name] for name in ('Low walnut serving board','Tall iced latte straw',
            'Short lemon iced tea glass','Squared glass honey jar')]+[latte]

def closed_lid(parent, material):
    # Each wall, the roof and the rim form one closed acrylic shell.
    depth,width,thickness,height=.412,.426,.0036,.0617
    verts=[]
    for x0,x1,y,z in ((0,depth,width/2,0),(0,depth,width/2,height),
                      (thickness,depth-thickness,width/2-thickness,0),
                      (thickness,depth-thickness,width/2-thickness,height-thickness)):
        verts.extend(((x0,-y,z),(x1,-y,z),(x1,y,z),(x0,y,z)))
    faces=[(4,5,6,7),(15,14,13,12)]
    for i in range(4):
        j=(i+1)%4
        faces.extend(((i,j,j+4,i+4),(i+8,i+12,j+12,j+8),(i,i+8,j+8,j)))
    geom=bpy.data.meshes.new('One-piece transparent acrylic')
    geom.from_pydata(verts,[],faces)
    bm=bmesh.new()
    bm.from_mesh(geom)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(geom)
    bm.free()
    cover=bpy.data.objects.new('One-piece acrylic dust cover',geom)
    bpy.context.collection.objects.link(cover)
    cover.parent=parent
    geom.materials.append(material)
    bevel=cover.modifiers.new('Soft moulded outside rim','BEVEL')
    bevel.width=.00073
    bevel.segments=3
    cover.modifiers.new('Stable flat-panel normals','WEIGHTED_NORMAL')
    return cover

def booth():
    objects=bpy.data.objects
    lid=objects['Lid hinge · local +Y']
    name='Grey violet tinted acrylic dustcover'
    shader(name,Roughness=.124,**{'Coat Weight':0.,'Transmission Weight':1.,'Specular IOR Level':.29})
    remove('Clear acrylic lid roof','Acrylic near side','Acrylic far side',
           'Acrylic front lip','Acrylic rear lip','Pressing microgroove')
    cover=closed_lid(lid,bpy.data.materials[name])
    shader('Glossy vinyl pressing', Roughness=.31,**{'Coat Weight':.04})
    shader('Fine horizontal turntable machining',Roughness=.36)
    mat=bpy.data.materials['Fine horizontal turntable machining']
    for node in mat.node_tree.nodes:
        if node.type=='VECT_MATH' and node.operation=='MULTIPLY':
            node.inputs[1].default_value=(1.1,47,58)
        elif node.type=='BUMP':
            node.inputs['Strength'].default_value=.075
    # Preserve the subtle pressing pattern at a scale legible behind the acrylic.
    mat=bpy.data.materials['Glossy vinyl pressing']
    nodes, links=mat.node_tree.nodes,mat.node_tree.links
    coords=nodes.new('ShaderNodeTexCoord')
    center=nodes.new('ShaderNodeVectorMath')
    center.operation='SUBTRACT'
    center.inputs[1].default_value=(.5,.5,0)
    links.new(coords.outputs['Generated'],center.inputs[0])
    plane=nodes.new('ShaderNodeVectorMath')
    plane.operation='MULTIPLY'
    plane.inputs[1].default_value=(1,1,0)
    links.new(center.outputs[0],plane.inputs[0])
    wave=nodes.new('ShaderNodeTexWave')
    wave.wave_type='RINGS'
    wave.rings_direction='Z'
    wave.inputs['Scale'].default_value=5.0
    wave.inputs['Distortion'].default_value=0.
    links.new(plane.outputs[0],wave.inputs[0])
    ramp=nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color=(.020,.020,.023,1.)
    ramp.color_ramp.elements[1].color=(.027,.027,.030,1.)
    links.new(wave.outputs['Color'],ramp.inputs[0])
    links.new(ramp.outputs[0],nodes['Principled BSDF'].inputs['Base Color'])
    return [cover,objects['Machined aluminium record player plinth']]

def hall():
    objects=bpy.data.objects
    targets=[]
    for prefix in ('Window wheel','Second wheel'):
        base=objects[prefix+' cast base']
        x,y,z=base.location
        remove(prefix+' wheel pan',prefix+' pan insert')
        p=[(.174,-.359),(.243,-.359),(.267,-.348),(.280,-.327),
           (.284,-.292),(.281,-.286),(.271,-.286),(.266,-.293),
           (.259,-.319),(.251,-.330),(.232,-.337),(.174,-.337),(.174,-.359)]
        pan=lathe(prefix+' recessed splash basin',p,bpy.data.materials['Mustard wheel splash-pan enamel'],
                  (x,y,0),96)
        mat=bpy.data.materials['Frame grey enamel']
        for xx,yy in ((.182,-.175),(.182,.175),(-.199,0)):
            foot=box(prefix+' rubber leveling foot',(x+xx,y+yy,-.839),(.085,.083,.107),mat,.010)
            targets.append(foot)
        targets.extend((base,pan))
    return targets

region_objects={'cafe':cafe,'booth':booth,'hall':hall}[args.scene]()
output=args.output or Path('renders')/args.scene
output.mkdir(parents=True,exist_ok=True)
width,height=(1008,567) if args.preview else (1280,720)
scene.render.resolution_x=width
scene.render.resolution_y=height
scene.render.resolution_percentage=100
scene.render.use_border=False
scene.render.use_crop_to_border=False
scene.render.use_persistent_data=True
scene.render.image_settings.color_mode='RGB'
scene.render.image_settings.compression=10
scene.cycles.samples=args.samples
scene.cycles.adaptive_threshold=.018 if args.scene in ('cafe','booth') else .023
scene.cycles.adaptive_min_samples=12
scene.cycles.use_denoising=True
scene.cycles.denoiser='OPTIX'
if args.scene in ('cafe','booth'):
    scene.cycles.caustics_reflective=False
    scene.cycles.caustics_refractive=True
    scene.cycles.sample_clamp_indirect=7.5
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX'
prefs.get_devices()
for item in prefs.devices:
    item.use=item.type=='OPTIX'
scene.cycles.device='GPU'

plan=json.loads(args.camera.read_text())[args.scene]

def camera_at(frame):
    eye=Vector(plan['eye'][frame])
    target=Vector(plan['target'][frame])
    camera.location=eye
    camera.rotation_euler=(target-eye).to_track_quat('-Z','Y').to_euler()
    camera.data.lens=plan['lens'][frame]
    camera.data.dof.aperture_fstop=plan['fstop']
    camera.data.dof.focus_distance=(target-eye).length

def report_bounds():
    points=[world_to_camera_view(scene,camera,obj.matrix_world@Vector(point))
            for obj in region_objects for point in obj.bound_box]
    x0,x1=[int(f(c.x for c in points)*width) for f in (min,max)]
    y0,y1=[int((1-f(c.y for c in points))*height) for f in (max,min)]
    return x0,y0,x1,y1

indices=[]
for span in args.frames.split(','):
    limits=[int(value) for value in span.split('-')]
    indices.extend(range(limits[0],limits[-1]+1))
for frame in indices:
    camera_at(frame)
    bpy.context.view_layer.update()
    bounds=report_bounds()
    scene.render.filepath=str((output/f'{frame:04d}.png').resolve())
    bpy.ops.render.render(write_still=True)
    print('SHOT',args.scene,frame,*bounds,flush=True)
