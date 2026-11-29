import bpy
import math

def material(name, color, roughness=.4, metallic=0.0, **values):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    p = m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (*color,1)
    p.inputs['Roughness'].default_value = roughness
    p.inputs['Metallic'].default_value = metallic
    for key,value in values.items():
        p.inputs[key].default_value = value
    return m

def grain(name, dark, light, stretch, roughness, amount, distance):
    m = material(name,light,roughness)
    nodes, links = m.node_tree.nodes,m.node_tree.links
    tex = nodes.new('ShaderNodeTexCoord')
    mapping=nodes.new('ShaderNodeVectorMath')
    mapping.operation='MULTIPLY'
    mapping.inputs[1].default_value=stretch
    links.new(tex.outputs['Object'],mapping.inputs[0])
    noise=nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=5
    noise.inputs['Detail'].default_value=4
    links.new(mapping.outputs['Vector'],noise.inputs['Vector'])
    ramp=nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position=.21
    ramp.color_ramp.elements[0].color=(*dark,1)
    ramp.color_ramp.elements[1].position=.78
    ramp.color_ramp.elements[1].color=(*light,1)
    links.new(noise.outputs['Fac'],ramp.inputs[0])
    p=nodes.get('Principled BSDF')
    links.new(ramp.outputs[0],p.inputs['Base Color'])
    bump=nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=amount
    bump.inputs['Distance'].default_value=distance
    links.new(noise.outputs['Fac'],bump.inputs['Height'])
    links.new(bump.outputs['Normal'],p.inputs['Normal'])
    return m

def soften(obj, width, segments=4):
    b=obj.modifiers.new('Rounded edges','BEVEL')
    b.width=width
    b.segments=segments
    obj.modifiers.new('Weighted normals','WEIGHTED_NORMAL')

def box(name, loc, dims, mat, radius=.004, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1)
    o=bpy.context.object
    o.name=name
    o.dimensions=dims
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    o.location=loc
    if parent: o.parent=parent
    o.data.materials.append(mat)
    if radius: soften(o,radius)
    return o

def lathe(name, profile, mat, center, segments=96, cap_ends=False):
    points=[(r*math.cos(2*math.pi*i/segments),r*math.sin(2*math.pi*i/segments),z)
            for r,z in profile for i in range(segments)]
    faces=[(j*segments+i,j*segments+(i+1)%segments,
            (j+1)*segments+(i+1)%segments,(j+1)*segments+i)
           for j in range(len(profile)-1) for i in range(segments)]
    if cap_ends:
        bottom, top = len(points), len(points) + 1
        points.extend([(0.,0.,profile[0][1]), (0.,0.,profile[-1][1])])
        last = (len(profile)-1)*segments
        for i in range(segments):
            following = (i+1)%segments
            faces.extend([(following,i,bottom), (last+i,last+following,top)])
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(points,[],faces)
    mesh.update()
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    obj.location=center
    obj.data.materials.append(mat)
    for polygon in mesh.polygons: polygon.use_smooth=True
    return obj

