"""Combine static scenery for the render while preserving local shader coordinates."""
import bpy
import numpy as np

def bake_set(scene, dynamic):
    bpy.context.view_layer.update()
    depsgraph=bpy.context.evaluated_depsgraph_get()
    candidates=[]
    for obj in scene.objects:
        if obj.type!='MESH' or obj.hide_render or not obj.visible_get():
            continue
        if obj.name.startswith(('panda_', 'REMO_Shard_','collisions')):
            continue
        chain={obj}
        parent=obj.parent
        while parent is not None:
            chain.add(parent)
            parent=parent.parent
        if chain & dynamic:
            continue
        candidates.append(obj)
    if not candidates:
        return
    vertices=[]
    material_indices=[]
    faces=[]
    smooth=[]
    local=[]
    generated=[]
    normals=[]
    uv_coords=[]
    mats={}
    count=0

    def scenery_material(material):
        key=material.name if material else ''
        if key not in mats:
            if material is None:
                mat=bpy.data.materials.new('Neutral stage geometry')
            else:
                mat=material.copy()
                if mat.use_nodes:
                    nodes,links=mat.node_tree.nodes,mat.node_tree.links
                    for node in list(nodes):
                        if node.type!='TEX_COORD' or node.object:
                            continue
                        for out,attr in (('Object','stage_local'),('Generated','stage_generated')):
                            connections=list(node.outputs[out].links)
                            if not connections:
                                continue
                            reader=nodes.new('ShaderNodeAttribute')
                            reader.attribute_name=attr
                            for connection in connections:
                                links.new(reader.outputs['Vector'],connection.to_socket)
            mats[key]=(len(mats),mat)
        return mats[key][0]

    for obj in candidates:
        evaluated=obj.evaluated_get(depsgraph)
        data=evaluated.to_mesh(preserve_all_data_layers=True,depsgraph=depsgraph)
        mat_ids={n:scenery_material(material) for n,material in enumerate(data.materials)}
        if not mat_ids:
            mat_ids[0]=scenery_material(None)
        if len(data.vertices):
            array=np.empty((len(data.vertices),3),np.float32)
            data.vertices.foreach_get('co',array.ravel())
            transform=np.asarray(obj.matrix_world)
            matrix=transform[:3,:3]
            world=array@matrix.T+transform[:3,3]
            vertices.extend(world.tolist())
            local.append(array)
            low=array.min(axis=0)
            generated.append((array-low)/np.maximum(array.max(axis=0)-low,.000001))
            loop=np.empty((len(data.loops),3),np.float32)
            data.corner_normals.foreach_get('vector',loop.ravel())
            loop=loop@np.linalg.inv(matrix)
            loop/=np.maximum(np.linalg.norm(loop,axis=1,keepdims=True),1e-9)
            normals.extend(loop.tolist())
            if data.uv_layers and len(data.loops):
                uv=np.empty((len(data.loops),2),np.float32)
                data.uv_layers.active.data.foreach_get('uv',uv.ravel())
                uv_coords.append(uv)
            else:
                uv_coords.append(np.zeros((len(data.loops),2),np.float32))
            for polygon in data.polygons:
                faces.append(tuple(count+index for index in polygon.vertices))
                material_indices.append(mat_ids[polygon.material_index])
                smooth.append(polygon.use_smooth)
            count+=len(data.vertices)
        evaluated.to_mesh_clear()
    mesh=bpy.data.meshes.new('Combined static room geometry')
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    for _,material in mats.values():
        mesh.materials.append(material)
    mesh.polygons.foreach_set('material_index',material_indices)
    mesh.polygons.foreach_set('use_smooth',smooth)
    mesh.normals_split_custom_set(normals)
    if uv_coords:
        uv=mesh.uv_layers.new(name='UVMap')
        uv.data.foreach_set('uv',np.concatenate(uv_coords).ravel())
    for name,coords in (('stage_local',local),('stage_generated',generated)):
        attr=mesh.attributes.new(name,'FLOAT_VECTOR','POINT')
        attr.data.foreach_set('vector',np.concatenate(coords).ravel())
    result=bpy.data.objects.new('Render-only static scenery',mesh)
    bpy.context.collection.objects.link(result)
    for obj in candidates:
        obj.hide_render=True
    print('STATIC_SCENERY',len(candidates),len(mesh.vertices),flush=True)
