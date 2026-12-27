"""USD visual-only material adapter. No body, collider or animation writes."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from ...appearance import ObjectAppearance


def face_uvs(vertices,triangles,appearance):
    """Return face-varying ST coordinates without splitting geometric vertices."""
    vertices=np.asarray(vertices,dtype=float)
    triangles=np.asarray(triangles,dtype=int).reshape(-1,3)
    if appearance.uv_mapping=='source_uv':
        points=[];uvs=[];faces=[];uvfaces=[]
        for line in Path(appearance.source_uv_mesh).read_text(encoding='utf-8').splitlines():
            fields=line.split()
            if not fields:continue
            if fields[0]=='v':points.append(fields[1:4])
            elif fields[0]=='vt':uvs.append([float(x) for x in fields[1:3]])
            elif fields[0]=='f':
                indices=[];texture=[]
                for token in fields[1:]:
                    parts=token.split('/')
                    if len(parts)<2 or not parts[1]:raise ValueError('Source OBJ has an untextured face')
                    v=int(parts[0]);t=int(parts[1])
                    indices.append(v-1 if v>0 else len(points)+v)
                    texture.append(t-1 if t>0 else len(uvs)+t)
                for i in range(1,len(indices)-1):
                    faces.append([indices[0],indices[i],indices[i+1]])
                    uvfaces.extend([texture[0],texture[i],texture[i+1]])
        if len(points)!=len(vertices) or not np.array_equal(np.asarray(faces),triangles):
            raise ValueError('Source OBJ topology differs from rendered object; refusing UV misalignment')
        indices=np.asarray(uvfaces,dtype=int)
        if not len(uvs) or indices.min()<0 or indices.max()>=len(uvs):raise ValueError('Invalid source UV indices')
        result=np.asarray(uvs,dtype=float)[indices]
    else:
        positions=vertices[triangles]
        normals=np.cross(positions[:,1]-positions[:,0],positions[:,2]-positions[:,0])
        if np.any(np.linalg.norm(normals,axis=1)<1e-15):raise ValueError('Degenerate object face')
        dominant=np.argmax(np.abs(normals),axis=1)
        result=np.empty((len(triangles),3,2))
        for axis,uv_axes in [(0,(1,2)),(1,(0,2)),(2,(0,1))]:
            selected=dominant==axis
            result[selected]=positions[selected][:,:,uv_axes]
        result=result.reshape(-1,2)/(appearance.texture_size_cm/100.)
    radians=np.deg2rad(appearance.uv_rotation_degrees)
    rotation=np.array([[np.cos(radians),-np.sin(radians)],[np.sin(radians),np.cos(radians)]])
    result=(result*np.asarray(appearance.uv_scale))@rotation.T+np.asarray(appearance.uv_offset)
    if not np.isfinite(result).all():raise ValueError('Nonfinite texture coordinates')
    return result.astype(np.float32)


def invariant_snapshot(mesh):
    """Hash immutable geometry and current object transforms/physical properties."""
    prim=mesh.GetPrim()
    values={}
    for attribute in prim.GetAttributes():
        name=attribute.GetName()
        if (name in ('points','faceVertexCounts','faceVertexIndices','normals','subdivisionScheme','xformOpOrder')
                or name.startswith(('xformOp:','physics:','physx'))):
            value=attribute.Get()
            if name in ('points','faceVertexCounts','faceVertexIndices','normals') and value is not None:
                array=np.asarray(value)
                values[name]={'shape':array.shape,'dtype':str(array.dtype),
                              'sha256':hashlib.sha256(array.tobytes()).hexdigest()}
            else:
                values[name]=str(value)
    packed=json.dumps(values,sort_keys=True).encode()
    return hashlib.sha256(packed).hexdigest()


def apply_appearance(stage,path,payload):
    from pxr import Gf,Sdf,UsdGeom,UsdShade
    appearance=ObjectAppearance.from_payload(payload)
    mesh=UsdGeom.Mesh(stage.GetPrimAtPath(path))
    if not mesh:raise ValueError('Appearance target must be a mesh')
    before=invariant_snapshot(mesh)
    vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int)
    if not all(x==3 for x in mesh.GetFaceVertexCountsAttr().Get()):raise ValueError('Expected triangles')
    uv=face_uvs(vertices,indices,appearance)
    signature=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    material_path=path+'/Looks/Appearance_'+signature[:20]
    if not stage.GetPrimAtPath(material_path):
        material=UsdShade.Material.Define(stage,material_path)
        surface=UsdShade.Shader.Define(stage,material_path+'/Surface')
        surface.CreateIdAttr('UsdPreviewSurface')
        surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*appearance.base_color))
        surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(appearance.roughness))
        surface.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(float(appearance.metallic))
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
        reader=UsdShade.Shader.Define(stage,material_path+'/Coordinates')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        for field,input_name,color_space in [('base_color_texture','diffuseColor','sRGB'),
                                              ('roughness_texture','roughness','raw')]:
            file=getattr(appearance,field)
            if file is None:continue
            shader=UsdShade.Shader.Define(stage,material_path+'/'+field)
            shader.CreateIdAttr('UsdUVTexture')
            shader.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(Path(file).resolve())))
            shader.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set(color_space)
            shader.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
            shader.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
            shader.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
            scale=(*appearance.base_color,1.) if field=='base_color_texture' else (appearance.roughness,)*3+(1.,)
            shader.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
            if field=='base_color_texture':
                shader.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
                surface.GetInput(input_name).ConnectToSource(shader.ConnectableAPI(),'rgb')
            else:
                shader.CreateOutput('r',Sdf.ValueTypeNames.Float)
                surface.GetInput(input_name).ConnectToSource(shader.ConnectableAPI(),'r')
    material=UsdShade.Material(stage.GetPrimAtPath(material_path))
    coordinates=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
    coordinates.Set([Gf.Vec2f(*map(float,value)) for value in uv])
    if coordinates.IsIndexed():coordinates.BlockIndices()
    binding=UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(material)
    bound,_=binding.ComputeBoundMaterial()
    after=invariant_snapshot(mesh)
    if before!=after:raise RuntimeError('Appearance mutation changed geometry, transform or physics')
    if str(bound.GetPath())!=material_path:raise RuntimeError('Appearance material binding did not take effect')
    return {'appearance':payload,'material_path':material_path,'bound_material':str(bound.GetPath()),
            'geometry_transform_physics_sha256_before':before,
            'geometry_transform_physics_sha256_after':after,'invariants_unchanged':before==after,
            'uv_count':len(uv),'uv_interpolation':'faceVarying',
            'uv_sha256':hashlib.sha256(uv.tobytes()).hexdigest(),
            'points_sha256':hashlib.sha256(np.asarray(vertices,dtype='<f4').tobytes()).hexdigest(),
            'readback':appearance_readback(stage,path)}

def appearance_readback(stage, path):
    """Read actual binding/UV/shaders and immutable mesh/physics state; exclude moving pose."""
    from pxr import UsdGeom, UsdShade, Usd
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    material, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
    if not material:
        raise RuntimeError('Object material binding disappeared')
    graph = {}
    for prim in Usd.PrimRange(material.GetPrim()):
        relative = str(prim.GetPath()).replace(str(material.GetPath()), '')
        graph[relative] = {a.GetName(): {'value': str(a.Get()),
                         'connections': [str(p).replace(str(material.GetPath()), '') for p in a.GetConnections()]}
                         for a in prim.GetAttributes()}
    geometry = {}
    for a in mesh.GetPrim().GetAttributes():
        name = a.GetName()
        if (name in ('points', 'faceVertexIndices', 'faceVertexCounts', 'normals', 'subdivisionScheme', 'xformOp:scale')
                or name.startswith(('physics:', 'physx'))):
            geometry[name] = str(a.Get())
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
    return {'material_path': str(material.GetPath()).replace(path, '<object>'),
            'graph_sha256': hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest(),
            'geometry_physics_sha256': hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest(),
            'points_sha256': hashlib.sha256(np.asarray(mesh.GetPointsAttr().Get(), dtype='<f4').tobytes()).hexdigest(),
            'uv_sha256': hashlib.sha256(np.asarray(uv.ComputeFlattened(), dtype='<f4').tobytes()).hexdigest(),
            'uv_interpolation': str(uv.GetInterpolation())}

