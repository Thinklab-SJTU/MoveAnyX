"""Visual-only template-anchored clothing for Isaac SMPL-X mesh replay."""
import hashlib
import json
from pathlib import Path
import numpy as np
from ...human_appearance import HumanAppearance


def linear_rgb(srgb):
    x=np.asarray(srgb,dtype=float)
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def fabric_pixels(color,pattern,seed,size=512):
    rng=np.random.default_rng(seed % (2**64))
    y,x=np.mgrid[:size,:size]
    weave=.015*np.cos(2*np.pi*x/4)+.015*np.cos(2*np.pi*y/4)
    if pattern=='heather':
        weave+=.025*np.sin(2*np.pi*(x+y*.13)/41)+.012*np.sin(2*np.pi*y/11)
    weave+=rng.normal(0,.008,(size,size))
    return np.rint(np.clip(np.asarray(color)[None,None,:]*(1+weave[:,:,None]),0,1)*255).astype(np.uint8)


def load_layout(path,faces):
    with np.load(path,allow_pickle=False) as data:
        rest=np.asarray(data['rest_vertices'],dtype=float)
        expected=np.asarray(data['faces'],dtype=np.int32)
        region=np.asarray(data['face_region'],dtype=np.int32)
    faces=np.asarray(faces,dtype=np.int32).reshape(-1,3)
    if not (np.array_equal(faces,expected) or np.array_equal(faces,expected[:,[0,2,1]])):
        raise ValueError('Human material layout topology differs from the animated SMPL-X surface')
    if len(region)!=len(faces) or set(np.unique(region))!={0,1,2,3}:
        raise ValueError('Human surface must have four complete semantic regions')
    return rest,region


def apply_human_appearance(stage,path,payload,cache_dir):
    from pxr import Gf,Sdf,UsdGeom,UsdShade
    from PIL import Image
    from .object_appearance import invariant_snapshot,face_uvs
    from ...appearance import ObjectAppearance
    appearance=HumanAppearance.from_payload(payload)
    mesh=UsdGeom.Mesh(stage.GetPrimAtPath(path))
    if not mesh:raise ValueError('Human appearance requires a SMPL-X surface mesh')
    before=invariant_snapshot(mesh)
    faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=np.int32).reshape(-1,3)
    rest,regions=load_layout(appearance.surface_layout,faces)
    with np.load(appearance.surface_layout,allow_pickle=False) as layout:
        labels=np.array(layout['vertex_region'],dtype=int)
    points=np.asarray(mesh.GetPointsAttr().Get())
    if len(points)!=len(rest) or labels.shape!=(len(points),):
        raise ValueError('SMPL-X vertex count differs from template layout')
    colors=np.array([appearance.skin_color_srgb,appearance.top_color_srgb,
                     appearance.bottom_color_srgb,appearance.socks_color_srgb])[labels]
    color=mesh.GetDisplayColorPrimvar()
    color.Set([Gf.Vec3f(*map(float,x)) for x in linear_rgb(colors)])
    color.SetInterpolation(UsdGeom.Tokens.vertex)
    uv=face_uvs(rest,faces,ObjectAppearance(texture_size_cm=appearance.texture_size_cm))
    st=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
    st.Set([Gf.Vec2f(*map(float,x)) for x in uv])
    if st.IsIndexed():st.BlockIndices()
    signature=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    cache=Path(cache_dir).resolve()/signature;cache.mkdir(parents=True,exist_ok=True)
    image=cache/'surface_roughness.png'
    # Small procedural variation affects roughness, never a photograph projected on skin.
    pixels=fabric_pixels((.80,.80,.80),appearance.fabric_pattern,appearance.seed)
    if not image.exists():Image.fromarray(pixels).save(image)
    elif not np.array_equal(np.array(Image.open(image)),pixels):raise ValueError('Cached roughness texture changed')
    material_path=path+'/Looks/Human_'+signature[:16]+'_surface'
    material=UsdShade.Material.Define(stage,material_path)
    shader=UsdShade.Shader.Define(stage,material_path+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
    reader=UsdShade.Shader.Define(stage,material_path+'/Colors');reader.CreateIdAttr('UsdPrimvarReader_float3')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
    reader.CreateOutput('result',Sdf.ValueTypeNames.Float3)
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
    coordinates=UsdShade.Shader.Define(stage,material_path+'/Coordinates');coordinates.CreateIdAttr('UsdPrimvarReader_float2')
    coordinates.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    coordinates.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    texture=UsdShade.Shader.Define(stage,material_path+'/Roughness');texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(image)))
    texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
    texture.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(coordinates.ConnectableAPI(),'result')
    texture.CreateOutput('r',Sdf.ValueTypeNames.Float)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(),'r')
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    binding=UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim());binding.Bind(material)
    actual,_=binding.ComputeBoundMaterial()
    if actual.GetPath()!=material.GetPath():raise RuntimeError('Human material binding failed')
    after=invariant_snapshot(mesh)
    if before!=after:raise RuntimeError('Human appearance modified animation geometry or transform')
    return {'appearance':payload,'geometry_transform_physics_sha256_before':before,
        'geometry_transform_physics_sha256_after':after,'geometry_unchanged':True,
        'uv_sha256':hashlib.sha256(uv.tobytes()).hexdigest(),
        'vertex_color_sha256':hashlib.sha256(linear_rgb(colors).astype('<f4').tobytes()).hexdigest(),
        'face_regions_sha256':hashlib.sha256(regions.astype('<i4').tobytes()).hexdigest(),
        'region_faces':{name:int((regions==i).sum()) for i,name in enumerate(('skin','top','bottom','socks'))},
        'bindings':{'surface':str(actual.GetPath()).replace(path,'<human>')},
        'fabric_assets':{str(image):hashlib.sha256(image.read_bytes()).hexdigest()},
        'render_method':'template_vertex_color_and_rest_uv_roughness_v1',
        'scope':'Template-anchored interpolated skin/sportswear colors and roughness texture; unchanged geometry'}
