"""Generate the UE 5.8 post-process material which exports native backward flow and previous depth."""
from pathlib import Path
import unreal

ASSET_NAME = "PPM_GroundTruthMotion"
ASSET_DIR = "/MoveAnyX/Materials"
ASSET_PATH = ASSET_DIR + "/" + ASSET_NAME
HLSL = r"""
// Native UE velocity is current NDC minus previous NDC; its Z component is
// current device Z minus previous device Z. The clear velocity buffer uses
// the engine's camera-only reprojection, matching PostProcessVelocityLookup.
float2 uv = GetDefaultSceneTextureUV(Parameters, PPI_Velocity);
float currentDeviceZ = ConvertToDeviceZ(SceneDepthCm.r);
float4 encoded = Texture2DSampleLevel(SceneTexturesStruct.GBufferVelocityTexture,
    SceneTexturesStruct_GBufferVelocityTextureSampler, uv, 0);
float2 nativeVelocity = NativeVelocity.xy;
float previousDeviceZ;
if (encoded.x > 0.0)
{
#if VELOCITY_ENCODE_DEPTH
    previousDeviceZ = currentDeviceZ - DecodeVelocityFromTexture(encoded).z;
#if VELOCITY_ENCODE_HAS_PIXEL_ANIMATION
    if (DecodeHasPixelAnimationFromVelocityTexture(encoded))
        return float3(abs(nativeVelocity), 0.0);
#endif
#else
    return float3(abs(nativeVelocity), 0.0);
#endif
}
else
{
    float2 screen = ViewportUVToScreenPos(BufferUVToViewportUV(uv));
    float4 previousClip = mul(float4(screen, currentDeviceZ, 1.0), View.ClipToPrevClip);
    if (previousClip.w <= 0.0)
        return float3(abs(nativeVelocity), 0.0);
    previousDeviceZ = previousClip.z / previousClip.w;
}
float previousDepthMeters = ConvertFromDeviceZ(previousDeviceZ) * 0.01;
if (currentDeviceZ <= 0.0 || previousDeviceZ <= 0.0 ||
    !isfinite(previousDepthMeters) || previousDepthMeters <= 0.0 ||
    previousDepthMeters >= 65500.0)
    previousDepthMeters = 0.0;
// UE clamps negative emissive values. Store magnitudes in this texture and
// independent sign bits in the companion depth texture to preserve FP16 precision.
return float3(abs(nativeVelocity), previousDepthMeters);
"""

def create():
    editor = unreal.MaterialEditingLibrary
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    if unreal.EditorAssetLibrary.does_asset_exist(ASSET_PATH):
        raise RuntimeError(f"Refusing to overwrite {ASSET_PATH}")
    material = tools.create_asset(ASSET_NAME, ASSET_DIR, unreal.Material, unreal.MaterialFactoryNew())
    if not material:
        raise RuntimeError("Could not create flow material")
    material.set_editor_property("material_domain", unreal.MaterialDomain.MD_POST_PROCESS)
    material.set_editor_property("blendable_location", unreal.BlendableLocation.BL_SCENE_COLOR_BEFORE_DOF)
    material.set_editor_property("user_scene_texture", "MoveAnyXGroundTruthMotion")
    material.set_editor_property("user_texture_divisor", unreal.IntPoint(1,1))
    material.set_editor_property("disable_pre_exposure_scale", True)
    velocity = editor.create_material_expression(material, unreal.MaterialExpressionSceneTexture, -600, -120)
    velocity.set_editor_property("scene_texture_id", unreal.SceneTextureId.PPI_VELOCITY)
    depth = editor.create_material_expression(material, unreal.MaterialExpressionSceneTexture, -600, 100)
    depth.set_editor_property("scene_texture_id", unreal.SceneTextureId.PPI_SCENE_DEPTH)
    expr = editor.create_material_expression(material, unreal.MaterialExpressionCustom, -260, 0)
    inputs = []
    for name in ("NativeVelocity","SceneDepthCm"):
        pin = unreal.CustomInput()
        pin.set_editor_property("input_name", name)
        inputs.append(pin)
    expr.set_editor_property("inputs", inputs)
    expr.set_editor_property("code", HLSL)
    expr.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    if not editor.connect_material_expressions(velocity, "Color", expr, "NativeVelocity"):
        raise RuntimeError("Velocity link failed")
    if not editor.connect_material_expressions(depth, "Color", expr, "SceneDepthCm"):
        raise RuntimeError("Depth link failed")
    if not editor.connect_material_property(expr, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR):
        raise RuntimeError("Emissive link failed")
    editor.recompile_material(material)
    if not unreal.EditorAssetLibrary.save_loaded_asset(material, False):
        raise RuntimeError("Saving flow material failed")
    print("MOVEANYX_FLOW_MATERIAL_SAVED", material.get_path_name())



DEPTH_NAME = "PPM_GroundTruthMotionDepth"
DEPTH_INTERNAL = "MoveAnyXGroundTruthMotionDepth"

def create_depth():
    editor = unreal.MaterialEditingLibrary
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    path = ASSET_DIR + "/" + DEPTH_NAME
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        raise RuntimeError(f"Refusing to overwrite {path}")
    material = tools.create_asset(DEPTH_NAME, ASSET_DIR, unreal.Material, unreal.MaterialFactoryNew())
    material.set_editor_property("material_domain", unreal.MaterialDomain.MD_POST_PROCESS)
    material.set_editor_property("blendable_location", unreal.BlendableLocation.BL_SCENE_COLOR_BEFORE_DOF)
    material.set_editor_property("user_scene_texture", DEPTH_INTERNAL)
    material.set_editor_property("user_texture_divisor", unreal.IntPoint(1, 1))
    material.set_editor_property("disable_pre_exposure_scale", True)
    depth = editor.create_material_expression(material, unreal.MaterialExpressionSceneTexture, -600, 0)
    depth.set_editor_property("scene_texture_id", unreal.SceneTextureId.PPI_SCENE_DEPTH)
    expr = editor.create_material_expression(material, unreal.MaterialExpressionCustom, -260, 0)
    velocity = editor.create_material_expression(material, unreal.MaterialExpressionSceneTexture, -600, -180)
    velocity.set_editor_property("scene_texture_id", unreal.SceneTextureId.PPI_VELOCITY)
    pins = []
    for name in ("SceneDepthCm", "NativeVelocity"):
        pin = unreal.CustomInput()
        pin.set_editor_property("input_name", name)
        pins.append(pin)
    expr.set_editor_property("inputs", pins)
    expr.set_editor_property("code", r"""
float depth = SceneDepthCm.r * 0.01;
if (View.CameraCut > 0.0 || depth <= 0.0 || depth >= 65500.0)
    depth = 0.0;
// Half-float retains these 11-bit unsigned integers exactly, even when their
// least-significant bit carries a per-pixel velocity sign.
uint frame = View.FrameNumber & 0x000fffffu;
uint x = ((frame & 1023u) << 1u) | (NativeVelocity.x < 0.0 ? 1u : 0u);
uint y = ((frame >> 10u) << 1u) | (NativeVelocity.y < 0.0 ? 1u : 0u);
return float3(depth, float(x), float(y));
""")
    expr.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    if not editor.connect_material_expressions(depth, "Color", expr, "SceneDepthCm"):
        raise RuntimeError("Depth link failed")
    if not editor.connect_material_expressions(velocity, "Color", expr, "NativeVelocity"):
        raise RuntimeError("Velocity sign link failed")
    if not editor.connect_material_property(expr, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR):
        raise RuntimeError("Emissive link failed")
    editor.recompile_material(material)
    if not unreal.EditorAssetLibrary.save_loaded_asset(material, False):
        raise RuntimeError("Saving motion depth failed")
    print("MOVEANYX_FLOW_DEPTH_SAVED", material.get_path_name())

if __name__ == "__main__":
    if not (Path(unreal.Paths.project_plugins_dir()) / "MoveAnyX/Content/Materials/PPM_GroundTruthMotion.uasset").is_file():
        create()
    create_depth()



