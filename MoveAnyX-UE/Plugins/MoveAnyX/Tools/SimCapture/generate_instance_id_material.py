"""Generate the native unlit ID materials in an empty MoveAnyX plugin content folder."""
import unreal


def make(name, *, per_instance):
    root = "/MoveAnyX/Materials"
    path = f"{root}/{name}"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        unreal.log(f"Keeping existing material {path}")
        return
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        name, root, unreal.Material, unreal.MaterialFactoryNew())
    if not mat:
        raise RuntimeError(f"Could not create {path}")
    mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property("two_sided", True)
    mat.set_editor_property("used_with_instanced_static_meshes" if per_instance
                            else "used_with_skeletal_mesh", True)
    edit = unreal.MaterialEditingLibrary
    if per_instance:
        color = edit.create_material_expression(
            mat, unreal.MaterialExpressionPerInstanceCustomData3Vector, -400, 0)
        color.set_editor_property("data_index", 0)
    else:
        color = edit.create_material_expression(
            mat, unreal.MaterialExpressionVectorParameter, -400, 0)
        color.set_editor_property("parameter_name", "IdColor")
    if not edit.connect_material_property(color, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR):
        raise RuntimeError(f"Could not connect {path}")
    edit.layout_material_expressions(mat)
    edit.recompile_material(mat)
    if not unreal.EditorAssetLibrary.save_loaded_asset(mat, only_if_is_dirty=False):
        raise RuntimeError(f"Could not save {path}")
    unreal.log(f"Saved {path}")


if __name__ == "__main__":
    make("M_ActorId", per_instance=False)
    make("M_InstanceIdPerInstance", per_instance=True)
