"""Private SPEAR handles and native channel names."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


SPEAR_SENSOR_CHANNELS: dict[str, str] = {
    "rgb": "final_tone_curve_hdr_",
    "instance": "sp_object_ids_uint8_",
    "seg": "sp_object_ids_uint8_",
    "depth": "sp_depth_meters_",
    "normal": "world_normal_",
    "final_tone_curve_hdr": "final_tone_curve_hdr_",
    "custom_stencil": "custom_stencil_",
    "diffuse_and_specular_post_process_input_2": "diffuse_and_specular_post_process_input_2_",
    "diffuse_color": "diffuse_color_",
    "diffuse_only_post_process_input_2": "diffuse_only_post_process_input_2_",
    "lighting_only_diffuse_color": "lighting_only_diffuse_color_",
    "lighting_only_post_process_input_2": "lighting_only_post_process_input_2_",
    "material_ao": "material_ao_",
    "metallic": "metallic_",
    "roughness": "roughness_",
    "scene_depth": "scene_depth_",
    "sp_depth_meters": "sp_depth_meters_",
    "sp_object_ids_float16": "sp_object_ids_float16_",
    "sp_object_ids_uint8": "sp_object_ids_uint8_",
    "sp_unlit_float16": "sp_unlit_float16_",
    "sp_unlit_uint8": "sp_unlit_uint8_",
    "sp_view_normal": "sp_view_normal_",
    "sp_world_position": "sp_world_position_",
    "specular_for_lighting": "specular_for_lighting_",
    "world_normal": "world_normal_",
}


@dataclass
class SpearSensorHandle:
    actor: Any
    components: dict[str, Any]
    mount_driver: Any | None = None
    native_kind: str | None = None
    motion_vector_history: Any | None = None
