"""Isaac sensor names shared by the SDK and Kit worker."""

CAMERA_CHANNELS = {
    "rgb": "rgb",
    "depth": "distance_to_image_plane",
    "normal": "normals",
    "instance": "instance_id_segmentation",
    "optical_flow": "motion_vectors",
    "vertex": "usd_surface_points",
}
SPATIAL_CHANNELS = {
    "lidar": "physx_lidar",
    "radar": "physx_radar",
    "imu": "simulated_imu",
    "gnss": "simulated_gnss",
}
SENSOR_CHANNELS = {**CAMERA_CHANNELS, **SPATIAL_CHANNELS}
