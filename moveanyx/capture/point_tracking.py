"""Raster visibility for tracked surface vertices in a calibrated pinhole camera.

Coordinates: UE world centimetres; camera rotation is (pitch, yaw, roll) degrees.
Depth must be camera-ray distance in metres, captured with the instance image
in the same frame. Pixel centres are (column + .5, row + .5). Occlusion tests
sample only the containing pixel: no search for a neighbouring matching ID.
"""
from enum import IntEnum
import numpy as np


class PointVisibility(IntEnum):
    VISIBLE = 0
    OCCLUDED_OTHER = 1
    SELF_OCCLUDED = 2
    BOUNDARY_UNCERTAIN = 3
    DEPTH_INCONSISTENT = 4
    INVALID_DEPTH = 5
    OUT_OF_VIEW = 6


def project_ue_points(points_cm, location_cm, rotation_deg, width, height, horizontal_fov_deg):
    points = np.asarray(points_cm, dtype=np.float64)
    location = np.asarray(location_cm, dtype=np.float64)
    angles = np.asarray(rotation_deg, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or location.shape != (3,)
            or angles.shape != (3,) or not np.isfinite(location).all()
            or not np.isfinite(angles).all() or width <= 0 or height <= 0
            or not 0 < horizontal_fov_deg < 180):
        raise ValueError('Invalid pinhole camera or Nx3 world points')
    pitch, yaw, roll = np.radians(angles)
    cp, sp, cy, sy, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
    # Columns are UE forward, right, up, including UE's signed roll convention.
    basis = np.column_stack(([cp*cy, cp*sy, sp],
        [sr*sp*cy-cr*sy, sr*sp*sy+cr*cy, -sr*cp],
        [-cr*sp*cy-sr*sy, sr*cy-cr*sp*sy, cr*cp]))
    local = (points-location) @ basis
    focal = width/(2*np.tan(np.radians(horizontal_fov_deg)/2))
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = np.column_stack((width/2+focal*local[:, 1]/local[:, 0],
                              height/2-focal*local[:, 2]/local[:, 0]))
    # Classify the coordinates that the raster sampler will actually receive.
    # A subpixel coordinate can round up to the raster edge in float32.
    uv = uv.astype(np.float32)
    in_frame = (np.isfinite(points).all(axis=1) & np.isfinite(uv).all(axis=1)
                & (local[:, 0] > .01) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return uv, in_frame, np.linalg.norm(points-location, axis=1)/100.


def surface_point_visibility(points_cm, *, camera_location_cm, camera_rotation_deg,
                             horizontal_fov_deg, depth_m, instance_ids, expected_ids,
                             depth_tolerance_m=.02):
    """Conservative per-vertex raster visibility with explicit unknown states.

    expected_ids are all material-slot IDs of the vertex's source component.
    A different component at contact depth never counts as visible. A one-pixel
    label/depth boundary is unknown unless depth proves definite occlusion.
    The depth tolerance is recorded in outputs, not a visibility oracle; thin
    self-overlap below it remains limited by the render's spatial resolution.
    """
    depth = np.asarray(depth_m)
    if depth.ndim != 2:
        raise ValueError('Need a 2D depth image')
    height, width = depth.shape
    uv, in_frame, expected_depth = project_ue_points(points_cm, camera_location_cm,
        camera_rotation_deg, width, height, horizontal_fov_deg)
    result = projected_point_visibility(uv, in_frame, expected_depth, depth_m=depth,
        instance_ids=instance_ids, expected_ids=expected_ids, depth_tolerance_m=depth_tolerance_m)
    result['ray_depth_m'] = expected_depth.astype(np.float32)
    return result


def projected_point_visibility(uv, in_frame, expected_depth, *, depth_m, instance_ids,
                               expected_ids, depth_tolerance_m=.02):
    """Compare projected points to aligned raster data using the same depth convention."""
    depth = np.asarray(depth_m)
    image = np.asarray(instance_ids)
    ids = np.asarray(tuple(expected_ids), dtype=np.uint32)
    if (depth.ndim != 2 or image.shape != depth.shape or ids.size == 0
            or np.any(ids == 0) or not np.isfinite(depth_tolerance_m)
            or depth_tolerance_m <= 0):
        raise ValueError('Need aligned 2D depth/instance images and nonzero source IDs')
    height, width = depth.shape
    n = len(uv)
    states = np.full(n, PointVisibility.OUT_OF_VIEW, dtype=np.uint8)
    sampled_ids = np.zeros(n, dtype=np.uint32)
    residual = np.full(n, np.nan, dtype=np.float32)
    pixels = np.full((n, 2), -1, dtype=np.int32)
    selected = np.flatnonzero(in_frame)
    pixels[selected] = np.floor(uv[selected]).astype(np.int32)
    x, y = pixels[selected].T
    observed = depth[y, x]
    sampled_ids[selected] = image[y, x]
    difference = expected_depth[selected]-observed
    residual[selected] = difference
    valid = np.isfinite(observed) & (observed > 0)
    # No neighbourhood may replace the sampled pixel. It only flags raster
    # boundaries where a subpixel vertex cannot receive a reliable binary label.
    boundary = (x == 0) | (y == 0) | (x == width-1) | (y == height-1)
    centre_own = np.isin(sampled_ids[selected], ids)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            neighbour_y = np.clip(y+dy, 0, height-1)
            neighbour_x = np.clip(x+dx, 0, width-1)
            neighbour_depth = depth[neighbour_y, neighbour_x]
            neighbour_ids = image[neighbour_y, neighbour_x]
            boundary |= np.isin(neighbour_ids, ids) != centre_own
            boundary |= neighbour_ids == 0
            with np.errstate(invalid='ignore'):
                boundary |= (~np.isfinite(neighbour_depth)
                             | (np.abs(neighbour_depth-observed) > depth_tolerance_m))
    local_state = np.full(len(selected), PointVisibility.INVALID_DEPTH, dtype=np.uint8)
    behind = valid & (difference > depth_tolerance_m)
    local_state[behind & centre_own] = PointVisibility.SELF_OCCLUDED
    local_state[behind & ~centre_own] = PointVisibility.OCCLUDED_OTHER
    near = valid & (np.abs(difference) <= depth_tolerance_m)
    local_state[near & centre_own & ~boundary] = PointVisibility.VISIBLE
    local_state[near & ~centre_own & ~boundary & (sampled_ids[selected] != 0)] = PointVisibility.OCCLUDED_OTHER
    local_state[near & boundary] = PointVisibility.BOUNDARY_UNCERTAIN
    # A foreground vertex can project into the background pixel beside its
    # silhouette. Preserve raster ambiguity instead of calling this stale depth.
    # Interior inconsistencies remain errors; no tolerance is enlarged and no
    # neighbouring pixel substitutes for the actual query pixel.
    ahead = valid & (difference < -depth_tolerance_m)
    local_state[ahead & ~boundary] = PointVisibility.DEPTH_INCONSISTENT
    local_state[ahead & boundary] = PointVisibility.BOUNDARY_UNCERTAIN
    states[selected] = local_state
    visible = states == PointVisibility.VISIBLE
    occluded = np.isin(states, [PointVisibility.OCCLUDED_OTHER, PointVisibility.SELF_OCCLUDED])
    return dict(uv=uv, pixel_xy=pixels, in_frame=in_frame, visible=visible,
                occluded=occluded, visibility_valid=visible | occluded, visibility_state=states,
                sampled_instance_id=sampled_ids, depth_residual_m=residual)


def build_point_tracks(vertex_bundle, *, component_ids, camera_location_cm,
                       camera_rotation_deg, horizontal_fov_deg, depth_m, instance_ids,
                       depth_tolerance_m=.02):
    """Project one atomic VertexSensorActor bundle, preserving chunk/point IDs.

    component_ids maps (actor_name, component_name) to all raw material IDs.
    Return arrays share the vertex bundle's original order and chunk keys.
    """
    points = np.asarray(vertex_bundle['data'])
    chunks = vertex_bundle['chunks']
    output = {}
    cursor = 0
    for chunk in chunks:
        count = int(chunk['vertex_count'])
        offset = int(chunk['vertex_offset'])
        if offset != cursor or count < 0 or offset+count > len(points):
            raise ValueError('Noncontiguous or invalid vertex chunk ranges')
        key = (chunk['actor_name'], chunk['component_path'].rsplit('.', 1)[-1])
        values = surface_point_visibility(points[offset:offset+count],
            expected_ids=component_ids[key], camera_location_cm=camera_location_cm,
            camera_rotation_deg=camera_rotation_deg, horizontal_fov_deg=horizontal_fov_deg,
            depth_m=depth_m, instance_ids=instance_ids, depth_tolerance_m=depth_tolerance_m)
        for name, value in values.items():
            output.setdefault(name, []).append(value)
        cursor += count
    if cursor != len(points):
        raise ValueError('Vertex chunks do not cover the captured points')
    if not chunks:
        raise ValueError('No tracked surface chunks')
    result = {key: np.concatenate(value) for key, value in output.items()}
    result.update(data=result['uv'], fields=('u', 'v'), coordinate_space='image_pixel_xy',
        world_coordinate_space='ue_world_cm', world_cm=points, chunks=chunks, chunk_keys=vertex_bundle['chunk_keys'],
        chunk_offsets=vertex_bundle['chunk_offsets'],
        camera_location_cm=np.asarray(camera_location_cm), camera_rotation_deg=np.asarray(camera_rotation_deg),
        horizontal_fov_deg=float(horizontal_fov_deg), depth_tolerance_m=float(depth_tolerance_m),
        visibility_states={item.name: int(item) for item in PointVisibility},
        pixel_convention='image_edges_xy_pixel_centres_half_integer')
    return result


def refine_subpixel_visibility(tracks, *, depth_m, instance_ids, component_ids_by_path, trace):
    """Verify undersampled boundaries with paired exact and pixel-centre rays.

    A two-sided geometry hit is never promoted to optically visible. Only an
    existing DEPTH_INCONSISTENT can become BOUNDARY_UNCERTAIN, and only when the
    exact ray reaches that component/point (or a nearer rendered occluder) AND the centre ray independently
    agrees with both rendered depth and rendered component identity. Stale
    interior buffers remain errors. Original raster labels remain available.
    trace(origin_cm, end_points_cm) returns (distances_m, component_paths, metadata).
    """
    states = tracks['visibility_state'].copy()
    tracks['raster_visibility_state'] = states.copy()
    verified = np.zeros(len(states), dtype=bool)
    selected = np.flatnonzero(states == PointVisibility.DEPTH_INCONSISTENT)
    # Bound native work; any excess stays explicitly inconsistent.
    selected = selected[:4096]
    tracks['subpixel_geometry_verified'] = verified
    tracks['visibility_refinement'] = dict(candidates=int((states == PointVisibility.DEPTH_INCONSISTENT).sum()),
        queried=len(selected), verified=0, policy='paired_geometry_evidence_never_promotes_visible')
    if not len(selected):
        return tracks
    depth = np.asarray(depth_m); ids = np.asarray(instance_ids)
    origin = np.asarray(tracks['camera_location_cm'], dtype=float)
    # Derive basis from the same pinhole convention as project_ue_points.
    pitch,yaw,roll=np.radians(tracks['camera_rotation_deg'])
    cp,sp,cy,sy,cr,sr=np.cos(pitch),np.sin(pitch),np.cos(yaw),np.sin(yaw),np.cos(roll),np.sin(roll)
    basis=np.column_stack(([cp*cy,cp*sy,sp],[sr*sp*cy-cr*sy,sr*sp*sy+cr*cy,-sr*cp],[-cr*sp*cy-sr*sy,sr*cy-cr*sp*sy,cr*cp]))
    height,width=depth.shape; focal=width/(2*np.tan(np.radians(tracks['horizontal_fov_deg'])/2))
    x,y=tracks['pixel_xy'][selected].T
    exact=tracks['world_cm'][selected]-origin
    exact/=np.linalg.norm(exact,axis=1)[:,None]
    centre=np.column_stack((np.ones(len(x)),(x+.5-width/2)/focal,-(y+.5-height/2)/focal)) @ basis.T
    centre/=np.linalg.norm(centre,axis=1)[:,None]
    distance=tracks['ray_depth_m'][selected]
    lengths=(np.maximum(distance,depth[y,x])+.1)*100
    ends=np.concatenate((origin+exact*lengths[:,None],origin+centre*lengths[:,None]))
    hit,paths,metadata=trace(origin,ends)
    hit=np.asarray(hit); paths=np.asarray(paths,dtype=object); count=len(selected)
    if hit.shape!=(2*count,) or len(paths)!=2*count or metadata.get('errors'):
        raise RuntimeError('Incomplete sparse visibility geometry query: '+str(metadata))
    own=np.empty(count,dtype=object)
    for chunk in tracks['chunks']:
        mask=(selected>=chunk['vertex_offset'])&(selected<chunk['vertex_offset']+chunk['vertex_count'])
        own[mask]=chunk['component_path']
    # 2 mm establishes that the ray reaches this exact tracked point. It is
    # stricter than the unchanged 2 cm raster tolerance, not an enlarged budget.
    exact_match=(paths[:count]==own)&(np.abs(hit[:count]-distance)<=.002)
    nearer=(hit[:count]>0)&(hit[:count]<distance-.002)
    known_occluder=np.array([bool(component_ids_by_path.get(str(path),())) for path in paths[:count]])
    exact_match |= nearer & known_occluder
    centre_match=np.array([int(label) in component_ids_by_path.get(str(path),()) for label,path in zip(ids[y,x],paths[count:])])
    centre_match &= (hit[count:]>0)&(np.abs(hit[count:]-depth[y,x])<=tracks['depth_tolerance_m'])
    verified[selected[exact_match&centre_match]]=True
    states[verified]=PointVisibility.BOUNDARY_UNCERTAIN
    tracks['visibility_state']=states
    tracks['visible']=states==PointVisibility.VISIBLE
    tracks['occluded']=np.isin(states,[PointVisibility.OCCLUDED_OTHER,PointVisibility.SELF_OCCLUDED])
    tracks['visibility_valid']=tracks['visible']|tracks['occluded']
    tracks['visibility_refinement'].update(verified=int(verified.sum()),surface_query=metadata,
        evidence=[dict(vertex=int(selected[j]),point_depth_m=float(distance[j]),raster_depth_m=float(depth[y[j],x[j]]),
            exact_hit_m=float(hit[j]),centre_hit_m=float(hit[count+j]),expected_component=str(own[j]),
            exact_component=str(paths[j]),centre_component=str(paths[count+j]),
            exact_match=bool(exact_match[j]),centre_match=bool(centre_match[j])) for j in range(count)])
    return tracks
