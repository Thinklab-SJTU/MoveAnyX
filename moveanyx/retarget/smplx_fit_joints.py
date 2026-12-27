"""Exact native-joint prefix of SMPL-X for joint-only fitting losses.

Final mesh generation must still call the complete original SMPL-X model.
"""


def supports_native_joint_fit(body, joint_ids):
    """Extra vertex/face landmarks and custom joint maps require full SMPL-X."""
    return (not body.use_pca and body.joint_mapper is None
            and not body.use_face_contour and len(body.parents) == 55
            and all(0 <= index < 55 for index in joint_ids))


def native_fit_joint_positions(body, *, betas, global_orient, body_pose,
                               left_hand_pose, right_hand_pose, transl,
                               jaw_pose, leye_pose, reye_pose, expression):
    """Preserve forward and gradient operations; skip unused mesh skinning.

    Zero extra landmarks retain the original translation-gradient reduction
    dimensions. They are placeholders, never valid fitting/export landmarks.
    This function is only for losses using native indices 0..54.
    """
    import torch
    from smplx.lbs import (blend_shapes, vertices2joints, batch_rodrigues,
                           batch_rigid_transform)

    if not supports_native_joint_fit(body, range(55)):
        raise ValueError('Native fitting prefix does not support this model')
    full_pose = torch.cat([
        global_orient.reshape(-1, 1, 3),
        body_pose.reshape(-1, body.NUM_BODY_JOINTS, 3),
        jaw_pose.reshape(-1, 1, 3), leye_pose.reshape(-1, 1, 3),
        reye_pose.reshape(-1, 1, 3),
        left_hand_pose.reshape(-1, 15, 3), right_hand_pose.reshape(-1, 15, 3),
    ], dim=1).reshape(-1, 165)
    full_pose += body.pose_mean
    batch_size = max(betas.shape[0], global_orient.shape[0], body_pose.shape[0])
    scale = int(batch_size / betas.shape[0])
    if scale > 1:
        betas = betas.expand(scale, -1)
        expression = expression.expand(scale, -1)
    shape_components = torch.cat([betas, expression], dim=-1)
    shapedirs = torch.cat([body.shapedirs, body.expr_dirs], dim=-1)
    v_shaped = body.v_template + blend_shapes(shape_components, shapedirs)
    rest = vertices2joints(body.J_regressor, v_shaped)
    rotations = batch_rodrigues(full_pose.view(-1, 3)).view(batch_size, -1, 3, 3)
    joints, _ = batch_rigid_transform(rotations, rest, body.parents, dtype=betas.dtype)
    extra = len(body.vertex_joint_selector.extra_joints_idxs) + len(body.lmk_faces_idx)
    joints = torch.cat([joints, torch.zeros(batch_size, extra, 3,
                        dtype=joints.dtype, device=joints.device)], dim=1)
    if transl is not None:
        joints += transl.unsqueeze(dim=1)
    return joints
