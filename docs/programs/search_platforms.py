"""Search HiPHI and record a ball carry in Unreal Engine."""

from dataclasses import replace
import os
from pathlib import Path

import numpy as np

from moveanyx import (
    CaptureConfig, HiphiAction, Recording, SearchedHiphiHoiNavRequest,
    SensorConfig, SensorPose, Simulator, SimulatorConfig,
)
from moveanyx.backend.spear import SpearHumanoidConfig
from moveanyx.backend.spear.replay.asset_import import bind_hiphi_replay
from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh

# Set the local paths before running from the repository root.
EDITOR = Path('../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor')
PROJECT = Path('results/tutorial_ue_project/CityparkWithEgo.uproject')
ASSETS = Path('../MoveAnyX-Asset-Folders')
SOLVER = Path('../HOI-Retarget')
OUTPUT = Path('results/ball_height_change')  # Choose a new folder for another run.
LEVEL = '/Game/MoveAnyXMinimal/MinimalFloor'

# Bind the fitted SMPL-X motion and its retargeted G1 track to UE meshes.
UE_BINDING = {
    'importer': 'Plugins/MoveAnyX/Tools/import_hoi_retarget_to_ue.py',
    'destination': '/Game/WalkAnywhereRuntime/HiPHI/tutorial',
    'source_template': 'Support/G1Retarget/smplx_ue_bind_pose.json',
    'target_rig': 'Support/G1Retarget/g1/g1_mocap_29dof.xml',
    'target_local_reference': 'Support/G1Retarget/g1_reference_local_rotations.json',
    'source': {
        'embodiment': 'smplx',
        'mesh': '/Game/SMPL_ACTIONS/SMPL_walk_001.SMPL_walk_001',
        'pelvis_calibration_mount': 'smplx:third_person',
        'use_legacy_adapter': True,
        'import_options': {'rotation_basis': 'smplx_blender_to_ue', 'translation_scale': 0.01},
    },
    'target': {
        'embodiment': 'g1',
        'mesh': '/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF',
        'use_legacy_adapter': True,
        'import_options': {'skip_missing_bones': True, 'translation_scale': 0.01},
    },
}


def run():
    hiphi = ASSETS / 'motion-sources/resources/HiPHI'
    model = ASSETS / 'external-models/smplx/SMPLX_NEUTRAL.npz'
    ue_resources = ASSETS / 'ue/MoveAnyX-SampleAssets/resources'
    solver = SOLVER.resolve(strict=True)
    os.environ['MOVEANYX_HOI_RETARGET_ROOT'] = str(solver)
    os.environ['HOI_RETARGET_ASSETS'] = str(solver / 'assets')
    simulator = SimulatorConfig(backend='spear', editor=EDITOR.resolve(),
                                project=PROJECT.resolve(), output_dir=OUTPUT.resolve())
    simulator.validate()
    OUTPUT.mkdir(parents=True)

    # The endpoints use ball-centre heights, not bottom heights.
    ball = hiphi / 'object_meshes/Ball_A_2.obj'
    vertices_m, _ = read_object_mesh(ball)
    radius_cm = float(np.ptp(vertices_m[:, 2])) * 50

    def convert_source(hit):
        return HiphiAction(sample=hit.motion_path, cycle=hit.cycle, smplx_model=model,
                           cache_dir=OUTPUT / 'source_conversion')

    def import_ue_animations(_selection, playback):
        action = playback.action
        replay = bind_hiphi_replay(action.resolve_replay(), simulator, UE_BINDING,
                                   base_dir=ue_resources)
        return replace(action, sample=None, cache_dir=None, replay=replay)

    # Search original box carries and prepare the selected cycle before recording.
    request = SearchedHiphiHoiNavRequest(
        hiphi_root=hiphi,
        object_mesh=ball,
        object_start_cm=(0, 0, 20 + radius_cm),
        object_end_cm=(250, 0, 30 + radius_cm),
        embodiment='smplx',
        humanoid_config=SpearHumanoidConfig(actor_class_path='/Script/Engine.Character',
                                            anim_transition=0, ground_mesh_by_sole=True),
        output_dir=OUTPUT,
        source_categories=('Bringing-carry',),
        travel_direction='forward',
        stationary_pickup=True,
        walking_speed_cm_s=65,
        max_speed_scale_ratio=1.15,
        max_object_scale_ratio=1.8,
        max_height_adaptation_cm=25,
        action_factory=convert_source,
        action_preparer=import_ue_animations,
    )
    prepared = request.prepare()
    print(f'Selected {prepared.selection.motion_id}, cycle {prepared.selection.cycle}')

    video = OUTPUT / 'rgb.mp4'
    with Simulator(simulator) as sim:
        world = sim.load_world(LEVEL)
        camera = world.actors.sensor('overview', SensorConfig(
            'overview', width=960, height=540, fov=58,
            pose=SensorPose(x=125, y=-425, z=220, yaw=90, pitch=-16),
        ))
        world.spawn_all()
        world.start()
        with world.capture(CaptureConfig((Recording(camera, video),))):
            result = world.run_searched_hiphi_hoi_nav(prepared)
    print(result.report, video)


if __name__ == '__main__':
    run()
