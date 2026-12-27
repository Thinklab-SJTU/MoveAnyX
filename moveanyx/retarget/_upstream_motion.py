"""Private HOI-Retarget frame adapter shared by the solver entry points."""

import os


def initialize_solver(robot: str) -> None:
    """Initialize process-wide upstream settings in a dedicated solver process."""
    from hoi_retarget.robots import activate_robot

    activate_robot(robot)
    os.environ['HOI_RETARGET_IK_SETTLE'] = '10'


def build_motion_data(**source):
    """Keep the dependency on the upstream private frame API in one place."""
    from hoi_retarget.retargeting.source_data import _build_motion_data_from_source_frames

    return _build_motion_data_from_source_frames(**source)
