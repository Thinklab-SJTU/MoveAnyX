"""Shared scene dimensions and walking task for the two minimal examples."""
from moveanyx import Navigate, SensorPose


# World-space XYZ in centimetres. G1 walks 2.7 m along +X at floor level.
START_CM = (-150, 0, 0)
GOAL_CM = (120, 0, 0)

# Place the cube 1 m beside the route. Its centre is half its height above the floor.
BOX_CENTER_CM = (0, 100, 30)
BOX_SIZE_CM = (60, 60, 60)


def spawn_g1(world, humanoid):
    # Place G1's feet on the floor and face along the direction of travel.
    return world.actors.humanoid("g1", humanoid, embodiment="g1",
                                 ground_location=dict(zip("XYZ", START_CM)),
                                 rotation={"Yaw": 0, "Pitch": 0, "Roll": 0})


def walk_to_goal(g1):
    # The task ends when G1 comes within 15 cm of the goal.
    return Navigate(g1, GOAL_CM, speed_cm_s=100, acceptance_radius_cm=15)


def fixed_view(y_sign=1):
    return SensorPose(x=320, y=-425 * y_sign, z=185, yaw=127 * y_sign, pitch=-12)


