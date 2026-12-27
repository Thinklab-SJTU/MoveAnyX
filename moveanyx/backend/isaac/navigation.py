"""Pure navigation controllers used by the Isaac runtime worker."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import atan2, cos, pi, sin, sqrt
from typing import Iterable, Protocol, Sequence

import numpy as np


def wrap_angle_radians(value: float) -> float:
    return (float(value) + pi) % (2.0 * pi) - pi


def is_ground_slab_obstacle(
    minimum_xyz: Sequence[float], maximum_xyz: Sequence[float], *,
    ground_top_m: float = 0.05, max_thickness_m: float = 0.15,
    min_planar_span_m: float = 1.0,
) -> bool:
    """Return true for broad, shallow collision slabs at floor height.

    Isaac maps often model a walkable floor as a thick cube instead of a zero-
    thickness plane. Its XY projection must not become an obstacle covering the
    whole route. Narrow baseboards and raised platforms remain obstacles.
    """
    minimum = np.asarray(minimum_xyz, dtype=np.float64)
    maximum = np.asarray(maximum_xyz, dtype=np.float64)
    if minimum.shape != (3,) or maximum.shape != (3,):
        return False
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        return False
    extent = maximum - minimum
    return bool(
        extent[2] >= 0.0
        and extent[2] <= max_thickness_m
        and maximum[2] <= ground_top_m
        and min(extent[0], extent[1]) >= min_planar_span_m
    )


@dataclass(frozen=True)
class ReferenceNavigationStep:
    position: np.ndarray
    yaw_radians: float
    remaining_distance_m: float
    reached: bool


@dataclass(frozen=True)
class AxisAlignedObstacle:
    """XY obstacle bounds in metres, already projected onto the walk plane."""

    minimum_x: float
    minimum_y: float
    maximum_x: float
    maximum_y: float

    def inflated(self, radius_m: float) -> "AxisAlignedObstacle":
        return AxisAlignedObstacle(
            self.minimum_x - radius_m,
            self.minimum_y - radius_m,
            self.maximum_x + radius_m,
            self.maximum_y + radius_m,
        )

    def contains_xy(self, point: Sequence[float]) -> bool:
        x, y = float(point[0]), float(point[1])
        return (
            self.minimum_x <= x <= self.maximum_x
            and self.minimum_y <= y <= self.maximum_y
        )


class PlanarObstacle(Protocol):
    minimum_x: float
    minimum_y: float
    maximum_x: float
    maximum_y: float

    def inflated(self, radius_m: float) -> "PlanarObstacle": ...

    def contains_xy(self, point: Sequence[float]) -> bool: ...


@dataclass(frozen=True)
class ConvexPolygonObstacle:
    """Convex XY footprint with an optional circular clearance margin."""

    vertices: tuple[tuple[float, float], ...]
    clearance_m: float = 0.0

    @classmethod
    def from_points(
        cls, points: Iterable[Sequence[float]], *, clearance_m: float = 0.0,
    ) -> "ConvexPolygonObstacle":
        unique = sorted({(float(point[0]), float(point[1])) for point in points})
        if len(unique) < 3:
            raise ValueError("convex obstacle requires at least three unique XY points")

        def cross(origin, a, b) -> float:
            return (
                (a[0] - origin[0]) * (b[1] - origin[1])
                - (a[1] - origin[1]) * (b[0] - origin[0])
            )

        lower: list[tuple[float, float]] = []
        for point in unique:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
                lower.pop()
            lower.append(point)
        upper: list[tuple[float, float]] = []
        for point in reversed(unique):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
                upper.pop()
            upper.append(point)
        hull = tuple(lower[:-1] + upper[:-1])
        if len(hull) < 3:
            raise ValueError("convex obstacle points are collinear")
        return cls(hull, float(clearance_m))

    @property
    def minimum_x(self) -> float:
        return min(point[0] for point in self.vertices) - self.clearance_m

    @property
    def minimum_y(self) -> float:
        return min(point[1] for point in self.vertices) - self.clearance_m

    @property
    def maximum_x(self) -> float:
        return max(point[0] for point in self.vertices) + self.clearance_m

    @property
    def maximum_y(self) -> float:
        return max(point[1] for point in self.vertices) + self.clearance_m

    def inflated(self, radius_m: float) -> "ConvexPolygonObstacle":
        return ConvexPolygonObstacle(
            self.vertices, self.clearance_m + float(radius_m),
        )

    def contains_xy(self, point: Sequence[float]) -> bool:
        value = np.asarray(point, dtype=np.float64)[:2]
        vertices = np.asarray(self.vertices, dtype=np.float64)
        signed_cross = []
        nearest = float("inf")
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            edge = end - start
            offset = value - start
            signed_cross.append(float(edge[0] * offset[1] - edge[1] * offset[0]))
            denominator = float(np.dot(edge, edge))
            alpha = 0.0 if denominator <= 1e-12 else float(
                np.clip(np.dot(offset, edge) / denominator, 0.0, 1.0)
            )
            nearest = min(nearest, float(np.linalg.norm(value - (start + alpha * edge))))
        inside = all(item >= -1e-9 for item in signed_cross)
        return inside or nearest <= self.clearance_m + 1e-9


def _segment_is_clear(
    start_xy: Sequence[float], end_xy: Sequence[float],
    obstacles: Sequence[PlanarObstacle], *, sample_spacing_m: float,
) -> bool:
    start = np.asarray(start_xy, dtype=np.float64)[:2]
    end = np.asarray(end_xy, dtype=np.float64)[:2]
    distance = float(np.linalg.norm(end - start))
    samples = max(2, int(np.ceil(distance / max(sample_spacing_m, 1e-3))) + 1)
    for alpha in np.linspace(0.0, 1.0, samples):
        point = (1.0 - alpha) * start + alpha * end
        if any(obstacle.contains_xy(point) for obstacle in obstacles):
            return False
    return True


def segment_is_clear(
    start_xy: Sequence[float], end_xy: Sequence[float],
    obstacles: Sequence[PlanarObstacle], *, sample_spacing_m: float,
) -> bool:
    """Return whether a sampled XY segment avoids all supplied footprints."""
    return _segment_is_clear(
        start_xy, end_xy, obstacles, sample_spacing_m=sample_spacing_m,
    )


def segment_is_clear_with_departure(
    start_xy: Sequence[float], end_xy: Sequence[float],
    obstacles: Sequence[PlanarObstacle], *, clearance_m: float,
    sample_spacing_m: float,
) -> bool:
    """Check a padded segment while permitting motion out of its start margin.

    Physical tracking can place the root inside a conservative clearance margin
    without entering the real collider.  Such a segment is valid only while it
    moves away on the same side of the raw footprint; crossing the raw obstacle
    is never permitted.
    """
    start = np.asarray(start_xy, dtype=np.float64)[:2]
    end = np.asarray(end_xy, dtype=np.float64)[:2]
    distance = float(np.linalg.norm(end - start))
    samples = max(2, int(np.ceil(distance / max(sample_spacing_m, 1e-3))) + 1)
    pairs = tuple((raw, raw.inflated(clearance_m)) for raw in obstacles)
    for alpha in np.linspace(0.0, 1.0, samples):
        point = (1.0 - alpha) * start + alpha * end
        for raw, padded in pairs:
            if not padded.contains_xy(point):
                continue
            if (
                padded.contains_xy(start)
                and not raw.contains_xy(point)
                and _segment_is_clear(
                    start, point, (raw,),
                    sample_spacing_m=max(sample_spacing_m * 0.5, 1e-3),
                )
            ):
                continue
            return False
    return True


def route_intersects_obstacles(
    route: Sequence[Sequence[float]], obstacles: Sequence[PlanarObstacle], *,
    clearance_m: float, sample_spacing_m: float,
) -> bool:
    """Return whether any remaining route segment intersects padded obstacles."""
    if len(route) < 2 or not obstacles:
        return False
    return any(
        not segment_is_clear_with_departure(
            start, end, obstacles,
            clearance_m=clearance_m,
            sample_spacing_m=sample_spacing_m,
        )
        for start, end in zip(route, route[1:])
    )


def moving_obstacle_conflicts_with_route(
    route: Sequence[Sequence[float]],
    moving_obstacles: Sequence[tuple[PlanarObstacle, Sequence[float]]], *,
    robot_speed_m_s: float, horizon_seconds: float, clearance_m: float,
    sample_interval_seconds: float = 0.1,
) -> bool:
    """Check synchronous robot/obstacle occupancy along a route horizon.

    Unlike a swept spatial hull, this predicts the robot's route arrival time
    and tests the moving obstacle at that same time. This lets a controller
    yield for a crossing obstacle without treating its full future trajectory
    as a permanent wall.
    """
    if len(route) < 2 or not moving_obstacles:
        return False
    values = (robot_speed_m_s, horizon_seconds, clearance_m, sample_interval_seconds)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("dynamic route prediction parameters must be finite")
    if robot_speed_m_s < 0.0 or horizon_seconds < 0.0 or clearance_m < 0.0:
        raise ValueError("dynamic route speed, horizon, and clearance must be nonnegative")
    if sample_interval_seconds <= 0.0:
        raise ValueError("dynamic route sample interval must be positive")

    interval = float(sample_interval_seconds)
    sample_count = int(np.ceil(float(horizon_seconds) / interval))
    for sample in range(sample_count + 1):
        elapsed = min(float(horizon_seconds), sample * interval)
        point = route_lookahead_point(
            route[0], route, 1,
            lookahead_m=float(robot_speed_m_s) * elapsed,
        )[:2]
        for footprint, velocity_xy in moving_obstacles:
            velocity = np.asarray(velocity_xy, dtype=np.float64)
            if velocity.shape != (2,) or not np.isfinite(velocity).all():
                raise ValueError("moving obstacle velocity must be a finite XY vector")
            if isinstance(footprint, ConvexPolygonObstacle):
                vertices = np.asarray(footprint.vertices, dtype=np.float64)
                footprint_clearance = footprint.clearance_m
            else:
                vertices = np.asarray((
                    (footprint.minimum_x, footprint.minimum_y),
                    (footprint.maximum_x, footprint.minimum_y),
                    (footprint.maximum_x, footprint.maximum_y),
                    (footprint.minimum_x, footprint.maximum_y),
                ), dtype=np.float64)
                footprint_clearance = 0.0
            predicted = ConvexPolygonObstacle(
                tuple(map(tuple, vertices + velocity * elapsed)),
                clearance_m=footprint_clearance + float(clearance_m),
            )
            if predicted.contains_xy(point):
                return True
    return False


def distance_to_segment_xy(
    point_xy: Sequence[float], start_xy: Sequence[float], end_xy: Sequence[float],
) -> float:
    """Shortest planar distance from a point to a finite route segment."""
    point = np.asarray(point_xy, dtype=np.float64)[:2]
    start = np.asarray(start_xy, dtype=np.float64)[:2]
    end = np.asarray(end_xy, dtype=np.float64)[:2]
    segment = end - start
    denominator = float(np.dot(segment, segment))
    alpha = 0.0 if denominator <= 1e-12 else float(
        np.clip(np.dot(point - start, segment) / denominator, 0.0, 1.0)
    )
    return float(np.linalg.norm(point - (start + alpha * segment)))


def obstacle_bounds_distance_xy(
    point_xy: Sequence[float], obstacle: PlanarObstacle,
) -> float:
    """Conservative distance to an obstacle's planar bounds."""
    x, y = float(point_xy[0]), float(point_xy[1])
    dx = max(obstacle.minimum_x - x, 0.0, x - obstacle.maximum_x)
    dy = max(obstacle.minimum_y - y, 0.0, y - obstacle.maximum_y)
    return float(np.hypot(dx, dy))


def predict_swept_obstacle(
    vertices_xy: Iterable[Sequence[float]], velocity_xy: Sequence[float],
    horizon_seconds: float,
) -> ConvexPolygonObstacle:
    """Conservatively cover a moving obstacle's footprint over a short horizon.

    This is a spatial approximation for a receding-horizon planner: the convex
    hull includes the current footprint and its constant-velocity prediction.
    It intentionally does not claim a time-optimal dynamic path.
    """
    points = np.asarray(tuple(vertices_xy), dtype=np.float64)
    velocity = np.asarray(velocity_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("moving obstacle footprint must contain at least 3 XY points")
    if velocity.shape != (2,) or not np.isfinite(points).all() or not np.isfinite(velocity).all():
        raise ValueError("moving obstacle velocity and footprint must be finite")
    if not np.isfinite(horizon_seconds) or horizon_seconds < 0.0:
        raise ValueError("prediction horizon must be finite and nonnegative")
    future = points + velocity * float(horizon_seconds)
    return ConvexPolygonObstacle.from_points((*points, *future))


def safe_speed_for_clearance(
    clearance_m: float, current_speed_m_s: float, *,
    deceleration_m_s2: float, reaction_time_s: float,
) -> float:
    """Return a conservative speed cap that can stop within free clearance.

    ``clearance_m`` is already reduced by the robot footprint radius.  The
    reaction distance accounts for sensing/replanning latency before braking
    takes effect; the remaining distance is reserved for constant deceleration.
    """
    values = (clearance_m, current_speed_m_s, deceleration_m_s2, reaction_time_s)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("clearance and braking parameters must be finite")
    if deceleration_m_s2 <= 0.0 or reaction_time_s < 0.0:
        raise ValueError("deceleration must be positive and reaction time nonnegative")
    clearance = max(0.0, float(clearance_m))
    speed = abs(float(current_speed_m_s))
    remaining = clearance - speed * float(reaction_time_s)
    if remaining <= 0.0:
        return 0.0
    return sqrt(2.0 * float(deceleration_m_s2) * remaining)


def route_lookahead_point(
    point_xyz: Sequence[float], route: Sequence[Sequence[float]],
    route_index: int, *, lookahead_m: float,
) -> np.ndarray:
    """Return a continuous pure-pursuit target along the remaining polyline.

    ``route_index`` names the next discrete waypoint.  The projection onto the
    current segment prevents lateral tracking error from moving the target
    backwards, then the requested arc length is consumed across later segments.
    """
    if lookahead_m < 0.0:
        raise ValueError("route lookahead cannot be negative")
    if not route:
        raise ValueError("route cannot be empty")
    index = min(max(int(route_index), 0), len(route) - 1)
    point = np.asarray(point_xyz, dtype=np.float64)
    if point.shape != (3,):
        raise ValueError("route lookahead point must have three components")
    if index == 0:
        cursor = np.asarray(route[0], dtype=np.float64).copy()
    else:
        start = np.asarray(route[index - 1], dtype=np.float64)
        end = np.asarray(route[index], dtype=np.float64)
        segment = end[:2] - start[:2]
        denominator = float(np.dot(segment, segment))
        alpha = 0.0 if denominator <= 1e-12 else float(np.clip(
            np.dot(point[:2] - start[:2], segment) / denominator, 0.0, 1.0,
        ))
        cursor = start + alpha * (end - start)

    remaining = float(lookahead_m)
    while index < len(route):
        end = np.asarray(route[index], dtype=np.float64)
        length = float(np.linalg.norm(end[:2] - cursor[:2]))
        if length >= remaining and length > 1e-12:
            return cursor + (remaining / length) * (end - cursor)
        remaining = max(0.0, remaining - length)
        cursor = end.copy()
        index += 1
    return np.asarray(route[-1], dtype=np.float64).copy()


def _smooth_route(
    route: Sequence[np.ndarray], obstacles: Sequence[PlanarObstacle], *,
    sample_spacing_m: float,
) -> list[np.ndarray]:
    if len(route) <= 2:
        return [point.copy() for point in route]
    result = [route[0].copy()]
    anchor = 0
    while anchor < len(route) - 1:
        candidate = len(route) - 1
        while candidate > anchor + 1 and not _segment_is_clear(
            route[anchor], route[candidate], obstacles,
            sample_spacing_m=sample_spacing_m,
        ):
            candidate -= 1
        result.append(route[candidate].copy())
        anchor = candidate
    return result


def _collapse_collinear_route(route: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Remove grid samples that do not change the planar travel direction."""
    if len(route) <= 2:
        return [point.copy() for point in route]
    result = [route[0].copy()]
    for index in range(1, len(route) - 1):
        previous = result[-1][:2]
        current = route[index][:2]
        following = route[index + 1][:2]
        first = current - previous
        second = following - current
        cross = abs(float(first[0] * second[1] - first[1] * second[0]))
        if cross <= 1e-9 and float(np.dot(first, second)) >= 0.0:
            continue
        result.append(route[index].copy())
    result.append(route[-1].copy())
    return result


def plan_grid_route(
    start: Sequence[float], destination: Sequence[float],
    obstacles: Iterable[PlanarObstacle], *,
    grid_resolution_m: float = 0.20,
    agent_radius_m: float = 0.35,
    search_margin_m: float = 3.0,
    clearance_weight: float = 2.0,
    soft_clearance_m: float = 0.60,
    start_yaw_radians: float | None = None,
    heading_lead_m: float = 0.80,
) -> tuple[np.ndarray, ...]:
    """Plan a deterministic XY route around static collision AABBs.

    This is the Isaac reference planner used before a learned G1 controller is
    connected.  It deliberately consumes only backend-owned collision bounds;
    no USD or Kit type escapes this pure module.
    """
    source = np.asarray(start, dtype=np.float64)
    target = np.asarray(destination, dtype=np.float64)
    if source.shape != (3,) or target.shape != (3,):
        raise ValueError("navigation endpoints must have three components")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("navigation endpoints must be finite")
    if (
        grid_resolution_m <= 0.0 or agent_radius_m < 0.0
        or search_margin_m <= 0.0 or clearance_weight < 0.0
        or soft_clearance_m < 0.0 or heading_lead_m < 0.0
    ):
        raise ValueError("grid resolution/search margin must be positive and radius nonnegative")

    source_obstacles = tuple(obstacles)
    inflated_pairs = tuple(
        (item, item.inflated(agent_radius_m)) for item in source_obstacles
    )
    planar_target = target.copy()
    planar_target[2] = source[2]
    # A spawn or goal marker can overlap a decorative collision volume.  The
    # endpoint itself remains authoritative, while every other cell is blocked.
    active_pairs = tuple(
        pair for pair in inflated_pairs if not pair[1].contains_xy(target)
    )
    active = tuple(pair[1] for pair in active_pairs)
    if start_yaw_radians is not None and heading_lead_m > grid_resolution_m:
        maximum_lead = min(
            heading_lead_m,
            float(np.linalg.norm(planar_target[:2] - source[:2])) * 0.5,
        )
        direction = np.asarray((
            cos(float(start_yaw_radians)), sin(float(start_yaw_radians)), 0.0,
        ))
        lead = maximum_lead
        heading_search_step = max(grid_resolution_m, min(0.25, heading_lead_m / 4.0))
        while lead >= grid_resolution_m:
            anchor = source + lead * direction
            anchor[2] = source[2]
            if _segment_is_clear(
                source, anchor, active,
                sample_spacing_m=grid_resolution_m * 0.5,
            ):
                try:
                    tail = plan_grid_route(
                        anchor, planar_target, source_obstacles,
                        grid_resolution_m=grid_resolution_m,
                        agent_radius_m=agent_radius_m,
                        search_margin_m=search_margin_m,
                        clearance_weight=clearance_weight,
                        soft_clearance_m=soft_clearance_m,
                        start_yaw_radians=None,
                        heading_lead_m=0.0,
                    )
                    return (source.copy(), anchor.copy(), *tail[1:])
                except ValueError:
                    pass
            lead -= heading_search_step
    source_inside_clearance = any(item.contains_xy(source) for item in active)
    if not source_inside_clearance and _segment_is_clear(
        source, target, active, sample_spacing_m=grid_resolution_m * 0.5,
    ):
        return source.copy(), planar_target

    # Bound A* to a corridor around the requested start-goal pair.  Including
    # every collision mesh in the stage in the grid bounds made 5 cm routing
    # allocate hundreds of thousands of irrelevant cells in large warehouse
    # scenes.  Obstacles are still checked if they intersect this local window.
    minimum = np.minimum(source[:2], planar_target[:2]) - search_margin_m
    maximum = np.maximum(source[:2], planar_target[:2]) + search_margin_m
    grid_pairs = tuple(
        (raw, padded) for raw, padded in active_pairs
        if padded.maximum_x >= minimum[0] and padded.minimum_x <= maximum[0]
        and padded.maximum_y >= minimum[1] and padded.minimum_y <= maximum[1]
    )
    grid_active = tuple(padded for _, padded in grid_pairs)
    shape = np.ceil((maximum - minimum) / grid_resolution_m).astype(int) + 1
    if int(shape[0]) * int(shape[1]) > 250_000:
        raise ValueError(
            f"navigation grid is too large: {tuple(map(int, shape))}; "
            "increase grid_resolution_m or constrain world collision bounds"
        )

    def node_for(point: np.ndarray) -> tuple[int, int]:
        value = np.rint((point[:2] - minimum) / grid_resolution_m).astype(int)
        value = np.clip(value, (0, 0), shape - 1)
        return int(value[0]), int(value[1])

    def point_for(node: tuple[int, int]) -> np.ndarray:
        return minimum + np.asarray(node, dtype=np.float64) * grid_resolution_m

    start_node = node_for(source)
    goal_node = node_for(target)

    def blocked(node: tuple[int, int]) -> bool:
        if node in {start_node, goal_node}:
            return False
        point = point_for(node)
        for raw, padded in grid_pairs:
            if not padded.contains_xy(point):
                continue
            if padded.contains_xy(source) and not raw.contains_xy(point):
                # A dynamic replan may start inside the conservative clearance
                # margin after tracking error or contact.  Permit an outward path
                # on the current side of the real collider, but never erase the
                # collider or allow a route through its solid footprint.
                if _segment_is_clear(
                    source, point, (raw,),
                    sample_spacing_m=grid_resolution_m * 0.25,
                ):
                    continue
            return True
        return False

    neighbours = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, sqrt(2.0)), (-1, 1, sqrt(2.0)),
        (1, -1, sqrt(2.0)), (1, 1, sqrt(2.0)),
    )
    frontier: list[tuple[float, float, tuple[int, int]]] = []
    heappush(frontier, (0.0, 0.0, start_node))
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start_node: None}
    cost = {start_node: 0.0}
    while frontier:
        _, current_cost, current = heappop(frontier)
        if current == goal_node:
            break
        if current_cost > cost.get(current, float("inf")) + 1e-12:
            continue
        for dx, dy, weight in neighbours:
            nxt = current[0] + dx, current[1] + dy
            if not (0 <= nxt[0] < shape[0] and 0 <= nxt[1] < shape[1]):
                continue
            if blocked(nxt):
                continue
            if dx and dy:
                if blocked((current[0] + dx, current[1])) or blocked((current[0], current[1] + dy)):
                    continue
            point = point_for(nxt)
            nearest = min(
                (obstacle_bounds_distance_xy(point, obstacle) for obstacle in grid_active),
                default=float("inf"),
            )
            risk = (
                max(0.0, (soft_clearance_m - nearest) / soft_clearance_m)
                if soft_clearance_m > 1e-12 else 0.0
            )
            initial_turn_penalty = 0.0
            if current == start_node and start_yaw_radians is not None:
                move_yaw = atan2(float(dy), float(dx))
                initial_turn = abs(wrap_angle_radians(
                    move_yaw - float(start_yaw_radians)
                ))
                initial_turn_penalty = (
                    heading_lead_m / grid_resolution_m
                ) * initial_turn / pi
            new_cost = current_cost + initial_turn_penalty + weight * (
                1.0 + clearance_weight * risk * risk
            )
            if new_cost + 1e-12 >= cost.get(nxt, float("inf")):
                continue
            cost[nxt] = new_cost
            parent[nxt] = current
            heuristic = float(np.linalg.norm(np.asarray(nxt) - np.asarray(goal_node)))
            heappush(frontier, (new_cost + heuristic, new_cost, nxt))
    if goal_node not in parent:
        raise ValueError("no collision-free route connects the requested endpoints")

    nodes = []
    cursor: tuple[int, int] | None = goal_node
    while cursor is not None:
        nodes.append(cursor)
        cursor = parent[cursor]
    nodes.reverse()
    route = [source.copy()]
    for node in nodes[1:-1]:
        point = np.empty(3, dtype=np.float64)
        point[:2] = point_for(node)
        point[2] = source[2]
        route.append(point)
    route.append(planar_target)
    route = _collapse_collinear_route(route)
    smoothing_obstacles = tuple(
        obstacle.inflated(soft_clearance_m * 0.5) for obstacle in grid_active
    )
    return tuple(_smooth_route(
        route, smoothing_obstacles,
        sample_spacing_m=grid_resolution_m * 0.5,
    ))


def advance_reference_navigation(
    current_position: Sequence[float],
    current_yaw_radians: float,
    destination: Sequence[float],
    *,
    speed_m_s: float,
    acceptance_radius_m: float,
    turn_rate_degrees_per_second: float,
    delta_seconds: float,
) -> ReferenceNavigationStep:
    """Advance one kinematic reference step with bounded yaw velocity."""
    current = np.asarray(current_position, dtype=np.float64)
    target = np.asarray(destination, dtype=np.float64)
    if current.shape != (3,) or target.shape != (3,):
        raise ValueError("navigation positions must have three components")
    if speed_m_s < 0.0 or acceptance_radius_m < 0.0:
        raise ValueError("navigation speed and acceptance radius cannot be negative")
    if turn_rate_degrees_per_second <= 0.0 or delta_seconds <= 0.0:
        raise ValueError("turn rate and delta time must be positive")
    delta = target - current
    remaining = float(np.linalg.norm(delta[:2]))
    if remaining <= acceptance_radius_m:
        return ReferenceNavigationStep(current.copy(), current_yaw_radians, remaining, True)
    desired_yaw = atan2(delta[1], delta[0])
    max_turn = np.deg2rad(turn_rate_degrees_per_second) * delta_seconds
    yaw_delta = float(np.clip(
        wrap_angle_radians(desired_yaw - current_yaw_radians), -max_turn, max_turn,
    ))
    yaw = current_yaw_radians + yaw_delta
    # The route is a polyline, not a car-like constant-radius orbit. If a
    # waypoint lies inside the old turning circle, translating at full speed
    # while yaw catches up can orbit it forever. Turn in place (bounded yaw),
    # then advance on the planned segment without overshooting its endpoint.
    aligned = abs(wrap_angle_radians(desired_yaw - yaw)) <= 1.0e-6
    distance = min(speed_m_s * delta_seconds, remaining) if aligned else 0.0
    result = current.copy()
    result[:2] += delta[:2] / remaining * distance
    new_remaining = float(np.linalg.norm((target - result)[:2]))
    return ReferenceNavigationStep(
        result, yaw, new_remaining, new_remaining <= acceptance_radius_m,
    )


def advance_walk_phase(
    phase_seconds: float,
    *,
    clip_duration_seconds: float,
    clip_root_distance_m: float,
    requested_speed_m_s: float,
    delta_seconds: float,
) -> float:
    """Match clip phase speed to requested ground speed without editing qpos."""
    if clip_duration_seconds <= 0.0 or delta_seconds <= 0.0:
        raise ValueError("clip duration and delta time must be positive")
    if requested_speed_m_s < 0.0:
        raise ValueError("requested speed cannot be negative")
    if clip_root_distance_m <= 1e-5:
        phase_rate = max(requested_speed_m_s, 0.1)
    else:
        phase_rate = clip_duration_seconds * requested_speed_m_s / clip_root_distance_m
    return float(
        (phase_seconds + phase_rate * delta_seconds) % clip_duration_seconds
    )
