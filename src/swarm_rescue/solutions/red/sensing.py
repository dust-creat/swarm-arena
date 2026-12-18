# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Copy the allowed sensor outputs once into an immutable per-step snapshot."""

from dataclasses import dataclass
import math

import numpy as np

from .geometry import wrap_angle


@dataclass(frozen=True)
class SemanticObservation:
    entity_type: str
    distance: float
    angle: float
    grasped: bool = False


@dataclass(frozen=True)
class SensorFrame:
    step: int
    walltime: float
    gps: tuple[float, float] | None
    compass: float | None
    odometry: tuple[float, float, float] | None
    lidar: np.ndarray | None
    ray_angles: np.ndarray
    semantic: tuple[SemanticObservation, ...]
    inventory: int | None = None
    health: int | None = None


def finite_tuple(value, length: int) -> tuple | None:
    """Validate vectors atomically, so partial invalid readings never integrate."""
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        return None
    return tuple(float(v) for v in array)


def finite_scalar(value) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _readonly_vector(value) -> np.ndarray:
    array = np.array(value, dtype=float, copy=True)
    if array.ndim != 1:
        array = np.empty(0, dtype=float)
    array.setflags(write=False)
    return array


def capture_frame(drone) -> SensorFrame:
    # Public values getters return None when disabled. In particular, the
    # measured_compass_angle helper would read compass_values twice.
    gps = finite_tuple(drone.gps_values(), 2)
    compass = finite_scalar(drone.compass_values())
    odometry = finite_tuple(drone.odometer_values(), 3)
    raw_lidar = drone.lidar_values()
    angles = _readonly_vector(drone.lidar_rays_angles())
    raw_semantic = drone.semantic_values()
    inventory = finite_scalar(drone.carried_bombs_count())
    health = finite_scalar(drone.drone_health)
    lidar = None if raw_lidar is None else _readonly_vector(raw_lidar)
    if lidar is not None:
        # Preserve ray indexing while ensuring invalid ranges cannot become hits.
        lidar.setflags(write=True)
        lidar[~np.isfinite(lidar) | (lidar < 0)] = np.nan
        lidar.setflags(write=False)
    semantic = []
    if raw_semantic is not None:
        for detection in raw_semantic:
            distance = finite_scalar(detection.distance)
            angle = finite_scalar(detection.angle)
            # Use the reported enum name, never entity identity or world objects.
            entity_type = getattr(detection.entity_type, "name", None)
            if distance is None or distance < 0 or angle is None or not entity_type:
                continue
            semantic.append(SemanticObservation(
                entity_type, distance, wrap_angle(angle), bool(detection.grasped)))
    return SensorFrame(
        int(drone.elapsed_timestep), float(drone.elapsed_walltime), gps,
        None if compass is None else wrap_angle(compass), odometry,
        lidar, angles, tuple(semantic),
        None if inventory is None else int(inventory),
        None if health is None else int(health))
