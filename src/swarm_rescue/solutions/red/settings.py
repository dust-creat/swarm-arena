# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Small, explicit parameters for the first mapping baseline."""

from dataclasses import dataclass

from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR


@dataclass(frozen=True)
class MappingSettings:
    resolution: int = 8
    update_interval: int = 3
    max_range: float = float(MAX_RANGE_LIDAR_SENSOR)
    hit_range: float = float(MAX_RANGE_LIDAR_SENSOR) - 20.0
    free_margin: float = 14.0
    stroke_width: int = 9
    segment_gap: float = 22.0
    support_threshold: float = 2.5
    keyframe_limit: int = 96
    max_position_std: float = 12.0
    max_heading_std: float = 0.13
    # Semantic foreground surfaces are not walls. Repeated/strong semantic
    # confirmation leaves a local negative-memory mask so stale Lidar hits from
    # disposal centers, bombs and drones cannot keep resurrecting as walls.
    semantic_negative_threshold: float = 2.5
