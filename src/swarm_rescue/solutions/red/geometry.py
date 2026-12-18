# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Coordinate conventions for submitted maps (size is width, height)."""

import math


def wrap_angle(angle: float) -> float:
    """Normalize radians into [-pi, pi); non-finite input remains invalid."""
    if not math.isfinite(angle):
        return math.nan
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def world_to_pixel(x: float, y: float, size: tuple[int, int]) -> tuple[int, int]:
    """Return row, column using scorer rounding, without clipping outside points."""
    width, height = size
    return round(-y + height / 2), round(x + width / 2)


def pixel_to_world(row: int, col: int, size: tuple[int, int]) -> tuple[float, float]:
    width, height = size
    return col - width / 2, height / 2 - row
