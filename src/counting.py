"""Counting logic: a crossing line with in/out direction, and polygon zones with dwell time."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

import cv2
import numpy as np

Point = tuple[float, float]


def side_of(p: Point, a: Point, b: Point) -> float:
    """Signed cross product of AB x AP. Sign tells which side of A->B the point is on."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _projection_t(p: Point, a: Point, b: Point) -> float:
    """Where p lands along segment A->B, as a fraction: 0 at A, 1 at B."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return -1.0
    return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length_sq


class LineCounter:
    """Counts people crossing a line, split into `in` and `out`.

    Direction convention: walking from A to B, the right-hand side is the "inside".
    So a crossing that ends on the right-hand side counts as `in`. Swap the endpoints
    (or pass `flip=True`) to reverse it. The overlay draws an arrow pointing the `in` way,
    so there is never any doubt about which direction was counted.
    """

    def __init__(self, start: Point, end: Point, flip: bool = False) -> None:
        self.start = start
        self.end = end
        self.flip = flip
        self.inside = 0
        self.outside = 0
        self._last_side: dict[int, float] = {}

    @property
    def total(self) -> int:
        return self.inside + self.outside

    @property
    def net(self) -> int:
        """in - out. For a doorway that is the occupancy change; for a line people cross
        both ways it is just a balance and can legitimately go negative."""
        return self.inside - self.outside

    def inward_arrow(self) -> tuple[Point, Point]:
        """Midpoint of the line and a point 40 px along the `in` direction, for drawing."""
        mid = ((self.start[0] + self.end[0]) / 2, (self.start[1] + self.end[1]) / 2)
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        # Right-hand normal in image coordinates (y grows downward).
        nx, ny = -dy / length, dx / length
        if self.flip:
            nx, ny = -nx, -ny
        return mid, (mid[0] + nx * 40, mid[1] + ny * 40)

    def update(self, track_id: int, point: Point) -> str | None:
        """Feed one position. Returns "in"/"out" on a crossing, else None."""
        side = side_of(point, self.start, self.end)
        previous = self._last_side.get(track_id)
        self._last_side[track_id] = side

        if previous is None or previous == 0 or side == 0:
            return None
        if (previous < 0) == (side < 0):
            return None
        if not 0.0 <= _projection_t(point, self.start, self.end) <= 1.0:
            return None

        entering = side > 0
        if self.flip:
            entering = not entering
        if entering:
            self.inside += 1
            return "in"
        self.outside += 1
        return "out"

    def forget(self, active_ids: set[int]) -> None:
        for track_id in list(self._last_side):
            if track_id not in active_ids:
                del self._last_side[track_id]


@dataclass
class ZoneStats:
    name: str
    occupancy: int = 0
    peak_occupancy: int = 0
    visitors: int = 0
    dwell_seconds: list[float] = field(default_factory=list)

    @property
    def mean_dwell(self) -> float:
        return statistics.fmean(self.dwell_seconds) if self.dwell_seconds else 0.0

    @property
    def median_dwell(self) -> float:
        return statistics.median(self.dwell_seconds) if self.dwell_seconds else 0.0

    @property
    def max_dwell(self) -> float:
        return max(self.dwell_seconds, default=0.0)


class Zone:
    """A polygon that tracks who is inside it, for how long, and how busy it gets."""

    def __init__(self, name: str, polygon: list[Point], seconds_per_frame: float) -> None:
        if len(polygon) < 3:
            raise ValueError(f"Zone {name!r} needs at least 3 points, got {len(polygon)}")
        self.name = name
        self.polygon = polygon
        self._contour = np.array(polygon, dtype=np.int32)
        self._seconds_per_frame = seconds_per_frame
        self._entered_at: dict[int, int] = {}
        self.stats = ZoneStats(name=name)
        self._visitors: set[int] = set()
        self.current: set[int] = set()

    def contains(self, point: Point) -> bool:
        return cv2.pointPolygonTest(self._contour, (float(point[0]), float(point[1])), False) >= 0

    def update(self, occupants: dict[int, Point], frame_number: int) -> None:
        """Recompute who is inside for this frame and bank the dwell time of anyone who left."""
        inside = {tid for tid, point in occupants.items() if self.contains(point)}

        for track_id in inside - self.current:
            self._entered_at[track_id] = frame_number
            self._visitors.add(track_id)

        for track_id in self.current - inside:
            entered = self._entered_at.pop(track_id, None)
            if entered is not None:
                self.stats.dwell_seconds.append((frame_number - entered) * self._seconds_per_frame)

        self.current = inside
        self.stats.occupancy = len(inside)
        self.stats.peak_occupancy = max(self.stats.peak_occupancy, len(inside))
        self.stats.visitors = len(self._visitors)

    def close(self, frame_number: int) -> None:
        """Bank dwell time for anyone still inside when the video ends."""
        for track_id, entered in self._entered_at.items():
            self.stats.dwell_seconds.append((frame_number - entered) * self._seconds_per_frame)
        self._entered_at.clear()
