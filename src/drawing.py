"""Overlay drawing: boxes, ids, trails, the counting line, zones and the HUD."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR, kept in step with the colours the web UI draws on the preview canvas.
LINE_COLOR = (250, 200, 90)    # #5ac8fa
ZONE_COLOR = (60, 171, 255)    # #ffab3c
TEXT_COLOR = (245, 245, 245)


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """A stable, bright BGR colour per track id (golden-ratio hue spacing)."""
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.72, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_box(frame: np.ndarray, xyxy, label: str, color, in_zone: bool = False) -> None:
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if in_zone else 2)

    (tw, th), baseline = cv2.getTextSize(label, FONT, 0.45, 1)
    top = max(y1 - th - baseline - 4, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + baseline + 4), color, -1)
    cv2.putText(frame, label, (x1 + 4, top + th + 2), FONT, 0.45, (20, 20, 20), 1, cv2.LINE_AA)

    # A dot at the feet: this is the point used for the line, zones and the heatmap.
    cv2.circle(frame, ((x1 + x2) // 2, y2), 3, color, -1, cv2.LINE_AA)


def draw_trail(frame: np.ndarray, points, color) -> None:
    if len(points) < 2:
        return
    pts = np.array(points, dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)


def draw_counting_line(frame: np.ndarray, counter, flash: bool = False) -> None:
    """The line itself plus an arrow showing which way counts as `in`."""
    color = (255, 255, 255) if flash else LINE_COLOR
    a = (int(counter.start[0]), int(counter.start[1]))
    b = (int(counter.end[0]), int(counter.end[1]))
    cv2.line(frame, a, b, (0, 0, 0), 7, cv2.LINE_AA)
    cv2.line(frame, a, b, color, 2, cv2.LINE_AA)
    for point in (a, b):
        cv2.circle(frame, point, 6, color, -1, cv2.LINE_AA)

    mid, tip = counter.inward_arrow()
    mid_i = (int(mid[0]), int(mid[1]))
    tip_i = (int(tip[0]), int(tip[1]))
    cv2.arrowedLine(frame, mid_i, tip_i, (0, 0, 0), 6, cv2.LINE_AA, tipLength=0.35)
    cv2.arrowedLine(frame, mid_i, tip_i, color, 2, cv2.LINE_AA, tipLength=0.35)
    cv2.putText(frame, "IN", (tip_i[0] + 6, tip_i[1] + 5), FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, "IN", (tip_i[0] + 6, tip_i[1] + 5), FONT, 0.5, color, 1, cv2.LINE_AA)


def draw_zone(frame: np.ndarray, zone) -> None:
    """Translucent polygon with the zone name and its live occupancy."""
    contour = np.array(zone.polygon, dtype=np.int32)

    overlay = frame.copy()
    cv2.fillPoly(overlay, [contour], ZONE_COLOR)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    cv2.polylines(frame, [contour], isClosed=True, color=ZONE_COLOR, thickness=2,
                  lineType=cv2.LINE_AA)

    label = f"{zone.name}: {zone.stats.occupancy}"
    anchor = contour[contour[:, 1].argmin()]
    x, y = int(anchor[0]), max(int(anchor[1]) - 10, 20)
    (tw, th), base = cv2.getTextSize(label, FONT, 0.6, 2)
    cv2.rectangle(frame, (x, y - th - base), (x + tw + 10, y + base), ZONE_COLOR, -1)
    cv2.putText(frame, label, (x + 5, y), FONT, 0.6, (25, 20, 5), 2, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, rows: list[str]) -> None:
    """Translucent stat panel in the top-left corner."""
    if not rows:
        return
    scale = 0.6
    pad = 12
    line_h = 26
    width = min(max(cv2.getTextSize(row, FONT, scale, 1)[0][0] for row in rows) + pad * 2,
                frame.shape[1])
    height = min(line_h * len(rows) + pad, frame.shape[0])

    region = frame[0:height, 0:width]
    shade = region.copy()
    shade[:] = (25, 25, 25)
    cv2.addWeighted(shade, 0.55, region, 0.45, 0, region)

    y = pad + 14
    for row in rows:
        cv2.putText(frame, row, (pad, y), FONT, scale, TEXT_COLOR, 1, cv2.LINE_AA)
        y += line_h
