"""Core people-counting pipeline, shared by the CLI (`track.py`) and the web app (`webapp.py`)."""

from __future__ import annotations

import csv
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2

from counting import LineCounter, Zone
from drawing import color_for_id, draw_box, draw_counting_line, draw_hud, draw_trail, draw_zone
from heatmap import Heatmap, add_legend

PERSON_CLASS = 0
# Sits low in the frame on purpose: near the horizon people are only a few pixels tall
# and crossings there are unreliable.
DEFAULT_LINE = "0.05,0.65,0.95,0.65"


class ConfigError(ValueError):
    """A user-supplied setting that cannot be used."""


@dataclass
class TrackingConfig:
    source: str = "data/crowd_street.mp4"
    output: str | None = "output/counted.mp4"
    model: str = "yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.3
    iou: float = 0.5
    imgsz: int = 640
    device: str = ""
    line: str = DEFAULT_LINE
    count_line: bool = True
    flip: bool = False
    # Each entry is "name:x1,y1 x2,y2 x3,y3 ..." - values <=1 are fractions of the frame.
    zones: list[str] = field(default_factory=list)
    heatmap_path: str | None = None
    timeline_path: str | None = None
    csv_path: str | None = None
    trails: bool = True
    trail_length: int = 40
    vid_stride: int = 1
    max_frames: int = 0
    codec: str = "mp4v"
    show: bool = False


@dataclass
class Progress:
    frame: int
    total_frames: int
    processed: int
    fps: float
    unique_people: int
    present: int
    inside: int
    outside: int

    @property
    def fraction(self) -> float | None:
        if self.total_frames <= 0:
            return None
        return min(self.frame / self.total_frames, 1.0)


@dataclass
class ZoneReport:
    name: str
    peak_occupancy: int
    visitors: int
    mean_dwell: float
    median_dwell: float
    max_dwell: float


@dataclass
class TrackingStats:
    frames: int = 0
    elapsed: float = 0.0
    fps: float = 0.0
    device: str = "cpu"
    unique_people: int = 0
    peak_concurrent: int = 0
    inside: int = 0
    outside: int = 0
    net: int = 0
    counted: bool = True
    zones: list[ZoneReport] = field(default_factory=list)


def resolve_source(source: str) -> str | int:
    return int(source) if str(source).isdigit() else source


def resolve_line(spec: str, width: int, height: int) -> tuple[tuple[float, float], tuple[float, float]]:
    try:
        x1, y1, x2, y2 = (float(v) for v in spec.split(","))
    except ValueError:
        raise ConfigError(f"Expected a line as 'x1,y1,x2,y2', got: {spec!r}") from None
    if max(x1, y1, x2, y2) <= 1.0:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    if (x1, y1) == (x2, y2):
        raise ConfigError("The counting line has zero length.")
    return (x1, y1), (x2, y2)


def resolve_zone(spec: str, width: int, height: int, index: int) -> tuple[str, list[tuple[float, float]]]:
    """Parse 'name:x1,y1 x2,y2 ...'. The name is optional."""
    name, _, points_part = spec.rpartition(":")
    name = name.strip() or f"zone {index + 1}"

    points: list[tuple[float, float]] = []
    for chunk in points_part.split():
        try:
            x, y = (float(v) for v in chunk.split(","))
        except ValueError:
            raise ConfigError(f"Bad zone point {chunk!r} in {spec!r}; expected 'x,y'") from None
        points.append((x, y))

    if len(points) < 3:
        raise ConfigError(f"Zone {name!r} needs at least 3 points, got {len(points)}")
    if all(max(p) <= 1.0 for p in points):
        points = [(x * width, y * height) for x, y in points]
    return name, points


def resolve_device(requested: str) -> tuple[str | None, str]:
    """Return (device to hand to ultralytics, human-readable label)."""
    import torch

    if requested:
        label = requested
        if requested not in {"cpu", "mps"} and torch.cuda.is_available():
            try:
                label = f"cuda:{requested} ({torch.cuda.get_device_name(int(requested))})"
            except (ValueError, RuntimeError):
                pass
        return requested, label

    if torch.cuda.is_available():
        return "0", f"cuda:0 ({torch.cuda.get_device_name(0)})"
    return "cpu", "cpu"


def track_video(config: TrackingConfig,
                on_progress: Callable[[Progress], None] | None = None,
                should_stop: Callable[[], bool] | None = None,
                on_frame: Callable[[cv2.Mat], None] | None = None) -> TrackingStats:
    """Detect and track people, writing an annotated video plus optional heatmap and CSVs."""
    from ultralytics import YOLO

    capture = cv2.VideoCapture(resolve_source(config.source))
    if not capture.isOpened():
        raise ConfigError(f"Could not open source: {config.source}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, config.vid_stride)

    if width <= 0 or height <= 0:
        capture.release()
        raise ConfigError(f"Source has no readable video stream: {config.source}")

    # Progress is reported against the frames we will actually read, so a capped run
    # still fills the bar all the way.
    if config.max_frames:
        capped = config.max_frames * stride
        total_frames = min(total_frames, capped) if total_frames > 0 else capped

    seconds_per_processed_frame = stride / src_fps
    device, device_label = resolve_device(config.device)
    model = YOLO(config.model)

    writer = None
    if config.output:
        out_path = Path(config.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*config.codec),
                                 src_fps / stride, (width, height))
        if not writer.isOpened():
            capture.release()
            raise ConfigError(f"Could not open a video writer for {out_path} "
                              f"with codec {config.codec!r}")

    counter = None
    if config.count_line:
        start, end = resolve_line(config.line, width, height)
        counter = LineCounter(start, end, flip=config.flip)

    zones = []
    for index, spec in enumerate(config.zones):
        name, polygon = resolve_zone(spec, width, height, index)
        zones.append(Zone(name, polygon, seconds_per_processed_frame))

    heat = Heatmap(width, height) if config.heatmap_path else None
    background = None

    csv_file = csv_writer = None
    if config.csv_path:
        Path(config.csv_path).parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(config.csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "track_id", "confidence", "x1", "y1", "x2", "y2",
                             "foot_x", "foot_y"])

    timeline_file = timeline_writer = None
    if config.timeline_path:
        Path(config.timeline_path).parent.mkdir(parents=True, exist_ok=True)
        timeline_file = open(config.timeline_path, "w", newline="", encoding="utf-8")
        timeline_writer = csv.writer(timeline_file)
        timeline_writer.writerow(["frame", "seconds", "present", "in", "out"]
                                 + [f"zone_{z.name}" for z in zones])

    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(2, config.trail_length)))
    seen_ids: set[int] = set()
    peak_concurrent = 0
    flash_until = -1
    frame_index = 0
    processed = 0
    started = time.perf_counter()

    def snapshot(present: int) -> Progress:
        elapsed = time.perf_counter() - started
        return Progress(frame=frame_index, total_frames=total_frames, processed=processed,
                        fps=processed / elapsed if elapsed else 0.0,
                        unique_people=len(seen_ids), present=present,
                        inside=counter.inside if counter else 0,
                        outside=counter.outside if counter else 0)

    try:
        while True:
            if should_stop and should_stop():
                break
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if (frame_index - 1) % stride:
                continue
            if config.max_frames and processed >= config.max_frames:
                break

            if background is None:
                background = frame.copy()

            result = model.track(frame, persist=True, tracker=config.tracker,
                                 classes=[PERSON_CLASS], conf=config.conf, iou=config.iou,
                                 imgsz=config.imgsz, device=device, verbose=False)[0]

            boxes = result.boxes
            feet: dict[int, tuple[float, float]] = {}
            detections = []

            if boxes is not None and boxes.id is not None:
                for xyxy, track_id, conf in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.id.int().cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                ):
                    # Feet, not the box centre: zones and the heatmap are about ground position.
                    foot = (float((xyxy[0] + xyxy[2]) / 2), float(xyxy[3]))
                    feet[track_id] = foot
                    detections.append((xyxy, track_id, conf, foot))
                    seen_ids.add(track_id)

                    if heat:
                        heat.add(foot)
                    if csv_writer:
                        csv_writer.writerow([frame_index, track_id, f"{conf:.4f}",
                                             *(f"{v:.1f}" for v in xyxy),
                                             f"{foot[0]:.1f}", f"{foot[1]:.1f}"])

            peak_concurrent = max(peak_concurrent, len(feet))

            for zone in zones:
                zone.update(feet, processed)
                draw_zone(frame, zone)

            for xyxy, track_id, conf, foot in detections:
                color = color_for_id(track_id)
                in_zone = any(track_id in zone.current for zone in zones)

                if config.trails:
                    trails[track_id].append((int(foot[0]), int(foot[1])))
                    draw_trail(frame, trails[track_id], color)

                draw_box(frame, xyxy, f"#{track_id} {conf:.2f}", color, in_zone=in_zone)

                if counter and counter.update(track_id, foot) is not None:
                    flash_until = processed + 3

            active_ids = set(feet)
            for stale_id in set(trails) - active_ids:
                del trails[stale_id]
            if counter:
                counter.forget(active_ids)

            processed += 1
            current = snapshot(len(feet))

            rows = [f"frame {frame_index}" + (f"/{total_frames}" if total_frames > 0 else ""),
                    f"present {len(feet)}  |  unique {len(seen_ids)}  |  peak {peak_concurrent}"]
            if counter:
                draw_counting_line(frame, counter, flash=processed <= flash_until)
                rows.append(f"in {counter.inside}   out {counter.outside}   "
                            f"net {counter.net:+d}")
            for zone in zones:
                rows.append(f"{zone.name}: {zone.stats.occupancy} now, "
                            f"{zone.stats.visitors} total, peak {zone.stats.peak_occupancy}")
            rows.append(f"{current.fps:.1f} fps  |  {device_label}")
            draw_hud(frame, rows)

            if timeline_writer:
                timeline_writer.writerow(
                    [frame_index, f"{frame_index / src_fps:.2f}", len(feet),
                     counter.inside if counter else 0, counter.outside if counter else 0]
                    + [z.stats.occupancy for z in zones])

            if writer:
                writer.write(frame)
            if on_frame:
                on_frame(frame)
            if config.show:
                cv2.imshow("people-counting", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

            if on_progress and (processed % 3 == 0 or processed == 1):
                on_progress(current)
    finally:
        capture.release()
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        if timeline_file:
            timeline_file.close()
        if config.show:
            cv2.destroyAllWindows()

    for zone in zones:
        zone.close(processed)

    if heat and background is not None and config.heatmap_path:
        Path(config.heatmap_path).parent.mkdir(parents=True, exist_ok=True)
        rendered = add_legend(heat.render(background), "Footfall density")
        cv2.imwrite(config.heatmap_path, rendered)

    elapsed = time.perf_counter() - started
    if on_progress:
        on_progress(snapshot(0))

    return TrackingStats(
        frames=processed,
        elapsed=elapsed,
        fps=processed / elapsed if elapsed else 0.0,
        device=device_label,
        unique_people=len(seen_ids),
        peak_concurrent=peak_concurrent,
        inside=counter.inside if counter else 0,
        outside=counter.outside if counter else 0,
        net=counter.net if counter else 0,
        counted=counter is not None,
        zones=[ZoneReport(name=z.stats.name, peak_occupancy=z.stats.peak_occupancy,
                          visitors=z.stats.visitors, mean_dwell=round(z.stats.mean_dwell, 1),
                          median_dwell=round(z.stats.median_dwell, 1),
                          max_dwell=round(z.stats.max_dwell, 1))
               for z in zones],
    )
