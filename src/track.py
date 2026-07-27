"""Command-line entry point for people counting.

Uses pretrained COCO weights, so there is no training step. Example:

    python src/track.py --source data/crowd_street.mp4 --heatmap output/heatmap.jpg
"""

from __future__ import annotations

import argparse
import sys

from pipeline import DEFAULT_LINE, ConfigError, Progress, TrackingConfig, track_video


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detect, track and count people in a video using pretrained YOLO + ByteTrack.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--source", default="data/crowd_street.mp4",
                   help="Video file, stream URL, or a webcam index like 0.")
    p.add_argument("--output", default="output/counted.mp4",
                   help="Where to write the annotated video. Use 'none' to skip writing.")
    p.add_argument("--model", default="yolo11n.pt",
                   help="Pretrained weights. Bigger = more accurate, slower (n/s/m/l/x).")
    p.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"],
                   help="Ultralytics tracker config.")
    p.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold.")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold.")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    p.add_argument("--device", default="",
                   help="'cpu', '0' for the first GPU, or empty to use a GPU when one is present.")
    p.add_argument("--line", default=DEFAULT_LINE,
                   help="Counting line x1,y1,x2,y2. Values <=1 are fractions of frame size.")
    p.add_argument("--no-line", action="store_true", help="Disable line counting.")
    p.add_argument("--flip", action="store_true",
                   help="Swap which side of the line counts as 'in'.")
    p.add_argument("--zone", action="append", default=[], metavar="SPEC",
                   help="Polygon zone as 'name:x1,y1 x2,y2 x3,y3 ...'. Repeatable.")
    p.add_argument("--heatmap", default="", help="Write a footfall heatmap image here.")
    p.add_argument("--timeline", default="", help="Write per-frame occupancy to this CSV.")
    p.add_argument("--csv", default="", help="Write per-frame detections to this CSV.")
    p.add_argument("--no-trails", action="store_true", help="Do not draw motion trails.")
    p.add_argument("--trail-length", type=int, default=40, help="Trail length in frames.")
    p.add_argument("--vid-stride", type=int, default=1, help="Process every Nth frame.")
    p.add_argument("--max-frames", type=int, default=0, help="Stop early. 0 means no limit.")
    p.add_argument("--codec", default="mp4v", help="FourCC for the writer, e.g. mp4v or avc1.")
    p.add_argument("--show", action="store_true", help="Preview in a window (needs a display).")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> TrackingConfig:
    return TrackingConfig(
        source=args.source,
        output=None if args.output.lower() == "none" else args.output,
        model=args.model,
        tracker=args.tracker,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        line=args.line,
        count_line=not args.no_line,
        flip=args.flip,
        zones=args.zone,
        heatmap_path=args.heatmap or None,
        timeline_path=args.timeline or None,
        csv_path=args.csv or None,
        trails=not args.no_trails,
        trail_length=args.trail_length,
        vid_stride=args.vid_stride,
        max_frames=args.max_frames,
        codec=args.codec,
        show=args.show,
    )


def report(progress: Progress) -> None:
    position = (f"{progress.frame}/{progress.total_frames}" if progress.total_frames > 0
                else str(progress.frame))
    print(f"\r  {position} frames  |  {progress.fps:.1f} fps  |  present {progress.present}"
          f"  |  in {progress.inside} out {progress.outside}", end="", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config(args)

    print(f"Source     : {config.source}")
    print(f"Model      : {config.model}  tracker: {config.tracker}")

    try:
        stats = track_video(config, on_progress=report)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None

    print(f"\n\nDone in {stats.elapsed:.1f}s ({stats.frames} frames, {stats.fps:.1f} fps)")
    print(f"Device         : {stats.device}")
    print(f"Unique people  : {stats.unique_people}")
    print(f"Peak at once   : {stats.peak_concurrent}")
    if stats.counted:
        print(f"Line crossings : in {stats.inside}, out {stats.outside}, "
              f"net {stats.net:+d}")
    for zone in stats.zones:
        print(f"Zone {zone.name!r}: {zone.visitors} visitors, peak {zone.peak_occupancy}, "
              f"dwell mean {zone.mean_dwell}s / median {zone.median_dwell}s / "
              f"max {zone.max_dwell}s")
    if config.output:
        print(f"Saved video    : {config.output}")
    if config.heatmap_path:
        print(f"Saved heatmap  : {config.heatmap_path}")
    if config.timeline_path:
        print(f"Saved timeline : {config.timeline_path}")
    if config.csv_path:
        print(f"Saved CSV      : {config.csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
