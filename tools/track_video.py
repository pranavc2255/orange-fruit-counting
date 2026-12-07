"""Stream a local video and record visible-fruit detections and track diagnostics."""

import argparse
import csv
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


FRAME_FIELDS = (
    "frame_index", "timestamp_seconds", "timestamp_source",
    "visible_fruit", "tracked_fruit", "track_ids",
)
HISTORY_FIELDS = (
    "frame_index", "timestamp_seconds", "track_id", "confidence",
    "x1", "y1", "x2", "y2",
)
TRACK_FIELDS = (
    "track_id", "first_frame", "last_frame", "first_timestamp_seconds",
    "last_timestamp_seconds", "observations", "mean_confidence",
)


def source_timestamp(frame_index, position_ms, fps, previous):
    """Use the decoder's position when available, with a source-relative fallback."""
    seconds = position_ms / 1000
    if (
        math.isfinite(seconds)
        and (seconds > 0 or (seconds == 0 and frame_index == 0))
        and (previous is None or seconds > previous)
    ):
        return seconds, "decoder"
    seconds = frame_index / fps
    if previous is not None and seconds <= previous:
        seconds = previous + 1 / fps
    return seconds, "fps_estimate"


class VideoStats:
    def __init__(self):
        self.frames = 0
        self.first_timestamp = None
        self.last_timestamp = None
        self.min_visible = None
        self.max_visible = 0
        self.visible_total = 0
        self.timestamps = Counter()
        self.tracks = {}

    def record_frame(self, timestamp, timestamp_source, visible):
        if self.frames == 0:
            self.first_timestamp = timestamp
            self.min_visible = visible
        self.frames += 1
        self.last_timestamp = timestamp
        self.min_visible = min(self.min_visible, visible)
        self.max_visible = max(self.max_visible, visible)
        self.visible_total += visible
        self.timestamps[timestamp_source] += 1

    def record_track(self, track_id, frame_index, timestamp, confidence):
        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "track_id": track_id,
                "first_frame": frame_index,
                "first_timestamp_seconds": timestamp,
                "observations": 0,
                "confidence_sum": 0.0,
            }
        track = self.tracks[track_id]
        track["last_frame"] = frame_index
        track["last_timestamp_seconds"] = timestamp
        track["observations"] += 1
        track["confidence_sum"] += confidence

    def track_rows(self):
        for track_id in sorted(self.tracks):
            row = self.tracks[track_id].copy()
            row["mean_confidence"] = row.pop("confidence_sum") / row["observations"]
            yield row


def csv_writer(stack, path, fields):
    handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return writer


def fruit_boxes(boxes, tracked=False):
    if boxes is None or len(boxes) == 0 or (tracked and not boxes.is_track):
        return []
    # Ultralytics Boxes stores xyxy, optional track ID, confidence, and class.
    return [row for row in boxes.data.cpu().tolist() if row[-1] == 0]


def annotate(cv2, frame, detections, tracks, frame_index, timestamp):
    frame = frame.copy()
    height, width = frame.shape[:2]
    scale = max(0.5, width / 1600)
    thickness = max(1, round(scale * 2))
    for x1, y1, x2, y2, _, _ in detections:
        cv2.rectangle(frame, (round(x1), round(y1)), (round(x2), round(y2)),
                      (0, 220, 0), thickness)
    for x1, y1, _, _, track_id, _, _ in tracks:
        cv2.putText(frame, f"ID {int(track_id)}", (round(x1), max(14, round(y1))),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 220, 255), thickness, cv2.LINE_AA)
    label = f"Frame {frame_index} | {timestamp:.3f} s | Visible fruit {len(detections)}"
    origin = (12, round(30 * scale))
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    if width % 2 or height % 2:
        # OpenCV's MP4 encoder can truncate odd dimensions.
        frame = cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2,
                                   cv2.BORDER_CONSTANT)
    return frame


def track_video(args, cv2, model_factory, ultralytics_version):
    tracker_config = f"{args.tracker}.yaml"
    video_path = args.output / "annotated.mp4"
    stats = VideoStats()
    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(args.source))
        stack.callback(capture.release)
        if not capture.isOpened():
            raise ValueError(f"Cannot open source video {args.source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Source has invalid FPS {fps}")
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        for _ in range(args.start_frame):
            if not capture.grab():
                raise ValueError(f"No source frame at index {args.start_frame}")
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"No source frame at index {args.start_frame}")

        model = model_factory(str(args.model))
        detections = None

        def capture_detections(predictor):
            nonlocal detections
            detections = fruit_boxes(predictor.results[0].boxes)

        # Register before YOLO.track installs its callback, which can drop unmatched boxes.
        model.add_callback("on_predict_postprocess_end", capture_detections)

        args.output.mkdir(parents=True, exist_ok=False)
        height, width = frame.shape[:2]
        size = (width + width % 2, height + height % 2)
        if args.overlay_width and args.overlay_width < size[0]:
            size = (args.overlay_width, max(2, 2 * round(height * args.overlay_width / width / 2)))
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        stack.callback(writer.release)
        if not writer.isOpened():
            raise ValueError(f"Cannot open MP4 writer for {video_path}")
        frames = csv_writer(stack, args.output / "frames.csv", FRAME_FIELDS)
        history = csv_writer(stack, args.output / "track_history.csv", HISTORY_FIELDS)
        detection_fields = ("frame_index", "timestamp_seconds", "x1", "y1", "x2", "y2", "confidence")
        raw_boxes = csv_writer(stack, args.output / "detections.csv", detection_fields)

        stop_reason = "source_read_ended"
        while ok:
            frame_index = args.start_frame + stats.frames
            timestamp, timestamp_source = source_timestamp(
                frame_index, capture.get(cv2.CAP_PROP_POS_MSEC), fps, stats.last_timestamp,
            )
            detections = None
            (result,) = model.track(
                source=frame, persist=True, tracker=tracker_config, classes=[0],
                conf=args.conf, device=args.device, imgsz=args.imgsz, verbose=False, save=False,
            )
            if detections is None:
                raise RuntimeError("Ultralytics did not provide pre-tracking detections")
            for x1, y1, x2, y2, confidence, _ in detections:
                raw_boxes.writerow(dict(zip(detection_fields, (frame_index, timestamp, x1, y1, x2, y2, confidence))))
            if stats.frames == 0:
                tracker_settings = vars(model.predictor.trackers[0].args).copy()
                if "device" in tracker_settings:
                    tracker_settings["device"] = str(tracker_settings["device"])
            tracks = fruit_boxes(result.boxes, tracked=True)
            track_ids = []
            for x1, y1, x2, y2, track_id, confidence, _ in tracks:
                track_id = int(track_id)
                track_ids.append(track_id)
                stats.record_track(track_id, frame_index, timestamp, confidence)
                history.writerow(dict(zip(HISTORY_FIELDS, (
                    frame_index, timestamp, track_id, confidence, x1, y1, x2, y2,
                ))))
            stats.record_frame(timestamp, timestamp_source, len(detections))
            frames.writerow(dict(zip(FRAME_FIELDS, (
                frame_index, timestamp, timestamp_source, len(detections),
                len(track_ids), " ".join(map(str, sorted(track_ids))),
            ))))
            overlay = annotate(cv2, frame, detections, tracks, frame_index, timestamp)
            if overlay.shape[1::-1] != size:
                overlay = cv2.resize(overlay, size, interpolation=cv2.INTER_AREA)
            writer.write(overlay)
            if stats.frames == args.frames:
                stop_reason = "frame_limit"
                break
            ok, frame = capture.read()

        csv_writer(stack, args.output / "tracks.csv", TRACK_FIELDS).writerows(stats.track_rows())

    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError(f"MP4 writer produced no output at {video_path}")
    summary = {
        "model": str(args.model),
        "source": str(args.source),
        "ultralytics_version": ultralytics_version,
        "opencv_version": cv2.__version__,
        "tracker": args.tracker,
        "tracker_config": tracker_config,
        "tracker_settings": tracker_settings,
        "confidence_threshold": args.conf,
        "device": args.device,
        "imgsz": args.imgsz,
        "fruit_class_id": 0,
        "source_fps": fps,
        "source_size": [width, height],
        "overlay_size": list(size),
        "source_reported_frame_count": (
            int(frame_count) if math.isfinite(frame_count) and frame_count > 0 else None
        ),
        "requested_frames": args.frames,
        "frames_processed": stats.frames,
        "first_frame": args.start_frame,
        "last_frame": args.start_frame + stats.frames - 1,
        "first_timestamp_seconds": stats.first_timestamp,
        "last_timestamp_seconds": stats.last_timestamp,
        "timestamp_sources": dict(stats.timestamps),
        "stop_reason": stop_reason,
        "visible_fruit_per_frame": {
            "min": stats.min_visible,
            "max": stats.max_visible,
            "mean": stats.visible_total / stats.frames,
        },
        "diagnostic_track_id_count": len(stats.tracks),
        "interpretation": (
            "Visible fruit counts describe individual frames. Track IDs are association "
            "diagnostics and may change after occlusion or re-entry, including on a full "
            "circle around a tree. These outputs cannot establish unique fruit or tree yield."
        ),
    }
    expected_end = args.start_frame + stats.frames
    if stop_reason == "source_read_ended" and summary["source_reported_frame_count"] and expected_end < frame_count:
        raise RuntimeError(f"Decoder stopped at frame {expected_end} before reported end {frame_count}")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local YOLO weights")
    parser.add_argument("--source", type=Path, required=True, help="Local source video")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--tracker", choices=("bytetrack", "botsort"), required=True)
    parser.add_argument("--conf", type=float, required=True, help="Detection confidence threshold (0, 1]")
    parser.add_argument("--device", required=True, help="Ultralytics device, e.g. cpu or 0")
    parser.add_argument("--start-frame", type=int, default=0, help="Zero-based source frame (default 0)")
    parser.add_argument("--frames", type=int, help="Maximum frames to process (default through EOF)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference size (default 640)")
    parser.add_argument("--overlay-width", type=int, help="Optional even display width for the annotated MP4")
    args = parser.parse_args(argv)
    if not 0 < args.conf <= 1:
        parser.error("--conf must be greater than 0 and at most 1")
    if args.start_frame < 0:
        parser.error("--start-frame must be nonnegative")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.imgsz < 1:
        parser.error("--imgsz must be positive")
    if args.overlay_width is not None and (args.overlay_width < 2 or args.overlay_width % 2):
        parser.error("--overlay-width must be a positive even width")
    for name in ("model", "source"):
        path = getattr(args, name).expanduser().resolve()
        if not path.is_file():
            parser.error(f"--{name} must be an existing local file ({path})")
        setattr(args, name, path)
    args.output = args.output.expanduser().absolute()
    if os.path.lexists(args.output):
        parser.error(f"--output must be a fresh directory ({args.output})")
    return args


def main(argv=None):
    args = parse_args(argv)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    try:
        import cv2
        from ultralytics import __version__
        from count_fruit import model_for

        summary = track_video(args, cv2, model_for, __version__)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Tracking failed: {exc}") from exc
    print(f"Processed {summary['frames_processed']} frames. Results in {args.output}")


if __name__ == "__main__":
    main()
