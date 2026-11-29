"""Video wildlife detection: per-frame YOLO11 inference + tracking + annotated output.

The trained *image* detector runs on every ``stride``-th frame. A
:class:`~src.tracking.WildlifeTracker` links detections across frames so each
animal is counted **once** (unique tracks), not once per frame. Skipped frames
re-use the latest boxes so the annotated video plays at the original frame rate.

The annotated video is written as browser-playable H.264 MP4 with the ffmpeg
binary bundled in ``imageio-ffmpeg``; without it, OpenCV's ``mp4v`` writer is
used (the file can be downloaded but may not play inside the browser).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Optional, Union

import cv2
import numpy as np
import pandas as pd

try:
    from .detection import Detection, draw_detections
    from .tracking import WildlifeTracker
except ImportError:  # pragma: no cover - top-level use
    from detection import Detection, draw_detections
    from tracking import WildlifeTracker

VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "m4v", "webm"]


class VideoError(RuntimeError):
    """Raised when a video cannot be opened or decoded."""


def probe_video(path: Union[str, Path]) -> dict:
    """Basic properties of a video file (fps, frame count, size, duration)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("could not open the video (unsupported codec or corrupt file)")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and math.isfinite(fps) and 1 <= fps <= 240 else 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok, _ = cap.read()
    cap.release()
    if not ok:
        raise VideoError("the video contains no readable frames")
    return {"fps": fps, "frames": n, "width": w, "height": h, "duration_s": n / fps if n else None}


class _SceneCutDetector:
    """Flags hard cuts between consecutive frames (edited footage, camera switches).

    A cut is declared when the hue/saturation histograms of two consecutive
    thumbnails barely correlate *and* their grey levels differ strongly, so slow
    pans and lighting changes are not mistaken for cuts.
    """

    def __init__(self, min_correlation: float = 0.5, min_mean_diff: float = 25.0):
        self.min_correlation, self.min_mean_diff = min_correlation, min_mean_diff
        self._hist = self._grey = None

    def __call__(self, rgb: np.ndarray) -> bool:
        small = cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        grey = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        cut = False
        if self._hist is not None:
            corr = cv2.compareHist(self._hist, hist, cv2.HISTCMP_CORREL)
            cut = corr < self.min_correlation and float(np.abs(grey - self._grey).mean()) > self.min_mean_diff
        self._hist, self._grey = hist, grey
        return cut


class _Writer:
    """H.264 via imageio-ffmpeg when available, else OpenCV mp4v."""

    def __init__(self, path: Path, size: tuple, fps: float):
        self.path, self.size, self.playable = path, size, False
        self._gen = self._cv = None
        try:
            import imageio_ffmpeg

            self._gen = imageio_ffmpeg.write_frames(
                str(path), size, fps=fps, codec="libx264", pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p", quality=None, macro_block_size=2,
                output_params=["-crf", "23", "-preset", "veryfast", "-movflags", "+faststart"],
            )
            self._gen.send(None)
            self.playable = True
        except Exception:  # noqa: BLE001 - fall back to OpenCV
            self._gen = None
            self._cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self._cv.isOpened():
                raise VideoError("no video encoder available (install imageio-ffmpeg)")

    def write(self, rgb: np.ndarray) -> None:
        if self._gen is not None:
            self._gen.send(np.ascontiguousarray(rgb))
        else:
            self._cv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
        if self._cv is not None:
            self._cv.release()


def process_video(
    detector,
    path: Union[str, Path],
    output_path: Union[str, Path],
    conf_threshold: float,
    stride: int = 3,
    max_seconds: Optional[float] = 60.0,
    max_side: int = 1280,
    progress: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Detect, track and count wildlife in a video.

    Args:
        detector: a loaded :class:`~src.detection.WildlifeDetector`.
        path: input video file.
        output_path: where the annotated MP4 is written.
        conf_threshold: confidence for starting / drawing tracks.
        stride: run the model on every ``stride``-th frame (1 = every frame).
        max_seconds: only the first ``max_seconds`` of video are analysed (None = all).
        max_side: the annotated output is downscaled so its longest side is at most this.
        progress: optional callback ``(fraction, message)``.

    Returns:
        dict with video info, ``tracks`` (one row per unique animal track),
        ``detections`` (per processed frame), ``timeline`` and output info.
    """
    info = probe_video(path)
    fps, w, h = info["fps"], info["width"], info["height"]
    stride = max(1, int(stride))
    limit = int(round(max_seconds * fps)) if max_seconds else None
    total = min(info["frames"], limit) if info["frames"] and limit else (info["frames"] or limit or 0)

    scale = min(1.0, max_side / max(w, h)) if max(w, h) else 1.0
    ow, oh = max(2, int(round(w * scale / 2)) * 2), max(2, int(round(h * scale / 2)) * 2)
    sx, sy = ow / w, oh / h
    out_path = Path(output_path)
    writer = _Writer(out_path, (ow, oh), fps)

    est_processed = max(1, (total or 1) // stride)
    tracker = WildlifeTracker(
        high_conf=conf_threshold,
        low_conf=max(detector.min_conf, 0.5 * conf_threshold),
        max_misses=max(2, int(math.ceil(1.5 * fps / stride))),       # ~1.5 s without a match
        min_hits=int(min(3, est_processed)),
    )

    det_rows, timeline, overlay = [], [], []
    scene_cut = _SceneCutDetector()
    cut_pending, scene_cuts = False, 0
    cap = cv2.VideoCapture(str(path))
    t0 = time.perf_counter()
    infer_s, idx, processed = 0.0, 0, 0
    try:
        while True:
            if limit is not None and idx >= limit:
                break
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if scene_cut(rgb):
                # New shot: boxes from the previous shot are stale and must not be
                # linked to animals in the new one, even where they overlap.
                scene_cuts += 1
                cut_pending, overlay = True, []
            if idx % stride == 0:
                ti = time.perf_counter()
                raw = detector.raw_detections(rgb)
                infer_s += time.perf_counter() - ti
                processed += 1
                if cut_pending:
                    tracker.reset()
                    cut_pending = False
                matched = tracker.update(raw, idx)
                overlay = []
                for t in matched:
                    c = t.class_id
                    name = detector.class_names[c]
                    x1, y1, x2, y2 = (float(v) for v in t.box)
                    overlay.append(Detection(c, f"#{t.track_id} {name}", t.score,
                                             x1 * sx, y1 * sy, x2 * sx, y2 * sy, detector.is_animal[c]))
                    det_rows.append({"frame": idx, "time_s": round(idx / fps, 3), "track_id": t.track_id,
                                     "species": name, "confidence": round(t.score, 4),
                                     "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                     "is_animal": detector.is_animal[c]})
                timeline.append({"frame": idx, "time_s": round(idx / fps, 3),
                                 "animals_visible": sum(d.is_animal for d in overlay),
                                 "detections": int((raw[:, 4] >= conf_threshold).sum()) if len(raw) else 0})
                if progress and total:
                    progress(min(1.0, idx / total), f"Frame {idx + 1}/{total} · {len(tracker.all_tracks())} track(s)")
            frame_out = cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
            writer.write(draw_detections(frame_out, overlay, detector.colors) if overlay else frame_out)
            idx += 1
    finally:
        cap.release()
        writer.close()

    if processed == 0:
        raise VideoError("no frames could be decoded from this video")

    rows = []
    for t in sorted(tracker.confirmed_tracks(), key=lambda t: t.track_id):
        c = t.class_id
        rows.append({
            "track_id": t.track_id,
            "species": detector.class_names[c],
            "is_animal": detector.is_animal[c],
            "first_seen_s": round(t.first_frame / fps, 2),
            "last_seen_s": round(t.last_frame / fps, 2),
            "duration_s": round((t.last_frame - t.first_frame) / fps, 2),
            "frames_detected": t.hits,
            "max_confidence": round(t.max_score, 3),
            "mean_confidence": round(t.mean_score, 3),
        })
    tracks = pd.DataFrame(rows, columns=["track_id", "species", "is_animal", "first_seen_s", "last_seen_s",
                                         "duration_s", "frames_detected", "max_confidence", "mean_confidence"])
    return {
        "fps": fps, "width": w, "height": h,
        "frames_read": idx, "frames_processed": processed, "stride": stride,
        "analysed_s": round(idx / fps, 2), "video_duration_s": info["duration_s"],
        "truncated": bool(limit is not None and info["frames"] and info["frames"] > limit),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "inference_ms_per_frame": round(1000 * infer_s / processed, 1),
        "tracks": tracks,
        "detections": pd.DataFrame(det_rows),
        "timeline": pd.DataFrame(timeline),
        "output_path": str(out_path), "output_playable": writer.playable,
        "output_size": (ow, oh),
        "min_hits": tracker.min_hits,
        "scene_cuts": scene_cuts,
    }
