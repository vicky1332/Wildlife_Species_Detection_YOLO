"""Wildlife detection inference with the trained YOLO11 (kyolo / Keras 3) model.

The detector is rebuilt from ``models/model_config.json`` with the kyolo
factory, then the trained weights are loaded **strictly** (any architecture or
class-count mismatch raises). Preprocessing is the exact letterbox used for
training (:mod:`src.dataset_preparation`).

No predictions are ever produced without real trained weights: if an artifact
is missing, :class:`ArtifactError` is raised with instructions.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import colorsys
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

try:  # works both as ``src.detection`` and as a top-level module in Colab
    from .dataset_preparation import boxes_from_letterbox, letterbox, load_image_rgb
except ImportError:  # pragma: no cover
    from dataset_preparation import boxes_from_letterbox, letterbox, load_image_rgb

REQUIRED_FILES = (
    "best.weights.h5",
    "class_names.json",
    "model_config.json",
    "preprocessing_config.json",
    "inference_config.json",
)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class ArtifactError(RuntimeError):
    """Raised when trained model artifacts are missing or inconsistent."""


@dataclass
class Detection:
    class_id: int
    species: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    is_animal: bool

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
def missing_artifacts(models_dir: Union[str, Path] = DEFAULT_MODELS_DIR) -> List[str]:
    """Names of required artifact files that are not present in ``models_dir``."""
    models_dir = Path(models_dir)
    return [f for f in REQUIRED_FILES if not (models_dir / f).is_file()]


def load_artifacts(models_dir: Union[str, Path] = DEFAULT_MODELS_DIR) -> Dict[str, dict]:
    """Read and cross-check every JSON artifact. Raises :class:`ArtifactError`."""
    models_dir = Path(models_dir)
    missing = missing_artifacts(models_dir)
    if missing:
        raise ArtifactError(
            f"Missing model artifacts in '{models_dir}': {', '.join(missing)}. "
            "Train the model with the Colab notebook, download "
            "wildlife_model_artifacts.zip and extract it into the project root."
        )

    def read(name):
        with open(models_dir / name, "r", encoding="utf-8") as f:
            return json.load(f)

    arts = {
        "classes": read("class_names.json"),
        "model": read("model_config.json"),
        "preprocessing": read("preprocessing_config.json"),
        "inference": read("inference_config.json"),
    }
    names = arts["classes"].get("class_names")
    nc = arts["model"].get("nc")
    if not names or nc != len(names):
        raise ArtifactError(
            f"Inconsistent artifacts: model_config nc={nc} but class_names.json "
            f"lists {0 if not names else len(names)} classes."
        )
    metrics_path = models_dir.parent / "reports" / "evaluation_metrics.json"
    if metrics_path.is_file():
        with open(metrics_path, "r", encoding="utf-8") as f:
            arts["metrics"] = json.load(f)
    return arts


def class_colors(n: int) -> List[tuple]:
    """Deterministic, well-separated RGB colours for ``n`` classes."""
    colors = []
    for i in range(n):
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class WildlifeDetector:
    """Load the trained kyolo YOLO11 model and run detection on RGB images."""

    def __init__(self, models_dir: Union[str, Path] = DEFAULT_MODELS_DIR):
        import keras
        import kyolo.models as kmodels
        from kyolo.postprocessing import YOLOPostprocessor

        self.models_dir = Path(models_dir)
        self.artifacts = load_artifacts(self.models_dir)
        mcfg = self.artifacts["model"]
        pcfg = self.artifacts["preprocessing"]
        icfg = self.artifacts["inference"]

        self.class_names: List[str] = list(self.artifacts["classes"]["class_names"])
        non_animal = set(self.artifacts["classes"].get("non_animal_classes", []))
        self.is_animal = [name not in non_animal for name in self.class_names]
        self.colors = class_colors(len(self.class_names))

        self.image_size = int(pcfg["image_size"])
        self.pad_color = tuple(int(v) for v in pcfg.get("pad_color", (114, 114, 114)))
        self.default_conf = float(icfg["conf_threshold"])
        self.min_conf = float(icfg.get("min_conf_threshold", 0.05))
        self.iou_threshold = float(icfg["iou_threshold"])
        self.max_detections = int(icfg.get("max_detections", 100))

        factory_name = mcfg["kyolo_factory"]
        factory = getattr(kmodels, factory_name, None)
        if factory is None:
            raise ArtifactError(f"kyolo has no model factory named '{factory_name}'.")
        self.model = factory(
            nc=int(mcfg["nc"]),
            input_shape=tuple(mcfg["input_shape"]),
            data_format=mcfg.get("data_format", "channels_last"),
        )
        weights = self.models_dir / mcfg.get("weights_file", "best.weights.h5")
        try:
            # Strict load: fails loudly on any shape / class-count mismatch.
            self.model.load_weights(str(weights))
        except Exception as exc:  # noqa: BLE001
            raise ArtifactError(f"Could not load trained weights '{weights}': {exc}") from exc

        self.postprocessor = YOLOPostprocessor(
            nc=self.model.nc,
            reg_max=self.model.reg_max,
            strides=self.model.strides,
            conf_threshold=self.min_conf,
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
        )
        self._infer = self._build_infer_fn(keras)
        # Warm-up: trace the graph once so the first user request is fast.
        self._infer(np.zeros((1, self.image_size, self.image_size, 3), np.float32))

    def _build_infer_fn(self, keras):
        def infer(images):
            feats = self.model(images, training=False)
            return self.postprocessor(feats)

        if keras.backend.backend() == "tensorflow":
            import tensorflow as tf

            spec = tf.TensorSpec((1, self.image_size, self.image_size, 3), tf.float32)
            fn = tf.function(infer, input_signature=[spec])
            return lambda x: fn(tf.convert_to_tensor(x, tf.float32)).numpy()
        return lambda x: keras.ops.convert_to_numpy(infer(x))

    # ------------------------------------------------------------------ #
    def raw_detections(self, image_rgb: np.ndarray) -> np.ndarray:
        """All detections above ``min_conf`` in ORIGINAL pixel coordinates.

        Returns an ``(N, 6)`` array ``[x1, y1, x2, y2, score, class_id]``.
        Threshold filtering can then be done cheaply with :meth:`filter`.
        """
        canvas, meta = letterbox(image_rgb, self.image_size, self.pad_color)
        batch = canvas[None].astype(np.float32) / 255.0
        det = self._infer(batch)[0]
        det = det[det[:, 4] > 0]
        if len(det):
            det[:, :4] = boxes_from_letterbox(det[:, :4], meta)
            wh = det[:, 2:4] - det[:, 0:2]
            det = det[(wh[:, 0] > 1) & (wh[:, 1] > 1)]
        return det.astype(np.float32)

    def filter(self, raw: np.ndarray, conf_threshold: float) -> List[Detection]:
        """Convert raw rows above ``conf_threshold`` into :class:`Detection` objects."""
        out = []
        for x1, y1, x2, y2, score, cls in raw:
            if score < conf_threshold:
                continue
            c = int(cls)
            out.append(
                Detection(
                    class_id=c,
                    species=self.class_names[c],
                    confidence=float(score),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    is_animal=bool(self.is_animal[c]),
                )
            )
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

    def predict(
        self, image: Union[np.ndarray, bytes, str, Path], conf_threshold: Optional[float] = None
    ) -> dict:
        """Detect wildlife in one image.

        Returns ``{"detections": [Detection], "raw": ndarray, "inference_ms": float,
        "width": int, "height": int}``.
        """
        image_rgb = image if isinstance(image, np.ndarray) else load_image_rgb(image)
        t0 = time.perf_counter()
        raw = self.raw_detections(image_rgb)
        ms = (time.perf_counter() - t0) * 1000.0
        conf = self.default_conf if conf_threshold is None else conf_threshold
        return {
            "detections": self.filter(raw, conf),
            "raw": raw,
            "inference_ms": ms,
            "width": int(image_rgb.shape[1]),
            "height": int(image_rgb.shape[0]),
        }

    # ------------------------------------------------------------------ #
    def draw(self, image_rgb: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
        """Draw boxes and ``species confidence`` labels on a copy of the image."""
        return draw_detections(image_rgb, detections, self.colors)


def draw_detections(
    image_rgb: np.ndarray, detections: Sequence[Detection], colors: Sequence[tuple]
) -> np.ndarray:
    """Render detections with scale-aware line width and filled label tags."""
    img = image_rgb.copy()
    h, w = img.shape[:2]
    scale = max(h, w) / 1000.0
    thick = max(2, int(round(2.5 * scale)))
    font_scale = max(0.5, 0.7 * scale)
    font_thick = max(1, int(round(1.6 * scale)))
    for d in detections:
        color = tuple(int(c) for c in colors[d.class_id % len(colors)])
        p1 = (int(d.x1), int(d.y1))
        p2 = (int(d.x2), int(d.y2))
        cv2.rectangle(img, p1, p2, color, thick, cv2.LINE_AA)
        label = f"{d.species} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        y_top = p1[1] - th - base - 4
        if y_top < 0:  # no room above the box: draw the tag inside it
            y_top = p1[1]
        x_end = min(p1[0] + tw + 6, w)
        cv2.rectangle(img, (p1[0], y_top), (x_end, y_top + th + base + 4), color, -1)
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        text_color = (0, 0, 0) if lum > 150 else (255, 255, 255)
        cv2.putText(
            img,
            label,
            (p1[0] + 3, y_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thick,
            cv2.LINE_AA,
        )
    return img


def encode_image(image_rgb: np.ndarray, fmt: str = ".png") -> bytes:
    """Encode an RGB image to PNG / JPEG bytes for downloading."""
    ok, buf = cv2.imencode(fmt, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("image encoding failed")
    return buf.tobytes()
