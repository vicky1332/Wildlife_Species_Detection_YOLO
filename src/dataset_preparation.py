"""Dataset preparation utilities for the wildlife detector.

Shared by the Colab training notebook and the local Streamlit application, so
training and inference use exactly the same preprocessing:

* image loading (RGB, uint8) and the YOLO letterbox (resize + grey padding)
* forward / inverse bounding-box transforms for the letterbox
* loaders that turn **Open Images V7** box CSV rows and **COCO Camera Traps**
  (LILA BC) box files into one common record format
* class-balanced image selection across sources
* near-duplicate / same-camera grouping for leakage-free splits
* fixed-size target padding (boxes, labels, mask) for kyolo training

Record format (one per image)::

    {"source", "image_id", "url", "file_name", "width", "height",
     "boxes" (N,4 xyxy pixels) or "boxes_norm" (N,4 xyxy in [0,1]),
     "labels" (N,), "group_key", "attribution"}

Only NumPy and OpenCV are required (scikit-learn for the split helper).
"""

from __future__ import annotations

import hashlib
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import quote

import cv2
import numpy as np

IMAGE_SIZE = 640
PAD_COLOR = (114, 114, 114)
MIN_BOX_SIZE = 2.0  # pixels in the ORIGINAL image; smaller boxes are dropped

__all__ = [
    "IMAGE_SIZE",
    "PAD_COLOR",
    "load_image_rgb",
    "letterbox",
    "coco_bbox_to_xyxy",
    "clip_boxes",
    "boxes_to_letterbox",
    "boxes_from_letterbox",
    "load_coco",
    "open_images_records",
    "camera_trap_records",
    "select_balanced",
    "finalize_boxes",
    "dhash",
    "file_md5",
    "group_near_duplicates",
    "primary_labels",
    "stratified_group_split",
    "pad_targets",
]


# --------------------------------------------------------------------------- #
# Image loading and letterboxing
# --------------------------------------------------------------------------- #
def load_image_rgb(source: Union[str, Path, bytes, bytearray]) -> np.ndarray:
    """Decode an image file path or raw bytes into an RGB ``uint8`` array.

    Grayscale and RGBA images are converted to 3-channel RGB. Raises
    ``ValueError`` if the data cannot be decoded (corrupt / not an image).
    """
    if isinstance(source, (bytes, bytearray)):
        buf = np.frombuffer(source, dtype=np.uint8)
    else:
        # np.fromfile + imdecode also works for non-ASCII Windows paths.
        buf = np.fromfile(str(source), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError("empty image data")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def letterbox(
    image: np.ndarray,
    new_size: int = IMAGE_SIZE,
    pad_color: Sequence[int] = PAD_COLOR,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Resize ``image`` to fit a ``new_size`` square, keeping aspect ratio.

    The remainder is padded with ``pad_color`` (YOLO grey) and the resized image
    is centred. Rounding follows the YOLO / kyolo letterbox convention.

    Returns:
        ``(canvas, meta)`` where ``canvas`` is ``(new_size, new_size, 3)`` uint8
        and ``meta`` holds ``ratio``, ``pad_x``, ``pad_y`` (integer offsets of
        the image inside the canvas), and the original / resized sizes. Use
        :func:`boxes_to_letterbox` / :func:`boxes_from_letterbox` with it.
    """
    h, w = image.shape[:2]
    r = min(new_size / h, new_size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = new_size - new_w, new_size - new_h
    left = int(round(dw / 2 - 0.1))
    top = int(round(dh / 2 - 0.1))

    if (new_w, new_h) != (w, h):
        # INTER_AREA avoids aliasing when shrinking large camera-trap frames.
        interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    else:
        resized = image
    canvas = np.full((new_size, new_size, 3), pad_color, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    meta = {
        "ratio": float(r),
        "pad_x": float(left),
        "pad_y": float(top),
        "orig_w": int(w),
        "orig_h": int(h),
        "new_w": int(new_w),
        "new_h": int(new_h),
        "size": int(new_size),
    }
    return canvas, meta


# --------------------------------------------------------------------------- #
# Bounding-box transforms
# --------------------------------------------------------------------------- #
def coco_bbox_to_xyxy(bbox: Sequence[float]) -> List[float]:
    """COCO ``[x, y, width, height]`` -> ``[x1, y1, x2, y2]``."""
    x, y, bw, bh = (float(v) for v in bbox)
    return [x, y, x + bw, y + bh]


def clip_boxes(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    """Clip ``(N, 4)`` xyxy boxes to the image rectangle."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes


def boxes_to_letterbox(boxes: np.ndarray, meta: Dict[str, float]) -> np.ndarray:
    """Map original-image xyxy boxes into letterboxed canvas pixels."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    boxes *= meta["ratio"]
    boxes[:, [0, 2]] += meta["pad_x"]
    boxes[:, [1, 3]] += meta["pad_y"]
    return clip_boxes(boxes, meta["size"], meta["size"])


def boxes_from_letterbox(boxes: np.ndarray, meta: Dict[str, float]) -> np.ndarray:
    """Map letterboxed canvas xyxy boxes back to original-image pixels."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    boxes[:, [0, 2]] -= meta["pad_x"]
    boxes[:, [1, 3]] -= meta["pad_y"]
    boxes /= meta["ratio"]
    return clip_boxes(boxes, meta["orig_w"], meta["orig_h"])


def finalize_boxes(
    record: dict, width: int, height: int, min_box_size: float = MIN_BOX_SIZE
) -> Tuple[np.ndarray, np.ndarray, Counter]:
    """Absolute, clipped, validated boxes for a record and its decoded image size.

    Handles both normalised boxes (Open Images) and pixel boxes (camera traps,
    rescaled if the metadata size differs from the decoded image).

    Returns:
        ``(boxes (N,4) float32, labels (N,) int32, report Counter)``.
    """
    report = Counter()
    if "boxes_norm" in record and record["boxes_norm"] is not None:
        boxes = np.asarray(record["boxes_norm"], np.float32).reshape(-1, 4) * [width, height, width, height]
    else:
        boxes = np.asarray(record["boxes"], np.float32).reshape(-1, 4).copy()
        mw, mh = record.get("width"), record.get("height")
        if mw and mh and (int(mw), int(mh)) != (int(width), int(height)):
            boxes[:, [0, 2]] *= width / float(mw)
            boxes[:, [1, 3]] *= height / float(mh)
            report["size_mismatch_rescaled"] += 1
    labels = np.asarray(record["labels"], np.int32).reshape(-1)
    finite = np.all(np.isfinite(boxes), axis=1)
    report["box_non_finite"] += int((~finite).sum())
    boxes, labels = boxes[finite], labels[finite]
    outside = (boxes[:, 0] < 0) | (boxes[:, 1] < 0) | (boxes[:, 2] > width) | (boxes[:, 3] > height)
    report["box_clipped_to_image"] += int(outside.sum())
    boxes = clip_boxes(boxes, width, height)
    keep = ((boxes[:, 2] - boxes[:, 0]) >= min_box_size) & ((boxes[:, 3] - boxes[:, 1]) >= min_box_size)
    report["box_too_small_dropped"] += int((~keep).sum())
    return boxes[keep], labels[keep], report


# --------------------------------------------------------------------------- #
# Source loaders
# --------------------------------------------------------------------------- #
def load_coco(path: Union[str, Path]) -> dict:
    """Load a COCO / COCO Camera Traps JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            raise ValueError(f"{path}: missing '{key}' section")
    return coco


OPEN_IMAGES_URL = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"


def open_images_records(
    boxes_df,
    mid_to_class: Dict[str, str],
    class_to_idx: Dict[str, int],
    image_meta=None,
) -> Tuple[List[dict], Counter]:
    """Build records from filtered Open Images box rows.

    Args:
        boxes_df: DataFrame with ``ImageID, split, LabelName, XMin, XMax, YMin,
            YMax, IsGroupOf, IsDepiction`` (already restricted to our MIDs).
        mid_to_class: Open Images MID -> our class name (several MIDs may map
            to one class, e.g. Bear + Brown bear -> "Bear").
        class_to_idx: our class name -> index.
        image_meta: optional DataFrame indexed by ImageID with ``Rotation``,
            ``License``, ``Author``, ``OriginalLandingURL``.

    Images are dropped when any of our boxes is a depiction (drawing / toy),
    a group-of box, or the photo needs a 90/180/270 degree rotation.
    """
    report = Counter()
    records = []
    for (image_id, split), g in boxes_df.groupby(["ImageID", "split"], sort=False):
        if (g["IsDepiction"] == 1).any():
            report["oi_image_depiction_dropped"] += 1
            continue
        if (g["IsGroupOf"] == 1).any():
            report["oi_image_group_box_dropped"] += 1
            continue
        attribution = None
        if image_meta is not None:
            if image_id in image_meta.index:
                m = image_meta.loc[image_id]
                rot = m.get("Rotation")
                if rot == rot and rot not in (None, "") and float(rot) % 360 != 0:  # NaN-safe
                    report["oi_image_rotated_dropped"] += 1
                    continue
                attribution = {k: (None if m.get(k) != m.get(k) else html.unescape(str(m.get(k))))
                               for k in ("Author", "License", "OriginalLandingURL")}
        boxes = g[["XMin", "YMin", "XMax", "YMax"]].to_numpy(np.float32)
        labels = np.array([class_to_idx[mid_to_class[l]] for l in g["LabelName"]], np.int32)
        records.append({
            "source": "open_images",
            "image_id": f"oi_{image_id}",
            "url": OPEN_IMAGES_URL.format(split=split, image_id=image_id),
            "file_name": f"{image_id}.jpg",
            "width": None, "height": None,
            "boxes_norm": boxes, "labels": labels,
            "group_key": None,
            "attribution": attribution,
        })
    report["oi_images_kept"] = len(records)
    return records, report


def camera_trap_records(
    coco: dict,
    name_to_class: Dict[str, str],
    class_to_idx: Dict[str, int],
    source: str,
    image_base_url: str,
    skip_prefixes: Sequence[str] = ("humans/",),
    max_per_sequence: Optional[int] = 3,
    seed: int = 42,
) -> Tuple[List[dict], Counter]:
    """Build records from a LILA COCO Camera Traps box file.

    Only boxed annotations become targets. An image is kept only if every
    species annotated on it is (a) one of our classes and (b) boxed, so no
    unlabelled or out-of-scope animal remains in a training image. Image-level
    tags that duplicate a boxed species are fine.

    ``group_key`` is the camera location, so a whole camera stays in one split.
    ``max_per_sequence`` keeps at most N frames of one burst/sequence, which
    gives more distinct sightings for the same number of images.
    """
    report = Counter()
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    per_image = defaultdict(list)
    for a in coco["annotations"]:
        per_image[a["image_id"]].append(a)

    records = []
    for image_id, anns in per_image.items():
        boxed = [a for a in anns if a.get("bbox") is not None]
        if not boxed:
            continue                                     # image-level label only
        im = images.get(image_id)
        if im is None:
            report["ct_annotation_unknown_image"] += 1
            continue
        if any(im["file_name"].startswith(p) for p in skip_prefixes) or im.get("corrupt"):
            report["ct_image_not_public_or_corrupt"] += 1
            continue
        names = {cats.get(a["category_id"], "") for a in anns}
        if any(name_to_class.get(n) is None for n in names):
            if any(name_to_class.get(n) is not None for n in names):
                report["ct_image_has_out_of_scope_animal"] += 1
            continue
        boxed_names = {cats[a["category_id"]] for a in boxed}
        if names - boxed_names:
            report["ct_image_species_without_box"] += 1
            continue
        boxes = np.array([coco_bbox_to_xyxy(a["bbox"]) for a in boxed], np.float32)
        labels = np.array([class_to_idx[name_to_class[cats[a["category_id"]]]] for a in boxed], np.int32)
        records.append({
            "source": source,
            "image_id": f"{source}_{image_id}",
            "url": image_base_url.rstrip("/") + "/" + quote(im["file_name"]),
            "file_name": im["file_name"],
            "width": im.get("width"), "height": im.get("height"),
            "boxes": boxes, "labels": labels,
            "group_key": f"{source}:{im.get('location', 'unknown')}",
            "seq_id": im.get("seq_id"),
            "attribution": None,
        })

    if max_per_sequence:
        rng = random.Random(seed)
        by_seq = defaultdict(list)
        for r in records:
            by_seq[r["seq_id"]].append(r)
        kept = []
        for seq, rs in by_seq.items():
            if seq is None or len(rs) <= max_per_sequence:
                kept.extend(rs)
            else:
                rng.shuffle(rs)
                kept.extend(rs[:max_per_sequence])
                report["ct_extra_sequence_frames_skipped"] += len(rs) - max_per_sequence
        records = kept
    report[f"{source}_images_kept"] = len(records)
    return records, report


def select_balanced(
    records: Sequence[dict], n_classes: int, cap_per_class: Union[int, Dict[int, Optional[int]]], seed: int = 42
) -> List[dict]:
    """Pick at most ``cap`` images per class, filling the rarest classes first.

    An image counts towards every class it contains, so multi-class images help
    several classes at once. ``cap_per_class`` may be one int for all classes or
    a dict ``class_index -> cap`` (``None`` = no limit).
    """
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for i, r in enumerate(records):
        for c in set(int(l) for l in r["labels"]):
            by_class[c].append(i)
    caps = cap_per_class if isinstance(cap_per_class, dict) else {c: cap_per_class for c in range(n_classes)}
    chosen, count = set(), Counter()
    for c in sorted(by_class, key=lambda c: len(by_class[c])):
        cap = caps.get(c)
        idx = by_class[c][:]
        rng.shuffle(idx)
        for i in idx:
            if cap is not None and count[c] >= cap:
                break
            if i in chosen:
                continue
            chosen.add(i)
            for k in set(int(l) for l in records[i]["labels"]):
                count[k] += 1
    return [records[i] for i in sorted(chosen)]


# --------------------------------------------------------------------------- #
# Near-duplicate detection and leakage-free splitting
# --------------------------------------------------------------------------- #
def dhash(image_rgb: np.ndarray, hash_size: int = 16) -> np.ndarray:
    """Difference hash: ``hash_size**2`` bits packed into a uint8 vector."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]
    return np.packbits(bits.flatten())


def file_md5(path: Union[str, Path], chunk: int = 1 << 20) -> str:
    """MD5 of a file's bytes (exact-duplicate detection)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def group_near_duplicates(
    hashes: np.ndarray,
    max_hamming: int,
    key_lists: Optional[Sequence[Sequence[Optional[str]]]] = None,
    chunk: int = 256,
) -> np.ndarray:
    """Union-find grouping of images that must stay in the same split.

    Images are joined when their perceptual hashes differ by at most
    ``max_hamming`` bits, or when they share a key in any of ``key_lists``
    (e.g. identical MD5, same camera location). ``None`` keys are ignored.

    Returns:
        ``(N,)`` int array of group ids.
    """
    hashes = np.asarray(hashes, dtype=np.uint8)
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for start in range(0, n, chunk):
        block = hashes[start : start + chunk]  # (c, B)
        dist = _POPCOUNT[np.bitwise_xor(block[:, None, :], hashes[None, :, :])].sum(-1)
        ii, jj = np.nonzero(dist <= max_hamming)
        for i, j in zip(ii + start, jj):
            if j > i:
                union(i, j)

    for keys in key_lists or []:
        first = {}
        for i, k in enumerate(keys):
            if k is None:
                continue
            if k in first:
                union(first[k], i)
            else:
                first[k] = i

    roots = np.array([find(i) for i in range(n)])
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids


def primary_labels(records: Sequence[dict], class_counts: Optional[Dict[int, int]] = None) -> np.ndarray:
    """One stratification label per image: its rarest class (by box count)."""
    if class_counts is None:
        class_counts = Counter(int(l) for r in records for l in r["labels"])
    return np.array(
        [min((int(l) for l in r["labels"]), key=lambda c: (class_counts[c], c)) for r in records]
    )


def stratified_group_split(
    labels: np.ndarray,
    groups: np.ndarray,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Assign ``train`` / ``val`` / ``test`` so no group spans two splits.

    Uses scikit-learn's ``StratifiedGroupKFold`` twice: once to carve out the
    test fold, then again on the remainder for validation. Deterministic for a
    given ``seed``.

    Returns:
        ``(N,)`` array of split names.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.asarray(labels)
    groups = np.asarray(groups)
    idx = np.arange(len(labels))
    split = np.empty(len(labels), dtype=object)

    n_test = max(2, int(round(1.0 / test_fraction)))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(idx, labels, groups))
    split[test_idx] = "test"

    val_share = val_fraction / (1.0 - test_fraction)
    n_val = max(2, int(round(1.0 / val_share)))
    sgkf = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed + 1)
    tr_rel, va_rel = next(sgkf.split(rest_idx, labels[rest_idx], groups[rest_idx]))
    split[rest_idx[tr_rel]] = "train"
    split[rest_idx[va_rel]] = "val"
    return split


# --------------------------------------------------------------------------- #
# Fixed-size training targets
# --------------------------------------------------------------------------- #
def pad_targets(
    boxes: np.ndarray, labels: np.ndarray, max_boxes: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad / truncate to ``max_boxes`` rows for kyolo's ``{boxes, labels, mask}``.

    Padding rows have ``mask == 0`` and are ignored by the loss.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)[:max_boxes]
    labels = np.asarray(labels, dtype=np.int32).reshape(-1)[:max_boxes]
    n = len(labels)
    out_b = np.zeros((max_boxes, 4), np.float32)
    out_l = np.zeros((max_boxes,), np.int32)
    out_m = np.zeros((max_boxes,), np.float32)
    out_b[:n], out_l[:n], out_m[:n] = boxes, labels, 1.0
    return out_b, out_l, out_m
