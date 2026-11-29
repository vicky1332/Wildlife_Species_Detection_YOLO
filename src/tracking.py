"""Lightweight multi-object tracker for counting animals in videos.

A simplified, dependency-free tracker in the spirit of ByteTrack
(Zhang et al., 2022):

* **Two-stage association.** Confident detections are matched to existing
  tracks first; leftover tracks are then matched to *low*-confidence detections,
  which keeps partly hidden or blurred animals on the same track instead of
  dropping them.
* **Constant-velocity prediction.** Each track's box is moved by its last
  displacement before matching, which helps with moving animals and with frames
  skipped by the frame stride.
* **Class-agnostic matching, voted species.** Association uses IoU only, so a
  track survives if the classifier briefly flips between similar species (e.g.
  Grey Fox vs Red Fox); the reported species is the confidence-weighted vote over
  the track's whole life.
* **Cross-class duplicate merging.** The detector's NMS is class-aware, so one
  animal can carry two near-identical boxes with different species (e.g. Deer
  and Rhinoceros). Before association such pairs (IoU >= ``dedup_iou``) are
  merged into the higher-scoring box, and the other species still adds to the
  track's vote, so one animal is never counted twice.
* **Scene cuts.** :meth:`WildlifeTracker.reset` ends all tracks; the video
  pipeline calls it at hard cuts, where overlapping boxes no longer mean the
  same animal.

It is not the official ByteTrack implementation (no Kalman filter); it is enough
to turn per-frame detections into *unique animal* counts for camera-trap clips.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

__all__ = ["Track", "WildlifeTracker", "iou_matrix", "merge_cross_class_duplicates"]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``(N, 4)`` and ``(M, 4)`` xyxy boxes."""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _greedy_match(iou: np.ndarray, threshold: float):
    """Greedy highest-IoU-first matching. Returns (pairs, unmatched_rows, unmatched_cols)."""
    pairs, used_r, used_c = [], set(), set()
    if iou.size:
        rows, cols = np.where(iou >= threshold)
        for k in np.argsort(-iou[rows, cols]):
            r, c = int(rows[k]), int(cols[k])
            if r in used_r or c in used_c:
                continue
            pairs.append((r, c))
            used_r.add(r)
            used_c.add(c)
    un_r = [r for r in range(iou.shape[0]) if r not in used_r]
    un_c = [c for c in range(iou.shape[1]) if c not in used_c]
    return pairs, un_r, un_c


def merge_cross_class_duplicates(dets: np.ndarray, iou_threshold: float = 0.7):
    """Class-agnostic greedy NMS over ``(N, 6)`` detections.

    Returns ``(kept, extra_votes)``: the kept rows (highest score first) and, per
    kept row, the ``(class_id, score)`` pairs of the boxes merged into it.
    """
    dets = np.asarray(dets, np.float32).reshape(-1, 6)
    if len(dets) < 2:
        return dets, [[] for _ in range(len(dets))]
    dets = dets[np.argsort(-dets[:, 4])]
    iou = iou_matrix(dets[:, :4], dets[:, :4])
    alive = np.ones(len(dets), bool)
    keep, extra = [], []
    for i in range(len(dets)):
        if not alive[i]:
            continue
        dup = np.where(alive & (iou[i] >= iou_threshold))[0]
        dup = dup[dup != i]
        alive[dup] = False
        keep.append(i)
        extra.append([(int(dets[j, 5]), float(dets[j, 4])) for j in dup])
    return dets[keep], extra


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    first_frame: int
    last_frame: int
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    hits: int = 1
    misses: int = 0
    max_score: float = 0.0
    score_sum: float = 0.0
    votes: Dict[int, float] = field(default_factory=lambda: defaultdict(float))

    def predicted_box(self) -> np.ndarray:
        return self.box + self.velocity

    def update(self, box: np.ndarray, score: float, cls: int, frame: int) -> None:
        gap = max(1, frame - self.last_frame)
        self.velocity = 0.5 * self.velocity + 0.5 * (box - self.box) / gap
        self.box = box.astype(np.float32)
        self.last_frame = frame
        self.score = score
        self.hits += 1
        self.misses = 0
        self.max_score = max(self.max_score, score)
        self.score_sum += score
        self.votes[cls] += score

    @property
    def class_id(self) -> int:
        return max(self.votes.items(), key=lambda kv: kv[1])[0]

    @property
    def mean_score(self) -> float:
        return self.score_sum / max(self.hits, 1)


class WildlifeTracker:
    """Associate per-frame detections into tracks.

    Args:
        high_conf: detections at or above this score can start / extend tracks.
        low_conf: detections between ``low_conf`` and ``high_conf`` may only
            extend existing tracks (second association stage).
        match_iou: IoU needed in the first stage (second stage uses 0.5 x this, min 0.2).
        max_misses: processed frames a track may go unmatched before it ends.
        min_hits: matched frames needed before a track counts as a real animal.
        dedup_iou: overlapping boxes of different species above this IoU are one animal.
    """

    def __init__(self, high_conf: float, low_conf: Optional[float] = None, match_iou: float = 0.3,
                 max_misses: int = 15, min_hits: int = 3, dedup_iou: float = 0.7):
        self.dedup_iou = dedup_iou
        self.high_conf = float(high_conf)
        self.low_conf = float(low_conf if low_conf is not None else high_conf * 0.5)
        self.match_iou = match_iou
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.active: List[Track] = []
        self.finished: List[Track] = []
        self._next_id = 1

    def update(self, dets: np.ndarray, frame: int) -> List[Track]:
        """Feed one processed frame of ``(N, 6)`` ``[x1,y1,x2,y2,score,cls]`` detections.

        Returns the tracks matched in this frame (confirmed or not).
        """
        dets = np.asarray(dets, np.float32).reshape(-1, 6)
        dets = dets[dets[:, 4] >= self.low_conf]
        dets, extra = merge_cross_class_duplicates(dets, self.dedup_iou)
        hi_mask = dets[:, 4] >= self.high_conf
        high, low = dets[hi_mask], dets[~hi_mask]
        extra_high = [e for e, m in zip(extra, hi_mask) if m]
        extra_low = [e for e, m in zip(extra, hi_mask) if not m]

        def add_votes(track, merged):
            for cls, score in merged:
                track.votes[cls] += score

        tracks = self.active
        pred = np.array([t.predicted_box() for t in tracks], np.float32).reshape(-1, 4)

        # Stage 1: tracks <-> confident detections
        pairs1, un_t, un_h = _greedy_match(iou_matrix(pred, high[:, :4]), self.match_iou)
        matched = []
        for ti, di in pairs1:
            d = high[di]
            tracks[ti].update(d[:4], float(d[4]), int(d[5]), frame)
            add_votes(tracks[ti], extra_high[di])
            matched.append(tracks[ti])

        # Stage 2: remaining tracks <-> low-confidence detections
        rem = [tracks[i] for i in un_t]
        pred2 = np.array([t.predicted_box() for t in rem], np.float32).reshape(-1, 4)
        pairs2, un_t2, _ = _greedy_match(iou_matrix(pred2, low[:, :4]), max(0.2, 0.5 * self.match_iou))
        for ti, di in pairs2:
            d = low[di]
            rem[ti].update(d[:4], float(d[4]), int(d[5]), frame)
            add_votes(rem[ti], extra_low[di])
            matched.append(rem[ti])

        # Unmatched tracks age; old ones finish
        still = []
        matched_ids = {t.track_id for t in matched}
        for t in tracks:
            if t.track_id not in matched_ids:
                t.misses += 1
            if t.misses > self.max_misses:
                self.finished.append(t)
            else:
                still.append(t)

        # New tracks from unmatched confident detections
        for di in un_h:
            d = high[di]
            t = Track(track_id=self._next_id, box=d[:4].copy(), first_frame=frame, last_frame=frame,
                      score=float(d[4]), max_score=float(d[4]), score_sum=float(d[4]))
            t.votes[int(d[5])] += float(d[4])
            add_votes(t, extra_high[di])
            self._next_id += 1
            still.append(t)
            matched.append(t)
        self.active = still
        return matched

    def reset(self) -> None:
        """End every active track (used at a scene cut, where IoU no longer means continuity)."""
        self.finished.extend(self.active)
        self.active = []

    def is_confirmed(self, t: Track) -> bool:
        return t.hits >= self.min_hits

    def all_tracks(self) -> List[Track]:
        return self.finished + self.active

    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.all_tracks() if self.is_confirmed(t)]
