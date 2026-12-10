"""Shared code for training and playing: data loading, model, augmentation, metrics.

Both train_model.py and play_model.py import from here so that training-time and
play-time preprocessing are guaranteed to be identical.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

DEFAULT_SIZE = (160, 120)  # (width, height); 640x480 JPEGs decode at 1/4 scale very quickly


# --------------------------------------------------------------------------- #
# Image preprocessing (used for BOTH training and live play)
# --------------------------------------------------------------------------- #
def decode_jpeg(data: bytes, size: tuple[int, int], crop=None) -> np.ndarray:
    """JPEG bytes -> (H, W, 3) uint8 RGB array at the model's input size.

    `crop` = (x0, y0, x1, y1) in the original 640x480 frame keeps only the game area.
    """
    size = (int(size[0]), int(size[1]))
    image = Image.open(io.BytesIO(data))
    if crop:
        image = image.convert("RGB").crop(tuple(int(v) for v in crop))
    else:
        image.draft("RGB", size)  # lets libjpeg decode at reduced scale (fast)
        image = image.convert("RGB")
    if image.size != size:
        image = image.resize(size, Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
@dataclass
class Session:
    name: str
    frames: np.ndarray          # (N, H, W, 3) uint8
    hard: np.ndarray            # (N,) float32, 1.0 on frames with a Space press
    fps: float                  # measured frame rate of this session
    press_intervals: list[float]  # seconds between consecutive Space presses
    debounced_presses: int = 0    # presses after merging events <80 ms apart (key chatter)


def find_sessions(data_dir: Path) -> list[Path]:
    return sorted(
        p for p in data_dir.glob("session_*")
        if (p / "frames.csv").exists() and (p / "frames").is_dir()
    )


def load_session(path: Path, size: tuple[int, int], cache_dir: Path | None, crop=None) -> Session | None:
    with (path / "frames.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    rows.sort(key=lambda r: int(r["frame_index"]))
    hard = np.array([1.0 if int(r["action"]) else 0.0 for r in rows], dtype=np.float32)
    times = np.array([int(r["host_monotonic_ns"]) for r in rows], dtype=np.float64) / 1e9

    fps = 0.0
    if len(rows) > 1 and times[-1] > times[0]:
        fps = (len(rows) - 1) / (times[-1] - times[0])
    if fps <= 0:
        meta_path = path / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            fps = float(meta.get("actual_fps") or meta.get("requested_fps") or 15)
        else:
            fps = 15.0

    cache_file = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tag = "_crop" + "-".join(str(int(v)) for v in crop) if crop else ""
        cache_file = cache_dir / f"{path.name}_{size[0]}x{size[1]}{tag}_{len(rows)}.npy"
    if cache_file is not None and cache_file.exists():
        frames = np.load(cache_file)
    else:
        frames = np.stack([
            decode_jpeg((path / "frames" / r["filename"]).read_bytes(), size, crop) for r in rows
        ])
        if cache_file is not None:
            np.save(cache_file, frames)

    intervals: list[float] = []
    debounced = 0
    actions_path = path / "actions.csv"
    if actions_path.exists():
        with actions_path.open(newline="", encoding="utf-8") as handle:
            press_ns = sorted(int(r["host_monotonic_ns"]) for r in csv.DictReader(handle) if r["input"] == "space")
        intervals = [d / 1e9 for d in np.diff(press_ns)] if len(press_ns) > 1 else []
        debounced = (1 + int((np.diff(press_ns) > 0.08e9).sum())) if press_ns else 0
    return Session(path.name, frames, hard, float(fps), intervals, debounced)


def soften_labels(hard: np.ndarray, soften: float) -> np.ndarray:
    """Give the frames right before/after a press a partial target (timing is only +-1 frame accurate)."""
    soft = hard.copy()
    if soften > 0:
        positives = np.flatnonzero(hard)
        for offset in (-1, 1):
            neighbours = np.clip(positives + offset, 0, len(hard) - 1)
            soft[neighbours] = np.maximum(soft[neighbours], soften)
    return soft


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _block(in_ch: int, out_ch: int, kernel: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class FlapNet(nn.Module):
    """Small CNN: a stack of recent RGB frames in, one 'press Space now' logit out.

    Spatial position matters (bird height vs. pipe gap), so the feature map is
    pooled to a small grid and flattened instead of globally averaged.
    """

    def __init__(self, stack: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            _block(3 * stack, 32, 5, 2),
            _block(32, 48, 3, 2),
            _block(48, 64, 3, 2),
            _block(64, 96, 3, 2),
            _block(96, 128, 3, 1),
            nn.AdaptiveAvgPool2d((4, 5)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 5, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


def frames_to_input(frames: list[np.ndarray] | np.ndarray) -> torch.Tensor:
    """(n, H, W, 3) uint8 frames, oldest first -> (1, n*3, H, W) float tensor in [0, 1]."""
    stacked = torch.from_numpy(np.ascontiguousarray(np.stack(frames)))
    n, h, w, _ = stacked.shape
    return stacked.permute(0, 3, 1, 2).reshape(1, n * 3, h, w).float().div_(255.0)


def make_batch(frames: torch.Tensor, idx: torch.Tensor, stack: int, stride: int, device) -> torch.Tensor:
    """Gather `stack` frames ending at each index in `idx` (oldest first) -> (B, stack*3, H, W) in [0, 1]."""
    offsets = torch.arange(stack - 1, -1, -1) * stride
    gather = idx[:, None] - offsets[None, :]
    batch = frames[gather]  # (B, stack, H, W, 3) uint8
    b, n, h, w, _ = batch.shape
    batch = batch.permute(0, 1, 4, 2, 3).reshape(b, n * 3, h, w)
    return batch.to(device, non_blocking=True).float().div_(255.0)


def augment(x: torch.Tensor, stack: int) -> torch.Tensor:
    """Per-sample augmentation, identical across the frames of one stack.

    Simulates different camera placement/angle (small affine warps) and different
    monitor brightness / colour / sensor noise.
    """
    b = x.shape[0]
    dev = x.device
    rnd = lambda lo, hi, *shape: torch.rand(*shape, device=dev) * (hi - lo) + lo  # noqa: E731

    angle = rnd(-math.radians(6), math.radians(6), b)
    scale = rnd(0.88, 1.12, b)
    tx, ty = rnd(-0.12, 0.12, b), rnd(-0.12, 0.12, b)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([
        torch.stack([cos, -sin, tx], dim=1),
        torch.stack([sin, cos, ty], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    brightness = rnd(0.7, 1.3, b, 1, 1, 1)
    contrast = rnd(0.75, 1.25, b, 1, 1, 1)
    gain = rnd(0.9, 1.1, b, 3).repeat(1, stack).view(b, -1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean) * brightness * gain
    x = x + torch.randn_like(x) * 0.02
    return x.clamp_(0.0, 1.0)


# --------------------------------------------------------------------------- #
# Decision logic and event-level metrics
# --------------------------------------------------------------------------- #
def apply_cooldown(probs: np.ndarray, threshold: float, cooldown_frames: int) -> np.ndarray:
    """Replays the live decision rule: flap when p >= threshold, then wait `cooldown_frames`."""
    fired = np.zeros(len(probs), dtype=bool)
    last = -10**9
    for i, p in enumerate(probs):
        if p >= threshold and i - last >= cooldown_frames:
            fired[i] = True
            last = i
    return fired


def event_counts(probs: np.ndarray, hard: np.ndarray, threshold: float, cooldown_frames: int, tol: int = 1):
    """Returns (correct_flaps, total_flaps, matched_presses, total_presses); +-tol frames counts as a match."""
    fired = apply_cooldown(probs, threshold, cooldown_frames)
    truth = hard > 0.5
    window = np.ones(2 * tol + 1)
    truth_near = np.convolve(truth.astype(float), window, mode="same") > 0
    fired_near = np.convolve(fired.astype(float), window, mode="same") > 0
    return int(truth_near[fired].sum()), int(fired.sum()), int(fired_near[truth].sum()), int(truth.sum())


def prf(counts: tuple[int, int, int, int]) -> tuple[float, float, float]:
    correct, fired, matched, truth = counts
    precision = correct / fired if fired else 0.0
    recall = matched / truth if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def pick_cooldown(intervals: list[float]) -> float:
    """Minimum seconds between flaps, learned from how fast the human actually tapped."""
    valid = [d for d in intervals if d > 0.08]
    if len(valid) < 10:
        return 0.25
    return float(np.clip(0.6 * np.median(valid), 0.15, 0.45))


def average_precision(scores: np.ndarray, hard: np.ndarray) -> float:
    """Threshold-free ranking quality of the per-frame scores. Chance level equals the press rate."""
    positives = hard > 0.5
    if not positives.any():
        return 0.0
    hits = positives[np.argsort(-scores, kind="stable")]
    precision = np.cumsum(hits) / (np.arange(len(hits)) + 1)
    return float((precision * hits).sum() / hits.sum())