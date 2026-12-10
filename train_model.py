"""Train a Flappy Bird "press Space?" model from recorded dataset sessions.

    py .\\train_model.py                       # use every session under datasets/
    py .\\train_model.py --epochs 40 --stack 4 --stride 1

The model sees the last few camera frames and predicts whether the human pressed
Space on the newest one (behaviour cloning). The checkpoint also stores the decision
threshold and flap cooldown that were tuned on held-out data.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from flappy_common import (
    DEFAULT_SIZE, FlapNet, augment, event_counts, find_sessions, load_session,
    average_precision, make_batch, pick_cooldown, prf, soften_labels,
)

HERE = Path(__file__).parent


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=HERE / "datasets", help="Folder containing session_* folders")
    p.add_argument("--sessions", nargs="*", help="Only use these session folder names")
    p.add_argument("--val-sessions", nargs="*", help="Session names to hold out for validation")
    p.add_argument("--val-fraction", type=float, default=0.2, help="Held-out share (default: %(default)s)")
    p.add_argument("--output", type=Path, default=HERE / "models" / "flappy.pt")
    p.add_argument("--cache-dir", type=Path, default=HERE / "model_cache", help="Decoded-frame cache")
    p.add_argument("--width", type=int, default=DEFAULT_SIZE[0])
    p.add_argument("--height", type=int, default=DEFAULT_SIZE[1])
    p.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Keep only this box of the 640x480 frame (the game area). Match --width/--height to its shape")
    p.add_argument("--stack", type=int, default=3, help="Frames fed to the model (gives it motion)")
    p.add_argument("--stride", type=int, default=1, help="Frame gap inside the stack")
    p.add_argument("--soften", type=float, default=0.3, help="Target for frames next to a press (0 disables)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--exclude", nargs="*", default=[], help="Session names to leave out")
    p.add_argument("--min-presses", type=int, default=50, help="Skip sessions with fewer presses (default: %(default)s)")
    p.add_argument("--tolerance", type=int, default=1, help="Frames of slack when matching flaps to presses")
    p.add_argument("--no-augment", action="store_true", help="Disable camera/brightness augmentation (debugging)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    size = (args.width, args.height)
    span = (args.stack - 1) * args.stride  # frames of history needed before a sample

    # ---- load sessions --------------------------------------------------- #
    paths = find_sessions(args.data_dir)
    if args.sessions:
        paths = [q for q in paths if q.name in set(args.sessions)]
    if not paths:
        p.error(f"No sessions found under {args.data_dir}")
    print(f"Loading {len(paths)} session(s) at {size[0]}x{size[1]} ...")
    sessions = []
    for path in paths:
        s = load_session(path, size, args.cache_dir, args.crop)
        if s is None or len(s.hard) <= span + 10:
            print(f"  skipping {path.name} (too short)")
            continue
        print(f"  {s.name}: {len(s.hard)} frames, {int(s.hard.sum())} presses, {s.fps:.1f} FPS")
        sessions.append(s)
    if not sessions:
        p.error("No usable sessions.")

    # Drop sessions that would teach the model the wrong thing.
    typical_fps = float(np.median([s.fps for s in sessions]))
    kept = []
    for s in sessions:
        logged = s.debounced_presses or int(s.hard.sum())
        if s.name in set(args.exclude):
            reason = "excluded with --exclude"
        elif abs(s.fps - typical_fps) > 0.25 * typical_fps:
            reason = f"{s.fps:.1f} FPS vs typical {typical_fps:.1f} (mixed frame rates break the motion cues)"
        elif s.hard.sum() < args.min_presses:
            reason = f"only {int(s.hard.sum())} presses"
        elif logged > 1.15 * s.hard.sum():
            reason = "taps faster than the frame rate (labels unreliable)"
        else:
            kept.append(s)
            continue
        print(f"  dropping {s.name}: {reason}")
    sessions = kept
    if not sessions:
        p.error("No sessions left after filtering. Lower --min-presses or check --exclude.")

    # ---- build one big frame tensor + train/val regions ------------------ #
    frames = torch.from_numpy(np.concatenate([s.frames for s in sessions]))
    hard_all = np.concatenate([s.hard for s in sessions])
    soft_all = torch.from_numpy(np.concatenate([soften_labels(s.hard, args.soften) for s in sessions]))
    starts = np.cumsum([0] + [len(s.hard) for s in sessions])

    names = [s.name for s in sessions]
    if args.val_sessions:
        val_set = set(args.val_sessions)
    elif len(sessions) >= 5:
        val_set = set(names[-max(1, round(len(names) * args.val_fraction)):])
    else:
        val_set = set()
    train_regions, val_regions = [], []
    for i, s in enumerate(sessions):
        a, b = int(starts[i]), int(starts[i + 1])
        if s.name in val_set:
            val_regions.append((a, b))
        elif not val_set and args.val_fraction > 0:  # few sessions: hold out the tail of each
            cut = b - int((b - a) * args.val_fraction)
            train_regions.append((a, cut))
            val_regions.append((cut, b))
        else:
            train_regions.append((a, b))
    if val_set:
        print(f"Validation: whole sessions {sorted(val_set)}")
    elif val_regions:
        print(f"Validation: last {args.val_fraction:.0%} of each session")
    else:
        print("Validation disabled; using default threshold 0.5")

    def indices(regions):
        return [np.arange(a + span, b) for a, b in regions if b - a > span]

    train_idx = torch.from_numpy(np.concatenate(indices(train_regions))).long()
    val_parts = indices(val_regions)

    pos = float(hard_all[train_idx.numpy()].sum())
    neg = len(train_idx) - pos
    if pos < 20:
        print(f"WARNING: only {int(pos)} training presses. Record more data for a usable model.")
    pos_weight = float(np.clip(np.sqrt(neg / max(pos, 1.0)), 1.0, 8.0))
    print(f"Train samples: {len(train_idx)} ({pos:.0f} presses, {pos / len(train_idx):.1%}); pos_weight={pos_weight:.1f}")

    # ---- cooldown and fps from the human's own tapping ------------------- #
    fps = float(np.median([s.fps for s in sessions]))
    cooldown_s = pick_cooldown([d for s in sessions for d in s.press_intervals])
    cooldown_frames = max(1, round(cooldown_s * fps))
    print(f"Median {fps:.1f} FPS; flap cooldown {cooldown_s:.2f}s = {cooldown_frames} frames")

    # ---- train ----------------------------------------------------------- #
    device = pick_device()
    print(f"Training on {device}")
    model = FlapNet(args.stack).to(device)
    print(f"Parameters: {sum(q.numel() for q in model.parameters()):,}")
    batch_size = min(args.batch_size, len(train_idx))
    steps = max(1, len(train_idx) // batch_size)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=args.epochs * steps)
    weight = torch.tensor(pos_weight, device=device)

    @torch.inference_mode()
    def predict(idx_array: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        for i in range(0, len(idx_array), 256):
            chunk = torch.from_numpy(idx_array[i:i + 256]).long()
            out.append(torch.sigmoid(model(make_batch(frames, chunk, args.stack, args.stride, device))).cpu())
        return torch.cat(out).numpy()

    if val_parts:
        base = np.sum([event_counts(np.ones(len(q)), hard_all[q], 0.5, cooldown_frames, args.tolerance) for q in val_parts], axis=0)
        chance = float(np.concatenate([hard_all[q] for q in val_parts]).mean())
        print(f"Validation baselines: metronome (ignores the screen) F1 {prf(tuple(base))[2]:.3f}; chance AP {chance:.3f}")
        print("A model has only learned the game if its F1 and AP are clearly above these.")
    best = {"f1": -1.0, "ap": -1.0}
    thresholds = np.linspace(0.1, 0.9, 17)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        total = 0.0
        for step in range(steps):
            idx = perm[step * batch_size:(step + 1) * batch_size]
            x = make_batch(frames, idx, args.stack, args.stride, device)
            if not args.no_augment:
                x = augment(x, args.stack)
            y = soft_all[idx].to(device)
            loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=weight)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()

        line = f"epoch {epoch:3d}/{args.epochs}  loss {total / steps:.4f}"
        if val_parts:
            probs = [predict(part) for part in val_parts]
            truths = [hard_all[part] for part in val_parts]
            scored = []
            for thr in thresholds:
                counts = np.sum([event_counts(pr, tr, thr, cooldown_frames, args.tolerance) for pr, tr in zip(probs, truths)], axis=0)
                scored.append((prf(tuple(counts)), float(thr)))
            (precision, recall, f1), thr = max(scored, key=lambda s: s[0][2])
            ap = average_precision(np.concatenate(probs), np.concatenate(truths))
            line += f"  val AP {ap:.3f}  F1 {f1:.3f} (P {precision:.2f} R {recall:.2f} @ thr {thr:.2f})"
            improved = ap > best["ap"]
            current = {"ap": ap, "f1": f1, "precision": precision, "recall": recall, "threshold": thr}
        else:
            improved, current = epoch == args.epochs, {"ap": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "threshold": 0.5}
        if improved:
            best = {**current, "epoch": epoch}
            torch.save({
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": {
                    "width": args.width, "height": args.height, "stack": args.stack, "stride": args.stride,
                    "crop": list(args.crop) if args.crop else None, "fps": round(fps, 2), "threshold": float(best["threshold"]),
                    "cooldown_seconds": round(cooldown_s, 3), "cooldown_frames": int(cooldown_frames),
                    "val_f1": float(best["f1"]), "val_ap": float(best["ap"]), "val_precision": float(best["precision"]),
                    "val_recall": float(best["recall"]), "epoch": epoch, "sessions": names,
                },
            }, args.output)
            line += "  *saved*"
        print(f"{line}  [{time.time() - started:.0f}s]")

    print(f"\nBest epoch {best['epoch']}: val AP {best['ap']:.3f}, F1 {best['f1']:.3f}, threshold {best['threshold']:.2f}")
    print(f"Saved {args.output}")
    print(f"Test without the game:  py .\\play_model.py --checkpoint {args.output} --replay datasets\\{names[-1]}")
    print(f"Play for real:          py .\\play_model.py --checkpoint {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())