"""Diagnose recorded sessions before (or after) training.

    py .\\inspect_dataset.py
    py .\\inspect_dataset.py --sessions session_20260101_120000 --presses 8

For each session it prints health checks and saves pictures to inspect_output/:

  <session>_overview.png      12 frames spread over the session (is the game visible and changing?)
  <session>_press_context.png frames from 4 before to 4 after several Space presses, at the size the
                              model sees. The red frame is the one labelled as a press.
  <session>_model_view.png    one full 640x480 frame next to what the network actually receives
                              (check that the bird and pipes are still clearly visible).

It also scores a "metronome" player that ignores the screen and flaps every cooldown period. Your
trained model's validation F1 must be clearly ABOVE this number, or it has not learned to read the game.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from flappy_common import DEFAULT_SIZE, decode_jpeg, event_counts, find_sessions, pick_cooldown, prf

HERE = Path(__file__).parent


def label(img: Image.Image, text: str, color=(255, 255, 255)) -> Image.Image:
    draw = ImageDraw.Draw(img)
    width = 6 * len(text) + 6
    draw.rectangle([0, 0, width, 12], fill=(0, 0, 0))
    draw.text((3, 0), text, fill=color)
    return img


def read_session(path: Path):
    with (path / "frames.csv").open(newline="", encoding="utf-8") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda r: int(r["frame_index"]))
    press_ns: list[int] = []
    actions = path / "actions.csv"
    if actions.exists():
        with actions.open(newline="", encoding="utf-8") as handle:
            press_ns = sorted(int(r["host_monotonic_ns"]) for r in csv.DictReader(handle) if r["input"] == "space")
    return rows, press_ns


def inspect(path: Path, args, flags: list[str]) -> dict | None:
    rows, press_ns = read_session(path)
    name = path.name
    print(f"\n=== {name} ===")
    if not rows:
        print("  frames.csv is empty.")
        return None

    n = len(rows)
    frames_dir = path / "frames"
    missing = [r["filename"] for r in rows if not (frames_dir / r["filename"]).exists()]
    hard = np.array([1 if int(r["action"]) else 0 for r in rows])
    times = np.array([int(r["host_monotonic_ns"]) for r in rows], dtype=np.float64) / 1e9
    elapsed = times[-1] - times[0] if n > 1 else 0.0
    fps = (n - 1) / elapsed if elapsed > 0 else 0.0
    intervals = [d / 1e9 for d in np.diff(press_ns)] if len(press_ns) > 1 else []
    cooldown_s = pick_cooldown(intervals)
    cooldown_frames = max(1, round(cooldown_s * fps)) if fps else 1

    print(f"  frames: {n}   duration: {elapsed:.0f}s   measured FPS: {fps:.1f}")
    press_frames = int(hard.sum())
    print(f"  Space presses logged: {len(press_ns)}   frames labelled as a press: {press_frames} ({press_frames / n:.1%})")
    if intervals:
        valid = [d for d in intervals if d > 0.08]
        if valid:
            print(f"  gap between presses: median {np.median(valid):.2f}s, 10th percentile {np.percentile(valid, 10):.2f}s, "
                  f"90th {np.percentile(valid, 90):.2f}s")
    if missing:
        flags.append(f"{name}: {len(missing)} frame files listed in frames.csv are missing")
    if len(press_ns) < 50:
        flags.append(f"{name}: only {len(press_ns)} presses; too few to learn from")
    if press_frames and len(press_ns) > press_frames * 1.1:
        debounced = 1 + int((np.diff(press_ns) > 0.08e9).sum()) if press_ns else 0
        print(f"  note: {len(press_ns) - press_frames} presses share a frame with another press. After merging events <80 ms apart "
              f"there are {debounced} real taps: {'likely key chatter, labels are fine' if debounced <= press_frames * 1.15 else 'genuine rapid tapping, labels are unreliable'}")
    if not np.all(np.diff(times) >= 0):
        flags.append(f"{name}: frame timestamps go backwards")
    if fps and fps < 0.7 * args.expected_fps:
        flags.append(f"{name}: measured {fps:.1f} FPS, well below the target {args.expected_fps}")
    if press_frames / n < 0.01 and press_frames:
        flags.append(f"{name}: presses are under 1% of frames")
    if press_frames / n > 0.30:
        flags.append(f"{name}: presses are over 30% of frames; was another key or the mouse involved?")

    # ---- image health (small grayscale copies of every frame) ----------- #
    gray = []
    for r in rows:
        file = frames_dir / r["filename"]
        if file.exists():
            gray.append(decode_jpeg(file.read_bytes(), (80, 60)).mean(axis=2, dtype=np.float32))
    stack = np.stack(gray)
    diffs = np.abs(np.diff(stack, axis=0)).mean(axis=(1, 2))
    frozen = float((diffs < 0.3).mean()) if len(diffs) else 0.0
    motion = float(stack.std(axis=0).mean())
    brightness = float(stack.mean())
    saturated = float((stack > 245).mean())
    print(f"  image: brightness {brightness:.0f}/255, blown-out pixels {saturated:.1%}, "
          f"frame-to-frame change {np.median(diffs):.2f}, near-identical consecutive frames {frozen:.0%}")
    if frozen > 0.5:
        flags.append(f"{name}: {frozen:.0%} of consecutive frames are nearly identical; the game or camera may be frozen/static")
    if motion < 3.0:
        flags.append(f"{name}: almost nothing changes over the session (temporal std {motion:.1f}); is the game in view?")
    if saturated > 0.25:
        flags.append(f"{name}: {saturated:.0%} of pixels are blown out; lower the monitor brightness")
    if brightness < 40:
        flags.append(f"{name}: image is very dark (mean {brightness:.0f})")

    # ---- metronome baseline, scored like the trainer's validation split --- #
    if fps and press_frames:
        probs = np.ones(n)  # always "flap"; the cooldown alone decides when
        whole = prf(event_counts(probs, hard, 0.5, cooldown_frames, args.tolerance))
        cut = n - int(n * args.val_fraction)
        tail = prf(event_counts(probs[cut:], hard[cut:], 0.5, cooldown_frames, args.tolerance))
        print(f"  metronome (ignores the screen, flaps every {cooldown_s:.2f}s): F1 {whole[2]:.2f} whole session "
              f"(P {whole[0]:.2f} R {whole[1]:.2f}); last {args.val_fraction:.0%}: F1 {tail[2]:.2f}")
    else:
        whole = tail = (0.0, 0.0, 0.0)

    # ---- pictures --------------------------------------------------------- #
    if not args.no_images and not missing:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        size = (args.width, args.height)

        def jpeg(i: int) -> bytes:
            return (frames_dir / rows[i]["filename"]).read_bytes()

        # overview: 12 frames spread over the session
        picks = np.linspace(0, n - 1, 12).astype(int)
        sheet = Image.new("RGB", (4 * 320, 3 * 240))
        for k, i in enumerate(picks):
            thumb = label(Image.fromarray(decode_jpeg(jpeg(int(i)), (320, 240))), f"frame {i}")
            sheet.paste(thumb, ((k % 4) * 320, (k // 4) * 240))
        sheet.save(args.out_dir / f"{name}_overview.png")

        # press context
        presses = np.flatnonzero(hard)
        presses = presses[(presses >= 4) & (presses < n - 4)]
        if len(presses):
            chosen = presses[np.linspace(0, len(presses) - 1, min(args.presses, len(presses))).astype(int)]
            w, h = size
            sheet = Image.new("RGB", (9 * w, len(chosen) * h))
            for row, f in enumerate(chosen):
                for col, off in enumerate(range(-4, 5)):
                    tile = Image.fromarray(decode_jpeg(jpeg(int(f) + off), size, args.crop))
                    label(tile, f"f{f}{off:+d}" if off else f"f{f} PRESS", (255, 80, 80) if off == 0 else (255, 255, 255))
                    if off == 0:
                        ImageDraw.Draw(tile).rectangle([0, 0, w - 1, h - 1], outline=(255, 0, 0), width=3)
                    sheet.paste(tile, (col * w, row * h))
            sheet.save(args.out_dir / f"{name}_press_context.png")

        # what the model sees vs the real frame
        mid = int(presses[len(presses) // 2]) if len(presses) else n // 2
        full = Image.open(frames_dir / rows[mid]["filename"]).convert("RGB")
        seen = Image.fromarray(decode_jpeg(jpeg(mid), size, args.crop))
        seen = seen.resize((640, int(640 * seen.height / seen.width)), Image.NEAREST)
        if args.crop:
            ImageDraw.Draw(full).rectangle(list(args.crop), outline=(255, 0, 0), width=2)
        both = Image.new("RGB", (1280, max(480, seen.height)))
        both.paste(label(full, "camera frame (640x480)"), (0, 0))
        both.paste(label(seen, f"model input ({size[0]}x{size[1]}, enlarged)"), (640, 0))
        both.save(args.out_dir / f"{name}_model_view.png")
        print(f"  pictures saved to {args.out_dir}")

    return {"name": name, "presses": len(press_ns), "frames": n, "metronome_tail_f1": tail[2], "metronome_whole_f1": whole[2]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=HERE / "datasets")
    p.add_argument("--sessions", nargs="*", help="Only these session folder names")
    p.add_argument("--out-dir", type=Path, default=HERE / "inspect_output")
    p.add_argument("--presses", type=int, default=6, help="Presses shown in the context sheet (default: %(default)s)")
    p.add_argument("--width", type=int, default=DEFAULT_SIZE[0], help="Model input width to preview")
    p.add_argument("--height", type=int, default=DEFAULT_SIZE[1], help="Model input height to preview")
    p.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="Preview this game-area crop")
    p.add_argument("--val-fraction", type=float, default=0.2, help="Match train_model.py's validation tail")
    p.add_argument("--tolerance", type=int, default=1, help="Frames of slack when matching flaps to presses")
    p.add_argument("--expected-fps", type=int, default=15)
    p.add_argument("--no-images", action="store_true", help="Statistics only")
    args = p.parse_args()

    paths = find_sessions(args.data_dir)
    if args.sessions:
        paths = [q for q in paths if q.name in set(args.sessions)]
    if not paths:
        p.error(f"No sessions found under {args.data_dir}")

    flags: list[str] = []
    results = [r for r in (inspect(path, args, flags) for path in paths) if r]

    print("\n=== Summary ===")
    print(f"  {len(results)} session(s), {sum(r['frames'] for r in results)} frames, {sum(r['presses'] for r in results)} presses")
    if results:
        solid = [r for r in results if r["presses"] >= 50] or results  # tiny sessions give meaningless tails
        mean_tail = float(np.mean([r["metronome_tail_f1"] for r in solid]))
        print(f"  Metronome baseline F1 (sessions with 50+ presses): {mean_tail:.2f}")
        print("  A trained model's val F1 only means something if it is clearly higher than this.")
    if flags:
        print("\n  Problems found:")
        for f in flags:
            print(f"   - {f}")
    else:
        print("\n  No data-health problems detected by these checks.")
    if not args.no_images:
        print(f"\n  Open the PNGs in {args.out_dir}: in *_model_view.png, can you clearly see the bird and pipes on the right?")
        print("  In *_press_context.png, does the bird visibly flap on or just after the red frame?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())