"""Play Flappy Bird with a trained model, using the XIAO camera as the eyes.

    py .\\play_model.py --checkpoint models\\flappy.pt
    py .\\play_model.py --checkpoint models\\flappy.pt --output dry-run     # watch decisions, press nothing
    py .\\play_model.py --checkpoint models\\flappy.pt --replay datasets\\session_...   # no hardware needed

Press Esc at any time to stop.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import platform
import time
from collections import deque
from ctypes import wintypes
from pathlib import Path

import numpy as np
import torch

from flappy_common import FlapNet, decode_jpeg, event_counts, frames_to_input, prf

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

HERE = Path(__file__).parent
IS_WINDOWS = platform.system() == "Windows"


# --------------------------------------------------------------------------- #
# Camera (same serial protocol as record_dataset.py)
# --------------------------------------------------------------------------- #
def find_port() -> str | None:
    if list_ports is None:
        return None
    for port in list_ports.comports():
        if port.vid == 0x303A or "ESP32" in (port.description or "").upper():
            return port.device
    return None


class SerialCamera:
    def __init__(self, port: str):
        self.conn = serial.Serial()
        self.conn.port, self.conn.baudrate = port, 921600
        self.conn.timeout, self.conn.write_timeout = 1, 5
        self.conn.dtr = self.conn.rts = False  # keep ESP32-S3 out of download mode
        self.conn.open()
        self.conn.dtr = self.conn.rts = False
        time.sleep(2)  # opening the port can reset the board
        self.conn.reset_input_buffer()
        self.streaming = False

    def start(self, fps: int, count: int) -> None:
        self.conn.write(f"STREAM {fps} {count}\n".encode("ascii"))
        self.streaming = True

    def frames(self, count: int):
        for _ in range(count):
            length, deadline = None, time.monotonic() + 10
            while time.monotonic() < deadline:
                line = self.conn.readline().decode("ascii", errors="replace").strip()
                if line.startswith("JPEG "):
                    length = int(line.split(maxsplit=1)[1])
                    break
                if line.startswith("ERROR "):
                    raise RuntimeError(f"Board reported: {line}")
            if length is None:
                raise RuntimeError("Timed out waiting for a camera frame.")
            image = self.conn.read(length)
            if len(image) != length or not image.startswith(b"\xff\xd8"):
                raise RuntimeError("Incomplete JPEG received.")
            yield image

    def close(self) -> None:
        try:
            if self.streaming:
                self.conn.write(b"STOP\n")
                end = time.monotonic() + 1.5
                while time.monotonic() < end and b"STOPPED" not in self.conn.readline():
                    pass
        finally:
            self.conn.close()


def replay_frames(session: Path):
    with (session / "frames.csv").open(newline="", encoding="utf-8") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda r: int(r["frame_index"]))
    for row in rows:
        yield (session / "frames" / row["filename"]).read_bytes()


# --------------------------------------------------------------------------- #
# Key output. To drive the game from the ESP32 as a USB keyboard instead, add
# another class with a press() method (see usb_keyboard_output.h) and select it below.
# --------------------------------------------------------------------------- #
class DryRunOutput:
    def press(self) -> None:
        pass


class WindowsKeyOutput:
    """Sends a real Space keystroke to whichever window has focus (Windows SendInput)."""

    KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, SCAN_SPACE = 0x0002, 0x0008, 0x39

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _UNION(ctypes.Union):
        pass

    class _INPUT(ctypes.Structure):
        pass

    def __init__(self):
        self._UNION._fields_ = [("ki", self._KEYBDINPUT), ("mi", self._MOUSEINPUT), ("hi", self._HARDWAREINPUT)]
        self._INPUT._fields_ = [("type", wintypes.DWORD), ("u", self._UNION)]

    def _send(self, flags: int) -> None:
        event = self._INPUT(type=1, u=self._UNION(ki=self._KEYBDINPUT(0, self.SCAN_SPACE, flags, 0, 0)))
        ctypes.windll.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event))

    def press(self) -> None:
        self._send(self.KEYEVENTF_SCANCODE)
        time.sleep(0.02)
        self._send(self.KEYEVENTF_SCANCODE | self.KEYEVENTF_KEYUP)


def escape_pressed() -> bool:
    return IS_WINDOWS and bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000)


# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=HERE / "models" / "flappy.pt")
    p.add_argument("--port", help="Serial port, e.g. COM3 (auto-detected by default)")
    p.add_argument("--output", choices=["keyboard", "dry-run"], default="keyboard" if IS_WINDOWS else "dry-run")
    p.add_argument("--seconds", type=float, default=120, help="Maximum play time (default: %(default)s)")
    p.add_argument("--countdown", type=int, default=5, help="Seconds to focus the game window first")
    p.add_argument("--press-start", action="store_true", help="Send one Space after the countdown to start the game")
    p.add_argument("--threshold", type=float, help="Override the checkpoint's flap threshold")
    p.add_argument("--cooldown", type=float, help="Override minimum seconds between flaps")
    p.add_argument("--fps", type=int, help="Override camera FPS (should match training)")
    p.add_argument("--replay", type=Path, help="Run on a recorded session folder instead of the camera")
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = FlapNet(cfg["stack"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    size = (cfg["width"], cfg["height"])
    stack, stride = cfg["stack"], cfg["stride"]
    history_len = (stack - 1) * stride + 1
    fps = args.fps or int(np.clip(round(cfg["fps"]), 1, 30))
    threshold = args.threshold if args.threshold is not None else cfg["threshold"]
    cooldown_s = args.cooldown if args.cooldown is not None else cfg["cooldown_seconds"]
    cooldown_frames = max(1, round(cooldown_s * fps))
    print(f"Model: val F1 {cfg['val_f1']:.2f}, threshold {threshold:.2f}, cooldown {cooldown_s:.2f}s, {fps} FPS")

    camera = None
    if args.replay:
        source, output = replay_frames(args.replay), DryRunOutput()
        limit = None
    else:
        if serial is None:
            p.error("pyserial is required: py -m pip install pyserial")
        port = args.port or find_port()
        if not port:
            p.error("No ESP32 serial port found. Connect the board or pass --port COM3.")
        if args.output == "keyboard" and not IS_WINDOWS:
            p.error("Keyboard output needs Windows; use --output dry-run.")
        output = WindowsKeyOutput() if args.output == "keyboard" else DryRunOutput()
        limit = max(1, round(fps * args.seconds))
        camera = SerialCamera(port)

    history: deque[np.ndarray] = deque(maxlen=history_len)
    probs: list[float] = []
    flaps, last_flap, late_frames = 0, -10**9, 0
    index = -1
    try:
        if camera:
            print(f"Switch to the game window. Starting in {args.countdown} s - press Esc to stop.")
            for remaining in range(args.countdown, 0, -1):
                print(f"  {remaining}...", flush=True)
                time.sleep(1)
            if args.press_start:
                output.press()
            camera.start(fps, limit)
            source = camera.frames(limit)
        started = time.monotonic()
        period = 1.0 / fps
        with torch.inference_mode():
            for jpeg in source:
                tick = time.perf_counter()
                index += 1
                history.append(decode_jpeg(jpeg, size, cfg.get("crop")))
                if len(history) < history_len:
                    probs.append(0.0)
                    continue
                prob = float(torch.sigmoid(model(frames_to_input([history[i] for i in range(0, history_len, stride)]))))
                probs.append(prob)
                fire = prob >= threshold and index - last_flap >= cooldown_frames
                if fire:
                    last_flap = index
                    flaps += 1
                    output.press()
                if camera:
                    late_frames += (time.perf_counter() - tick) > period
                    print(f"\r{time.monotonic() - started:6.1f}s  p={prob:4.2f}  flaps={flaps:4d}  {'FLAP' if fire else '    '}", end="", flush=True)
                    if escape_pressed():
                        print("\nEsc pressed - stopping.")
                        break
    except KeyboardInterrupt:
        print("\nStopped.")
    except RuntimeError as exc:
        print(f"\n{exc}")
    finally:
        if camera:
            camera.close()

    print()
    if args.replay:
        with (args.replay / "frames.csv").open(newline="", encoding="utf-8") as handle:
            hard = np.array([int(r["action"]) for r in sorted(csv.DictReader(handle), key=lambda r: int(r["frame_index"]))])
        precision, recall, f1 = prf(event_counts(np.array(probs), hard[:len(probs)], threshold, cooldown_frames))
        print(f"Replay: model flapped {flaps}x vs {int(hard.sum())} human presses; "
              f"precision {precision:.2f}, recall {recall:.2f}, F1 {f1:.2f} (+-1 frame tolerance)")
        print("Note: if this session was used for training, the score is optimistic.")
    else:
        print(f"Done: {index + 1} frames, {flaps} flaps.")
        if late_frames > 0.1 * max(index, 1):
            print(f"WARNING: {late_frames} frames took longer than {1000 / fps:.0f} ms to process; "
                  "decisions were delayed. Re-train and play with a lower --fps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())