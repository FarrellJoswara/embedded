"""Record timestamped camera frames and Space actions for training data."""

from __future__ import annotations

import argparse
import bisect
import csv
import ctypes
from datetime import datetime, timedelta
import json
from pathlib import Path
import platform
import threading
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

try:
    from pynput import keyboard
except ImportError:
    keyboard = None


def find_port() -> str | None:
    if list_ports is None:
        return None
    for port in list_ports.comports():
        if port.vid == 0x303A or "ESP32" in (port.description or "").upper():
            return port.device
    return None


def watch_inputs(
    stop: threading.Event,
    start_recording: threading.Event,
    stop_recording: threading.Event,
    events: list[tuple[int, str]],
    lock: threading.Lock,
) -> None:
    if platform.system() == "Windows":
        get_key_state = ctypes.windll.user32.GetAsyncKeyState
        keys = {"space": 0x20, "escape": 0x1B}
        previous = {name: False for name in keys}
        while not stop.is_set():
            now = time.perf_counter_ns()
            for name, virtual_key in keys.items():
                down = bool(get_key_state(virtual_key) & 0x8000)
                if down and not previous[name]:
                    if name == "space":
                        with lock:
                            events.append((now, name))
                        start_recording.set()
                    else:
                        stop_recording.set()
                previous[name] = down
            time.sleep(0.001)
        return

    # macOS / Linux (X11): global key listener via pynput.
    space_down = False

    def on_press(key) -> None:
        nonlocal space_down
        now = time.perf_counter_ns()
        if key == keyboard.Key.space:
            if space_down:  # ignore key auto-repeat
                return
            space_down = True
            with lock:
                events.append((now, "space"))
            start_recording.set()
        elif key == keyboard.Key.esc:
            stop_recording.set()

    def on_release(key) -> None:
        nonlocal space_down
        if key == keyboard.Key.space:
            space_down = False

    with keyboard.Listener(on_press=on_press, on_release=on_release) as key_listener:
        while not stop.is_set():
            time.sleep(0.01)
        key_listener.stop()


def print_progress(received: int, total: int, started: float) -> None:
    width = 30
    fraction = received / total
    filled = int(width * fraction)
    elapsed = time.monotonic() - started
    rate = received / elapsed if elapsed > 0 else 0.0
    remaining = (total - received) / rate if rate > 0 else 0.0
    bar = "#" * filled + "-" * (width - filled)
    print(
        f"\rRecording [{bar}] {fraction:6.1%}  {received}/{total} frames  "
        f"{timedelta(seconds=int(elapsed))} elapsed  "
        f"about {timedelta(seconds=int(remaining))} left",
        end="",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture camera frames and label them with Space presses."
    )
    parser.add_argument("--port", help="Serial port, e.g. COM3 or /dev/cu.usbmodem1101 (auto-detected by default)")
    parser.add_argument("--fps", type=int, default=15, help="Target capture rate, 1–30 (default: %(default)s)")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=float, help="Recording duration in seconds")
    duration.add_argument("--minutes", type=float, help="Recording duration in minutes")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "datasets",
        help="Folder for dataset sessions (default: %(default)s)",
    )
    args = parser.parse_args()
    duration_seconds = (
        args.seconds if args.seconds is not None
        else args.minutes * 60 if args.minutes is not None
        else 30.0
    )

    if serial is None:
        parser.error("pyserial is required. Install it with: python3 -m pip install pyserial")
    if platform.system() != "Windows" and keyboard is None:
        parser.error("pynput is required on this platform. Install it with: python3 -m pip install pynput")
    if args.fps < 1 or args.fps > 30 or duration_seconds <= 0:
        parser.error("--fps must be 1–30 and recording duration must be positive")
    port = args.port or find_port()
    if not port:
        parser.error("No ESP32 serial port found. Connect the board or pass --port (e.g. COM3 or /dev/cu.usbmodem1101).")

    count = max(1, round(args.fps * duration_seconds))
    session = args.output_dir / datetime.now().strftime("session_%Y%m%d_%H%M%S")
    frames_dir = session / "frames"
    frames_dir.mkdir(parents=True, exist_ok=False)
    frame_rows: list[tuple[int, int, str]] = []
    events: list[tuple[int, str]] = []
    lock = threading.Lock()
    stop = threading.Event()
    start_recording = threading.Event()
    stop_recording = threading.Event()
    listener = threading.Thread(
        target=watch_inputs,
        args=(stop, start_recording, stop_recording, events, lock),
        daemon=True,
    )
    stopped_early = False

    try:
        with serial.Serial(port, 921600, timeout=1, write_timeout=5) as connection:
            time.sleep(2)  # Opening the XIAO USB serial port can reset the board.
            connection.reset_input_buffer()
            listener.start()
            print(f"Ready. Focus the game window, then press Space to start recording {count} frames at {args.fps} FPS.")
            print("Press Esc at any time to stop and save the frames collected so far.")
            try:
                while not start_recording.wait(timeout=0.05):
                    if stop_recording.is_set():
                        frames_dir.rmdir()
                        session.rmdir()
                        print("Cancelled before recording started; no session was saved.")
                        return 0
            except KeyboardInterrupt:
                frames_dir.rmdir()
                session.rmdir()
                print("Cancelled before recording started; no session was saved.")
                return 0
            recording_started = time.monotonic()
            print("Starting. Space presses are recorded; other keys are ignored.")
            connection.write(f"STREAM {args.fps} {count}\n".encode("ascii"))
            deadline = recording_started + duration_seconds + 30
            print_progress(0, count, recording_started)
            try:
                for index in range(count):
                    if stop_recording.is_set():
                        stopped_early = True
                        break
                    length = None
                    while time.monotonic() < deadline:
                        line = connection.readline().decode("ascii", errors="replace").strip()
                        if line.startswith("JPEG "):
                            length = int(line.split(maxsplit=1)[1])
                            break
                        if line.startswith("ERROR "):
                            parser.error(f"Board reported: {line}")
                        if stop_recording.is_set():
                            stopped_early = True
                            break
                    if length is None:
                        if stopped_early:
                            break
                        parser.error(f"Timed out after receiving {index} of {count} frames.")
                    arrived_ns = time.perf_counter_ns()
                    image = connection.read(length)
                    if len(image) != length or not image.startswith(b"\xff\xd8"):
                        parser.error(f"Incomplete JPEG at frame {index}: received {len(image)} of {length} bytes.")
                    filename = f"{index:06d}.jpg"
                    (frames_dir / filename).write_bytes(image)
                    frame_rows.append((index, arrived_ns, filename))
                    print_progress(index + 1, count, recording_started)
                    if stop_recording.is_set():
                        stopped_early = True
                        break
            except KeyboardInterrupt:
                stopped_early = True
            if stopped_early and len(frame_rows) < count:
                print("\nStopping the camera stream and saving this partial session...")
                connection.write(b"STOP\n")
                stop_deadline = time.monotonic() + 1.5
                while time.monotonic() < stop_deadline:
                    if connection.readline().decode("ascii", errors="replace").strip() == "STOPPED":
                        break
            stopped_early = stopped_early and len(frame_rows) < count
            print()
    except (OSError, ValueError, serial.SerialException) as exc:
        parser.error(f"Serial recording failed on {port}: {exc}")
    finally:
        stop.set()
        if listener.is_alive():
            listener.join(timeout=1)

    with lock:
        captured_events = sorted(events)
    if not frame_rows:
        frames_dir.rmdir()
        session.rmdir()
        print("No camera frames were received, so no session was saved.")
        return 0
    frame_times = [row[1] for row in frame_rows]
    actions_by_frame: dict[int, list[str]] = {}
    assigned_events: list[tuple[int, str, int | None]] = []
    for event_time, action in captured_events:
        frame_index = bisect.bisect_right(frame_times, event_time) - 1
        if frame_index < 0 or frame_index >= len(frame_rows):
            assigned = 0 if frame_index < 0 and frame_rows else None
        else:
            assigned = frame_index
        if assigned is not None:
            actions_by_frame.setdefault(assigned, []).append(action)
        assigned_events.append((event_time, action, assigned))

    with (session / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "host_monotonic_ns", "filename", "action", "inputs"])
        for index, timestamp, filename in frame_rows:
            inputs = actions_by_frame.get(index, [])
            writer.writerow([index, timestamp, filename, int(bool(inputs)), "|".join(inputs)])

    with (session / "actions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["host_monotonic_ns", "input", "frame_index"])
        for timestamp, action, frame_index in assigned_events:
            writer.writerow([timestamp, action, "" if frame_index is None else frame_index])

    elapsed = (frame_times[-1] - frame_times[0]) / 1e9 if len(frame_times) > 1 else 0
    actual_fps = (len(frame_times) - 1) / elapsed if elapsed > 0 else 0
    metadata = {
        "requested_fps": args.fps,
        "requested_duration_seconds": duration_seconds,
        "stopped_early": stopped_early,
        "actual_fps": round(actual_fps, 2),
        "frame_count": len(frame_rows),
        "resolution": "640x480",
        "jpeg_quality": 24,
        "action_inputs": ["space"],
        "action_mapping": "Each Space event is assigned to the latest frame at or before it; events before the first frame are assigned to frame 0.",
        "frame_timestamp": "Host monotonic clock at receipt of the JPEG frame header.",
    }
    (session / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    prefix = "Stopped early. Saved" if stopped_early else "Saved"
    print(f"{prefix} {len(frame_rows)} frames at {actual_fps:.1f} FPS to {session.resolve()}")
    if actual_fps + 0.5 < args.fps:
        print(f"Measured rate was below target {args.fps} FPS; lower --fps or use a smaller frame size.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())