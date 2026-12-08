"""Request a JPEG from an ESP32-S3 camera over USB serial and save it locally."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


def find_port() -> str | None:
    if list_ports is None:
        return None
    for port in list_ports.comports():
        if port.vid == 0x303A or "ESP32" in (port.description or "").upper():
            return port.device
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture one photo from an ESP32 camera over USB serial.")
    parser.add_argument("--port", default=None, help="Serial port, e.g. COM3 (auto-detected by default)")
    parser.add_argument("--baud", type=int, default=921600, help="Serial speed (default: %(default)s)")
    parser.add_argument("--count", type=int, default=1, help="Number of photos to capture (default: %(default)s)")
    parser.add_argument("--fast", action="store_true", help="Use QVGA burst mode for high frame rate")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "captures",
        help="Folder for saved pictures (default: %(default)s)",
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="Capture timeout in seconds")
    args = parser.parse_args()
    burst_mode = args.fast and args.count > 1

    if serial is None:
        parser.error("pyserial is required. Install it with: py -m pip install pyserial")
    port = args.port or find_port()
    if not port:
        parser.error("No ESP32 serial port found. Connect the board or pass --port COM3.")

    try:
        # Keep DTR/RTS low so ESP32-S3 USB-Serial/JTAG does not boot into download mode.
        connection = serial.Serial()
        connection.port = port
        connection.baudrate = args.baud
        connection.timeout = 1
        connection.write_timeout = 5
        connection.dtr = False
        connection.rts = False
        connection.open()
        connection.dtr = False
        connection.rts = False
        with connection:
            # Opening USB serial can reset the board. Read any startup
            # diagnostics for up to two seconds, then queue the capture command.
            startup_deadline = time.monotonic() + 2
            startup_lines = []
            while time.monotonic() < startup_deadline:
                line = connection.readline().decode("ascii", errors="replace").strip()
                if line:
                    startup_lines.append(line)
                if line.startswith("READY"):
                    break
            for line in startup_lines:
                if line.startswith(("EXPOSURE", "Camera init failed", "READY")):
                    print(f"Board: {line}")
            connection.reset_input_buffer()
            if args.count < 1:
                parser.error("--count must be at least 1")
            if burst_mode:
                command = f"BURST {args.count}\n".encode("ascii")
            else:
                # Use the same VGA JPEG settings as the dataset recorder.
                command = f"STREAM 15 {args.count}\n".encode("ascii")
            connection.write(command)
            deadline = time.monotonic() + args.timeout
            total_bytes = 0
            started = time.perf_counter()
            for index in range(args.count):
                length = None
                while time.monotonic() < deadline:
                    line = connection.readline().decode("ascii", errors="replace").strip()
                    if line.startswith("JPEG "):
                        length = int(line.split(maxsplit=1)[1])
                        break
                    if line.startswith("ERROR "):
                        parser.error(f"Board reported: {line}")
                if length is None:
                    parser.error("Timed out waiting for the board. Check that the camera firmware is flashed.")
                image = connection.read(length)
                if len(image) != length or not image.startswith(b"\xff\xd8"):
                    parser.error(f"Incomplete or invalid JPEG received ({len(image)} of {length} bytes).")
                args.output_dir.mkdir(parents=True, exist_ok=True)
                if burst_mode:
                    filename = datetime.now().strftime(f"frame_%Y%m%d_%H%M%S_%f_{index:04d}.jpg")
                else:
                    filename = datetime.now().strftime("photo_%Y%m%d_%H%M%S_%f.jpg")
                destination = args.output_dir / filename
                destination.write_bytes(image)
                total_bytes += length
            elapsed = time.perf_counter() - started
    except (OSError, ValueError, serial.SerialException) as exc:
        parser.error(f"Serial capture failed on {port}: {exc}")

    if burst_mode:
        print(f"Saved {args.count} frames ({total_bytes:,} bytes) in {elapsed:.2f}s: {total_bytes / max(args.count, 1):,.0f} bytes/frame, {args.count / elapsed:.1f} FPS")
    elif args.count > 1:
        print(f"Saved {args.count} dataset-size photos ({total_bytes:,} bytes) to {args.output_dir.resolve()}")
    else:
        print(f"Saved {total_bytes:,} bytes to {destination.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
