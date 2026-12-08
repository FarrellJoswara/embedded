"""Listen for the harmless F13 test key sent by usb_keyboard_test.ino."""

import argparse
import ctypes
from ctypes import wintypes
import time


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Windows received the ESP32 F13 HID test key.")
    parser.add_argument("--timeout", type=float, default=20, help="Seconds to wait (default: %(default)s)")
    args = parser.parse_args()
    user32 = ctypes.windll.user32
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
    user32.PeekMessageW.restype = wintypes.BOOL
    vk_f13 = 0x7C
    if not user32.RegisterHotKey(None, 1, 0, vk_f13):
        parser.error("Could not register the harmless F13 test hotkey.")
    deadline = time.monotonic() + args.timeout
    message = wintypes.MSG()
    print("Waiting for the ESP32 F13 test key...")
    try:
        while time.monotonic() < deadline:
            if user32.PeekMessageW(ctypes.byref(message), None, 0x0312, 0x0312, 1):
                print("PASS: Windows received the ESP32 USB keyboard event (F13).")
                return 0
            time.sleep(0.001)
        print("FAIL: F13 was not observed before the timeout.")
        return 1
    finally:
        user32.UnregisterHotKey(None, 1)


if __name__ == "__main__":
    raise SystemExit(main())
