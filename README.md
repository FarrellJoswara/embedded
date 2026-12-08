# ESP32-S3 Flappy Bird Data Collector

This project records camera frames from a Seeed Studio XIAO ESP32S3 Sense over USB serial and labels each frame with Space or left mouse button presses. No Wi-Fi or SD card is needed. The game runs on the computer; the ESP32 sends camera images to the recorder.

## What you need

- Seeed Studio XIAO ESP32S3 Sense with its camera connected
- USB data cable
- Windows PC with Python 3
- Arduino IDE with the Espressif Arduino-ESP32 3.x board package

## Set up the board

1. Open `xiao_camera_ap/xiao_camera_ap.ino` in Arduino IDE.
2. Select **XIAO_ESP32S3** and the port for the board.
3. Upload the sketch. If upload does not start, hold **BOOT** while starting the upload and release it once uploading begins.
4. Leave the board connected by USB. The sketch sends 640×480 JPEG frames to the PC for recording.

## Set up the computer

Install Python 3, then install the serial library:

```powershell
py -m pip install pyserial
```

## Collect a session

From this project folder, run:

```powershell
py .\record_dataset.py --fps 15 --seconds 60
```

Keep the game visible to the camera and the game window active while you play. Press **Space** or left-click to flap. The recorder saves a JPEG frame and the inputs associated with it. Each run creates a new `datasets/session_...` folder containing:

- `frames/`: numbered JPEG images
- `frames.csv`: one row per image, including its action label
- `actions.csv`: input event timestamps and their assigned frame numbers
- `metadata.json`: recording settings and measured frame rate

The default target is 15 frames per second. To adjust duration or rate, use `--seconds` and `--fps` (supported target range: 1–30 FPS; actual speed depends on the board, USB connection, and computer). For example:

```powershell
py .\record_dataset.py --fps 10 --seconds 120
```

The recorder auto-detects the ESP32 serial port. If it cannot find it, pass the port explicitly, for example `--port COM3`.

## Share data

Give each collector the project files and access to the same camera board. Each person can create separate sessions on their computer, then send the resulting `datasets/session_...` folders to the person combining the data. Keep sessions separate so they can be reviewed or excluded individually.

Do not commit recorded images or generated datasets to this source repository. They can be large and should be transferred separately. The `.gitignore` excludes `captures/`, `datasets/`, and generated build/cache files.

## Optional: take a still photo

`capture_photo.py` saves a full-resolution camera JPEG to `captures/`:

```powershell
py .\capture_photo.py
```

