# Flappy Bird ESP32 Data Collector

This project records 640×480 camera frames from a Seeed Studio XIAO ESP32S3 Sense over USB. It saves Space presses beside the frame they belong to. It needs no Wi-Fi or SD card.

## Project files

```text
embedded/
├── README.md
├── platformio.ini             # PlatformIO build and upload settings
├── record_dataset.py          # Record game frames and input labels
├── capture_photo.py           # Save one full-resolution still photo
├── xiao_camera_ap/
│   └── xiao_camera_ap.ino     # Camera firmware to flash onto the ESP32
├── usb_keyboard_output.h      # ESP32 keyboard output for later model control
├── usb_keyboard_test/
│   └── usb_keyboard_test.ino  # Sends a harmless F13 test key
└── verify_usb_keyboard.py    # Checks that Windows receives the F13 key
```

Recorded sessions are saved under `datasets/`. They are intentionally kept out of the default branch and committed from each collector's own branch.

## What each collector needs

- The same Seeed Studio XIAO ESP32S3 Sense camera board, connected by a USB data cable
- A Windows PC with Python 3
- Arduino IDE
- Internet access once to install Arduino's ESP32 board support and Python's `pyserial` package

## Flash the camera sketch

Do this once on each PC that will use the board, or whenever the camera firmware needs to be restored.

1. Connect the XIAO ESP32S3 Sense to the PC with a USB data cable. A charge-only cable will not work.
2. Start Arduino IDE.
3. Open **File → Preferences**. In **Additional boards manager URLs**, add Espressif's stable ESP32 package URL if it is not already listed: `https://espressif.github.io/arduino-esp32/package_esp32_index.json`. If other URLs are already there, separate entries with commas. Click **OK**.
4. Open **Tools → Board → Boards Manager…**. Search for `esp32` and install the package named **esp32 by Espressif Systems**, version 3.x.
5. In Arduino IDE, choose **File → Open…** and open `xiao_camera_ap/xiao_camera_ap.ino` from the project folder. Do not open the folder by itself.
6. Choose **Tools → Board → esp32 → XIAO_ESP32S3**. If that entry is not available, reopen Boards Manager and confirm the Espressif `esp32` package finished installing.
7. Open **Tools → USB Mode** and select **Hardware CDC and JTAG**.
8. Open **Tools → PSRAM** and select **OPI PSRAM**. This setting is required for the camera's image buffers.
9. Choose **Tools → Port** and select the port that appeared when you plugged in the XIAO. If you are unsure which one it is, unplug the board, look at the port list, plug it back in, and choose the new port.
10. Click the **Upload** arrow near the top of Arduino IDE. Wait for the bottom status area to say `Done uploading`.
11. If upload gets stuck at `Connecting...`, hold the board's **BOOT** button, click **Upload**, and release **BOOT** as soon as `Connecting...` appears. Wait for `Done uploading`.
12. Leave the board plugged in. Close Arduino IDE's Serial Monitor if it is open; only one program can use the serial port at a time.

The sketch keeps automatic exposure, gain, and white balance enabled, with darker exposure and image-brightness compensation for bright monitor screens. Dataset recording uses 640×480 JPEG frames; still-photo settings are restored after each stream.

If you already flashed an earlier copy of the sketch, upload the current `xiao_camera_ap.ino` again. The updated firmware understands the stop command used to end a recording early.

### Alternative: use PlatformIO

Use this path instead of Arduino IDE if you prefer PlatformIO. The included `platformio.ini` selects the XIAO ESP32S3 board and builds the camera sketch in `xiao_camera_ap/`. PlatformIO uses the `seeed_xiao_esp32s3` board identifier for this board.

1. Install **Visual Studio Code**.
2. In Visual Studio Code, open **Extensions** from the left sidebar. Search for **PlatformIO IDE** by PlatformIO and click **Install**.
3. Restart Visual Studio Code when it asks. Open the downloaded `embedded` project folder with **File → Open Folder…**. Select the folder that contains `platformio.ini`; do not open only the `xiao_camera_ap` subfolder.
4. Wait for PlatformIO to finish its first-time setup and download the Espressif platform. This can take several minutes.
5. Connect the XIAO ESP32S3 Sense with a USB data cable. Close any Arduino Serial Monitor or other program using the board's COM port.
6. In the PlatformIO icon in the left sidebar, open **Project Tasks → env:xiao_esp32s3 → General → Upload**. Wait for the terminal to report success.
7. If upload remains at `Connecting...`, hold the board's **BOOT** button, start **Upload** again, and release **BOOT** when the connection attempt begins.

The same upload can be started in the PlatformIO terminal from the project folder:

```powershell
pio run -e xiao_esp32s3 -t upload
```

If automatic port detection fails, specify the board's port:

```powershell
pio run -e xiao_esp32s3 -t upload --upload-port COM3
```

Use the Arduino IDE steps above or the PlatformIO steps here; both upload the same camera firmware. Keep the port closed in the IDE after the upload so `record_dataset.py` can use it.

## Set up Python

Open PowerShell and move into the project folder. Replace the example path with the folder where you cloned or extracted this repository:

```powershell
cd C:\path\to\embedded
py -m pip install pyserial
```

The install command is needed once on each PC. The recorder watches Windows' global keyboard state, so it currently requires Windows.

## Record data

Put the camera in front of the game screen. Make the game large and clear in the camera view, and keep the game window active. Start a recording from PowerShell in the project folder:

```powershell
py .\record_dataset.py --fps 15 --minutes 10
```

The recorder opens the ESP32 serial port and displays `Ready`. Focus the game window and press **Space** once when you are ready to begin. That first Space press starts the timer and is included as an action. The recorder then shows a live progress bar while it saves frames to a new folder under `datasets/`. During recording, press **Space** to flap. Space presses are labeled; mouse clicks and other keys are ignored. Each press is assigned to the most recently received frame at or before the press time. If the first press arrives before the first image, it is assigned to frame 0.

Press **Esc** at any time to stop early. The recorder asks the ESP32 to stop, then saves the partial session, including its images, `frames.csv`, `actions.csv`, and `metadata.json`. **Ctrl+C** also stops and saves while the frame stream is running. If you stop before any image arrives, the empty session is removed.

For clearer training frames, point the camera squarely at the screen and move it closer until the game fills most of the camera view. The sample frames in this repository show the screen taking up only part of the image and at a steep angle. Lower the monitor brightness if the game area looks washed out. Check a test photo before recording a long session.

### Recording options

- `--fps`: target number of frames per second. Default is 15. You can request 1 through 30; the actual rate depends on the PC, USB connection, and board.
- `--minutes`: recording duration in minutes. For example, `--minutes 10` records for about ten minutes.
- `--seconds`: alternative duration in seconds. Use this for short trials, such as `--seconds 20`. Do not use `--minutes` and `--seconds` together.
- `--port`: serial port name if automatic detection does not find the board, for example `--port COM3`.
- `--output-dir`: where session folders are saved. The default is this project's `datasets` folder.

Examples:

```powershell
# 10 minutes at 15 frames per second
py .\record_dataset.py --fps 15 --minutes 10

# 2 minutes at 10 frames per second
py .\record_dataset.py --fps 10 --minutes 2

# 20-second test using COM3
py .\record_dataset.py --fps 5 --seconds 20 --port COM3
```

If no duration is provided, the recorder runs for 30 seconds. Each session contains `frames/` (JPEG images), `frames.csv` (one label row per image), `actions.csv` (input timestamps and assigned frame numbers), and `metadata.json` (recording settings and measured rate).

## Put your collection on your own branch

Each collector should use a separate branch so their sessions can be reviewed and merged independently. The repository owner must first give each collector **write access** to this GitHub repository. If they do not have write access, they can fork the repo and push the branch to their fork instead.

Run these commands once in PowerShell, replacing `alex` with your name or initials:

```powershell
git clone https://github.com/FarrellJoswara/embedded.git
cd embedded
git switch -c data/alex
```

Flash the camera sketch, install `pyserial`, and record one or more sessions as described above. Then save and push the data from that branch:

```powershell
git add .\datasets\session_YYYYMMDD_HHMMSS
git commit -m "Add Alex gameplay data"
git push -u origin data/alex
```

Replace the example session folder with the actual folder name printed by the recorder. Keep each recording in its own `session_...` folder. For later recordings, stay on the same personal branch, record again, and repeat the `git add`, `git commit`, and `git push` commands. Do not push personal data directly to `main`.

The `datasets/` folder is not ignored, so these commands include the image files on that branch. Before recording many hours, check that the session sizes are reasonable for GitHub. Do not use `git add .` if you have other files you do not want to share.

## Optional: take a test photo

With the camera firmware flashed and Arduino Serial Monitor closed, run:

```powershell
py .\capture_photo.py
```

The photo is saved under `captures/` at the same 640×480 resolution and JPEG setting used for dataset frames. This makes it a quick way to check the camera view before collecting data. Use `--count 5` to save five test frames.

The test-photo command waits briefly for the board to restart, then transfers a 640×480 frame. Dataset recording uses the same frame size and JPEG setting so its images match the test photo.
