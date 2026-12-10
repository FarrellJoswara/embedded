# Training and running the Flappy Bird model

The model is trained by **behaviour cloning**: it looks at the last 3 camera frames (so it can see
motion) and predicts "did the human press Space on this frame?". Training reads the sessions that
`record_dataset.py` writes (`frames/`, `frames.csv`, `actions.csv`, `metadata.json`).

## Setup (once)

```powershell
py -m pip install -r requirements-ml.txt
```

## 1. Collect data

Use the camera exactly as it will be used for play: same board, same position, same game. Then record
several sessions (see `README.md`). Merge collectors' `data/<name>` branches so everything is under `datasets/`.

Rough guide: 10 min is enough to check the pipeline works; **30-60+ minutes across several sessions**
(different camera nudges, brightness, good and bad runs) is what a decent player needs.
Aim for the game to fill most of the camera view.

## 2. Train

```powershell
py .\train_model.py
```

* Uses every `datasets/session_*` folder. With 5+ sessions, ~20% are held out whole; with fewer, the last
  20% of each session is held out.
* Prints per-epoch **event-level F1** on held-out data: a predicted flap counts as correct if a real press
  is within +-2 frames. The best epoch is saved to `models/flappy.pt`, along with the tuned flap
  threshold and a cooldown (minimum time between flaps, learned from how fast you actually tapped).
* A GPU makes this several times faster, but CPU is fine for a few thousand frames.
* Useful flags: `--epochs 40`, `--stack 4`, `--width 128 --height 96` (faster), `--val-sessions session_A session_B`.

## 3. Test without the game

```powershell
py .\play_model.py --checkpoint models\flappy.pt --replay datasets\session_YYYYMMDD_HHMMSS
```

Runs the model over a recorded session and compares its flaps to the human's. Use a session that was
**not** used for training, otherwise the score is optimistic.

## 4. Play for real

```powershell
py .\play_model.py --checkpoint models\flappy.pt
```

You get a 5 s countdown to click the game window, then the model presses Space (via Windows `SendInput`)
based on what the camera sees. **Press Esc to stop.** Add `--press-start` to have it send the first Space,
or `--output dry-run` to watch the probabilities without pressing anything. Stop the game from stealing
focus (e.g. don't leave a terminal in front), because keystrokes go to the focused window.

## Tips if it plays badly

* Check `captures/` test photos: is the bird/pipes clearly visible? Reduce monitor glare/brightness.
* If it flaps too often, raise `--threshold`; too rarely, lower it. Try `--cooldown 0.3`.
* If the log warns that frames took too long, retrain/play at a lower `--fps` (record at that rate too).
* Collect more data, especially near pipes and crashes. A model cloned from human play only knows the
  situations the human showed it, so recover-from-mistake examples help a lot.
* The training sessions must be recorded at about the FPS you play at (the model infers speed from frame
  spacing). The checkpoint stores the training FPS and play uses it automatically.