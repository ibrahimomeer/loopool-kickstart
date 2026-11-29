# Test videos

Recorded overhead footage used by the replay tests (`pytest -m replay`). The video files themselves are
**git-ignored**: the README's test footage came from public YouTube videos, which we may not be free to
redistribute. Tests that need a video **skip with a message** when it is missing.

| File | What it is |
|---|---|
| `demo.mp4` | The demo video. Static overhead camera, blue felt, all six pockets in view. 1920x1080, 59.94 fps, 203.6 s, with an AAC audio track. |
| `demo.calibration.json` | The demo table's calibration (7 ft, corners fitted to the cushion edges). Tracked in git. |
| `demo.balls.json` | Hand-verified balls at t = 0, 30, 90, 150, 190 s (counts checked by eye; kinds checked at t=90). A draft: please re-check it with the debug view. Tracked in git. |
| `demo.detections.json.gz` | The detector's output for every frame of `demo.mp4` (ball positions in cm, identity guesses, occluder outlines). No pixels. The tracking replay tests run on it. Tracked in git. |
| `demo.events.json` | The shots in `demo.mp4`: start time, first ball hit, balls potted and their pockets, ball counts. **A draft** derived from the pipeline's output and spot-checked against the frames (the counts are independent: they are the detector's), to be confirmed by a person; its `status` field says so. Tracked in git. |

Put new clips here as `<name>.mp4` and add `<name>.events.json` next to them.
