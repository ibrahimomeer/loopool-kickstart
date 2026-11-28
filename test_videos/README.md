# Test videos

Recorded overhead footage used by the replay tests (`pytest -m replay`). The video files themselves are
**git-ignored**: the README's test footage came from public YouTube videos, which we may not be free to
redistribute. Tests that need a video **skip with a message** when it is missing.

| File | What it is |
|---|---|
| `demo.mp4` | The demo video. Static overhead camera, blue felt, all six pockets in view. 1920x1080, 59.94 fps, 203.6 s, with an AAC audio track. |
| `demo.events.json` | Ground truth for `demo.mp4` (shot times, potted balls). Added in Phase 4 after you confirm it. Tracked in git. |

Put new clips here as `<name>.mp4` and add `<name>.events.json` next to them.
