#!/usr/bin/env python
"""Wrapper: `python scripts/replay.py test_videos/demo.mp4` (same as `python -m loopool.vision.replay`)."""

from loopool.vision.replay import main

if __name__ == "__main__":
    raise SystemExit(main())
