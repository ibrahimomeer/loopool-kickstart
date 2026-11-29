#!/usr/bin/env python
"""Wrapper: `python scripts/seed_demo.py [--reset]` (same as `python -m loopool.seed`)."""

from loopool.seed import main

if __name__ == "__main__":
    raise SystemExit(main())
