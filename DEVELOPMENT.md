# Development (new Python backend)

The README still describes the old n8n version until Phase 9 rewrites it. See [PLAN.md](PLAN.md) for the roadmap.

```bash
python3.12 -m venv .venv            # 3.11 or 3.12; PyTorch wheels (Phase 2) are safest there
.venv/bin/pip install -e ".[dev]"
cp .env.example .env                # fill in only what you need; .env is git-ignored
```

| Task | Command |
|---|---|
| Fast tests | `.venv/bin/pytest -m "not replay"` |
| All tests, incl. demo-video replay | `.venv/bin/pytest` |
| Lint / format | `.venv/bin/ruff check . && .venv/bin/ruff format loopool tests scripts` |
| Replay a video | `.venv/bin/python -m loopool.vision.replay test_videos/demo.mp4` |
| Run the server | `.venv/bin/uvicorn loopool.main:app --reload` |

Replay tests need `test_videos/demo.mp4` (not committed, see [test_videos/README.md](test_videos/README.md)); they skip with a message when it is missing.
