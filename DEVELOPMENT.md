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

## Calibrating a table (Phase 1)

```bash
.venv/bin/uvicorn loopool.main:app --port 8000      # then open http://localhost:8000/calibrate?table=T1
```

1. Enter a video file under `test_videos/` (or `data/`) and press **Use this video**.
2. Slide to a moment when nothing is over the table, click the four corners of the playing surface (where the inner cushion edges meet), drag to adjust. The top-down check shows what the pipeline will see.
3. **Save calibration** writes `data/calibration/T1.json`. Set `STAFF_PIN` in `.env` to require a PIN for saving.

The demo video's calibration is committed as `test_videos/demo.calibration.json` (7 ft table, 193 x 96.5 cm).

Draw the calibration over a video, without the server:

```bash
.venv/bin/python -m loopool.vision.debug_view test_videos/demo.mp4 \
    --calibration test_videos/demo.calibration.json --t 30 --t 120 --out out/        # PNGs
.venv/bin/python -m loopool.vision.debug_view test_videos/demo.mp4 \
    --calibration test_videos/demo.calibration.json --video out/debug.mp4 --step 6    # side-by-side video
```

## Ball detection (Phase 2)

```bash
# draw detections (circles + identity labels + the top-down map) over the demo video
.venv/bin/python -m loopool.vision.debug_view test_videos/demo.mp4 \
    --calibration test_videos/demo.calibration.json --detect classical --t 30 --t 150 --out out/

# score a detector against hand-verified frames (test_videos/demo.balls.json)
.venv/bin/python -m loopool.vision.evaluate test_videos/demo.mp4 \
    --calibration test_videos/demo.calibration.json --truth test_videos/demo.balls.json --detector classical
.venv/bin/python -m loopool.vision.evaluate ... --detector yolo --weights models/my-weights.pt --imgsz 1280 --conf 0.1
```

- `DETECTOR=classical` (default, no model needed) or `yolo` with `YOLO_MODEL_PATH`; `BALL_SET=standard|pink`.
- **Never load `.pt` weights from a source you don't trust: they are pickles and can run code.** `YoloDetector`
  scans every `.pt` first and refuses unsafe ones. To check a file yourself: `.venv/bin/python -I -m loopool.vision.weights path/to/model.pt`.
- Put downloaded weights in their own folder under `models/` (git-ignored).

## Tracking (Phase 3)

Detection is the slow stage (about 40 ms per 1080p frame), so detect once, cache, and iterate on tracking from the cache:

```bash
# detect every frame in parallel (~3 min for the 3-minute demo) and save the result
.venv/bin/python -m loopool.vision.detections test_videos/demo.mp4 \
    --calibration test_videos/demo.calibration.json --out out/demo.detections.json.gz --workers 6

# score the tracker (add --tracker bytetrack for the baseline; needs `pip install -e ".[compare]"`)
.venv/bin/python -m loopool.vision.evaluate_tracking test_videos/demo.detections.json.gz \
    --calibration test_videos/demo.calibration.json --tracker gated

# watch it: IDs, identities, velocity arrows and trails over the video
.venv/bin/python -m loopool.vision.debug_view test_videos/demo.mp4 --calibration test_videos/demo.calibration.json \
    --cache test_videos/demo.detections.json.gz --track --video out/tracks.mp4 --start 44 --end 58 --step 2
```

`test_videos/demo.detections.json.gz` (committed) is the detector's output for the demo video: ball coordinates and
labels, no pixels. The tracking replay tests run on it, so they need neither the video nor the detector.

## Shots (Phase 4)

A shot is found from the tracker's output: the cue ball leaves its spot fast, and the shot ends when everything has been still for 1.5 s. The record says which ball was hit first, what was potted (number, pocket, time), the cushions, the cue ball's path and speed, and a coarse spin estimate. All from the same detections cache as the tracker:

```bash
# print every shot, and score them against the ground-truth events file
.venv/bin/python -m loopool.vision.evaluate_shots test_videos/demo.detections.json.gz \
    --calibration test_videos/demo.calibration.json --events test_videos/demo.events.json --out out/shots.json

# a review video: only the stretch around each shot, with the cue ball's path, the ball it hit (yellow ring),
# cushion hits (dots) and pots (a red ring in the pocket, "POT 13")
.venv/bin/python -m loopool.vision.debug_view test_videos/demo.mp4 --calibration test_videos/demo.calibration.json \
    --cache test_videos/demo.detections.json.gz --track --shots out/shots.json --only-shots --step 3 \
    --video-out out/shots.mp4
```

In code: `ShotPipeline(GatedTracker(table))`, then `balls, finished = pipe.update(t, detections)` once per frame and `pipe.flush()` at the end of a recording. `ShotRecord.to_dict()` is JSON; `to_event_form(table)` is the shape of the old `/pool?action=shot&event=` hook.

`test_videos/demo.events.json` lists the real shots: when, which ball was hit first, what was potted and where. Its `status` field says it is a draft until you have confirmed it against the review video. Tests: `tests/vision/test_shots_sim.py` (end to end on the billiards simulator: pot, scratch, no-rail, bank, kick, thin cut, combination, ghost, hand nudge, arm dropout), `test_shot_events.py` and `test_shots_segmenter.py` (hand-built trajectories) and `tests/replay/test_demo_shots.py` (the whole demo).

## Rules and scoring (Phase 5a)

The rules are pure Python in `loopool/domain/`: no clock, no database, no network.

```python
from loopool.domain.rules.engine import GameSession, new_game
from loopool.domain.rules.adapters import shot_input_from_record

session = GameSession(new_game("8-ball", "Sam", "Lee", game_id="g1", now=0, table_name="Table 1"))
# shot_record is a ShotRecord from the camera pipeline
result = session.shot(shot_input_from_record(shot_record, table), now_ms)
result.game.to_public()  # the UI's own game shape
result.effects  # log lines, messages, "finished"
session.vote("champ", "accept", "Sam", now_ms)
session.staff_resolve("uphold", now_ms)
session.undo(now_ms)
```

Rule choices are `RuleOptions` (break 8, lowest ball first, no-rail, review threshold, undo depth); `RuleOptions.legacy()` is the old engine.
Tests: `tests/domain/test_golden.py` replays 27 games recorded from the ORIGINAL engine (`tests/domain/fixtures/old_engine_golden.json`;
`node tests/domain/fixtures/generate_golden.js` made it, once: the old engine goes in Phase 9, so do not regenerate it),
`test_rules.py` (the new options, reviews, votes, flags, confirm, staff, undo), `test_scoring.py` (the arithmetic and the
geometry judgements on hand-built shots) and `test_adapters.py`. `tests/replay/test_demo_shots.py` plays the demo video's
11 shots through the engine as a whole game.

## The server (Phase 5b)

```bash
.venv/bin/uvicorn loopool.main:app --port 8000      # then open http://localhost:8000/pool-app (the unchanged app)
```
Settings come from `.env` (see `.env.example`): `DATABASE_URL` (SQLite by default, `data/loopool.db`), `DATA_DIR`, `STAFF_PIN`,
`PUBLIC_BASE_URL` (the address in the links in messages). A new database starts as an empty venue with four tables; Table 1
is the camera table.

To see a game played by the camera: set Table 1's calibration and source on `/calibrate`, start a match, then replay a recording:

```bash
curl "localhost:8000/pool?action=start_match&table=T1&players=Lee,%20Sam&gameType=8"
curl -X POST localhost:8000/api/tables/T1/camera -H 'content-type: application/json' \
     -d '{"action": "start", "detections": "test_videos/demo.detections.json.gz", "speed": 8}'     # 8x video speed; omit for flat out
curl localhost:8000/api/tables/T1/camera            # off | running | finished | stopped | failed
```
(With `STAFF_PIN` set, add `-H "X-Staff-Pin: ..."`.) Leave out `detections` to detect balls in the recording live (slow).

The API: `GET /pool?action=...` (the old UI's), `POST /api/pool/{action}`, `GET /api/state`, `WS /ws?ticket=&player=`, `GET /act`,
`GET /api/tables/{id}/frame.jpg`. Tests: `tests/domain/test_golden_venue.py` replays 224 requests recorded from the ORIGINAL
engine (`node tests/domain/fixtures/generate_golden_venue.js` made them, once), `tests/db`, `tests/api`, `tests/camera` (on the
billiards simulator) and `tests/replay/test_demo_end_to_end.py` (the demo video through the whole stack).

## The language model, for words only (Phase 6)

Optional. Put `OPENROUTER_API_KEY` (and the model slug in `OPENROUTER_MODEL`) in `.env` and restart; leave the key empty and
there are simply no tips, no commentary and no "Ask the referee" (it says so), and nothing else changes. The model writes text
from facts this system gives it: a coaching tip and a TV commentary line after each shot (`tip` and `ai` on the shot, which the
unchanged UI already shows), and answers to `GET /api/ask?q=&ticket=` (also `/pool-ask`). It never decides a foul, a pot, a
score or a rating, and nothing it writes is read back as data.

```
loopool/llm/openrouter.py   the client: text or None, never raises, breaker after 3 failures in a row (60 s)
loopool/llm/tips.py         facts from a ShotRecord -> a tip          loopool/llm/commentary.py   facts from the game -> a line
loopool/llm/ask.py          house rules (from the constants and RuleOptions) + live board brief; the rate limit
loopool/llm/words.py        the background worker, and the only code that writes model text into the venue
```

To try it without a key or any network, run a stand-in server that speaks the chat-completions shape and point
`OPENROUTER_BASE_URL` at it (the tests do exactly that with `httpx.MockTransport`, and over a real socket in
`tests/llm/test_openrouter.py`). Tests: `tests/llm` (client, facts, words, and `test_no_influence.py`, which plays a game with
no model, a dead one and a hostile one and requires the same result), `tests/api/test_ask_api.py` and
`tests/replay/test_demo_llm.py` (the whole demo with the model down).

## Ratings (Phase 7)

Glicko-2: everyone starts at 1500 (RD 350, volatility 0.06) and a rating is "provisional" until its uncertainty (RD) is at or
below 110. Every finished *rated* game (Table 1, or a table with a camera running) updates both players at once; unrated games
move nothing. Time away makes a rating less sure again, in steps of one rating period. Change the numbers in `.env`
(`RATING_TAU`, `RATING_PROVISIONAL_RD`, `RATING_PERIOD_DAYS`); the starting values are the published defaults.

```python
from loopool.ratings import glicko2 as gl

winner, loser = gl.rate_game(
    gl.Rating(1500, 200, 0.06), gl.Rating(1400, 30, 0.06), winner_idle=0.0, loser_idle=3.0
)
gl.win_probability(winner, loser)  # the chance the first beats the second, both uncertainties included
gl.is_provisional(winner)  # RD above 110?
```

```
loopool/ratings/glicko2.py   the maths (pure functions)           loopool/ratings/scale.py    the number a screen shows
loopool/ratings/system.py    what the venue calls: Glicko2System (start values, rate a game, provisional, win chance)
```
The venue holds its rating system in `RuleOptions.ratings`; `tests/domain/legacy_elo.py` is the old Elo, used only by the golden
tests that prove the rest of the venue against the original engine. Tests: `tests/ratings` (the paper's worked example,
properties, a bisection cross-check), `tests/domain/test_ratings_venue.py` (a game, time away, undo, win chances),
`tests/api/test_ratings_api.py` and the rating tests in `tests/db/test_store.py` (restart, and an old database gaining its columns).

Changing the app page: edit `source/src/*.js`, then rebuild into a scratch folder and copy the page over (a plain
`node source/build.js` also rewrites the n8n workflow and its fragment, which go away in Phase 9):

```bash
node source/build.js /tmp/loopool-build && cp /tmp/loopool-build/index.html index.html && git checkout source/loopool-fragment.html
```
`tests/api/test_app_page.py` fails if the served page is not the one built from the current source.

## The queue (Phase 8)

Who plays whom is a venue setting: `skill_matched` (the default; closest ratings first, nobody waits past the limit),
`winner_stays` (the winner keeps the table, 3 in a row at most while anybody waits) or `round_robin` (next two names in order,
both leave after each game). Change it as staff (with `X-Staff-Pin` when `STAFF_PIN` is set):

```bash
curl -G localhost:8000/pool --data-urlencode action=queue_save --data-urlencode strategy=skill_matched \
     --data-urlencode maxWaitMin=15 -H "X-Staff-Pin: ..."
curl localhost:8000/api/state | python -m json.tool | grep -A12 queueRules      # what is set, and the choices
```
`maxWaitMin` (1 to 120) is the skill-matching limit and is remembered while another strategy is chosen. The state also carries
`nextUp` for each table in play (who is called next) and each ticket's `eta` is worked out from how long games here really take.

```
loopool/queue/base.py            Waiter, Seated and the QueueStrategy interface
loopool/queue/winner_stays.py    round_robin.py    skill_matched.py     the three strategies (pure functions of the waiting list)
loopool/queue/strategies.py      the settings, the registry and the validation        loopool/queue/eta.py   measured game lengths
```
`domain/lifecycle.py` asks the strategy in `settle` and `finish_game`. Tests: `tests/queue` (`test_strategies.py` the pure choices
and properties, `test_eta.py`, `test_venue_queue.py` the flows on a venue), and the golden test, which runs with winner stays on.
