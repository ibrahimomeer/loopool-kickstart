# Loopool

**A pool hall's fair queue, and a camera referee that follows every ball.**

![The bar TV during a game: the camera's top-down picture after a shot, the groups and balls potted, the call and the score](screenshots/hero.png)

**Overall Second Place** at the UBC eProjects LOOP Hackathon, Vancouver, November 2026 (the story of the first version, and what this rebuild changed, is in [CHANGELOG.md](CHANGELOG.md)).

In most bars the pool queue is coins on the rail or a name on a chalkboard, and arguments about who hit what are settled by whoever is loudest. Loopool replaces both:

- **A fair queue.** Players scan the QR code on the bar TV, put their name on the board from their phone and get an email when their table is free. They check in with one tap. The bar chooses how games are matched: **skill matched** (the default: the waiting players with the closest ratings play each other, and nobody waits past a limit), **winner stays on**, or **round robin**.
- **A camera referee.** A camera above the table is followed ball by ball. Every shot is measured (which ball was hit first, what went in, the cue ball's speed and path, a rough read of spin), turned into a 0-100 score, and the rules do the rest: turns, solids and stripes, fouls, ball in hand, the winner. When the camera is unsure of a foul, play pauses and both players vote; staff settle disagreements and can undo any call.
- **Ratings.** Glicko-2: new players are marked provisional until the system has settled on their level, and the board shows each side's chance of winning.
- **For the bar.** A TV with the live game and the camera's picture after each shot, a counter tablet, a bar app (profile, events, queue mode, camera set-up), and "Ask the referee": a language model that answers rules and queue questions from the house rules and the live board. The model only writes words: it never decides a foul, a pot, a score or a rating.

## Screens

| Screen | Address | Used by |
|---|---|---|
| Player app | `/#play` (the QR code opens `/#mobile&bar=home`) | Players, on their phone: name and email, then Home (the best bar right now, your rating and games), a bar's page, **Join the queue**, your place and the wait, the live game, check-in, foul votes, the result. |
| Bar app | `/#bar` | Owners and staff, on a tablet or phone: register the bar once, then Start a game (by hand, from the queue, or with the camera), events, the queue mode, the counter tablet's tools. |
| Bar TV | `/#tv` (or **Open the bar TV** in the bar app) | The screen above the bar. |
| Calibration | `/calibrate` | Once per table: click the four corners of the cloth. |

| Join from the phone | A shot, called by the camera | A disputed foul | Counter tablet | Camera set-up |
|---|---|---|---|---|
| ![Join](screenshots/phone-join.png) | ![Shot](screenshots/phone-live-shot.png) | ![Foul review](screenshots/phone-foul-review.png) | ![Tablet](screenshots/counter-tablet.png) | ![Camera](screenshots/camera-setup.png) |

## How it works

```
camera ─► detect balls ─► track them ─► shot events ─► rules + score ─► SQLite ─► REST + WebSocket ─► phones, TV, tablet
(a table's   (classical or    (Kalman,     (first contact,   (pure Python:      (one         (the same JSON for      │
 recording)   YOLO, no model   identities)  pots, cushions,   turns, fouls,      transaction  every screen)           │
              needed)                        speed, spin)      reviews, ratings) per request)                        ▼
                                                                                      a language model, optional: tips, commentary,
                                                                                      "Ask the referee" (words only, in the background)
```

- **Vision** (`loopool/vision`): a homography maps the picture to table centimetres; a detector finds the balls (the default classical detector needs no model; YOLO weights can be swapped in); a tracker follows them and names them (colours and the opening rack); the shot logic finds each stroke and measures it. Everything is deterministic, and replay tests on a recorded demo game check it.
- **Rules and queue** (`loopool/domain`, `loopool/queue`, `loopool/ratings`): pure Python. The rules were proven against recordings of the original JavaScript engine (224 requests across 14 flows, field for field).
- **Server** (`loopool/api`): FastAPI. `POST /api/pool/{action}` for actions, `GET /api/state`, `WS /ws` for pushes, the camera and calibration APIs. State lives in SQLite; every request is one transaction.
- **The language model** (`loopool/llm`): optional, through OpenRouter. Nothing it writes is read back as data, and with no key or no network the system behaves exactly as without it.

## Run it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env                       # fill in only what you need; .env is git-ignored
.venv/bin/uvicorn loopool.main:app --port 8000
```

Open http://localhost:8000. To see a venue with something in it: `python scripts/seed_demo.py` fills it with made-up players, results and a queue.

To have the camera follow a game, give a table a recording and a calibration (open the bar app, **Start a game**, **Set up the camera**), then start a match and press **Start the camera**. A recording is the only picture source for now: see Limits.

### Settings (`.env`)

| Setting | What it does |
|---|---|
| `STAFF_PIN` | The PIN for staff and bar actions (start or end a match, undo, edit the bar, set the queue mode, start the camera). The app asks for it when needed. **Set it before putting the server on a network:** with it empty, anyone who can reach the server can do these things (the log says so at start-up). |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | The language model for tips, commentary and "Ask the referee". Empty: no model, no words, nothing else changes. |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`, `SMTP_SECURITY` | Email to players (your table is ready; vote on a foul; confirm a result), with buttons that link back to the server. Empty `SMTP_HOST`: no email, and the same messages show in the app. |
| `PUBLIC_BASE_URL` | The address people reach the server at: used in links in emails and in the QR code. |
| `DATABASE_URL`, `DATA_DIR` | Where the venue (SQLite by default) and the tables' calibration and snapshots are kept. |
| `DETECTOR`, `YOLO_MODEL_PATH`, `BALL_SET` | The ball detector, and which colours are which numbers on your tables. |
| `RATING_TAU`, `RATING_PROVISIONAL_RD`, `RATING_PERIOD_DAYS` | Glicko-2 tuning. |

Put the server behind HTTPS in a real venue: players' passwords are sent once, to make an account or log in (the server keeps only a salted scrypt hash, and the phone keeps a token instead of the password).

## Rules

- **8-ball:** the table is open until someone legally pots a ball, which sets solids or stripes. Pot your own ball without a foul and you keep shooting. Fouls (scratch, no ball hit, wrong ball first) give the other player ball in hand, and a shot where no ball reaches a cushion after contact goes to a vote. The 8 wins only after your group is cleared; early, or on a foul, it loses. The 8 potted on the break is respotted.
- **9-ball and 10-ball:** the lowest ball on the table must be hit first. Pot something without a foul and you keep shooting; the 9 (or 10) potted without a foul wins; on a foul it comes back and the other player has ball in hand.
- **Uncertain calls:** a foul the camera is less than 80% sure of pauses play; both players vote on their phones; staff decide a disagreement. A player can flag the last shot to open the same review.
- **Scoring a shot (0-100):** the pot, where the cue ball ends up, and the difficulty (all measured from the shot's geometry); a foul caps it at 10.
- **Queue:** skill matched, winner stays on (at most 3 in a row while others wait) or round robin, chosen in the bar app; 3 minutes to check in when called.
- **Ratings:** Glicko-2, 1500 to start; only games on a camera table count.

## Limits

- **Picture sources are recordings only.** A live camera needs the ball detector to keep up with the stream (the classical detector takes about 40 ms a frame; a camera sends 60 a second), and a "motion gate" that detects rarely while the table is still. That is not built. Use a recording, or replay saved detections.
- The camera follows a table's game in the type it was started for (8-ball: 16 balls); change the game type and restart the camera. A camera does not restart itself when the server restarts.
- Spin is an estimate with low confidence (a few degrees of path deflection at this frame rate), and the score's thresholds are a first guess to be tuned on real play. The demo's shot list is a draft that a person should confirm.
- Not checked by the camera: double hits and balls touched by hand. Staff decide those.
- The language model is only tried against stand-in servers in the tests and on a developer's machine, and no model name has been checked against the live OpenRouter list: set `OPENROUTER_MODEL` yourself.
- One server process per venue (a lock makes requests take turns; there is no clustering).

## What's in this repository

| Path | What it is |
|---|---|
| `loopool/` | The Python package: `vision`, `domain` (rules, venue, scoring), `queue`, `ratings`, `db`, `api`, `camera`, `llm`, `notify`. |
| `web/` | The app: `index.html`, `css/`, `js/`, and the calibration page. No build step. |
| `tests/` | The tests: unit, golden (against the original engine), API, and replay on the demo video. |
| `test_videos/` | The demo footage's calibration, detections and labels (the video itself is not committed). |
| `scripts/` | `replay.py` (replay a video through the pipeline) and `seed_demo.py` (made-up demo data). |
| `API.md` | Every endpoint, action and parameter. |
| `DEVELOPMENT.md` | How to work on it: commands, each part of the pipeline, how it is tested. |
| `CHANGELOG.md` | The rebuild, phase by phase, and the history of the first version. |
| `screenshots/`, `hackathon/` | The screens, and the award certificate. |

## Team

Loopool was built by Nick Lian, Nic Saunders, Ava Soh and Ibrahim Tekkanat at the UBC eProjects LOOP Hackathon, November 2026, and rebuilt on a computer-vision backend afterwards.

## Built with, and outside services

- **Python**: FastAPI, SQLModel (SQLite), OpenCV, NumPy and SciPy, supervision, and optionally Ultralytics YOLO for detection (AGPL-3.0). Tests use pytest; style is checked with ruff.
- **OpenRouter** (optional) for the language model; **an SMTP server of your choice** (optional) for email.
- **Google Fonts** (Big Shoulders, Gochi Hand, Instrument Sans, IBM Plex Mono) and **qrcodejs** from cdnjs for the QR code, both loaded by the page.
- **Test footage**: public YouTube videos used to develop and test the referee, "Pool Drill 8 - Overhead View" and other drills from The Billiard Room by Jason Creglia, and "8 Ball Lesson - GoPro top view runout breakdown" from Misha's Billiards. A few still frames appear in the screenshots; the videos themselves are not included here.
- AI coding assistants helped write and test the code.
