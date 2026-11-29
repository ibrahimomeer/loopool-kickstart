# Loopool changelog

Loopool began as a hackathon project: one workflow in a no-code automation tool that served the app, kept the queue and the
rules, and asked an AI model to read photos of each shot. This file is the record of rebuilding it as a Python system with a
real computer-vision pipeline, and of the old system that came before. The old system is gone from the code; it lives on in
git history and in the notes below.

## The rebuild, phase by phase

| Phase | What it did |
|---|---|
| 0 | Python scaffold, settings, a replay harness for recorded video |
| 1 | Table calibration (homography), table geometry, a debug view and a calibration page |
| 2 | Ball detection (a classical detector needing no model, ball identity from colour, an optional YOLO wrapper), evaluated on labelled frames |
| 3 | Tracking: a Kalman-gated tracker, identity fusion, a ByteTrack baseline |
| 4 | Shot segmentation and physics events (first contact, pots, cushions, cue speed, a coarse spin estimate) |
| 5a | The rules engine (8-, 9- and 10-ball, fouls, reviews, undo) and shot scoring, as pure Python, proven against the old engine |
| 5b | The venue (queue, tables, results, staff actions), the SQLite store, the HTTP API and WebSocket, and cameras that replay recordings end to end |
| 6 | A language model for words only: coaching tips, commentary and "Ask the referee"; it decides nothing |
| 7 | Glicko-2 ratings (replacing Elo), with a provisional mark and win chances |
| 8 | Queue strategies: skill matched (default), winner stays on, round robin; waiting times from measured game lengths |
| 9 | The old system removed: the app is served from `web/` and talks to this server only (REST, WebSocket, a staff PIN), accounts use server-side password hashing and tokens, email goes by SMTP, the camera is set up from the bar app, README and API.md rewritten |

Each phase below (section 10) has what was built, how it was checked, the decisions made on the way and the limits left open.

## History: the first version

The first version won **Overall Second Place** (CAD $200 team cash prize) at the UBC eProjects × n8n LOOP Hackathon, held at
the UBC LIFE Building in Vancouver on November 14-15, 2026: a two-day build event run by UBC eProjects, powered by n8n and
Nebius, with an Investly sponsor track (theme: use n8n and AI to make work, learning or community systems more useful, human
and reliable). Teams of 1 to 4 had about 27 hours.

- Hackathon page: https://loop.devpost.com/ (rules: https://loop.devpost.com/rules, projects: https://loop.devpost.com/project-gallery)
- The submission: https://devpost.com/software/loopool, and the demo video: https://youtu.be/OconluBigy8
- The award certificate is in `hackathon/`. Built by Nick Lian, Nic Saunders, Ava Soh and Ibrahim Tekkanat.

**How that version worked.** One n8n workflow (56 nodes) served the app, kept the queue, rules and ratings in the workflow's
static data, sent emails through Gmail and answered "Ask the referee" with an AI agent. A browser page above each table
detected shots by frame differencing, uploaded six photos, and a vision model said which balls went in and which was hit first;
code turned that into a 0-100 score and applied the rules. It cost about 0.2 US cents a shot and every screen polled every 4 to
20 seconds, each poll one workflow execution.

**How the AI model was chosen.** A test inside the workflow cut 184 real shots from 10 public overhead pool videos, labelled
them frame by frame and ran them through six vision models (Claude Haiku 5.5, Claude Sonnet 5.5, GPT-6 Luna, GPT-6.1 Terra,
Gemini 3.1 Flash-Lite and Qwen3-VL Plus). Claude Haiku 5.5 was the most cost-effective: at least as accurate as models up to ten
times its price. Seeing that a ball dropped was the easy part; naming it was hard (from above a ball is about 20 pixels wide, so
the models go by colour), and telling the model the table's ball colours helped most. The test footage had almost no fouls, so
it showed that the AI rarely calls a foul that did not happen, not how well it catches real ones.

**What the rebuild replaced.** Reading stills with a model could miss fast or hidden moments, two requests within a tenth of
a second could overwrite each other, and state in a workflow's static data fits one venue. The new system measures every shot
from video, keeps state in SQLite, and uses a language model only for words.

---

# The plan and its record

What follows is the plan written before any code (about the system as it was then), with a results section added to each
phase as it was finished.

## 0. Summary

- The repo is **not** laid out the way the brief describes (no `table-camera.html`, `table-display.html`, `pool-state`/`pool-match`/`pool-action`/`pool-queue` webhooks, frontend app folder or tests). It is one 56-node n8n workflow plus one vanilla-JS single-page app built from `source/src/*`. Details in section 1.
- All game logic lives in **one file, `source/src/engine.js`** (771 lines), which runs both in the browser demo and inside an n8n Code node. That file is what gets ported to Python. The n8n side only adds an AI vision call and a 0-100 score rubric (`source/workflow-parts.js`).
- Apart from the shot photo, "Ask the referee", the bar-profile lookup and the camera upload, the UI talks to the backend through **one function** (`api()` in `app.js`, a `GET /pool?action=…` call that returns a "public state" JSON). I keep that JSON shape, so most of the UI survives untouched. The shot-replay map in the UI already expects real ball positions, which the CV pipeline will finally supply.
- I found **real bugs and security holes in the old code** (section 4), some of which need a rules decision from you. In particular: anyone can call `?action=reset` on a live venue and wipe it, and a ball potted on the 8-ball break can never be respotted.
- Section 12 lists **8 decisions I need from you** before Phase 0, and the dependencies I want approved.

---

## 1. What is actually in the repo

| Path | What it is |
|---|---|
| `source/src/engine.js` | Referee engine: queue, tables, 8/9/10-ball rules, fouls, foul review, undo, ratings, leaderboard, badges, bar profile, events, accounts. 771 lines of plain JS, no dependencies. |
| `source/workflow-parts.js` | Code-node bodies for the n8n workflow: request readers, email writer, AI shot prompt, **score rubric**, "Ask the referee" brief, commentator brief, bar-profile scraper. |
| `source/build.js` | Generates `pool-referee.n8n.json` and `index.html` from the sources. I rebuilt both in a scratch copy: **they are byte-identical to the checked-in files**, so `source/` is the truth and there is no hand-edited drift. |
| `source/src/{head.html, body.html, app.js, player.js, business.js, camera.js, script.js}` | The UI. `head.html` = CSS, `body.html` = markup, `app.js` = shell, TV, staff tablet, data layer; `player.js` = phone app; `business.js` = bar app; `camera.js` = camera page; `script.js` = scripted demo game. |
| `index.html`, `source/loopool-fragment.html`, `pool-referee.n8n.json` | Build outputs. |
| `API.md`, `README.md` | Docs (n8n-centric). |
| `screenshots/`, `hackathon/` | Images. Keep. |
| `test_videos/demo.mp4` (git-ignored) | **Updated after approval:** you replaced the original 640×360 / 29.97 fps / 5 MB `demo-video` with a **1920×1080, 59.94 fps, 203.6 s, 29 MB** copy of the same footage (H.264 + AAC audio). Static overhead camera, blue felt, all six pockets visible, balls ~50 px wide with numbers readable, no hands in the frames I sampled. It looks like a practice drill with a few shots. The table looks like a roughly 7-ft bar table (about 9 px/cm); Phase 1 settles the size. |

**Where the brief and the repo differ**

1. `table-camera.html`, `table-display.html`: not in the repo. `camera.js` says it is a "port of `loopool/tablecamera.html`". The table display is the `#tv` view inside `app.js`.
2. `pool-state`, `pool-match`, `pool-action`, `pool-queue`: these are the *original* endpoint names. `API.md` ("From the original endpoints") says they were merged into `GET /pool?action=…`. Only `pool-score` and `pool-apply` still exist under their old names.
3. There are **no tests** (nothing to port), no `.gitignore`, no Python.
4. The app is bigger than a referee: player accounts, a bar-profile editor with auto-fill, events/tournaments, a bar directory, email notifications, an "Ask the referee" AI chat and per-shot AI commentary. Most of these are not in the brief (see decision 5).
5. README mentions "OpenCV (Python) for an earlier computer-vision referee". **That code is not in this repo or its two-commit history.** If you still have it, it could save time.

---

## 2. n8n webhooks and what the UI expects

Eight webhook paths exist (`build.js`). All JSON replies send `Access-Control-Allow-Origin: *`.

| Webhook | Method | Called by | Becomes |
|---|---|---|---|
| `/pool-app` | GET | Browser page load (serves the whole app as HTML) | FastAPI static files |
| `/pool?action=…` | GET | `app.js api()`: every screen, the staff tablet, the bar app, the camera page's "Table now" poll (adds `&cams=T1,…`) | REST actions + WebSocket state push |
| `/pool-score` | POST multipart | `camera.js pump()`: `table`, `ball_set`, `frame_start`, `frame_mid_1..4`, `frame_end`, `frame_diff` (JPEGs) | **Deleted.** Replaced by the CV pipeline. |
| `/pool-apply` | POST JSON | The workflow itself (an internal second run, only to dodge n8n's save-on-run-end race) | **Deleted.** Not needed once state is in SQLite. |
| `/pool-frame?table=T1&at=…` | GET → JPEG | `<img>` on TV and phones (`photoURL`) | `GET /api/tables/{id}/frame.jpg` (latest top-down snapshot) |
| `/pool-act?a=&t=&k=&v=` | GET | Email buttons only (check in, vote, confirm, leave; per-ticket key `k`) | `GET /act` (kept as GET: mail clients only do GET) |
| `/pool-ask?q=&ticket=` | GET → `{ok, answer}` | `askReferee()` | Phase 6 |
| `/pool-lookup?url=` | GET → `{ok, profile, found[], error?}` | `business.js` bar set-up auto-fill | Optional, Phase 9 (decision 5) |

### 2.1 `/pool?action=…` actions (every one the UI or email can send)

- **Players:** `state`, `join`, `checkin`, `leave`, `flag`, `vote`, `report`, `confirm`, `account_create`, `account_login`.
- **Staff tablet** (all take `table`): `start_match`, `switch_turn`, `foul`, `set_group`, `end_match`, `next_match`, `undo`, `reset_table`, `staff` (`decision=uphold|overrule`).
- **Bar app:** `venue_save`, `venue_open`, `venue_delete`, `event_save`, `event_remove`, `event_join`, `event_leave`.
- **Camera / demo:** `shot` (event form, see 2.3), `shot_ai` (internal), `advance`, `skip`, `reset`. **`advance`, `skip` and `reset` are demo-only and must not be ported** (section 4).

Common params: `ticket`, `player`, `cams`, `k`. Every call returns the full public state.

### 2.2 The public-state JSON (the contract the UI depends on)

Built by `publicState()` in `engine.js`. I will reproduce it field for field.

```jsonc
{ "ok": true, "error?": "…", "code?": 400, "now": 1700000000000,
  "venue": { "name","note","address","mapsUrl","phone","website","about","hours":{"mon":{"open","close","closed"},…},
             "tableCount","tableBrand","tableSize","cues","lat","lng","open","openedAt","eventId","setup" },
  "rules": { "maxWins": 3, "checkinSec": 180 },
  "tables": [ { "id":"T1","name":"Table 1","ref":true,"camera":bool,"camLive":bool,"gameType":"8-ball",
      "status":"empty|checkin|waiting|playing|review|staff|confirm","streak":0,
      "champ":Seat|null, "challenger":Seat|null,       // Seat = {name,rating,present,real,ticket,checkinLeft,streak}
      "lastGame":{id,winner,loser,at}|null, "frameAt":ms|null, "practice":{…}|null, "canUndo":bool,
      "game?": { "id","mode":"sim|manual|camera","rated","startedAt","minutes","left","status":"live|review|confirm",
                 // camera mode adds:
                 "gameType","lastReason","turn":"champ|challenger|null","groups":{"champ":"solids|stripes|null","challenger":…},
                 "onTable":[1..15], "positions":{"cue":[x,y],"1":[x,y],…}   // UI units: 1000 x 500
                 "lastShot":{"no","cuePath":[[x,y],…],"pockets":{"ball":pocketIdx},"from":positions},
                 "shots":[last 14 Shot], "review":Review|null, "ballInHand":bool, "winner","winReason","confirm":{} } } ],
  "queue":[ {ticket,name,gameType,refOnly,status:"waiting|called",table,eta:{min,table}|null,position} ],
  "leaderboard":[ top 10 {pid,name,rating,w,l,matches,winRate,shots,avgShot,fouls,best,badges[]} ],
  "recent":[6 history rows], "feed":[14 {at,kind,text}], "events":[…], "directory":[…],
  "my":{leaderboard row + rank, of, games[8]}|null,
  "me":{ticket,name,pid,emailOn,gameType,refOnly,status,rating,position,eta,table,side,result,texts[]}|null,
  "account?":{name,email} }
```

Shot object: `{no, side, shooter, potted[], firstContact, scratch, fouls[], possible[], at, clip, score, grade, tip, observations, breakdown{pot,cue_ball,difficulty_bonus,foul}, confidence, needsReview, ai, note, reason, cleared?, flagged?}`.

Review object: `{shotNo, side, accused, source:"ai|player", foul:{code,text,conf}, threshold, ball, clip, votes:{champ,challenger}, at, staff, ifFoul, ifClean, replay:{from,to,cuePath,pockets,highlight}}`.

Table geometry the UI hard-codes (`TABLE` in `engine.js`): 1000×500 units, ball radius 11, pocket index order `[TL(0,0), TM(500,-6), TR(1000,0), BL(0,500), BM(500,506), BR(1000,500)]`. **The new backend must emit positions in these units** (1 unit ≈ 0.254 cm on a 9-ft table; the 11-unit radius matches a 5.715 cm ball).

### 2.3 Wire formats the CV service replaces

- `/pool-score` reply (what the camera log renders): `ok, player, score, grade, breakdown, potted_balls[], first_contact, foul_reason, observations, tip, confidence, needs_review, game{practice,shooter,keeps_turn,turn_after,reason,ball_in_hand,finished,winner,review}, apply_error`.
- The **event form** `GET /pool?action=shot&table=T1&event={potted:[n], firstContact:n|"unknown", cueBallPotted, confidence:{firstContact}, positions, cuePath, pockets, clip}` already exists as the hook for an external vision service. It is essentially the `ShotRecord` the CV pipeline will produce, so the mapping is straightforward.

---

## 3. Game logic inventory (nothing may be lost)

Everything below is in `engine.js` unless noted. Constants: `maxWins 3`, `checkinSec 180`, `avgGameMin {8:14, 9:11, 10:12}`, `startRating 1200`, `aiReviewBelow 0.6` (0.8 on the event path), `undoDepth 8`.

| Area | Behaviour to port | New home |
|---|---|---|
| **Ball sets** | 8-ball = 1-15, 9-ball = 1-9, 10-ball = 1-10. `groupOf`: 8 = eight, 1-7 solids, 9-15 stripes. 8-ball rack coordinates exist; 9/10-ball start with no positions. | `rules/types.py` |
| **Turn order** | `challenger` breaks by default; staff-started matches: the first name breaks. | `rules/engine.py` |
| **8-ball shot** | Fouls: no ball hit, scratch, wrong first ball (not on the break). Open table: first ball may not be the 8. Own group: must hit own group first, or the 8 once cleared. Open table: first legal pot after the break sets groups (majority; tie → solids). Pot own ball with no foul → keep shooting. Foul → other player, **ball in hand**. 8 potted: legal only if group cleared and no foul; otherwise opponent wins ("too early" / "fouled on the 8"). | `rules/eight_ball.py` |
| **9/10-ball shot** | Any pot with no foul → keep shooting. Money ball (9 or 10) potted with no foul → win. Money ball potted on a foul → **respotted**, opponent has ball in hand. Only foul checks: no-contact and scratch. | `rules/nine_ten_ball.py` |
| **Uncertain foul** | A foul with confidence below the threshold becomes `possible`: play pauses (`status=review`), both players vote on their phones, disagreement goes to staff. Resolve → foul (turn passes, ball in hand) or clean (turn per `ifClean`). Player `flag` of the last shot opens the same review. | `rules/review.py` |
| **Game end** | `status=confirm`; both players confirm; then `finishGame`. Manual (camera-less) tables: a player `report`s, the other `confirm`s. | `rules/engine.py` |
| **Undo** | Snapshot (table, players, history, queue, finished counter) before each mutation, depth 8 per table; `undo` restores it, **including a finished match and its ratings**. | `rules/undo.py` |
| **Staff actions** | `start_match` (replace game needs `force=1`), `switch_turn`, `foul`, `set_group`, `end_match`, `next_match`, `reset_table`, `staff` (uphold/overrule). | `api/actions.py` |
| **Queue** | Join (dedupe same name+email/ticket returns the old ticket), eligibility = waiting + same game type + `refOnly` only on camera tables, call two players, 180 s check-in timer, missed turn → next name, winner stays on, **max 3 wins in a row if someone waits**, leave, ETA per ticket (earliest table free, adds avg game length). | `queue/` (Phase 8) |
| **Ratings** | Elo, K 48 for a player's first 5 games, else 32, × `(1 + 0.05 × loser's balls left)`, ± up to 5 from average shot score. Only `rated` games count (Table 1). Replaced by Glicko-2. | `ratings/glicko2.py` (Phase 7) |
| **Shot score** (`workflow-parts.js scoreShot`) | `pot` 55 if target potted, else close 25 / medium 12 / far 0; `cue` good 25 / ok 15 / bad 5 / scratch 0; `difficulty` easy 0 / medium 10 / hard 20 (half if the target was missed); total capped at 100; **a foul caps it at 10**. Grades: ≥85 Excellent, ≥70 Good, ≥50 Okay, else Needs work. `needs_review` = confidence < 0.6. | `scoring.py` |
| **Leaderboard and badges** | Top 10 by rating. `sharpshooter` (best average shot, 5+ shots), `fair_play` (fewest fouls per shot, 5+ shots), `best_shot` (best ≥ 85). `my` = own row + rank + last 8 games. | `public_state.py`, `badges.py` |
| **Bar app** | Profile validation, 7-day hours, events (CRUD, sign-up with cap), session open/close, bar directory. | `venue.py` |
| **Accounts** | `account_create` / `account_login`, and `join` requires the hash once an account exists for that email. | `auth.py` |
| **Messages** | Emails with action buttons (check in, vote foul/no foul, confirm result), result page after an email tap, 40-item outbox shown to the player. | `notify/` |
| **AI text** (prompts, all "words only") | Commentator (≤32 words per shot), Ask-the-referee (rules + live board brief), bar-profile reader, shot tip. | `llm/` (Phase 6) |

The score rubric took its inputs (`miss_quality`, `cue_ball_outcome`, `difficulty`) from an LLM's judgement. In the new system **these three must be computed from measured geometry**. The AI prompt defines the thresholds in words (easy = object ball within about ¼ table length of its pocket and a nearly straight cut; hard = over ½ table, a cut past about 45°, a bank/kick, or the cue ball passing close to other balls; good cue-ball position = within ¼ table of a pottable ball with a clear, nearly straight line; bad = on the cushion or blocked). I will code those definitions literally and tune the numbers on replay data. This is new code, not a copy-paste.

---

## 4. Problems and unclear things in the old code (your call, I will not guess)

**Bugs / missing rules**

1. **8 potted on the 8-ball break is lost forever.** `applyShot` skips the 8-ball win/loss check when `isBreak`, but still removes every potted ball from `onTable`. The 8 is gone, never respotted, and the game can then never end by potting the 8. Options: respot on the foot spot (my default), instant win, or re-rack. *(decision 3)*
2. **9/10-ball has no "lowest ball first" foul.** Only no-contact and scratch are checked. Real 9/10-ball requires the lowest ball first. With measured first contact we can enforce it. *(decision 3)*
3. **Not implemented but in your Phase 4:** no-rail foul and the break rules (e.g. 4 balls to a rail). README says "not checked by the camera: a cushion after contact, double hits, balls touched by hand". I will add no-rail as a new, switchable rule.
4. `HOUSE_RULES` text says "Elo, K = 32" while the code uses 48/32 plus a margin factor (and `RULES.k` is unused). The AI referee currently tells players a wrong rule. The new house-rules text will be generated from config.

**Security / safety (these would be dangerous on a real server)**

5. **Anyone can wipe a live venue:** the Referee engine code does `if (!S || req.action === 'reset') S = seedState(...)`. `advance` and `skip` time-travel the clock. All three are demo helpers. None will be ported.
6. **Every staff action is an unauthenticated GET with CORS `*`:** `start_match`, `end_match`, `undo`, `reset_table`, `venue_save`, `venue_delete`. Proposal: a `STAFF_PIN` in `.env`; the staff tablet/bar app asks for it once (a small UI change, decision 4). State-changing GET stays only for the signed email links.
7. **Passwords:** the phone sends `SHA-256("loopool|email|password")` (a fast, unsalted-per-user hash), and the server stores it, so the hash *is* the password. The code comment itself says "fine for a hackathon". Proposal: send the password over HTTPS and hash it server-side with argon2/bcrypt; it touches `player.js` `hashPassword`. *(decision 4)*
8. **`/pool-lookup` fetches any URL server-side.** Its host check blocks `localhost`, `127.`, `10.`, `192.168.`, `169.254.` but not `172.16/12`, IPv6 or DNS-rebinding: a server-side request forgery risk. If ported, it needs a proper SSRF guard.

**Demo fakery mixed into production state**

9. `seedState` creates fake players (Sam, Lee, Ana, …), four "sim" games that finish themselves on a timer, and fake events/bars. A **fake walk-in "Diego" is scheduled 75 s after the first real player joins** (`flags.walkIn`). None of this belongs in a real database. I will keep it only as an optional `--demo` seeder.

**UI assumptions to remove**

10. `app.js` detects hosting via `/\/pool-app\/?$/`, has a settings dialog that asks for an n8n base URL, and the demo mode runs `engine.js` in the browser. `camera.js` runs motion detection in the browser and uploads JPEGs. These are the parts Phase 9 rewrites.

---

## 5. Target architecture

```
camera / video file ──► FrameSource ──► motion gate ──► detector (YOLO) ──► tracker (ByteTrack + Kalman)
                                                                                   │ table-cm coordinates
                                                                                   ▼
                       WebSocket / REST ◄── SQLite ◄── rules engine ◄── shot segmenter + physics events
                              │                              ▲                  │ ShotRecord (JSON)
                              ▼                              │                  ▼
                              UI                       Glicko-2, queue      (async, optional) LLM for words only
```

- **One Python process** (FastAPI + uvicorn) on the machine next to the camera. One pipeline worker per table (thread, so OpenCV/torch don't block the event loop); results are posted to the event loop and written to SQLite in transactions. This removes the old "two requests can overwrite each other" race.
- **Time comes from the video, not the wall clock** (frame PTS), so replay and live behave identically and tests are deterministic. The rules engine takes an injectable clock.
- **A cheap motion gate** (frame differencing, the same idea and thresholds as the old camera page: start 0.3% of pixels, end 0.1%, still for 1.5 s) lets the detector idle at a few Hz while the table is still, and run at full rate only during a shot. This is what makes real-time feasible on modest hardware.
- **Detection and the homography.** I recommend detecting on the **original (unwarped) frame**, then mapping box centres through the homography. Warping first stretches and blurs the far side of the table and can mangle the ball shape and numbers. This was measured in Phase 2 (see its results): for YOLO the two are equivalent in recall and the warped view is ~0.1 cm more accurate in position; the classical detector uses the raw frame. The demo video is now 1080p with balls ~50 px wide, so the model can run at a modest `imgsz` (640-960) on the full frame; a 640×360 camera would need `imgsz` 960-1280 or a tiled input.
- **Ball identity** comes from the model (numbered classes if it has them, otherwise solid/stripe/8/cue plus a colour-to-number mapping from the table's `ball_set`, the same `standard`/`pink` choice the camera page has today), then from the tracker's identity constraints (≤16 balls, count only ever decreases).
- **Pockets/rails** are defined in table coordinates (6 pocket circles, 4 rail lines) from the calibration and the table-size config.
- **LLM boundary:** the model may only write tips/commentary/answers from numbers we hand it. It never decides fouls, pots or scores.

## 6. File structure (proposed)

```
loopool/                      Python package
  config.py                   pydantic-settings, reads .env
  main.py                     FastAPI app factory, lifespan starts pipelines, mounts web/
  api/        state.py actions.py ws.py frames.py act.py ask.py compat.py
  db/         models.py session.py            SQLModel + SQLite (WAL)
  domain/
    rules/    types.py eight_ball.py nine_ten_ball.py engine.py review.py undo.py
    scoring.py badges.py public_state.py venue.py auth.py
    ratings/  glicko2.py scale.py             scale.py = display conversion layer (FargoRate-like later)
    queue/    base.py winner_stays.py round_robin.py skill_matched.py eta.py
  vision/
    calibration.py geometry.py source.py detector.py tracker.py kalman.py
    shots.py events.py spin.py pipeline.py replay.py debug_view.py
  llm/        openrouter.py tips.py commentary.py ask.py
  notify/     email.py templates.py
web/                          UI (index.html, css, js split out of source/src, same look and feel)
tests/                        unit/ (rules, glicko2, queue, events) + replay/ (video tests)
test_videos/                  demo.mp4 + ground-truth JSON (video not committed, see decision 8)
scripts/                      replay.py calibrate.py debug_view.py seed_demo.py
data/                         SQLite, calibration JSON, snapshots (gitignored)
models/                       YOLO weights (gitignored)
pyproject.toml  .env.example  .gitignore  README.md  API.md  CHANGELOG.md
```

## 7. What gets deleted, ported, and added

**Deleted (Phase 9, after the new path works)**
`pool-referee.n8n.json`, `source/workflow-parts.js` (n8n parts), `source/loopool-fragment.html`, `source/build.js` and the generated `index.html` (if decision 6 = split files), the browser-side motion detection and `/pool-score` upload in `camera.js`, `script.js` (scripted demo game), the in-browser `engine.js` demo path, the "connect to n8n" settings dialog, every n8n mention in README/API.md, the `/pool-apply` hop and the base64 photo stored in workflow state.

**Ported**: everything in section 3, plus the UI (`head.html`, `body.html`, `player.js`, `business.js`, TV/staff code in `app.js`, the tab/"Table now"/shot-log chrome of `camera.js`).

**New**: calibration, detection, tracking, shot segmentation, spin estimate, WebSocket push, SQLite persistence, Glicko-2, skill-matched queue, OpenRouter client, staff auth, `.env` handling, tests, debug view, replay mode.

## 8. API contract (new backend)

| Endpoint | Purpose |
|---|---|
| `GET /api/state?ticket=&player=` | Public state JSON from section 2.2, **same shape**. |
| `POST /api/pool/{action}` (JSON body = the old query params) | Every action in 2.1 except the demo-only ones. Replies with the public state, **same shape**, `ok/error/code` unchanged. |
| `GET /pool?action=…` | **Compatibility shim** (Phase 5b only) so the *current* UI works against the new backend with just a base-URL change. Removed in Phase 9 when `api()` switches to `POST /api/pool/*`. |
| `WS /ws?ticket=&player=` | Pushes the same public-state JSON whenever something changes (replaces the 4 s / 20 s polling), plus lightweight `{type:"shot"}` events. Clients fall back to polling `GET /api/state`. |
| `GET /api/tables/{id}/frame.jpg` | Latest top-down snapshot (replaces `/pool-frame`). |
| `POST /api/tables/{id}/calibration`, `GET …/calibration` | Four corner points in image pixels + table size; returns the homography check overlay. |
| `GET/POST /api/tables/{id}/camera` | Source config (device / RTSP URL / file) and start/stop; status feeds the "Watching / Shot in progress / Paused" pill. |
| `GET /act?a=&t=&k=&v=` | Email-button actions (same keys as today). |
| `GET /api/ask?q=&ticket=` | "Ask the referee" (Phase 6). |
| `GET /debug/{table}` (dev only) | Live MJPEG of the debug map. |

Additions (backwards compatible; the old UI ignores unknown fields): per-seat/leaderboard `rd`, `volatility`, `provisional`; per-match `winProb`; per-shot `speedCmps`, `cushions`, `spin{label,confidence}`, `firstContactConfidence`, `trajectories`. Positions stay in the 1000×500 UI units; internally everything is centimetres.

## 9. Data model (SQLite via SQLModel)

`venue`, `tables` (id, name, game type, `rated`, size 7/8/9 ft, calibration JSON, camera source), `players` (name, rating, rd, volatility, w, l, shot stats), `accounts`, `queue_tickets`, `games` (state JSON + status), `shots` (ShotRecord JSON, score, review fields), `rating_history`, `history`, `feed`, `events`, `event_signups`, `undo_snapshots` (per table, depth 8), `outbox`, `settings` (queue strategy, thresholds). Game state stays a JSON blob inside `games` so the rules engine can remain a pure function `(state, shot) → (state', effects)`.

---

## 10. Phases

Every phase: unit tests + the **demo video replay** must pass; commit with a clear message; summary of results to you. Tests are written with the phase, not after. I will stop and show results at the end of each phase if you want a gate.

### Phase 0 (new, small): scaffold and replay harness
- `pyproject.toml`, venv, `.gitignore` (`.env`, `data/`, `models/`, `__pycache__`, `test_videos/*.mp4`), `.env.example` (`OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `STAFF_PIN`, `PUBLIC_BASE_URL`, `SMTP_*`, `DATABASE_URL`, `YOLO_MODEL_PATH`), pytest, ruff, a "hello" FastAPI app.
- Move the demo video → `test_videos/demo.mp4`; `scripts/replay.py` (= `python -m loopool.vision.replay`) reads it and reports frame count, fps and duration (1920×1080, 59.94 fps, 203.6 s).
- **Done when:** `pytest` is green and the replay test passes on the demo video.

### Phase 1: table calibration (homography) — DONE

**Result:** the demo table is a **7 ft table (193 × 96.5 cm)**: its cushion-edge corners were fitted to sub-pixel accuracy, and a real ball measures ~52 px in the picture against the 51.7 px the 7 ft calibration predicts (8 ft would predict 44.5). `test_videos/demo.calibration.json` holds it. Findings that matter for later phases:
- The demo video **starts with the racked table and the break**, so it is a real game from the first frame, not a drill.
- Balls sometimes **rest inside a pocket zone** without being potted (the 8-ball and another ball do at t=30 s). Phase 4 must detect a ball *vanishing* in a zone, never mere presence.
- The calibration is validated three ways in the replay tests: felt coverage inside the corners (96-99%), pocket zones on the pocket cups, and a strict **cushion-edge alignment check** (`cushion_edge_offsets`: within 0.12 cm on the demo; it catches a corner 20 px off, which the other two do not). The edge check is also usable at runtime as a "camera was bumped" alarm.
- Added beyond the plan: a staff-PIN dependency (`STAFF_PIN`) guarding the calibration and camera-source writes, and an allow-list so the API only opens video files under `test_videos/` or `data/`.
- The calibration page (`web/calibrate.html`, served at `/calibrate`) is **new UI in the app's Chalkboard style, for you to review**.

Original scope:
- `vision/geometry.py`: table presets (7/8/9 ft playing-surface sizes, editable; ball diameter 5.715 cm configurable), 6 pocket circles and 4 rails in table cm.
- `vision/calibration.py`: four clicked corners → `cv2.getPerspectiveTransform`, `warpPerspective` to a top-down image at a fixed px/cm, `pixel↔table` conversion both ways, saved per table (JSON in `data/`). Validation: reprojection check and an aspect-ratio sanity check against the table size.
- A calibration page (click 4 corners on a frame, see the warped result and pocket overlay), styled with the existing UI tokens. **Ask-first item:** it is a new screen, so I will show you a mockup/screenshot before polishing.
- `debug_view` v1: draws the top-down map with pockets and rails.
- **Tests:** synthetic homography round-trip; corners of a known synthetic grid map to the right cm; replay: warped demo frame is ≥95% felt colour and the six pocket zones land on the dark pocket cups.

### Phase 2: ball detection — DONE

**Result: the downloaded pretrained model is not good enough, so the default detector is a calibration-aware classical one that needs no model.** The detectors sit behind one interface (`loopool/vision/detector.py`), so fine-tuned YOLO weights drop in via `DETECTOR=yolo` + `YOLO_MODEL_PATH`.

| Detector (5 hand-verified frames, 64 balls; `python -m loopool.vision.evaluate`) | Recall | Precision | Position error |
|---|---|---|---|
| **Classical** (default; ~25-45 ms/frame on CPU) | **100%**\* | **100%**\* | ~0.04 cm\* |
| Binssin/PoolBall YOLOv8n, best setting (imgsz 1280, conf 0.10) | 56% | 97-100% | 0.27-0.38 cm |

\*Circular for positions: the ground-truth positions were taken from this detector's own output after I checked every overlay by eye. What it independently confirms is that the *counts* are right and there are no phantom balls. The solid/stripe/cue/eight kinds at t=90 were checked separately by eye: **13 of 14 correct**.

What happened with the model you approved: `Binssin/PoolBall` (6.2 MB, MIT per its card, scanned clean, HF scan clean) is a **single-class** detector ("ball"), so it never knows the cue ball from the 8. On this blue felt and top-down view it finds the cue ball and light-coloured balls but misses nearly all dark and saturated ones (blue, red, green, purple, the 8) and reports both side-pocket cups as balls (the cloth filter removes those). Raw frame vs warped top-down made no difference to recall (52-56% either way); the warped view was a hair more accurate in position (0.28 vs 0.38 cm), so `YoloDetector` defaults to the top-down view. The classical detector runs on the raw frame by design (identity needs full-resolution pixels).

How the classical detector works: felt colour = median of the calibrated surface, so any felt colour works; non-felt pixels are balls; ball size in pixels comes from the calibration; the pocket cups (large, very dark regions) and felt-coloured cushion cloth are masked out; a rack (15/10/9 balls on a lattice) is resolved by fitting the rack template; small touching clusters are split with distance-transform peaks; a motion-smeared fast ball stays one ball; a blob far bigger than a ball that is not a rack is reported as an `occluder` (the player's arm, hand or cue). Identity (`ballid.py`) is cue / 8 / solid / stripe + number from white fraction and dominant colour via the table's colour set.

**Known limits, handled in later phases (not hidden):**
- **Solid vs stripe from one frame is a guess when little white shows.** A solid's number disc at the rim and a stripe's white cap at the rim look alike (white 0.12 vs 0.17 in the demo). Those calls carry low confidence. Phase 3 fuses calls over time (a ball that ever shows a clear white band is a stripe).
- **A stripe pressed against a cushion that shows mostly its white cap reads as the cue ball** (the one miss at t=90). Phase 3 uses "exactly one cue ball" and "the cue ball is the one that moves first".
- **Balls merged with an arm or hand are lost for that frame** (the rail ball at t=150); the tracker coasts through it.
- **Balls resting in a pocket mouth are real** (the 8 rests at the bottom side pocket for the whole video) and are detected; only a ball that *vanishes* there is potted (Phase 4).
- **Balls on the wooden rail** (two in this video) are outside the playing surface and ignored. Phase 4 should treat a ball that leaves the cloth without entering a pocket as "off the table".
- Hand-labelled ground truth is only 5 frames; `demo.balls.json` is a draft for you to check with the debug view (`--detect classical`).

Safety: the model download was a PyTorch pickle, so I added a **default-deny static scanner** (`vision/weights.py`) that reads a `.pt`'s imports without running anything. `YoloDetector` runs it before loading any `.pt` and refuses unsafe files. The Binssin file passes (23 benign imports). Ultralytics analytics are switched off (`settings sync=False`).

Original scope:
- **Model spike first:** find a public YOLOv11n pool-ball model (Roboflow Universe/Hugging Face), check its **classes** (numbered 1-15 vs cue/8/solid/stripe), **licence**, and how it copes with *this* video's blue felt and top-down view. Needs network access and possibly a Roboflow API key (goes in `.env`). Model path is configurable (`YOLO_MODEL_PATH`) so fine-tuned weights drop in.
- `vision/detector.py` returns `[(class/id, centre_cm, confidence)]` per frame. Compare detect-on-raw-frame vs detect-on-warped on the demo video; document the winner.
- A classical baseline (felt mask + circle detection) for comparison and as a fallback if the pretrained model struggles on blue felt; it can also pseudo-label frames for fine-tuning later.
- Colour→number mapping from `ball_set` (`standard` / `pink`).
- **Tests:** detector contract on a stub model; on the demo video, ball count at frame 0 matches a hand count that I will confirm with you; precision/recall on ~20 hand-checked frames; measured fps on this Mac.

### Phase 3: tracking — DONE

**Result: a Kalman-gated tracker (`vision/tracker.py`) is the default; ByteTrack lost on this footage.** Measured on all 12,202 frames of the demo video (`python -m loopool.vision.evaluate_tracking`; the yardstick is derived from the detector's output at quiet moments, so it needs no hand labels):

| Tracker | track ids for 16 balls | fragmentation | resting-ball id stability | pots found | false pot exits | teleports | rest jitter | cost |
|---|---|---|---|---|---|---|---|---|
| **Gated Kalman (ours)** | **31** | **1.9x** | 98% | **9 / 9** | 1 | 0 | 0.036 cm | 1 ms/frame |
| ByteTrack, best of 4 IoU settings | 91 | 5.7x | 98% | no pot logic | | | none (no velocity, no rest) | 0.3 ms/frame |
| ByteTrack, default-ish (IoU 0.5) | 142 | 8.9x | 96% | | | | | |

ByteTrack matches by box overlap, so a ball that moves more than its own width between frames has none: it fragments identities 3-5 times as much as the gated tracker. (`ByteTrack` is no longer in `supervision`; it moved to Roboflow's `trackers` package, added as the optional `compare` extra, used only for this benchmark.)

What the tracker does: a per-ball Kalman filter in table cm (smoothed position and **velocity in cm/s**, rolling friction in prediction, a maneuver reset at collisions, and a zero-velocity update so a resting ball reports exactly 0); Hungarian matching inside a gate that grows with speed and uncertainty, in two ByteTrack-like stages plus a wide pass so a *struck resting ball* is not dropped; per-detection measurement noise (a smeared or split detection is trusted less); predictions bounded to the table with cushion bounces; **occlusion handling** (a ball under a detected arm is held `occluded` for up to 30 s; a vanished ball otherwise coasts briefly, then is dropped); a ball that disappears heading into a pocket ends with reason `pocket` and the pocket index; **ball conservation** (balls only leave the table, so it never invents one, and at quiet moments the detector's count is the truth); and **identity fusion** (`vision/identity.py`).

Identity fusion fixes both Phase 2 problems: each ball pools its single-frame guesses (clean, sharp, non-touching views only), a clear band must be seen over several frames to prove a stripe, and identities are assigned **globally and uniquely** (Hungarian), so there is one cue ball and one of each number. All 16 balls are identified at the start of the game and the identity set at each quiet moment only ever shrinks: the nine balls that leave are 13, 3, 6, 1, 7, 2, 4, 5 and finally the **8** (the last shot). Along the way I corrected the red/maroon colour cut, which was wrong for this table (the 7 and 15 were never recognised).

**Hand-off to Phase 4 (what the shot logic should use):**
- Read identities from the **resting snapshots before and after a shot** and take the difference, not from the dying track: a ball that is lost mid-shot is reborn with a new track id and no evidence (e.g. the ball potted at 110 s ends on a track with identity `None`).
- `tracker.ended` lists pocket exits (`reason == "pocket"`, with pocket index, last position and speed, and the full `(t, x, y, vx, vy)` history). Measured on the demo: **12 pocket exits for the 9 real pots**. Every pot has one, and there are 3 extras (a duplicate inside a pot's window, one outside any window, one from a short-lived track). So treat an exit as a *candidate*: Phase 4 confirms a pot by the ball-count drop and the identity difference between the quiet snapshots, and discards exits from tracks that had not been alive for at least 1 s.
- `tracker.balls_on_table` and `tracker.absent_identities` (fill it from pot events) let identity deduction by elimination name a ball with no evidence of its own.
- `GatedTracker.hint(track_id, 0)` is for "this ball moved first at the shot start: it is the cue ball".

**Known limits (not hidden):**
- **Track ids are not stable through a hard shot** (31 ids for 16 balls): a ball blurred or merged into a cluster is lost and reborn. Identities survive at rest; track ids do not. Phase 4 must key on identities.
- The **maroon stripe against the right rail** looks like the cue ball in one view, so its number flickers in and out of the identity set (15 comes and goes). Elimination with Phase 4's potted list resolves it; until then the replay test allows only that flicker.
- A ball merged into the player's arm is lost and re-found later (a new id).
- Red vs maroon is a single brightness cut tuned on this table; **learning each table's palette from the opening rack** (all 15 balls visible) is the proper fix and is left for later.
- The yardstick is a proxy; the pot times and the nine departing numbers should be confirmed by you in Phase 4's debug video.

Original scope:
- ByteTrack via `supervision` for identities, plus a constant-velocity Kalman filter per ball (smoothed position, velocity in cm/s), short occlusion handling (arm/cue over a ball) by coasting.
- **Technical risk to flag:** ByteTrack is IoU-based. A ball that moves more than one ball diameter between frames has **zero IoU** with its previous box. At the demo video's ~50 px balls and 60 fps that is anything faster than roughly 3.4 m/s, which a firm shot or a break easily exceeds. I will therefore gate association with the Kalman-predicted position and add ball-specific constraints (unique IDs, no new balls appearing, count never increases). I will measure ID switches on the demo video for plain ByteTrack vs the gated version and report before choosing.
- **Tests:** synthetic tracks (straight roll, collision, short dropout); replay: ID-switch count and stationary-ball jitter below thresholds.

### Phase 4: shot segmentation and physics events — DONE

**What was built** (`loopool/vision/`):
- `shots.py`: `ShotSegmenter` (the state machine) and `ShotPipeline` (tracker + segmenter, which is how the rest of the system will use them: `balls, finished_shots = pipe.update(t, detections)`).
- `shot_events.py`: pure functions for what happened inside a shot: following the cue ball, first contact, cushion hits, a spin estimate, matching the table before and after, resolving pots.
- `shotrecord.py`: `ShotRecord` (plain JSON) and `to_event_form()`, the shape of the old `/pool?action=shot&event=` hook (`potted`, `firstContact`, `cueBallPotted`, `confidence`, `positions` in UI units, `cuePath`, `pockets`).
- `evaluate_shots.py`: run the pipeline over a detections cache and score it against `test_videos/demo.events.json`.
- Debug view: `--shots out/shots.json [--only-shots]` draws the cue ball's path, a ring on the ball it hit, a dot at each cushion hit and a ring in the pocket for each pot, with a one-line summary.
- Two small additions to the Phase 3 tracker (its tests are unchanged): `GatedTracker.reference` (the latest quiet-moment snapshot of the table) and `EndedTrack.last_seen_t` (when a pot really happened, a moment before the track is closed).

**Result on the demo** (11 strokes, 9 pots, 203 s):

| | Result |
|---|---|
| Strokes found / real / extra | **11 / 11 / 0**, start times within 40 ms |
| Balls potted, in order | **13, 3, 6, 1, 7, 2, 4, 5, 8**, each with a pocket exit seen (pockets BL, TR, TR, BM, TM, TL, BL, TR, BM) |
| Ball count before / after each shot vs the detector's quiet counts | **11 / 11** (16 down to 7) |
| First ball hit | 10 of 10 checked agree with the draft; 3 are low-confidence guesses (0.35) because the cue ball was blurred |
| False shots / false pots from ghosts | **0** (the stick tip at 3.55 s; a pocket exit at 64.9 s that was the stick, not a ball) |
| Cost | tracker plus shot logic 1.05 ms per frame; the shot logic's own share is within measurement noise (under 0.1 ms) |

**What the real video taught** (the Phase 3 hand-off notes were not enough):
- **Around every stroke the table is full of ghosts.** The cue stick's tip, the player's hand and sleeve become "balls": sharp ones that last seconds and are tracked, so the tracker's live ball count was off by one at most strokes, and one ghost by the left cushion even carried a firm number (it was read as the 10, with 96% confidence). Counting pots from the live count, as the plan said, produced false pots. So the table before and after a stroke is read from **reference snapshots**: the last moment the detector saw only sharp balls with nothing over the table and the same count for a second (the same test as the Phase 3 yardstick). When the arm hovers and there is no such moment, the segmenter uses what the previous shot left behind (balls only ever leave), or the live tracks, and **says so in the record's notes**.
- **A pot needs positive evidence**: it left the table and either its own track ran into a pocket, or its number is firmly known. A ghost that comes and goes is reported in the notes, never as a pot.
- **A stroke is the cue ball leaving its spot fast** (resting at least 0.5 s, 80 cm/s and 4 cm within 0.3 s). While a cue ball is recognised and still at rest, nothing else moving counts. This rejects the stick tip dashing off, and hands brushing balls at 30-40 cm/s.
- **Track ids swap at a stop shot** (the cue ball stops dead, the ball it hit carries on, and the tracker's cue track follows the moving one into the pocket). So the exit is paired with the vanished ball whose spot the track passed over, the ball hit first is read from the cue ball's position *before* anything moved, and cushion hits after the first contact are labelled just "ball".
- **The tracker's velocity of a blurred cue ball is wrong** (its launch speed for the break was 74 cm/s; a break is several m/s). The record's `cue_launch_speed` is distance over time from the cue ball's spot to the first contact when that is at least 30 cm, else the tracker's own speed, and `cue_speed_source` says which.

**Known limits (not hidden):**
- **Three of 11 strokes lose the blurred cue ball** (82, 109 and 187 s). The record flags `cue_path_complete: false` (a check that the tracked cue ball ends where the cue ball really came to rest), gives no spin and a lower confidence. The first contact and the pots are still right there, because they come from the resting tables, not from the cue ball's track.
- **Spin is a coarse estimate of vertical spin only** (follow / stun / draw with a confidence of at most 0.6). On the demo it is reported for 6 of the 8 clean paths (follow x4, stun, draw). There is no ground truth for spin, so those readings are untested against reality. **Side spin is not estimated**: at 1080p / 60 fps it is smaller than the measurement noise.
- **No scratch and no no-rail foul happens in the demo**, so both are tested only on the billiards simulator (and unit tests), not on real footage. Ball-in-hand after a scratch (the player places the cue ball by hand) is not handled yet.
- **The break's "balls before" has no quiet moment** (the stick and arm are over the table), so it uses the tracked balls at rest, and says so.
- A real pot of a ball with no readable number and no exit seen (a track born in the middle of the shot) is not reported as a pot; it appears in the notes. None occurs in the demo.
- **`demo.events.json` is a draft derived from the pipeline's output and spot-checked against the video frames**, not an independent hand labelling. The counts it holds are independent (the detector's); the ball **numbers** are the least certain part. Please confirm it with `out/phase4_shots.mp4`, and correct anything wrong.

**Hand-off to Phase 5 (the rules engine):** a `ShotRecord` gives `first_contact` (number, confidence), `potted` (number, pocket, time, confidence, whether an exit was seen), `scratch`, `no_contact`, `no_rail` (None when there was no contact), `balls_before/after`, `confidence` and `notes`. Low-confidence calls (`first_contact.confidence`, `confidence`) are what should go to the "possible foul" review path; the thresholds belong in config. The old "4 balls to a rail on the break" rule cannot be checked reliably from this (tracks swap at collisions, so who bounced is unknown): keep it manual/off.

Original scope:
- State machine: all still → cue ball moves = SHOT START; all still for ~1.5 s = SHOT END (frame-time based). Deterministic code, no LLM.
- Events: **first contact** (cue velocity changes sharply within ~2 radii of a ball that then moves), **pot** (a ball vanishes inside a pocket zone, not just an occlusion), **cushion hit** (normal velocity component reverses near a rail), **scratch** (cue ball potted), **no-rail foul** (after first contact, no ball touches a cushion and nothing is potted), **cue peak speed**, **spin estimate** (deflection of the post-contact cue direction against the tangent line: ≈90° stun, forward curve follow, backward draw; side-spin from rail rebound angle if feasible). Spin is labelled an *estimate* with a confidence; spin shows up as a few degrees of path deflection, so even at 1080p60 I expect low confidence on soft shots.
- Output `ShotRecord` JSON (shooter filled in by the rules layer, potted, first ball hit, cushions, fouls, speed, spin, cue start/end, full trajectories) and a mapping to the UI shapes (`positions`, `lastShot.cuePath`, `pockets`) and to the existing event-form fields.
- **Tests:** synthetic trajectories: a scripted straight pot, a scratch, a no-rail foul, a bank shot, a thin cut, a kick, a combination, two-ball pot, an occlusion dropout. Replay: a ground-truth file `demo.events.json` (shot times and potted balls). I will draft it from the debug video and **ask you to confirm it**, since there is no other source of truth.

### Phase 5a: rules engine and scoring (pure Python) — DONE

**What was built** (`loopool/domain/`, nothing in it touches a clock, a database or the network):
- `rules/types.py`: `Game`, `Shot`, `Review` (JSON in and out; `to_public()` is the UI's own shape: same camelCase names, positions in 1000 x 500 units), `ShotInput` (the old event form plus the camera's measured extras), `RuleOptions`, and the effects the engine returns (`Log`, `Notify`, `Finished`).
- `rules/engine.py`: pure functions `apply_shot`, `flag_shot`, `cast_vote`, `staff_resolve`, `staff_switch_turn`, `staff_foul`, `staff_set_group`, `end_match`, `confirm_result`, `report_result`, each `(game, ...) -> new game + effects` or a `RuleError` carrying the old engine's message and HTTP code. `GameSession` adds the undo stack (depth 8, a refused request leaves no snapshot, undoing a game that was just finished brings it back) and stores itself as JSON.
- `rules/adapters.py`: a Phase 4 `ShotRecord` into a `ShotInput`, with the camera's confidences.
- `scoring.py`: the old 0-100 arithmetic, with the three judgements the old AI made now measured from geometry.
- `tests/domain/fixtures/old_engine_golden.json`: what the ORIGINAL `engine.js` does on **27 games / 126 steps** (the demo's scripted 14-shot game with its break, scratch, low-confidence shot, ball in hand and the 8; every 8-ball case; 9- and 10-ball; staff actions; undo including a finished game), recorded by running the real old code under Node (`generate_golden.js`, run once; the JSON is frozen because Phase 9 deletes the old engine).

**Result:**
- With `RuleOptions.legacy()` the port reproduces the old engine **step by step on all 27 games**: the game left behind, the error text and code for every refused request, and the exact shot-reason and feed text.
- Phase 4's 11 demo shots play through the engine as one game: Lee breaks, Sam takes stripes with the 13, Lee takes solids with the 3, clears them and pots the 8. The balls the rules think are on the table agree with the detector's own count after every shot.
- 117 tests in `tests/domain`. I broke 30 behaviours of the engine, scoring and adapters one at a time and checked a test fails for each. One survived at first (the undo depth was untested); it is tested now.

**Your decisions, as applied** (all switchable in `RuleOptions`):
- **8 on the 8-ball break: respot** (default). The 8 goes back on the foot spot (when the camera sends positions), the table stays open, and the breaker shoots on if there was no foul. Also `win` (breaker wins unless the shot was a foul), `rerack` (rack again, same breaker) and `lost` (the old bug: the 8 vanishes, kept only so the golden tests can prove the port).
- **9/10-ball: lowest ball first** is on, including the break.
- **No-rail foul is on, as a REVIEW by default**, not an instant foul. The cushion count is the least tested measurement (the demo has no such shot), so the engine pauses for both players to decide, and `no_rail_foul="foul"` makes it automatic. It never applies on the break, after a pot or after a scratch.
- **Review threshold 0.8**: the old engine used 0.8 for camera events and 0.6 only for its photo-reading AI path. A scratch, a no-contact or a wrong-ball call the camera is less sure of than that now goes to review instead of being made; with no confidence given they are definite fouls, as before.
- A ball the camera saw go in but could not name pauses the game for review (the engine will not guess which ball left the table).

**Not ported, on purpose:** the pretend players (auto-votes and auto-confirm after 3 s for seats with no phone), the photo-reading AI path and its helpers, and everything about seats, queue, ratings, history and the table lifecycle (`start_match`, `next_match`, `reset_table`, join/check-in/leave, `finishGame`'s rating and streak changes). Those belong to Phases 5b, 7 and 8. The engine says "the game is over" with a `Finished` effect; players' shot statistics are a one-line sum of the scores now on each shot.

**Found in the old engine while porting (kept as it was; say if you want any changed):**
1. **A possible foul on the 8 ends the game without a review.** If the group is cleared and the 8 goes in on a shot the camera is only unsure was a foul, the shooter loses immediately ("fouled on the 8"). The review is skipped.
2. A player who flags a shot they took themselves is recorded as disputing it.
3. After a respot or a re-rack nothing in the old engine says where the ball goes; the new engine sets the 8's position only when the camera's positions leave it out.

**The score** is the old arithmetic exactly (pot 55 / close 25 / medium 12 / far 0, cue ball good 25 / ok 15 / bad 5 / scratch 0, difficulty 0 / 10 / 20 and half of it on a miss, capped at 100, a foul caps it at 10, grades at 85 / 70 / 50). The three inputs are now measured: **difficulty** from the distance to the pocket, the cut angle, a kick or bank, or the cue ball's line passing close to another ball; **miss quality** from how near the ball's path came to its pocket; **cue ball outcome** from where it stopped (on a cushion, blocked, too far, or within a quarter table of a ball with a clear, nearly straight pot). The ball played is the ball that went in (a combination counts as a pot and is rated hard), else the ball hit first.

**Honest limit: the score thresholds are first guesses, not tuned.** The old prompt gave numbers for some ("a quarter of the table length", "past about 45 degrees") and none for others (how close is a close miss, what is nearly straight); I chose them and marked them FIRST GUESS in `scoring.py`. The demo has two shots that potted nothing (the break and one miss), so there is nothing real to tune on yet. On the demo game the scores run from 47 to 100; the break scores 47 because, as in the old system, it is rated like any other shot (nothing potted, so a medium miss).

**Hand-off to 5b:** a game is stored as `Game.to_dict()` (and a whole table's undo history as `GameSession.to_dict()`), the camera glue is `shot_input_from_record(record, table)` into `session.shot(...)`, and every outcome comes back as effects (log lines for the feed, per-player messages with their buttons, "finished") for the persistence layer to apply. `Game.to_public()` is what `public_state.py` should put in the table's `game`.

Original scope:
- Port section 3's rules to `domain/rules/*` as pure functions with the old behaviour as the baseline, then your decisions on section 4 (items 1-3) as switchable options. Port the score rubric, now fed by measured geometry (`miss_quality`, `cue_ball_outcome`, `difficulty` computed from trajectories; thresholds tuned on replay data). Foul-review thresholds (0.6) become config; low-tracking-confidence calls go to `possible`.
- **Tests (the old code had none):** groups, open table, turn changes, ball in hand, legal/illegal 8 and 9/10, win/loss, respots, review flow, undo snapshots (including undoing a finished game), staff actions, table-driven cases written from the old code's behaviour, plus a handful of golden scenarios replayed from the old demo script (`script.js` `SHOT_SPEC`, a scripted 14-shot 8-ball game with a break, a scratch, a low-confidence shot, ball in hand and the 8) as a regression check: I run the old `engine.js` under Node to generate expected-output fixtures, then require the Python engine to match.

### Phase 5b: persistence, API, WebSocket (the end-to-end path) — DONE

**What was built:**
- **The venue as pure Python** (`loopool/domain/`): `state.py` (`VenueState`: players, tables with seats and game, the queue, results, feed, bar profile), `lifecycle.py` (the queue calls two players, check-in, a game starts and finishes, winner stays on, ETAs), `actions.py` (`handle(state, action, params, now)`: every action of the old `/pool` endpoint with its messages and HTTP codes, table-level undo), `public_state.py` (the object every screen polls, field for field), `venue.py` (bar profile and events).
- **SQLite** (`loopool/db/`): SQLModel tables and a `Store` whose `transaction()` loads the venue, runs one request under a lock and writes back only the rows that changed. Requests take turns (the old workflow's overwrite race is gone), a request that raises saves nothing, and every shot is kept with its full `ShotRecord`.
- **The API** (`loopool/api/`): the old UI's `GET /pool?action=` (the compatibility shim), `POST /api/pool/{action}`, `GET /api/state`, `GET /act` (the buttons in players' emails, with the old result page), `WS /ws` (the state for your own ticket whenever anything changes, plus `{"type": "shot"}` events), `GET /api/tables/{id}/frame.jpg` and `/pool-frame`, `GET/POST /api/tables/{id}/camera` (start and stop a table's camera), and `GET /pool-app`, which serves the app itself.
- **Cameras** (`loopool/camera/`): a worker thread per table runs detections through the tracker, the shot segmenter and the rules; each finished shot goes to the table's game (or becomes a practice shot when no game is on), is stored, announced and snapshotted. A table counts as refereed and live while its worker runs.

**Result:**
- **The venue layer matches the old engine.** `old_venue_golden.json` holds the complete public state the ORIGINAL engine answered with after each of **224 requests in 14 flows** (the queue and check-in, a missed check-in, real tickets voting and flagging, the result and ratings, winner stays on and the 3-in-a-row hand-over, staff actions and undo, accounts, the bar profile and events, ETAs), recorded from an empty venue. The Python `handle` reproduces every one. That is a stronger check than the planned shape tests: it compares values as well as shapes.
- **The existing UI runs unchanged against it.** With the server up, `http://localhost:8000/pool-app` is the old app in live mode. I started a match, replayed the demo through Table 1's camera, and the bar TV page followed the game shot by shot: the groups and potted balls, the camera's top-down photo after each shot, the feed line "Shot 11: Lee potted the 8. Lee wins!" and the "LEE WINS" banner. (Screenshots in `out/e2e/`.)
- **End to end on the demo video** (`tests/replay/test_demo_end_to_end.py`): recorded detections go through the tracker, shot segmenter, rules, SQLite and the API. The 11 shots are stored with their records and scores, 11 `shot` events reach the screens, the result flows into ratings, history and the leaderboard, and the venue is identical after reopening the database file.
- Tests: 77 new ones (530 in all) across `tests/domain` (golden, venue state), `tests/db`, `tests/api`, `tests/camera` and the end-to-end replay.

**Decisions made while building (all reversible):**
- **JSON columns, not a fully normalised schema.** Stable fields that are queried (who, rating, ticket status) are columns; a table's seats and game, a ticket's result, the feed are JSON. The venue is small and every request needs all of it, so it is loaded whole and only changed rows are written. Shots are rows of their own so shot statistics and ratings can be rebuilt later.
- **Staff and bar actions need the PIN; players' do not.** Guarded: `start_match`, `switch_turn`, `foul`, `set_group`, `end_match`, `next_match`, `undo`, `reset_table`, `staff`, `shot`, `venue_save/open/delete`, `event_save/remove`. The PIN is `X-Staff-Pin` or `?pin=`. With `STAFF_PIN` unset the server is open and says so in its log.
- **Ratings are still the old Elo** and the queue is still the old winner-stays-on: both are marked temporary, and Phases 7 and 8 replace them.
- **A shot that arrives during a foul review (or after the result) is stored but not played**, and the event says `ignored`.
- **A shot with no game on is a practice shot**, scored on its own and shown on the table.

**Known limits (not hidden):**
- **The old UI cannot use the PIN yet.** It sends no PIN, so with `STAFF_PIN` set, the staff tablet and the bar app are refused until Phase 9 adds the PIN prompt. Without a PIN everything works but staff actions are open to anyone who can reach the server.
- **Cameras replay recorded files only.** A live camera needs a real-time detector: the classical detector takes about 40 ms a frame and the camera streams at 60, so it cannot keep up live. The "motion gate" in the architecture (detect rarely while the table is still, at full rate only during a shot) is not built and is not scheduled in any phase yet. Replays go flat out or at a chosen speed.
- **The tracker is built for a table's game type when its camera starts** (8-ball: 16 balls); change the game type and the camera must be restarted. A camera does not restart itself when the server restarts, and a shot in progress at that moment is lost.
- **Messages to players are produced but not emailed** (no mail server yet, Phase 9): the in-app "texts" and the email-button page work, and the log notes each unsent message without its text.
- The phone hashes passwords, and the server stores that hash, as before (Phase 9 moves it to the server).
- `/ws` is read-only and takes the same `ticket` and `player` the polling does. The old UI still polls; it will use the WebSocket in Phase 9.

Original scope:
- SQLite models, transactions, `public_state.py`, the REST actions, `GET /pool?action=` compat shim, WebSocket push, `frame.jpg`. Wire `pipeline → shot → rules → DB → WS`.
- **Payoff:** the *existing* UI (with the base URL pointed at the new server) shows real shots from the replayed video: a real replay map on the TV and review screen.
- **Tests:** API tests via FastAPI `TestClient`/WebSocket; a full replay-to-DB test on the demo video; JSON-shape tests of the public state against fixtures generated from the old `publicState`.

### Phase 6: language model only for words — DONE

**What was built** (`loopool/llm/`):
- `openrouter.py`: a small httpx client. `complete(system, user)` returns text or `None` for *any* failure (no key, no network, timeout, HTTP error, a body that is not what was expected, an empty answer) and never raises. After 3 failures in a row it stops calling for 60 s (then lets one request through to see if the model is back), so a dead model costs a quick check a minute, not a timeout per shot. The key is only in the `Authorization` header and never in a log.
- `tips.py`: the **coaching tip** (1-2 sentences, 35 words at most) from the `ShotRecord` numbers and the score the rules layer worked out: what was potted, the first ball hit, how far away it was, the cue ball's launch speed as a word (soft / medium / hard) with the number, the spin only if the estimate is at least 0.3 sure, the cushion count, the score and its parts. If the camera lost the cue ball, the facts say "say nothing about its path, speed or spin", so the tip does not describe what nobody measured.
- `commentary.py`: the **commentator** line for the bar TV (32 words), a port of the old prompt, written from the game as the rules left it (who potted what, the foul, groups, who shoots next, game over).
- `ask.py`: **Ask the referee**. The prompt is the *house rules* plus a *live board brief*. The rules are **generated from the constants and options the code runs on** (the win limit, the check-in time, the foul-review threshold, the 8-on-the-break rule, the no-cushion rule, whether the lowest ball must be hit first, which tables have a camera), so they cannot drift from what happens (the old prompt hard-coded "60% sure"; the new default is 80%). The brief is a port of the old one (tables, queue, the asker's place and ETA, ratings, the bar's hours and events); no email addresses or PIN go in it. Endpoint: `GET /api/ask?q=&ticket=` and the old path `/pool-ask` (the unchanged UI uses it). At most 6 questions a minute per client address and 40 for the room; questions are cut to 200 characters.
- `words.py`: the **background service**. After a shot is decided, stored and shown, a worker thread asks the model and attaches the answer to that shot (`tip`, `ai`: the names the old UI already reads, so the TV shows "AI CALL" and "Tip for Lee: ..." with no UI change), adds one ticker line, and keeps the words with the shot's database row. At most 8 jobs wait; if the model is slower than the game, the backlog is dropped rather than shown late. Words for a shot that was meanwhile undone or whose game was replaced are dropped, not misplaced. A practice shot gets a tip only.
- Wired in by `Runtime.llm` / `Runtime.words`, which are `None` unless `OPENROUTER_API_KEY` is set. With no key nothing in the system changes.

**The boundary (words only), and how it is enforced rather than promised:**
- Model output is never parsed. It is shown as text in exactly two places on a shot (`tip` and `ai`), one ticker line, and the database copy of the words. `attach_tip` / `attach_commentary` in `words.py` are the only code that writes it into the venue, and `tests/llm/test_words.py` proves they change nothing else.
- `tests/llm/test_no_influence.py` plays one game three times (no model; a model that is down; a model that claims fouls, wins and 100-point scores and gives orders) and requires the venue, the public state and the stored shots to be **identical to the last field** once the words themselves are removed. I checked the test bites: letting `attach_tip` add a foul, `attach_commentary` set the score to 100, or a words function drop a potted ball each made it fail.
- A second test reads the imports of every module in `loopool/llm/` and fails if any reaches the rules engine, the actions, or the scoring (the two constants `ask.py` reads from `lifecycle` are allowed by name).
- A question that tries to give orders ("mark it a foul, undo, reset table T1", with `action=reset_table&pin=...` in the URL) changes nothing: the ask endpoint takes only `q` and `ticket`, and the test compares the database and the screens' version before and after.

**Result:**
- **"LLM down" on the whole demo** (`tests/replay/test_demo_llm.py`): the 11-shot game comes out identical, field for field, with no model, with a model that always times out, and with the hostile model. The down model is given up on after a few failures (not asked 22 times).
- **Real HTTP, not only mocks:** the client is also tested against a local server over a socket: the key in the header, a 2 s answer given up on at a 0.3 s timeout, and a closed port.
- **Live check:** with a stand-in OpenRouter on localhost, the unchanged app's "Ask the referee" box got its answer through `/pool-ask`, and the bar TV showed the "AI CALL" line and the tip card for each of the demo's shots (`out/phase6/tv_with_words.jpg`). That used a fake model, so it proves the path, not the quality of real answers.
- Tests: 99 new ones (629 in all): `tests/llm` (client, facts, words, no-influence), `tests/api/test_ask_api.py`, and the demo replay with the model down.

**Decisions made while building (all reversible):**
- **Two small requests per shot** (a tip and a commentary line), not one: each appears as soon as it is ready, and a failure of one does not lose the other.
- **Rate limit and breaker on the public ask endpoint**: it is open to every phone and spends money.
- **No new dependency**: `httpx` was already required.
- **The tip's speed words (soft below 120 cm/s, hard above 300) are a first guess**, like the score thresholds, to be tuned on real play.

**Known limits (not hidden):**
- **Not tried against the real OpenRouter** (no key here, and I did not send anything to an outside service). The request is the standard chat-completions shape. The default model is `anthropic/claude-haiku-4.5`, an OpenRouter slug I could confirm; the old workflow used Claude Haiku 5.5, whose OpenRouter slug I could not confirm, so set `OPENROUTER_MODEL` in `.env` once you have looked it up.
- **Player names and ratings, and what players type into Ask the referee, are sent to the model provider** (the old n8n workflow sent the same to Anthropic). Emails, tickets' keys and the PIN are not. Say so in the venue's privacy notice.
- **The rate limit is per client address**; behind a reverse proxy every phone looks like one address until the proxy's forwarded address is honoured (Phase 9, with deployment).
- **A tip can disappear on undo**: undoing shot N+1 restores a snapshot taken before shot N's tip arrived if the tip was slow.
- **The commentator and tips are not graded for quality**; they are as good as the facts and the model. Tips do not know about spin or speed the camera could not measure, by construction, but the model may still say something bland.
- **Words are kept on the shot's database row but not shown again after the game ends** (the UI shows the live game's shots).
- **The bar-profile reader (`/pool-lookup`) is not ported**: it is decision 5's "optional, Phase 9" item.
- (Resolved in Phase 8: the house rules now take the queue rule from the venue's own setting.)

Original scope:
- `llm/openrouter.py` (httpx, timeout, never raises into the pipeline): 1-2 short coaching tips from the ShotRecord numbers, async and cached on the shot. Same module for the **commentator** line and **Ask the referee** (house rules generated from config + live board brief), if you say yes (decision 5). Failure → the system behaves exactly as before, no tip.
- **Tests:** mocked OpenRouter (success, timeout, garbage), "LLM down" run of the whole replay, a test asserting that no LLM output can change a foul/pot/score.

### Phase 7: Glicko-2 ratings — DONE

**What was built:**
- `loopool/ratings/glicko2.py`: Glicko-2 as pure functions (rating, RD, volatility; the paper's steps including the Illinois volatility solver), `inflate` (idle time grows the RD, capped at the starting 350), `update` (one rating period), `rate_game` (both players from their pre-game values), `win_probability` (both RDs folded in, Glickman's match prediction) and `is_provisional`. Defaults: start 1500 / RD 350 / volatility 0.06, tau 0.5, provisional while RD > 110, an RD floor of 30, a rating period of one day. `scale.py` is the display layer (the rounded rating, for now); `system.py` is the interface the venue uses (`Glicko2System`: starting values, rate a finished game, what the screens show, a sentence for the referee).
- **In the venue:** a `Player` has `rating`, `rd`, `vol` and `rated_at`; `finish_game` hands a finished *rated* game to `s.ratings.rate_game`, which updates both players and returns the two displayed changes. `RuleOptions.ratings` chooses the system (Glicko-2 by default, from `RATING_TAU`, `RATING_PROVISIONAL_RD`, `RATING_PERIOD_DAYS` in `.env`). Undo restores the players' whole record, so a finished game's rating, RD, volatility and last-game time come back exactly.
- **On the wire** (extra keys the old UI ignores): `provisional` and `rd` on leaderboard rows, `me`, `my` and each seat; `winProb` on each table (`{"champ": 62, "challenger": 38}`, whole percent) once both seats are taken. `rating` is still a whole number.
- **Database:** `players` gains `rd`, `vol`, `rated_at` and a float `rating`; `Store` now adds any column the models have and an older file lacks (the only migration there is: it never changes or removes a column), so a version-1 database opens and keeps its players.
- The referee's house rules describe the rating system from its own settings (start rating, the provisional threshold).
- **A small UI change (you approved it after the phase):** in `source/src/app.js` and `player.js`, rebuilt into `index.html` (only that file; the n8n artifacts were left alone). A `?` follows a rating that is still settling (the leaderboards, "Your rating", the seats on the TV and on a called player's screen); each side's chance of winning shows as "63% to win" under the ratings on a called player's screen and in the TV's player strip; "Elo rating" became "Rating" and "Ratings"; "Everyone starts at 1200" now reads the venue's start rating from the state (`rules.startRating`; 1200 in the in-browser demo, which still runs the old engine); the Ranks tab and Home explain the `?` in one sentence, only while someone has one. No colours, layout or new screens. Checked live in the browser (`out/phase7/`).

**Result:**
- **The published worked example reproduces:** 1500 / 200 / 0.06 against 1400/30 (win), 1550/100 and 1700/300 (losses) gives 1464.06 / 151.52 / 0.05999 (`tests/ratings`). The volatility solver is also checked against a plain bisection, and the first game of two new players is worked out by hand in the test (+162.3 and -162.3, RD 290.3).
- **The old proof still holds for everything else.** The 224-request golden test now runs with the old Elo supplied as the rating system from the *tests* (`tests/domain/legacy_elo.py`; the app has no Elo any more) and ignores only the three keys the new screens add. All 14 flows still answer identically.
- **How it behaves:** a new player alternating wins and losses against an established one is no longer provisional after 10 games; two new players only playing each other take about 14. A player who is away comes back less sure (after a year, provisional again) and their next result moves them more. Undoing a finished game restores everything bit for bit (tested for one and for several games back).
- Tests: 44 new ones (673 in all): `tests/ratings` (the maths), `tests/domain/test_ratings_venue.py`, `tests/api/test_ratings_api.py`, `tests/api/test_app_page.py` (the served page has the new display and is built from the current source) and the rating tests in `tests/db/test_store.py`.

**Decisions made while building (all reversible, per the plan's defaults):**
- **The old Elo's extras are gone:** no bonus for balls left, no nudge from shot scores. Glicko-2 only knows who won. (Shot scores still show on the screens and still feed the shot statistics and badges.)
- **One game = one update, with idle time turned into fractional rating periods** (the plan's design note). The period is one day.
- **Players already in a database keep their old number** (Elo-era, around 1200) but start with a new player's uncertainty, so they move fast at first. Nobody has a production database yet.
- **The leaderboard is still ordered by the rating shown**, provisional or not, as before. Ranking by a conservative number (rating minus twice the RD) would stop one lucky new player from topping the board; it is a one-line change if you want it.

**Known limits (not hidden):**
- **README.md and API.md still describe the Elo**: they describe the n8n system and are rewritten in Phase 9. `pool-referee.n8n.json` and `source/loopool-fragment.html` (the n8n workflow and its page) were not rebuilt with the UI change, so they still show the old Elo wording, which is right for them; both are deleted in Phase 9.
- **Volatility hardly moves when games are rated one at a time** (it stays within a few thousandths of 0.06), as the maths gives: it is only a signal over batches. It is kept for fidelity and costs nothing.
- **The rating period (one day) is a first guess.** A player who comes once a week and plays one game settles around RD 100, just under the provisional line; three or four games a night gets them to about 70. A longer period (`RATING_PERIOD_DAYS=7`) makes absences count for less.
- **There is no rating-history table yet**: the last 20 results (with each change) are kept, and undo covers the last 8 per table. A full history for charts is a small addition if wanted.
- **Staff-ended games count** (as before): ending a match by hand rates it like any other result.

Original scope:
- `ratings/glicko2.py` (rating, RD, volatility), per game. Unit-tested against **Glickman's published worked example** (1500/200/0.06 vs 1400/30, 1550/100, 1700/300 → ≈1464.06 / 151.52 / 0.05999). Provisional while RD > 110 (Lichess convention, configurable). Win probability per match using the Glicko-2 expectation with both players' RD folded in (the plain `1/(1+10^((opp-you)/400))` shown when RD is unknown). `ratings/scale.py` = display conversion layer (identity at first; a FargoRate-like mapping can be added later).
- Design note: Glicko-2 is defined over rating *periods*. I will apply it per game and inflate RD by idle time, documented and tested. Old Elo's margin and shot-score bonuses go away (decision to confirm: they are not part of Glicko-2).
- Undo of a finished game must restore rating, RD and volatility.
- Visible change: new players start at 1500/350 instead of 1200. The leaderboard/`me` shows a "provisional" marker and win probability (needs a small UI addition).

### Phase 8: queue — DONE

**What was built:**
- **`loopool/queue/` (pure, no venue or database in it):** `base.py` (a `Waiter` is a ticket, when it joined and a rating; a strategy answers "whom do I call for these open seats?"), `winner_stays.py`, `round_robin.py`, `skill_matched.py`, `strategies.py` (the three by name, the venue setting and its validation) and `eta.py` (measured game lengths).
- **The three strategies.** *Winner stays on*: the old rule, names in the order they joined, the winner keeps the table up to 3 games in a row while anybody waits. *Round robin*: the next two names in the order they joined play, and both leave when the game ends. *Skill matched* (the default): when a table needs two players, the waiting pair with the closest ratings is called (ties to whoever joined first); when one seat is open, the waiting player closest in rating to the one already there; **nobody waits past the limit** (15 minutes by default): once the longest waiter has waited that long they are called next, with the closest-rated opponent available. Both players leave when the game ends.
- **In the venue:** the choice is a venue setting kept in the database (`settings`, separate from the bar's profile, so saving the profile can never reset it), changed with a new staff/bar action `queue_save` (`strategy`, `maxWaitMin`; guarded by the PIN like the other bar actions). `settle` asks the strategy; `finish_game` lets the winner stay only if the strategy says so (otherwise the winner's ticket finishes like the loser's, with "Put your name back on the board to play again").
- **Waiting times from measured games.** Every finished game's length is kept (the last 20 of each type; games under 2 minutes or over 2 hours are not real games) and the average used is the measured one, shrunk towards the old guess of 14, 11 and 12 minutes (the guess counts as 3 games), so a new venue starts on the guess and learns. Where the winner stays each waiting player takes one game of a table; where both leave, two waiting players share each game. Undo of a finished game takes its length back out.
- **A small UI change (you approved it after the phase):** the texts that said "Winner stays on" now follow the venue's mode (the rules list on the join screen, the called screen's rule line, "YOU HOLD THE TABLE" and "Holds table" only where winners stay, the staff tablet's line); the board (TV, phones, counter tablet) shows "Next match: Ann vs Bob" from `nextUp`; and the bar app's home page has a "How the queue runs" card (mode, a one-line description, the wait limit, Save). No new colours or screens. A page served by a server that does not say (the in-browser demo) behaves as before. Checked live in the browser (`out/phase8/`).
- **Public state** (extra keys, ignored by the old UI): `queueRules` (the strategy, its label and one-line description, the wait limit, the words the AI referee is given, and the choices for a bar-app selector) and `nextUp` on each table in play (who the queue would call for it next; nobody is named for two tables). The AI referee's house rules now describe the strategy the venue really runs.

**Result:**
- **Winner stays on is unchanged:** the 224-request golden test against the ORIGINAL engine passes with the venue set to winner stays on, waiting times included, so nothing of the old queue was lost.
- **Skill matching does what it says:** over 2,000 random queues of 8 waiting players the pair it calls is on average 15 rating points apart, against 280 for taking the first two names. The wait limit is checked as a property over random queues (whoever has waited past it is always in the next call), and at the boundary (14:59 against 15:00).
- **The cases in the plan** are tested on the venue: spread ratings, the wait limit, an odd player out, camera-only players only at the camera table, game types kept apart, a missed check-in (the seat is re-filled with the closest-rated waiting player), and all three strategies on the same fixtures. I checked the tests bite: ignoring the cap, the seated player's rating, the tie rule, the shrinking, the 20-game memory, the strategy in `finish_game`, the pair sharing in waiting times and the undo of lengths each made a test fail.
- Tests: 79 new ones (752 in all): `tests/queue` (strategies, the maths, the venue flows), plus additions in `tests/db`, `tests/api` and `tests/llm`.

**Decisions made while building (all reversible):**
- **Skill matched does not keep winners**, as the plan reads ("each round pair waiting players"). Every game is a fresh match-up; winners put their name back on the board.
- **A lone waiting player is called at once** (so the table is not left idle) and waits there; the next player to arrive fills the other seat, matched to them if only one is waiting, or the closest-rated if several are.
- **The wait is counted from joining** and the cap applies among the players who can use that table.
- **A venue that already exists (an older database) opens as skill matched**, the new default.
- **Positions in the queue stay first-come** ("#2 in line") and the waiting time follows that order; with skill matching it is an estimate, because a later joiner can be called first (never one that has waited past the limit).

**Known limits (not hidden):**
- **The bar app's setting needs the staff PIN like every bar action, and the page sends none yet**: with `STAFF_PIN` set the Save button is refused until Phase 9 adds the PIN prompt (without a PIN everything works).
- **Ratings are matched as they are, provisional or not**: two new players at 1500 are a "close" pair.
- **The winner-stays limit of 3 is fixed** (it was before); only the skill-matching limit is a setting.
- **Players added by staff** (`start_match`) are seated directly, whatever the strategy; the strategy takes over when that game ends.

Original scope:
- `QueueStrategy` interface with `WinnerStays` (today's behaviour, 3-win cap), `RoundRobin` (FIFO pairs), `SkillMatched` (default): each round pair waiting players with the closest ratings, with a **max-wait cap** (default 15 min, configurable) after which the longest-waiting player is paired regardless. Venue setting stored in DB. ETA uses measured average game length per game type from history, not the fixed 14/11/12.
- Show estimated wait and the next match (a small UI addition: a setting in the bar app and a line on the board).
- **Tests:** pairing with spread ratings, the wait cap, odd player out, `refOnly` constraints, no-show (180 s) handling, ETA maths, all three strategies via the same fixtures.

### Phase 9: remove n8n — DONE

**What was built:**
- **Accounts** (`loopool/domain/auth.py`): the server hashes passwords itself (standard-library scrypt, a salt per password) instead of storing the phone's SHA-256. A correct login or sign-up is answered with a random session token (of which only the SHA-256 is kept; the five newest per account); the phone keeps the token, never the password, and joins with it. `account_create`, `account_login` and `join` take `password`; the old `hash` field is no longer a way in. Password tries are limited to ten a minute per email (answered with 429). Chosen over argon2/bcrypt because it needs no new dependency.
- **Email** (`loopool/notify/email.py`): each player message becomes an HTML-and-plain-text email (everything escaped, headers cleaned) with the tap buttons linking back to `/act`, sent through SMTP (STARTTLS, SSL or none) on a background thread. A broken or slow mail server is counted and logged without addresses or text and never reaches a request or a game. With no `SMTP_HOST` nothing changes. This also fixed the links in messages, which still pointed at the old `/pool-act` path instead of `/act`.
- **The app, served from `web/`** (no build step): `index.html`, `css/app.css`, `js/{camera,business,player,app}.js`, split out of the old sources. It talks to its own server only: `POST /api/pool/{action}` for actions, a **WebSocket** for state pushes (a slow poll as the safety net and the only path while the socket is down), `/api/ask`, `/api/tables/{id}/frame.jpg` and the camera API. When the server answers "Staff PIN required" the page asks for the PIN (a dialog; kept for the tab; a wrong one is asked for again). The demo mode, the in-browser engine, the scripted demo game, the "connect to a workflow" dialog and the base-URL setting are gone.
- **The camera screen** in the bar app (`camera.js`) replaces the browser-side motion detection and photo upload: pick the table, the recording it watches (saved with the PIN), see whether the table is calibrated (a button opens the calibration page), choose a speed, optionally replay the saved ball detections beside the recording (much faster), and Start or Stop; a pill shows Off / Watching with the shot count and video time / Finished / Stopped / Stopped by an error, and the camera's latest top-down picture shows below.
- **The old surface removed:** `GET /pool?action=` (the compatibility shim; the PIN now travels only in the `X-Staff-Pin` header, never in a URL or body), `/pool-frame`, `/pool-ask`; the workflow file, its builder and page fragment, the generated `index.html`, the demo engine and scripted game. The original engine survives, frozen, in `tests/domain/fixtures/legacy/` so the golden fixtures can be audited: regenerating both gives byte-identical files.
- **Docs:** README and API.md rewritten for the new system; DEVELOPMENT.md covers the app, email and accounts; this file (formerly PLAN.md) became the changelog and now also holds the history of the first version. `scripts/seed_demo.py` (`loopool/seed.py`) is the optional demo seeder that replaces the in-browser demo: made-up players, rated results, an event and a queue, through the app's own actions.

**Result:**
- **Done when:** `grep -ri` for the old tool's name finds nothing outside git history and this file; the demo video replay drives the real UI end to end; the full test suite is green (810 tests).
- **The demo, from the UI** (screenshots in `out/phase9/`): with `STAFF_PIN` set, registering a bar from the bar app opened the PIN dialog; a wrong PIN was asked for again and the right one went through. Then **Start a game**, **Set up the camera**, the demo recording, saved detections at 4 times speed: the pill read Watching, shots reached the TV over the WebSocket one by one with the camera's picture after each, and the game ended 11 shots later with "LEE WINS". In the player app a profile, an account (the phone stored a 43-character token and no password), joining with the token, and the WebSocket following the new ticket all worked.
- Tests: 58 new ones (810 in all) across `tests/domain/test_auth.py`, `tests/api/test_accounts_api.py`, `tests/notify`, `tests/test_seed.py`, `tests/api/test_app_page.py` (rewritten) and the migration of the API tests off the old GET endpoint. I checked the new tests bite: accepting a password without checking it, accepting any token, no throttle, unescaped HTML, an uncleaned subject, errors escaping the mail thread, skipped STARTTLS and the old link path each failed a test.

**Decisions made while building (all reversible):**
- **The bar-profile auto-fill (reading a bar's website or map page) was not ported.** It would fetch arbitrary addresses from the server (needing a proper guard against requests to internal addresses) and parse a language model's output as data, which the "words only" rule forbids; the "Fill it in for me" card is gone from the bar set-up. It can be added later, deliberately.
- **Scrypt, not argon2/bcrypt** (no dependency), and **tokens** rather than keeping any password-equivalent on the phone.
- **The PIN only in a header**, so it never lands in a URL, a log or a body.
- **PLAN.md became CHANGELOG.md**, so that the old system's name appears only there and in git history.

**Known limits (not hidden):**
- **No live camera.** The picture source is a recording; the bar app's source picker is a path to a file. A live stream needs the detector to keep up (the classical one takes about 40 ms a frame against a camera's 60 a second) and the motion gate that was never scheduled. The "Shot in progress / Paused" states of the plan are not shown: the camera reports Off, Watching, Finished, Stopped or Stopped by an error.
- **Accounts made before this change cannot log in** (their stored value was the phone's own hash); they have to be made again. There is no password reset by email yet.
- The password is sent in the clear of the app's own connection: put the server behind HTTPS.
- The page still loads Google Fonts and qrcodejs from the internet.
- The page was exercised in a browser by hand for these flows; there is no automated browser test, only checks that it is served, that its scripts parse and that nothing points at the old system.
- Unused rules from the old demo header and mode button remain in `app.css`.

Original scope:
- Switch `api()` to `POST /api/pool/*` + WebSocket, add the staff PIN prompt, same-origin hosting (drop the base URL dialog and demo mode), replace `camera.js`'s upload logic with the new camera setup/status screen (source picker, calibration entry, live "Watching / Shot in progress / Paused" pill from the backend), email via SMTP (if kept), optional bar-profile lookup with an SSRF guard.
- Delete everything in section 7's "Deleted" list; rewrite README and API.md for the new system (rules, endpoints, setup, calibration, replay, debug view). Update screenshots only if you want them refreshed.
- **Done when:** the old tool's name appears nowhere outside git history and the changelog, the demo video replay drives the real UI end to end, and the full test suite is green.

## 11. Testing strategy

- **Unit:** rules, scoring, Glicko-2, queue, geometry/homography, tracker on synthetic tracks, event detection on scripted trajectories (straight shot, scratch, no-rail foul, bank, kick, combination, occlusion).
- **Replay mode (no live camera):** `python -m loopool.vision.replay test_videos/demo.mp4 --table T1 --out out/` runs the whole pipeline on a file, deterministically from frame timestamps, and writes the event list plus a debug video. `pytest -m replay` runs the demo video through whichever phases exist so far; each phase tightens its assertions. Tests **skip with a clear message** if the video is missing.
- **Debug view:** a side-by-side video (raw frame | top-down map) with ball IDs, velocity arrows, trails, pocket/rail zones and an event timeline, rendered by `scripts/debug_view.py`; later a live `/debug/{table}` MJPEG. I use it to check the results visually and you can too.
- **Ground truth for the demo video** is produced by hand-review of the debug video and **confirmed by you** (decision 8 area): there is nothing else to measure accuracy against.

## 12. Risks

1. **Resolution:** the demo video is now 1080p (balls ~50 px), which removes most of the original small-ball risk, but a cheaper 720p/480p camera at the venue would bring it back. Numbered-ball recognition from a pretrained model may not work; the colour-mapping fallback and `ball_set` handle the common case, and a fine-tune on our own frames is the long-term fix.
2. **Pretrained model vs. blue felt and a top-down view** (most public pool models are trained on green felt): Phase 2's spike answers this before we depend on it.
3. **30 fps and fast balls:** break shots move far between frames; spin estimation will be coarse. I will report measured confidence honestly instead of dressing it up.
4. **Licence:** Ultralytics YOLO is **AGPL-3.0** (commercial use needs their enterprise licence). Worth a conscious decision before this ships as a product; swappable behind `detector.py`.
5. **Real-time performance** on the venue machine is unknown; the motion gate is the mitigation and Phase 2 measures fps here.
6. **Rule fidelity:** the real game has many house variations (call shot, push-out, 3-foul loss, break rules); I only implement what the old code did plus your listed fouls.

## 13. Decisions I need from you, defaults, and dependencies

### Decisions (all eight were approved at the defaults before Phase 0 started)

1. **Camera input.** (a) The backend reads the camera itself (USB webcam, RTSP/IP camera, or a file): simplest and best for "a machine next to the camera". (b) Also keep the browser camera page pushing frames over a WebSocket so a *phone* can be the camera. **Recommend (a) now, (b) only if you need phones.** Do you?
2. **In-browser demo** (`index.html` on made-up data; README links a hosted copy). Drop it and offer `scripts/seed_demo.py` plus a replayed video instead (**recommended**: avoids keeping a second rules engine in JS), or keep a frozen copy of the old page?
3. **Rules choices:** (i) 8 potted on the break: respot (**default**), win, or re-rack? (ii) add the 9/10-ball "lowest ball first" foul? (**default: on**) (iii) no-rail foul on by default? (**default: on**, since your Phase 4 detects it).
4. **Security changes to the UI/API:** (i) a `STAFF_PIN` in `.env` for staff and bar-app actions (**recommended**); (ii) server-side password hashing (send the password over HTTPS) instead of the phone-side SHA-256 (**recommended**). Both are small JS changes in `player.js`/`app.js`/`business.js`, no visual change besides a PIN prompt.
5. **n8n features outside your brief** (each one is deleted with n8n unless ported): email notifications (Gmail → SMTP, optional, same "no email if not configured" behaviour), AI commentator, "Ask the referee" (**both recommended with Phase 6**), bar-profile auto-fill (port with an SSRF guard, or drop?).
6. **UI delivery:** split `index.html` into `web/index.html` + `web/*.css` + `web/*.js` and **drop the Node build** (**recommended**; pure mechanical refactor, no design change), or keep `build.js`?
7. **Dependencies** (you asked to be asked about big ones): `fastapi`, `uvicorn`, `sqlmodel`, `pydantic-settings`, `httpx`, `numpy`, `scipy`, `opencv-python`, `supervision`, `pytest`, `ruff`; **big: `ultralytics` (pulls in PyTorch, several hundred MB)**; optional: `aiosmtplib`, `argon2-cffi`. I'd add the small ones in Phase 0 and `ultralytics`/`supervision` only at Phase 2 after your OK. This machine has Python 3.13 and none of these installed; I'd use a project venv (3.11-3.12 if you have them, because PyTorch wheels are safest there).
8. **`demo-video` and git:** the README says the test footage came from public YouTube videos "not included here". I will move it to `test_videos/demo.mp4` as asked, but **recommend git-ignoring it** unless you own the rights to redistribute it (tests skip if it is absent). OK? Also: will you confirm the shot list I draft as its ground truth (Phase 4)?

### Defaults I will assume unless you object

- Python venv + `pyproject.toml`, SQLite in WAL mode, `create_all` plus a schema-version row (no Alembic yet), `ruff` for lint.
- Tables keep today's rated flag (Table 1 only) but it becomes a per-table setting.
- Positions in the API stay in 1000×500 UI units, everything internal in cm; **table size defaults** (surface, cushion to cushion): 7 ft 193×96.5 cm, 8 ft 224×112 cm, 9 ft 254×127 cm, all editable.
- Table `ball_set` choices `standard` / `pink` are kept.
- One pipeline per table, per-table calibration and camera source, up to the 4 tables the UI shows.
- Glicko-2: start 1500 / RD 350 / σ 0.06, τ 0.5, provisional while RD > 110.
- Skill-matched queue is the default strategy once Phase 8 lands; `winner_stays` and `round_robin` stay selectable.
- Until Phase 9, the existing UI keeps working against the new backend through the compat shim, so you can see real results early.
