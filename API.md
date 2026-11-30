# Loopool API

One server serves the app and every endpoint, on one address (for example `http://localhost:8000`). Interactive documentation
of the typed endpoints is at `/docs` when the server runs.

| Endpoint | Method | Who calls it | What it does |
|---|---|---|---|
| `/`, `/pool-app` | GET | People | The app. Views by hash: `#play` (player), `#bar` (bar app), `#tv` (bar TV). `/pool-app` is the address in QR codes and emails. |
| `/api/pool/{action}` | POST (JSON) | The app, staff, scripts | Every action: queue, game, staff tools, accounts, the bar. Replies with the full public state. |
| `/api/state?ticket=&player=` | GET | Anything | The public state, read only. |
| `/ws?ticket=&player=` | WebSocket | The app | The public state, pushed whenever something changes, and `{"type": "shot"}` events from cameras. |
| `/api/ask?q=&ticket=` | GET | Phones | "Ask the referee": `{ok, answer}`. Rate limited. |
| `/act?a=&t=&k=&v=` | GET | Email buttons | Check in, vote, confirm or leave from a player's email (keyed per ticket); answers with a small page. |
| `/api/tables/{id}/frame.jpg` | GET | TV, phones | The camera's latest top-down picture of a table (JPEG). |
| `/api/tables/{id}/camera` | GET, POST | Bar app | A table's camera: status; `{"action": "start" \| "stop", "speed", "detections"}`. Needs the staff PIN to change. |
| `/api/tables/{id}/source` | GET, PUT | Bar app | The recording a table's camera watches. PUT needs the PIN. |
| `/api/tables/{id}/calibration` | GET, PUT | Calibration page | The table's corners (a homography) and size. PUT needs the PIN. Also `calibration/frame.jpg` and `calibration/preview`. |
| `/api/table-sizes` | GET | Calibration page | The preset table sizes. |
| `/calibrate?table=T1` | GET | Staff | The page for clicking a table's four corners. |
| `/health` | GET | Monitoring | `{ok, version}`. |

## Conventions

- **Actions:** `POST /api/pool/{action}` with the parameters as a JSON body (strings, numbers or booleans). Parameters that are objects (`event`, `profile`) may be sent as objects.
- **Replies:** every reply to an action is the full public state with `ok`; when a request is refused there are also `error` (a sentence a person can read) and `code` (400 bad request, 401 not allowed, 403 wrong link key, 409 conflict, 429 too many tries). The HTTP status is 200 either way: the screens read `ok`.
- **The staff PIN:** with `STAFF_PIN` set, staff and bar actions need it in the `X-Staff-Pin` header (a body or query parameter is not accepted). Without it a request is refused with `code: 401, error: "Staff PIN required"`. With no `STAFF_PIN` the server is open (and says so in its log at start-up). Staff actions are: `start_match`, `switch_turn`, `foul`, `set_group`, `end_match`, `next_match`, `undo`, `reset_table`, `staff`, `shot`, and the bar actions `venue_save`, `venue_open`, `venue_delete`, `event_save`, `event_remove`, `queue_save`. The camera, source and calibration writes need it too.
- **Tickets:** `join` returns the player's `ticket` in `me`; send `ticket=` on later calls to get `me` (your place, wait and result) in the state. Any call with `player=<name>` also returns `my`: that player's rating, rank, record and last games.

## The actions

**Players**

| action | params | effect |
|---|---|---|
| `state` | `ticket?`, `player?` | read only |
| `join` | `name`, `email?`, `gameType` (`8-ball`, `9-ball`, `10-ball`), `refOnly?` (camera table only), `token?` or `password?` | joins the queue; emails "you're on the board" if an email is given and a mail server is set up. Joining with the name and email (or ticket) of someone already on the board returns their ticket. If the email has an account, a `token` from a login (or the `password`) is required. |
| `checkin` | `ticket` | "I'm at the table" (3 minutes after being called, or the next name is called) |
| `leave` | `ticket` | leaves the queue or gives up a called seat |
| `flag` | `ticket` | flags the last shot as a foul: both players vote |
| `vote` | `ticket`, `vote=accept\|dispute` | a foul-review vote; if the players disagree, staff decide |
| `report` | `ticket`, `result=won\|lost` | a table without a camera: report the result |
| `confirm` | `ticket` | the other player confirms the reported result, or confirms a camera game's result; ratings update |

**Accounts** (made after a player's first game)

| action | params | effect |
|---|---|---|
| `account_create` | `name`, `email`, `password` (6 to 200 characters) | creates the account; replies `{account: {name, email, token}}`. The server keeps a salted scrypt hash of the password. |
| `account_login` | `email`, `password` | checks the password; replies `{account: {name, email, token}}` |

The `token` is what a phone keeps (and sends as `token` to `join`): 256 random bits, of which the server stores only a SHA-256 digest; the five newest per account are valid. Password tries (login, create, join with a password) are limited to ten a minute per email: more get `code: 429`. Send passwords over HTTPS.

**Staff tools** (counter tablet). All take `table` (`T1` to `T4`).

| action | params | effect |
|---|---|---|
| `start_match` | `players=Ali,Bora` (the first breaks), `gameType=8\|9\|10`, `force=1` to replace a game | starts a match; on a camera table the camera referee scores it |
| `switch_turn` | | gives the turn to the other player |
| `foul` | | a manual foul: the turn passes, ball in hand |
| `set_group` | `player`, `group=solids\|stripes` | fixes the 8-ball groups |
| `end_match` | `winner` | ends the match now and updates ratings |
| `next_match` | | calls the next people in the queue to the table |
| `undo` | | reverts the last shot or staff change (also a finished match and its ratings; the last 8 per table) |
| `reset_table` | | clears the table; the queue is called |
| `staff` | `decision=uphold\|overrule` | decides a disputed foul review |
| `shot` | `event` | a shot reported by hand or by another service: `{potted: [n], firstContact: n \| "unknown", cueBallPotted, confidence: {firstContact}, positions?}` |

**The bar** (the bar app). Players sign up for events from their phone.

| action | params | effect |
|---|---|---|
| `venue_save` | `profile` (`name`, `about`, `address`, `mapsUrl`, `phone`, `website`, `tableCount`, `tableBrand`, `tableSize`, `cues`, `hours: {mon: {open: "16:00", close: "00:00", closed: false}, ...}`) | saves the bar profile |
| `venue_open` | `open=1\|0`, `event?` | starts or ends tonight's session |
| `venue_delete` | | deletes the bar profile and its events |
| `event_save` | `event` (`id?` to edit, `title`, `kind=tournament\|league\|social\|lesson`, `date=YYYY-MM-DD`, `time=HH:MM`, `gameType`, `cap`, `fee`, `prize`, `about`) | adds or edits an event |
| `event_remove` | `id` | cancels an event |
| `event_join`, `event_leave` | `id`, `name` (or `ticket`) | a player signs up for, or drops out of, an event (no PIN) |
| `queue_save` | `strategy=skill_matched\|winner_stays\|round_robin`, `maxWaitMin?` (1 to 120, for skill matching) | how games are matched; remembered with the venue |

## The public state

Every screen reads one object (positions are on the table's 1000 x 500 canvas):

```
{ ok, error?, code?, now,
  venue:   { name, address, hours, open, ... },
  rules:   { maxWins, checkinSec, startRating },
  queueRules: { strategy, label, about, keepsWinner, maxWins, maxWaitMin, rules, choices: [{id, label, about}] },
  tables:  [ { id, name, ref, camera, camLive, gameType, status, streak, champ: Seat, challenger: Seat,
               winProb: {champ, challenger}, nextUp: [names], frameAt, canUndo,
               game?: { id, mode, status, turn, groups, onTable, positions, shots: [...last 14], lastShot, review, ballInHand,
                        winner, winReason, ... } } ],
  queue:   [ { ticket, name, gameType, refOnly, status: "waiting"|"called", table, eta: {min, table}, position } ],
  leaderboard: [ { pid, name, rating, provisional, rd, w, l, matches, winRate, shots, avgShot, fouls, best, badges } ],  (top 10)
  recent, feed, events, directory, my?, me? }
Seat = { name, rating, provisional, present, real, ticket, checkinLeft, streak }
```

A shot has `no`, `shooter`, `potted`, `firstContact`, `scratch`, `fouls`, `possible`, `reason`, and what the camera measured:
`score` and `grade` with a `breakdown`, `speedCmps`, `cushions`, `spin: {label, confidence}`, `firstContactConfidence`,
`trajectories`, and, when a language model is set up, `tip` and `ai`.

## The WebSocket

`/ws?ticket=A102&player=Ann` sends `{"type": "state", "state": {...}}` straight away and again after every change (and every
few seconds, so countdowns stay right), for that viewer: their `me` and `my`. Camera events arrive as
`{"type": "shot", "table", "kind", "gameId", "shot"}`. The page falls back to polling `/api/state` if the socket is down.

## The camera

```bash
curl -X PUT localhost:8000/api/tables/T1/source -H 'content-type: application/json' -H "X-Staff-Pin: $PIN" \
     -d '{"kind": "file", "path": "test_videos/demo.mp4"}'
curl -X POST localhost:8000/api/tables/T1/camera -H 'content-type: application/json' -H "X-Staff-Pin: $PIN" \
     -d '{"action": "start", "speed": 4}'            # `speed` 1 = as recorded; leave it out for as fast as possible
curl localhost:8000/api/tables/T1/camera              # {state: off|running|finished|stopped|failed, videoTime, shots, error}
```

A recording must be a file inside `test_videos/` or the data directory. If `name.detections.json.gz` sits beside it, `source`
reports it as `detections` and a start may pass `"detections": "<that path>"` to replay the saved ball detections instead of
detecting again (much faster). Starting needs the table calibrated (`/calibrate`).

## Rules

- **8-ball:** open table until the first legal pot sets solids or stripes (majority if both kinds go down, ties to solids). Own ball potted without a foul: keep shooting. Fouls (scratch, no ball hit, wrong ball first) give the other player ball in hand; a shot where no ball reaches a cushion after contact is sent to a vote. The 8 wins only after the group is cleared and without a foul; early, or on a foul, it loses. The 8 potted on the break is respotted.
- **9-ball and 10-ball:** the lowest ball on the table must be hit first. A legal pot keeps you shooting; the money ball (9 or 10) potted without a foul wins; on a foul it comes back and the other player has ball in hand.
- **Reviews:** a foul the camera is less than 80% sure of pauses play for a vote; staff decide a disagreement; staff can undo any call.
- **Score (0-100):** pot 55 (or 25, 12, 0 for how close a miss was), cue ball position 25, 15, 5 or 0, plus a difficulty bonus of 0, 10 or 20 (half on a miss); a foul caps it at 10. Grades: 85 Excellent, 70 Good, 50 Okay, else Needs work.
- **Queue:** `skill_matched` (default), `winner_stays` (3 in a row at most while others wait) or `round_robin`. 3 minutes to check in when called, or the next name is called.
- **Ratings:** Glicko-2 (1500 start, RD 350, volatility 0.06, tau 0.5), per game, with idle time growing the uncertainty. A rating is provisional while its RD is above 110. Only games on a camera table are rated.
- **Badges:** sharpshooter (best average shot, 5+ shots), fair play (fewest fouls per shot, 5+ shots), best shot (85+).
