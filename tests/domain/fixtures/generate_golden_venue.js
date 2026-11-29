// Generates old_venue_golden.json: what the ORIGINAL engine (source/src/engine.js) answers for whole venue flows, the
// complete public state after every request: the queue, check-in, games with real tickets (votes, flags, confirm),
// results and ratings, staff actions, undo, accounts, the bar profile and events.
// tests/domain/test_golden_venue.py replays the same requests through the Python code and compares the replies.
//
//   node tests/domain/fixtures/generate_golden_venue.js
//
// A one-off, like generate_golden.js: the old engine is deleted in Phase 9, after which the JSON is frozen.
// The old engine's pretend players are switched off by starting from an empty venue (no fake players, games, bars or
// walk-ins), which is what the new system starts with.
const fs = require('fs'), vm = require('vm'), path = require('path');
const SRC = path.join(__dirname, '..', '..', '..', 'source', 'src');
const code = ['engine.js', 'script.js'].map(f => fs.readFileSync(path.join(SRC, f), 'utf8')).join('\n');
const ctx = vm.createContext({ console, Math, Date, JSON });
vm.runInContext(code + '\nthis.__api = { handle, seedState, venueProfile };', ctx);
const api = ctx.__api;
const NOW = 1700000000000;
const clone = o => JSON.parse(JSON.stringify(o));

function emptyVenue() {
  const S = api.seedState(NOW);
  S.players = {}; S.queue = []; S.history = []; S.feed = []; S.outbox = []; S.events = []; S.directory = []; S.scheduled = [];
  S.flags = { walkIn: true };            // no scheduled walk-in "Diego"
  S.seq = 101; S.finished = 0; S.undo = {};
  S.venue = api.venueProfile({}, 4);
  S.tables.forEach(t => { t.champ = null; t.challenger = null; t.game = null; t.streak = 0; delete t.lastGame; delete t.frameAt; delete t.practice; });
  return S;
}

const SCENARIOS = [];
const step = (at, action, params, event) => ({ at, action, params: params || {}, event: event || null });
const MIN = 60000;
const ev = (potted, firstContact, o) => Object.assign({ potted, firstContact, cueBallPotted: false, confidence: {}, pockets: {}, cuePath: null, positions: null, clip: null }, o || {});
const shot = (at, e, table) => step(at, 'shot', { table: table || 'T1' }, e);

// players A (Ann) and B (Bob) get tickets A102 and A103, and are called to Table 1 (the only camera table)
const join2 = [
  step(1000, 'join', { name: 'Ann', gameType: '8-ball', refOnly: 'true' }),
  step(2000, 'join', { name: 'Bob', gameType: '8-ball', refOnly: 'true' }),
  step(3000, 'checkin', { ticket: 'A102' }),
  step(4000, 'checkin', { ticket: 'A103' }),
];
// Ann is the champ (called first), Bob the challenger and the breaker. Bob breaks, then Ann takes solids.
const opening = [shot(5000, ev([], 1)), shot(6000, ev([2], 2))];

SCENARIOS.push({ name: 'queue_call_and_check_in', steps: [
  step(500, 'state', {}), ...join2, step(5000, 'state', { ticket: 'A102', player: 'Ann' }),
] });
SCENARIOS.push({ name: 'players_with_tickets_vote_and_flag_and_the_game_ends', steps: [
  ...join2, ...opening,
  shot(7000, ev([], 12, { confidence: { firstContact: 0.5 } })),           // Ann (solids) hits a stripe, 50% sure: review
  step(8000, 'vote', { ticket: 'A102', vote: 'dispute' }),                  // Ann says no foul
  step(9000, 'vote', { ticket: 'A103', vote: 'accept' }),                   // Bob says foul: they disagree: staff
  step(10000, 'state', { ticket: 'A103' }),
  step(11000, 'staff', { table: 'T1', decision: 'overrule' }),
  shot(12000, ev([9], 9)),                                                  // Bob pots a stripe
  step(13000, 'flag', { ticket: 'A102' }),                                  // Ann flags Bob's shot
  step(14000, 'vote', { ticket: 'A103', vote: 'dispute' }), step(15000, 'vote', { ticket: 'A102', vote: 'dispute' }),
  shot(16000, ev([10, 11, 12, 13, 14, 15], 10)),
  shot(17000, ev([8], 8)),                                                  // Bob pots the 8 legally and wins
  step(18000, 'confirm', { ticket: 'A103' }), step(19000, 'confirm', { ticket: 'A102' }),
  step(20000, 'state', { ticket: 'A102', player: 'Ann' }),
] });
SCENARIOS.push({ name: 'winner_stays_on_then_hands_over_after_three_wins_when_someone_waits', steps: (() => {
  // Ann (champ) beats each challenger in turn: the challenger breaks and misses, Ann takes solids, clears them, pots the 8.
  // (Tickets are named, not numbered: a game's id comes from the same counter as ticket numbers.)
  const out = [...join2, step(4500, 'join', { name: 'Cy', gameType: '8-ball', refOnly: 'true' })];
  const annWins = (t0, loser) => [
    shot(t0, ev([], 1)), shot(t0 + 100, ev([2], 2)), shot(t0 + 200, ev([1, 3, 4, 5, 6, 7], 1)), shot(t0 + 300, ev([8], 8)),
    step(t0 + 400, 'confirm', { ticketOf: 'Ann' }), step(t0 + 500, 'confirm', { ticketOf: loser }),
  ];
  out.push(...annWins(5000, 'Bob'));                                           // game 1: Ann stays on, Cy is called
  out.push(step(8000, 'checkin', { ticketOf: 'Cy' }));                         // game 2 starts
  out.push(step(8500, 'join', { name: 'Di', gameType: '8-ball', refOnly: 'true' }));
  out.push(...annWins(9000, 'Cy'));                                            // game 2: Ann has 2 in a row; Di is called
  out.push(step(12000, 'checkin', { ticketOf: 'Di' }));                        // game 3 starts
  out.push(step(12500, 'join', { name: 'Ed', gameType: '8-ball', refOnly: 'true' }));
  out.push(...annWins(13000, 'Di'));                                           // game 3: 3 in a row with Ed waiting: handed over
  out.push(step(16000, 'state', { ticketOf: 'Ann', player: 'Ann' }));
  out.push(step(17000, 'state', { ticketOf: 'Ed' }));
  return out;
})() });
SCENARIOS.push({ name: 'a_player_who_does_not_check_in_misses_the_turn', steps: [
  step(1000, 'join', { name: 'Ann', gameType: '8-ball', refOnly: 'true' }),
  step(2000, 'join', { name: 'Bob', gameType: '8-ball', refOnly: 'true' }),
  step(3000, 'join', { name: 'Cy', gameType: '8-ball', refOnly: 'true' }),
  step(4000, 'checkin', { ticket: 'A102' }),
  step(4000 + 181 * 1000, 'state', { ticket: 'A103' }),
  step(4000 + 182 * 1000, 'checkin', { ticket: 'A104' }),
  step(4000 + 183 * 1000, 'state', { ticket: 'A103', player: 'Bob' }),
] });
SCENARIOS.push({ name: 'leaving_the_queue_and_the_board', steps: [
  ...join2.slice(0, 2),
  step(3000, 'join', { name: 'Cy', gameType: '8-ball', refOnly: 'true' }),
  step(4000, 'leave', { ticket: 'A102' }),
  step(5000, 'leave', { ticket: 'A104' }),
  step(6000, 'leave', { ticket: 'NOPE' }),
  step(7000, 'checkin', { ticket: 'A103' }), step(8000, 'checkin', { ticket: 'A102' }),
] });
SCENARIOS.push({ name: 'joining_rules_names_emails_accounts_and_game_types', steps: [
  step(1000, 'join', { name: '   ' }),
  step(2000, 'join', { name: 'Ann', email: 'not-an-email' }),
  step(3000, 'join', { name: 'Ann', email: 'ann@example.com', gameType: '9-ball', refOnly: 'true' }),   // refOnly dropped for 9-ball
  step(4000, 'join', { name: 'ann', gameType: '8-ball' }),                                                   // same name, different person
  step(5000, 'join', { name: 'ANN', email: 'ANN@example.com' }),                                             // same email: gets her ticket back
  step(6000, 'join', { name: 'Zed', gameType: 'nonsense' }),                                                 // defaults to 8-ball
  step(7000, 'account_create', { email: 'zed@example.com', hash: 'abcdef0123456789', name: 'Zed' }),
  step(8000, 'account_create', { email: 'zed@example.com', hash: 'abcdef0123456789', name: 'Zed' }),
  step(9000, 'account_login', { email: 'zed@example.com', hash: '0000000000000000' }),
  step(10000, 'account_login', { email: 'zed@example.com', hash: 'abcdef0123456789' }),
  step(11000, 'account_create', { email: 'bad', hash: 'abcdef0123456789', name: 'X' }),
  step(12000, 'account_create', { email: 'x@example.com', hash: 'short', name: 'X' }),
  step(13000, 'join', { name: 'Zoe', email: 'zed@example.com' }),                                           // an account exists for that email
  step(14000, 'join', { name: 'Zoe', email: 'zed@example.com', hash: 'abcdef0123456789' }),
  step(15000, 'state', { ticketOf: 'Zoe', player: 'zed' }),
] });
SCENARIOS.push({ name: 'a_9ball_table_without_a_camera_is_played_by_report_and_confirm', steps: [
  step(1000, 'join', { name: 'Ann', gameType: '9-ball' }), step(2000, 'join', { name: 'Bob', gameType: '9-ball' }),
  step(3000, 'checkin', { ticket: 'A102' }), step(4000, 'checkin', { ticket: 'A103' }),
  step(5000, 'report', { ticket: 'A102', result: 'won' }),
  step(6000, 'report', { ticket: 'A102', result: 'won' }),
  step(7000, 'confirm', { ticket: 'A103' }),
  step(8000, 'state', { ticket: 'A103', player: 'Bob' }),
] });
SCENARIOS.push({ name: 'staff_start_match_end_match_ratings_and_undo', steps: [
  step(1000, 'start_match', { table: 'T1', players: 'Lee, Sam', gameType: '8' }),
  step(2000, 'start_match', { table: 'T1', players: 'Lee, Sam' }),
  step(3000, 'start_match', { table: 'T1', players: 'Lee, Lee', force: '1' }),
  step(4000, 'start_match', { table: 'T1', players: 'Kim, Pat', force: '1', gameType: '10-ball' }),
  step(5000, 'switch_turn', { table: 'T1' }), step(6000, 'foul', { table: 'T1' }),
  step(7000, 'end_match', { table: 'T1', winner: 'Pat' }),
  step(8000, 'end_match', { table: 'T1', winner: 'Pat' }),
  step(9000, 'state', { player: 'Pat' }),
  step(10000, 'undo', { table: 'T1' }), step(11000, 'undo', { table: 'T1' }),
  step(12000, 'state', { player: 'Pat' }),
  step(13000, 'end_match', { table: 'T1', winner: 'Nobody' }),
  step(14000, 'reset_table', { table: 'T1' }), step(15000, 'undo', { table: 'T1' }),
  step(16000, 'next_match', { table: 'T1' }), step(17000, 'next_match', { table: 'T9' }),
  step(18000, 'start_match', { table: 'T2', players: 'Ann, Bob', gameType: '9' }),
  step(19000, 'end_match', { table: 'T2', winner: 'Ann' }),
  step(20000, 'foul', { table: 'T2' }),
] });
SCENARIOS.push({ name: 'rated_results_and_the_leaderboard', steps: (() => {
  const out = [step(1000, 'start_match', { table: 'T1', players: 'Lee, Sam', gameType: '8' })];
  let t = 2000;
  for (let g = 0; g < 7; g++) {        // seven staff-ended games on the rated table: ratings move, the board fills up
    out.push(step(t += 1000, 'end_match', { table: 'T1', winner: g % 3 === 2 ? 'Lee' : 'Sam' }));
    out.push(step(t += 1000, 'start_match', { table: 'T1', players: 'Lee, Sam', gameType: '8' }));
  }
  out.push(step(t += 1000, 'state', { player: 'sam' }));
  out.push(step(t += 1000, 'start_match', { table: 'T2', players: 'Ann, Bob', gameType: '9' }));
  out.push(step(t += 1000, 'end_match', { table: 'T2', winner: 'Ann' }));
  out.push(step(t += 1000, 'state', { player: 'Ann' }));
  return out;
})() });
SCENARIOS.push({ name: 'etas_for_several_waiting_players', steps: [
  step(1000, 'start_match', { table: 'T1', players: 'Lee, Sam', gameType: '8' }),
  step(2000, 'start_match', { table: 'T2', players: 'Kim, Pat', gameType: '9' }),
  step(3000, 'join', { name: 'Ann', gameType: '8-ball', refOnly: 'true' }),
  step(4000, 'join', { name: 'Bob', gameType: '8-ball' }),
  step(5000, 'join', { name: 'Cy', gameType: '9-ball' }),
  step(6000, 'join', { name: 'Di', gameType: '10-ball' }),
  step(7 * MIN, 'state', { ticketOf: 'Cy' }),
] });
SCENARIOS.push({ name: 'the_results_and_the_leaderboard_are_capped_at_20_and_10', steps: (() => {
  const out = []; let t = 0;
  const names = ['Ann', 'Bob', 'Cy', 'Di', 'Ed', 'Flo', 'Gus', 'Hal', 'Ivy', 'Jon', 'Kit', 'Lou'];
  for (let g = 0; g < 22; g++) {       // 22 staff-ended games on the rated table, 12 different players
    const a = names[g % 12], b = names[(g + 5) % 12];
    out.push(step(t += 1000, 'start_match', { table: 'T1', players: a + ', ' + b, gameType: '8', force: '1' }));
    out.push(step(t += 1000, 'end_match', { table: 'T1', winner: g % 3 === 0 ? b : a }));
  }
  out.push(step(t += 1000, 'state', { player: 'Lou' }));
  return out;
})() });
SCENARIOS.push({ name: 'etas_stack_up_for_the_same_table', steps: [
  step(1000, 'start_match', { table: 'T1', players: 'Lee, Sam', gameType: '8' }),
  step(2000, 'start_match', { table: 'T3', players: 'Kim, Pat', gameType: '8' }),
  step(3000, 'join', { name: 'Ann', gameType: '8-ball', refOnly: 'true' }),
  step(4000, 'join', { name: 'Bob', gameType: '8-ball', refOnly: 'true' }),
  step(5000, 'join', { name: 'Cy', gameType: '8-ball' }),
  step(6000, 'join', { name: 'Di', gameType: '8-ball' }),
  step(10 * MIN, 'state', { ticketOf: 'Di' }),
] });
SCENARIOS.push({ name: 'the_bar_profile_and_events', steps: [
  step(1000, 'venue_save', { profile: JSON.stringify({ name: 'Rack & Roll', note: 'Hello', address: '1 Main St', mapsUrl: 'https://maps.example/x', phone: '555', website: 'https://example.com', about: 'Nice bar', tableCount: 6, cues: 12, lat: 49.2, lng: -123.1, hours: { mon: { open: '12:00', close: '23:30' }, tue: { closed: true } } }) }),
  step(2000, 'venue_save', { profile: JSON.stringify({ name: '' }) }),
  step(3000, 'venue_save', { profile: JSON.stringify({ name: 'X', mapsUrl: 'http://nope' }) }),
  step(4000, 'venue_save', { profile: JSON.stringify({ name: 'Rack & Roll', website: 'ftp://no' }) }),
  step(5000, 'venue_save', { profile: 'not json' }),
  step(6000, 'event_save', { event: JSON.stringify({ title: 'Tuesday 8-ball', kind: 'league', date: '2023-11-14', time: '19:30', gameType: '9-ball', cap: 2, fee: '$10', prize: 'Tab', about: 'Fun' }) }),
  step(7000, 'event_save', { event: JSON.stringify({ title: '', date: '2023-11-14' }) }),
  step(8000, 'event_save', { event: JSON.stringify({ title: 'No date' }) }),
  step(9000, 'event_save', { event: JSON.stringify({ id: 'e999', title: 'Ghost', date: '2023-11-14' }) }),
  step(10000, 'event_join', { id: 'e101', name: 'Ann' }), step(11000, 'event_join', { id: 'e101', name: 'ann' }),
  step(12000, 'event_join', { id: 'e101', name: 'Bob' }), step(13000, 'event_join', { id: 'e101', name: 'Cy' }),
  step(14000, 'event_join', { id: 'e101' }),
  step(15000, 'event_leave', { id: 'e101', name: 'Bob' }), step(16000, 'event_leave', { id: 'e101', name: 'Bob' }),
  step(17000, 'event_save', { event: JSON.stringify({ id: 'e101', title: 'Renamed', date: '2023-11-15', cap: 500 }) }),
  step(18000, 'venue_open', { open: '1', event: 'e101' }), step(19000, 'venue_open', { open: 'true', event: 'e777' }),
  step(20000, 'venue_open', { open: '0' }),
  step(21000, 'event_remove', { id: 'e101' }), step(22000, 'event_remove', { id: 'e101' }),
  step(23000, 'venue_delete', {}),
] });
// (the old engine's demo-only actions advance, skip and reset are NOT in this fixture: the new system refuses them)
SCENARIOS.push({ name: 'unknown_actions_and_bad_requests_are_refused', steps: [
  step(1000, 'nonsense', {}),
  step(5000, 'shot', { table: 'T1' }, null), step(6000, 'shot', { table: 'T9' }, ev([], 1)),
  step(7000, 'shot', { table: 'T1' }, ev([], 1)),
  step(8000, 'vote', { ticket: 'A999', vote: 'accept' }), step(9000, 'flag', { ticket: 'A999' }),
  step(10000, 'confirm', { ticket: 'A999' }), step(11000, 'report', { ticket: 'A999' }), step(12000, 'staff', { table: 'T1', decision: 'uphold' }),
  step(13000, 'state', { k: 'x', ticket: 'A999' }),
] });

const out = [];
for (const sc of SCENARIOS) {
  let S = emptyVenue();
  const steps = [];
  for (const st of sc.steps) {
    const p = Object.assign({}, st.params);
    if (p.ticketOf) { const q = S.queue.slice().reverse().find(x => x.name === p.ticketOf); p.ticket = q ? q.ticket : 'NONE'; delete p.ticketOf; }
    if (st.action === 'shot' && st.event) p.event = JSON.stringify(st.event);
    // a shot event with no event at all: the old UI sends nothing
    const r = api.handle(S, st.action, p, NOW + st.at);
    S = r.S;
    steps.push({ at: st.at, action: st.action, params: st.params, event: st.event, response: clone(r.response), notifyCount: r.notify.length, finished: r.finished ? clone(r.finished) : null });
  }
  out.push({ name: sc.name, steps });
}
fs.writeFileSync(path.join(__dirname, 'old_venue_golden.json'), JSON.stringify({ now: NOW, scenarios: out }));
console.log('wrote', out.length, 'scenarios,', out.reduce((n, s) => n + s.steps.length, 0), 'steps');
