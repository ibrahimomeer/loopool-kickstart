// Generates old_engine_golden.json: what the ORIGINAL engine (source/src/engine.js) does for a set of games.
// The Python rules engine (loopool/domain/rules) must reproduce it; tests/domain/test_golden.py checks that.
//
//   node tests/domain/fixtures/generate_golden.js
//
// This is a one-off. The fixture is committed, so the tests never need Node. The old engine is deleted in Phase 9
// (with n8n), after which this script can no longer run and the JSON is frozen: do not try to regenerate it then.
const fs = require('fs'), vm = require('vm'), path = require('path');
const SRC = path.join(__dirname, '..', '..', '..', 'source', 'src');
const code = ['engine.js', 'script.js'].map(f => fs.readFileSync(path.join(SRC, f), 'utf8')).join('\n');
const ctx = vm.createContext({ console, Math, Date, JSON });
vm.runInContext(code + '\nthis.__api = { handle, seedState, buildScript };', ctx);
const api = ctx.__api;

const NOW = 1700000000000;
// Steps are 50 ms apart on purpose: the old engine lets its pretend players (staff-started seats count as such) confirm a
// result after 3 s, which is demo fakery that does not exist in the new engine.
const TICK_MS = 50;
const clone = o => JSON.parse(JSON.stringify(o));
// the parts of a game the UI shows and the rules decide (timestamps aside, which the test pins to NOW)
const GAME_KEYS = ['mode', 'gameType', 'turn', 'groups', 'onTable', 'positions', 'lastShot', 'shots', 'review', 'ballInHand', 'winner', 'winReason', 'lastReason', 'status', 'confirm'];

function newTable(gameType) {
  const S = api.seedState(NOW);
  const r = api.handle(S, 'start_match', { table: 'T1', players: 'Lee, Sam', gameType: String(gameType), force: '1' }, NOW);
  if (!r.response.ok) throw new Error('start_match failed: ' + r.response.error);
  return r.S;
}
function snapshot(S) {
  const t = S.tables.find(x => x.id === 'T1');
  const g = t.game;
  const game = g ? Object.fromEntries(GAME_KEYS.filter(k => k in g).map(k => [k, clone(g[k])])) : null;
  return { game, finished: S.finished || 0, champ: t.champ && t.champ.name, challenger: t.challenger && t.challenger.name };
}

function run(name, gameType, steps) {
  let S = newTable(gameType);
  const start = snapshot(S);
  const out = [];
  let tick = 0;
  for (const step of steps) {
    const before = S.feed.length;
    const p = Object.assign({ table: 'T1' }, step.params || {});
    if (step.action === 'shot') p.event = JSON.stringify(step.event);
    const r = api.handle(S, step.action, p, NOW + (++tick) * TICK_MS);
    S = r.S;
    const feed = S.feed.slice(before).map(f => ({ kind: f.kind, text: f.text }));
    out.push({
      action: step.action, params: step.params || null, event: step.event || null,
      ok: r.response.ok !== false, error: r.response.ok === false ? r.response.error : null, code: r.response.ok === false ? r.response.code : null,
      feed: S.feed.length >= before ? feed : [], after: snapshot(S),
    });
  }
  return { name, gameType, start, steps: out };
}

const shot = (event, extra) => Object.assign({ action: 'shot', event }, extra || {});
const ev = (potted, firstContact, o) => Object.assign({ potted, firstContact, cueBallPotted: false, confidence: {}, pockets: {}, cuePath: null, positions: null, clip: null }, o || {});
const scripted = api.buildScript();   // the demo's own 14-shot 8-ball game (break, scratch, a low-confidence shot, ball in hand, the 8)

const scenarios = [];

// 1. the scripted game; the low-confidence shot (shot 6) pauses for a review, resolved both ways
for (const [label, decision] of [['overruled', 'overrule'], ['upheld', 'uphold']]) {
  const steps = [];
  scripted.forEach((e, i) => {
    steps.push(shot({ potted: e.potted, firstContact: e.firstContact, cueBallPotted: e.cueBallPotted, confidence: e.confidence, pockets: e.pockets, cuePath: e.cuePath, positions: e.positions, clip: e.clip }));
    if (i === 5) steps.push({ action: 'staff', params: { decision } });
  });
  scenarios.push(run('scripted_8ball_review_' + label, 8, steps));
}

// 2. 8-ball rule cases (each starts from a fresh game; the break first, since it is special)
const brk = shot(ev([], 1));
scenarios.push(run('8ball_break_nothing_potted_then_open_table_pot_sets_groups', 8, [brk, shot(ev([3], 3)), shot(ev([11], 11)), shot(ev([], 4))]));
scenarios.push(run('8ball_open_table_first_ball_may_not_be_the_8', 8, [brk, shot(ev([], 8))]));
scenarios.push(run('8ball_break_with_scratch_gives_ball_in_hand', 8, [shot(ev([], 1, { cueBallPotted: true })), shot(ev([2], 2))]));
scenarios.push(run('8ball_no_contact_is_a_foul', 8, [brk, shot(ev([], null))]));
scenarios.push(run('8ball_unknown_first_contact_is_not_a_foul', 8, [brk, shot(ev([], 'unknown'))]));
// after the break Lee is on stripes and Sam on solids (Sam potted a solid on the open table)
scenarios.push(run('8ball_wrong_group_is_a_foul_or_a_possible_foul_by_confidence', 8, [
  brk, shot(ev([2], 2)),                                           // Sam takes solids; Sam shoots on
  shot(ev([], 12)),                                                // Sam hits a stripe first: a foul (confident)
  shot(ev([], 3, { confidence: { firstContact: 0.7 } })),          // Lee hits a solid first, but only 70% sure: review
  { action: 'staff', params: { decision: 'uphold' } },             // staff say it was a foul
  shot(ev([], 13, { confidence: { firstContact: 0.5 } })),         // Sam hits a stripe, 50% sure: review
  { action: 'staff', params: { decision: 'overrule' } },           // staff say it was not
]));
scenarios.push(run('8ball_pot_the_8_too_early_loses', 8, [brk, shot(ev([2], 2)), shot(ev([8], 8))]));
scenarios.push(run('8ball_clear_the_group_then_pot_the_8_wins', 8, [
  brk, shot(ev([2], 2)), shot(ev([1, 3, 4, 5, 6, 7], 1)), shot(ev([8], 8)),
]));
scenarios.push(run('8ball_foul_on_the_8_loses', 8, [
  brk, shot(ev([2], 2)), shot(ev([1, 3, 4, 5, 6, 7], 1)), shot(ev([8], 8, { cueBallPotted: true })),
]));
scenarios.push(run('8ball_must_hit_the_8_first_once_the_group_is_cleared', 8, [
  brk, shot(ev([2], 2)), shot(ev([1, 3, 4, 5, 6, 7], 1)), shot(ev([], 9)), shot(ev([], 8)),
]));
scenarios.push(run('8ball_8_potted_on_the_break_is_lost_in_the_old_engine', 8, [shot(ev([8], 1)), shot(ev([2], 2)), shot(ev([], 3))]));
scenarios.push(run('8ball_a_ball_not_on_the_table_cannot_be_potted_again', 8, [brk, shot(ev([2], 2)), shot(ev([2, 40], 2))]));
scenarios.push(run('8ball_pot_both_kinds_open_table_majority_sets_groups', 8, [brk, shot(ev([3, 4, 9], 3))]));
scenarios.push(run('8ball_pot_both_kinds_tie_goes_to_solids', 8, [brk, shot(ev([3, 9], 3))]));

// 3. 9-ball and 10-ball
scenarios.push(run('9ball_run_with_fouls_respot_and_win', 9, [
  shot(ev([], 1)), shot(ev([], null)), shot(ev([2], 2)), shot(ev([9], 3, { cueBallPotted: true })),
  shot(ev([3], 3)), shot(ev([9], 4)),
]));
scenarios.push(run('9ball_9_on_the_break_wins', 9, [shot(ev([9], 1))]));
scenarios.push(run('9ball_any_first_ball_is_legal_in_the_old_engine', 9, [shot(ev([], 1)), shot(ev([], 7))]));
scenarios.push(run('10ball_game_to_the_10', 10, [shot(ev([], 1)), shot(ev([4], 1)), shot(ev([], 2, { cueBallPotted: true })), shot(ev([10], 5))]));
scenarios.push(run('9ball_potting_the_9_after_a_miss_wins', 9, [shot(ev([], 1)), shot(ev([9], 3))]));

// 4. staff actions and undo
scenarios.push(run('staff_switch_turn_foul_set_group_and_undo', 8, [
  brk, shot(ev([3], 3)),
  { action: 'switch_turn' }, { action: 'foul' },
  { action: 'set_group', params: { player: 'Sam', group: 'stripes' } },
  { action: 'set_group', params: { player: 'Nobody', group: 'stripes' } },
  { action: 'undo' }, { action: 'undo' }, { action: 'undo' }, { action: 'undo' },
]));
scenarios.push(run('staff_set_group_is_8ball_only', 9, [{ action: 'set_group', params: { player: 'Sam', group: 'solids' } }]));
scenarios.push(run('staff_actions_refused_during_a_review', 8, [
  brk, shot(ev([2], 2)), shot(ev([], 12, { confidence: { firstContact: 0.5 } })),   // Sam (solids) hits a stripe: review
  { action: 'switch_turn' }, { action: 'foul' }, { action: 'set_group', params: { player: 'Sam', group: 'stripes' } },
  shot(ev([], 3)),                                                                   // a shot while the review is open
  { action: 'staff', params: { decision: 'uphold' } },
  { action: 'staff', params: { decision: 'uphold' } },                               // nothing left to decide
]));
scenarios.push(run('staff_actions_refused_while_the_players_confirm_the_result', 8, [
  brk, shot(ev([2], 2)), shot(ev([1, 3, 4, 5, 6, 7], 1)), shot(ev([8], 8)),
  { action: 'switch_turn' }, { action: 'foul' }, { action: 'set_group', params: { player: 'Sam', group: 'stripes' } },
]));
scenarios.push(run('staff_end_match_and_undo_a_finished_game', 8, [
  brk, shot(ev([2], 2)), { action: 'end_match', params: { winner: 'Lee' } }, { action: 'undo' },
]));
scenarios.push(run('shot_on_a_game_that_is_over_is_refused', 8, [
  brk, shot(ev([2], 2)), shot(ev([1, 3, 4, 5, 6, 7], 1)), shot(ev([8], 8)), shot(ev([], 9)),
]));

fs.writeFileSync(path.join(__dirname, 'old_engine_golden.json'), JSON.stringify({ now: NOW, tickMs: TICK_MS, scenarios }, null, 1));
console.log('wrote', scenarios.length, 'scenarios,', scenarios.reduce((n, s) => n + s.steps.length, 0), 'steps');
