// Evaluate the predictor the way the game uses it.
//
//   node tools/eval-sim.mjs
//
// Two questions:
//   1. Does the online adapter learn a driver the frozen net has never seen?
//   2. Do model-driven chasers actually catch more runs than greedy chasers?

import fs from 'node:fs';
import { Run, Bot } from './sim.js';
import { TurnNet, AdaptivePredictor } from './model.js';

const DT = 1 / 50;
const MAX_T = 75;
const EPISODES = 60;
const PERSONAS = ['hybrid', 'hybrid-flee']; // both held out of training

const net = new TurnNet(JSON.parse(fs.readFileSync('turn-net.json', 'utf8')));

function makePredictor(kind) {
  if (kind === 'greedy') return null;
  if (kind === 'frozen') return new AdaptivePredictor(net, { gain: 0, maxGain: 0 });
  return new AdaptivePredictor(net);
}

function episode(seed, kind, PERSONA) {
  const predictor = makePredictor(kind);
  const run = new Run({
    seed,
    predictor,
    usePrediction: kind !== 'greedy',
    chasers: 1,
    confThreshold: 0.42,
  });
  const bot = new Bot(run, PERSONA, seed * 31 + 7);
  const preds = [];
  const observed = [];

  if (predictor) {
    const orig = predictor.predict.bind(predictor);
    predictor.predict = (f, mask, opts) => {
      const out = orig(f, mask, opts);
      preds.push(out.turn);
      return out;
    };
  }
  run.onJunction = (s) => observed.push(s.turn);

  while (run.t < MAX_T && !run.over) {
    run.step(DT, bot.update(DT));
    run.drainEvents();
  }

  // pair each prediction with the turn that actually followed
  let hits = 0;
  const perIndex = [];
  for (let i = 0; i < Math.min(preds.length, observed.length); i++) {
    const ok = preds[i] === observed[i];
    if (ok) hits++;
    perIndex.push(ok ? 1 : 0);
  }

  return {
    seed,
    captured: run.over,
    seconds: run.t,
    deliveries: run.deliveries,
    junctions: observed.length,
    predicted: perIndex.length,
    accuracy: perIndex.length ? hits / perIndex.length : 0,
    early: perIndex.slice(0, 10),
    late: perIndex.slice(10),
  };
}

function mean(a) { return a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0; }

const results = {};
for (const PERSONA of PERSONAS) {
  results[PERSONA] = {};
  for (const kind of ['greedy', 'frozen', 'adaptive']) {
  const eps = [];
  for (let k = 0; k < EPISODES; k++) eps.push(episode(9000 + k, kind, PERSONA));
  const captured = eps.filter((e) => e.captured);
  const earlyAll = eps.flatMap((e) => e.early);
  const lateAll = eps.flatMap((e) => e.late);
  results[PERSONA][kind] = {
    episodes: eps.length,
    capture_rate: captured.length / eps.length,
    mean_seconds_to_capture: mean(captured.map((e) => e.seconds)),
    mean_deliveries: mean(eps.map((e) => e.deliveries)),
    mean_junctions: mean(eps.map((e) => e.junctions)),
    prediction_accuracy: mean(eps.map((e) => e.accuracy)),
    accuracy_first_10_junctions: mean(earlyAll),
    accuracy_after_10_junctions: mean(lateAll),
  };
  }
}

const out = {
  personas: PERSONAS,
  episodes_per_condition: EPISODES,
  note:
    'Driver is a scripted bot with a junction-type habit that never appears in training. ' +
    'greedy = chasers drive at where you are; frozen = chasers use the trained net only; ' +
    'adaptive = net plus the online adapter that learns the driver during the run.',
  results,
};
fs.mkdirSync('docs', { recursive: true });
fs.writeFileSync('eval-sim.json', JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
