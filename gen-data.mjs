// Generate training data: scripted drivers with different habits run the real
// simulation and every junction decision they make is recorded with the
// features the game would see before the turn.
//
//   node tools/gen-data.mjs <runs> <outfile> [startSeed]

import fs from 'node:fs';
import path from 'node:path';
import { Run, Bot } from '../src/sim.js';

const RUNS = Number(process.argv[2] || 400);
const OUT = process.argv[3] || path.join(process.cwd(), 'data', 'samples.jsonl');
const START = Number(process.argv[4] || 1000);
const PERSONAS = ['commuter', 'lefty', 'righty', 'wanderer', 'courier'];
const DT = 1 / 50;
const MAX_T = 75;

fs.mkdirSync(path.dirname(OUT), { recursive: true });
const stream = fs.createWriteStream(OUT);

let total = 0;
const perPersona = {};

for (let k = 0; k < RUNS; k++) {
  const seed = START + k;
  const persona = PERSONAS[k % PERSONAS.length];
  const run = new Run({ seed, chasers: 1, predictor: null });
  const bot = new Bot(run, persona, seed * 7919 + 13);
  const runId = 'r' + seed;
  run.onJunction = (s) => {
    stream.write(JSON.stringify({
      f: Array.from(s.f, (v) => Math.round(v * 10000) / 10000),
      mask: s.mask.map((b) => (b ? 1 : 0)),
      y: s.turn,
      exits: s.exits,
      prev: s.prevTurn,
      run: runId,
      persona,
    }) + '\n');
    total++;
    perPersona[persona] = (perPersona[persona] || 0) + 1;
  };
  while (run.t < MAX_T && !run.over) {
    run.step(DT, bot.update(DT));
    run.drainEvents();
  }
}

stream.end();
console.log(JSON.stringify({ runs: RUNS, samples: total, perPersona, out: OUT }, null, 2));
