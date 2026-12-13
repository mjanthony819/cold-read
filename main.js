// Cold Read - boot, input, loop, HUD.
//
// The only moving parts: load the trained net, wrap it in the adaptive
// predictor, run the simulation, draw it. No keys, no servers, no paid APIs.

import { Run, Bot, CFG } from './sim.js';
import { TurnNet, AdaptivePredictor } from './model.js';
import { makeView, resizeView, drawFrame, PAL } from './render.js';

const $ = (id) => document.getElementById(id);
const TURN_NAMES = ['LEFT', 'STRAIGHT', 'RIGHT', 'U-TURN'];

const view = makeView($('stage'));
let net = null;
let modelInfo = null;
let run = null;
let predictor = null;
let autopilot = null;
let running = false;
let last = 0;
let raf = 0;
let clock = 0;

const params = new URLSearchParams(location.search);
const demoMode = params.get('demo') === '1';
const recordMode = params.get('record') === '1';
const STEP = 1 / 30;
const fixedSeed = params.get('seed') ? Number(params.get('seed')) : null;

resizeView(view);
window.addEventListener('resize', () => { resizeView(view); if (run) drawFrame(view, run, { time: clock }); });

async function boot() {
  try {
    net = await TurnNet.load('turn-net.json');
    modelInfo = net.meta || {};
    const acc = modelInfo.test_accuracy ? (modelInfo.test_accuracy * 100).toFixed(1) + '%' : 'n/a';
    $('modelLine').textContent = `Model loaded: 22 features, 48-48 hidden. Held-out next-turn accuracy ${acc} against scripted drivers, ${(modelInfo.baselines ? (modelInfo.baselines.markov_prev_turn * 100).toFixed(1) + '%' : 'n/a')} for the strongest baseline.`;
  } catch (err) {
    $('modelLine').textContent = 'Model file did not load, so the pursuit falls back to plain chasing. The rest of the game still runs.';
  }
  $('play').disabled = false;
  if (demoMode) startRun(true);
}

function startRun(demo) {
  const seed = fixedSeed !== null ? fixedSeed : Math.floor(Math.random() * 1e6);
  predictor = net ? new AdaptivePredictor(net) : null;
  run = new Run({ seed, predictor, usePrediction: !!predictor, chasers: 1 });
  autopilot = demo ? new Bot(run, 'demo', seed * 3 + 11) : null;
  running = true;
  clock = 0;
  $('start').hidden = true;
  $('over').hidden = true;
  $('hud').hidden = false;
  $('readPanel').style.opacity = predictor ? '1' : '0.4';
  last = performance.now();
  cancelAnimationFrame(raf);
  if (recordMode) {
    // Frame-exact capture: the page never advances on wall-clock time, so a
    // recorder can step and screenshot without drift.
    window.__step = (n) => {
      const count = n || 1;
      for (let i = 0; i < count; i++) {
        if (run.over) break;
        run.step(STEP, autopilot ? autopilot.update(STEP) : readInput());
        const evs = run.drainEvents();
        for (const ev of evs) onEvent(ev);
        clock += STEP;
      }
      drawFrame(view, run, { time: clock });
      updateHud();
      return run.over ? 'over' : 'ok';
    };
    window.__summary = () => run.summary();
    return;
  }
  raf = requestAnimationFrame(frame);
}

const keys = new Set();
window.addEventListener('keydown', (e) => {
  if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', ' '].includes(e.key)) e.preventDefault();
  keys.add(e.key.toLowerCase());
  if (e.key.toLowerCase() === 'r' && !running && !$('start').hidden) startRun(false);
});
window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));

function readInput() {
  if (autopilot) return autopilot.update(1 / 60);
  const up = keys.has('arrowup') || keys.has('w');
  const down = keys.has('arrowdown') || keys.has('s');
  const left = keys.has('arrowleft') || keys.has('a');
  const right = keys.has('arrowright') || keys.has('d');
  let throttle = 0;
  if (up) throttle += 1;
  if (down) throttle -= 1;
  let steer = 0;
  if (left) steer -= 1;
  if (right) steer += 1;
  return { throttle, steer };
}

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (!run) return;
  clock += dt;

  const input = readInput();
  run.step(dt, input);
  const events = run.drainEvents();
  for (const ev of events) onEvent(ev);

  drawFrame(view, run, { time: clock });
  updateHud();

  if (run.over) {
    endRun();
    return;
  }
  raf = requestAnimationFrame(frame);
}

let toastTimer = 0;
function toast(text, color) {
  const el = $('toast');
  el.textContent = text;
  el.style.color = color || PAL.amber;
  el.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('on'), 900);
}

function onEvent(ev) {
  if (ev.type === 'pickup') toast('PICKED UP', PAL.amber);
  else if (ev.type === 'delivery') toast('DELIVERED +100', PAL.amber);
  else if (ev.type === 'hit') toast('IT CALLED YOU', PAL.red);
}

function updateHud() {
  if (!run) return;
  $('score').textContent = String(run.score);
  $('drops').textContent = String(run.deliveries);
  $('clock').textContent = run.t.toFixed(1);

  const pred = run.lastPrediction;
  const locked = run.lockedOn > 0.2;
  const pursuit = $('pursuit');
  pursuit.textContent = locked ? 'LOCKED ON' : 'SCANNING';
  pursuit.className = 'value' + (locked ? '' : ' calm');

  const readTurn = $('readTurn');
  const readConf = $('readConf');
  if (!predictor) {
    readTurn.textContent = 'NO MODEL LOADED';
    readTurn.className = 'read-turn idle';
    readConf.textContent = '--';
  } else if (!pred) {
    readTurn.textContent = 'WAITING FOR A JUNCTION';
    readTurn.className = 'read-turn idle';
    readConf.textContent = '--';
    setBars([0, 0, 0, 0]);
  } else {
    readTurn.textContent = TURN_NAMES[pred.turn];
    readTurn.className = 'read-turn';
    readConf.textContent = (pred.confidence * 100).toFixed(0) + '%';
    setBars(pred.p);
  }

  const s = run.stats;
  const acc = s.predicted ? (s.hits / s.predicted) * 100 : 0;
  $('readAcc').textContent = s.predicted ? `accuracy ${acc.toFixed(0)}% of ${s.predicted}` : 'accuracy --';
  const tc = s.turnCounts;
  const total = tc[0] + tc[1] + tc[2] + tc[3] || 1;
  $('readPattern').textContent = `L${Math.round((tc[0] / total) * 100)} S${Math.round((tc[1] / total) * 100)} R${Math.round((tc[2] / total) * 100)} U${Math.round((tc[3] / total) * 100)}`;
}

function setBars(p) {
  const bars = $('bars').children;
  for (let i = 0; i < 4; i++) bars[i].querySelector('i').style.setProperty('--p', String(Math.max(0.02, p[i])));
}

function endRun() {
  running = false;
  cancelAnimationFrame(raf);
  drawFrame(view, run, { time: clock });
  const s = run.summary();
  const rows = [
    ['Score', String(s.score)],
    ['Drops', String(s.deliveries)],
    ['Survived', s.seconds.toFixed(1) + ' s'],
    ['Junctions', String(s.junctions)],
    ['Turns read', String(s.predicted)],
    ['It called your turn', s.predicted ? `${(s.accuracy * 100).toFixed(0)}% (${s.hits}/${s.predicted})` : 'n/a'],
    ['Mean confidence', (s.meanConfidence * 100).toFixed(0) + '%'],
    ['Your pattern', `L ${s.turnCounts[0]} · S ${s.turnCounts[1]} · R ${s.turnCounts[2]} · U ${s.turnCounts[3]}`],
    ['Pattern entropy', s.entropy.toFixed(2) + ' bits'],
  ];
  const html = rows.map(([k, v]) => `<div class="row"><span>${k}</span><span>${v}</span></div>`).join('');
  const verdict = s.entropy > 1.7
    ? 'You drove close to random. A predictable driver is caught faster; entropy above about 1.7 bits out of 2 is why it kept guessing wrong.'
    : 'Your turns clustered. That is the habit the network was built to find: the lower the entropy, the more of your turns it called before you made them.';
  $('report').innerHTML = html + `<p class="note">${verdict} These numbers are this run only. The model card and its held-out accuracy are in the repository.</p>`;
  $('over').hidden = false;
  $('hud').hidden = true;
}

$('play').addEventListener('click', () => startRun(false));
$('watch').addEventListener('click', () => startRun(true));
$('again').addEventListener('click', () => startRun(demoMode));

boot();
