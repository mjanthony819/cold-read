// Cold Read - pure simulation core.
// No DOM, no canvas, no network. The browser game and the headless
// data-generation and evaluation tools all run this exact file.

export const DIRS = [[1, 0], [0, 1], [-1, 0], [0, -1]]; // E, S, W, N (screen coords, y grows down)
export const TURN = { LEFT: 0, STRAIGHT: 1, RIGHT: 2, UTURN: 3 };
export const TURN_OFFSET = [-1, 0, 1, 2]; // turn class -> offset from the incoming direction index
export const FEATURES = 22;

export const CFG = {
  grid: 11,
  spacing: 168,
  margin: 148,
  roadHalf: 40,
  carRadius: 11,
  maxFwd: 300,
  maxRev: 95,
  accel: 480,
  brake: 700,
  dragK: 1.6,
  turnRate: 4.4,
  junctionR: 46,
  captureDist: 26,
};

export function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

export function normAngle(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- city

export function makeCity(seed) {
  const rng = mulberry32(seed);
  const n = CFG.grid;
  const size = CFG.margin * 2 + (n - 1) * CFG.spacing;
  const buildings = [];
  const pad = 7;
  for (let i = 0; i < n - 1; i++) {
    for (let j = 0; j < n - 1; j++) {
      const x0 = CFG.margin + i * CFG.spacing + CFG.roadHalf + pad;
      const y0 = CFG.margin + j * CFG.spacing + CFG.roadHalf + pad;
      const x1 = CFG.margin + (i + 1) * CFG.spacing - CFG.roadHalf - pad;
      const y1 = CFG.margin + (j + 1) * CFG.spacing - CFG.roadHalf - pad;
      const cols = rng() < 0.45 ? 1 : 2;
      const rows = rng() < 0.45 ? 1 : 2;
      const gw = (x1 - x0) / cols;
      const gh = (y1 - y0) / rows;
      for (let c = 0; c < cols; c++) {
        for (let r = 0; r < rows; r++) {
          if (rng() < 0.16) continue; // empty lot
          const m = 4 + rng() * 5;
          const w = gw - m * 2;
          const h = gh - m * 2;
          if (w < 12 || h < 12) continue;
          buildings.push({
            x: x0 + c * gw + m,
            y: y0 + r * gh + m,
            w, h,
            tone: rng(),
          });
        }
      }
    }
  }
  return { seed, n, size, buildings };
}

export function nodeX(i) { return CFG.margin + i * CFG.spacing; }
export function nodeY(j) { return CFG.margin + j * CFG.spacing; }

export function exitsAt(city, i, j) {
  const out = [];
  for (let d = 0; d < 4; d++) {
    const ni = i + DIRS[d][0];
    const nj = j + DIRS[d][1];
    if (ni >= 0 && ni < city.n && nj >= 0 && nj < city.n) out.push(d);
  }
  return out;
}

export function nearestNode(city, x, y) {
  const i = clamp(Math.round((x - CFG.margin) / CFG.spacing), 0, city.n - 1);
  const j = clamp(Math.round((y - CFG.margin) / CFG.spacing), 0, city.n - 1);
  return { i, j };
}

export function nodeDist(a, b) {
  return Math.hypot(nodeX(a.i) - nodeX(b.i), nodeY(a.j) - nodeY(b.j));
}

// ---------------------------------------------------------------- vehicles

function hitsBuilding(city, x, y, r) {
  for (const b of city.buildings) {
    const cx = Math.max(b.x, Math.min(x, b.x + b.w));
    const cy = Math.max(b.y, Math.min(y, b.y + b.h));
    const dx = x - cx;
    const dy = y - cy;
    if (dx * dx + dy * dy < r * r) return true;
  }
  return false;
}

export function makeVehicle(x, y, heading) {
  return { x, y, heading, speed: 0, crash: 0 };
}

export function stepVehicle(city, v, input, dt) {
  const thr = clamp(input.throttle || 0, -1, 1);
  const st = clamp(input.steer || 0, -1, 1);
  if (thr > 0) v.speed += CFG.accel * thr * dt;
  else if (thr < 0) v.speed -= CFG.brake * -thr * dt * (v.speed > 0 ? 1 : 0.3);
  v.speed *= Math.exp(-CFG.dragK * dt);
  v.speed = clamp(v.speed, -CFG.maxRev, CFG.maxFwd);
  const grip = Math.min(1, Math.abs(v.speed) / 150);
  v.heading = normAngle(v.heading + st * CFG.turnRate * dt * grip);

  const dx = Math.cos(v.heading) * v.speed * dt;
  const dy = Math.sin(v.heading) * v.speed * dt;
  let moved = false;
  if (!hitsBuilding(city, v.x + dx, v.y, CFG.carRadius)) { v.x += dx; moved = true; }
  if (!hitsBuilding(city, v.x, v.y + dy, CFG.carRadius)) { v.y += dy; moved = true; }
  if (!moved) v.speed *= 0.3;
  v.crash = moved ? 0 : 1;
}

export function dirFromHeading(h) {
  const c = Math.cos(h);
  const s = Math.sin(h);
  let best = 0;
  let bd = -2;
  for (let d = 0; d < 4; d++) {
    const dot = c * DIRS[d][0] + s * DIRS[d][1];
    if (dot > bd) { bd = dot; best = d; }
  }
  return best;
}

export function classifyTurn(delta) {
  const a = Math.abs(delta);
  if (a < 0.55) return TURN.STRAIGHT;
  if (a > 2.1) return TURN.UTURN;
  return delta > 0 ? TURN.RIGHT : TURN.LEFT; // positive delta turns clockwise (right on screen)
}

// ---------------------------------------------------------------- junctions

export class JunctionTracker {
  constructor() {
    this.at = false;
    this.node = null;
    this.enterHeading = 0;
    this.enterSpeed = 0;
    this.enterTime = 0;
    this.lastExitTime = -99;
    this.lastTurn = null;
    this.entered = 0;
  }

  update(v, t) {
    const i = Math.round((v.x - CFG.margin) / CFG.spacing);
    const j = Math.round((v.y - CFG.margin) / CFG.spacing);
    const inGrid = i >= 0 && i < CFG.grid && j >= 0 && j < CFG.grid;
    const nx = nodeX(i);
    const ny = nodeY(j);
    const dist = Math.hypot(v.x - nx, v.y - ny);
    const ev = { enter: null, exit: null };

    if (!this.at && inGrid && dist < CFG.junctionR && Math.abs(v.speed) > 70) {
      this.at = true;
      this.node = { i, j };
      this.enterHeading = v.heading;
      this.enterSpeed = v.speed;
      this.enterTime = t;
      this.entered++;
      ev.enter = { i, j, inDir: dirFromHeading(v.heading) };
    } else if (this.at && (!inGrid || dist > CFG.junctionR * 1.6)) {
      const delta = normAngle(v.heading - this.enterHeading);
      const turn = classifyTurn(delta);
      ev.exit = { i: this.node.i, j: this.node.j, turn, delta };
      this.at = false;
      this.node = null;
      this.lastExitTime = t;
      this.lastTurn = turn;
    }
    return ev;
  }
}

export function maskFor(city, node, inDir) {
  const exits = new Set(exitsAt(city, node.i, node.j));
  const mask = [false, false, false, false];
  for (let turn = 0; turn < 4; turn++) {
    const d = (inDir + TURN_OFFSET[turn] + 4) % 4;
    mask[turn] = turn === TURN.UTURN ? true : exits.has(d);
  }
  return mask;
}

export function computeFeatures(city, tracker, player, target, chaserDist, lastTurns, t) {
  const f = new Float32Array(FEATURES);
  let k = 0;
  for (let s = 0; s < 3; s++) {
    const turn = lastTurns[s];
    if (turn === undefined || turn === null) k += 4;
    else { f[k + turn] = 1; k += 4; }
  }
  f[k++] = clamp(Math.abs(player.speed) / CFG.maxFwd, 0, 1);
  f[k++] = clamp((t - tracker.lastExitTime) / 8, 0, 1);
  f[k++] = clamp(1 - chaserDist / 500, 0, 1);

  const node = tracker.node || nearestNode(city, player.x, player.y);
  const tx = nodeX(target.i) - player.x;
  const ty = nodeY(target.j) - player.y;
  const bearing = normAngle(Math.atan2(ty, tx) - player.heading);
  f[k++] = Math.sin(bearing);
  f[k++] = Math.cos(bearing);

  f[k++] = clamp(Math.hypot(tx, ty) / 600, 0, 1);

  const exits = exitsAt(city, node.i, node.j).length;
  f[k++] = exits === 2 ? 1 : 0;
  f[k++] = exits === 3 ? 1 : 0;
  f[k++] = exits === 4 ? 1 : 0;
  f[k++] = Math.cos(bearing) > 0.3 ? 1 : 0;

  const inDir = dirFromHeading(player.heading);
  return { f, mask: maskFor(city, node, inDir), exits, node, inDir };
}

// ---------------------------------------------------------------- chasers

function bfsPath(city, from, to) {
  const key = (i, j) => j * city.n + i;
  const start = key(from.i, from.j);
  const goal = key(to.i, to.j);
  if (start === goal) return [];
  const prev = new Map();
  const seen = new Set([start]);
  const q = [from];
  while (q.length) {
    const cur = q.shift();
    for (const d of exitsAt(city, cur.i, cur.j)) {
      const ni = cur.i + DIRS[d][0];
      const nj = cur.j + DIRS[d][1];
      const kk = key(ni, nj);
      if (seen.has(kk)) continue;
      seen.add(kk);
      prev.set(kk, cur);
      if (kk === goal) {
        const path = [];
        let c = { i: ni, j: nj };
        while (c && !(c.i === from.i && c.j === from.j)) {
          path.unshift(c);
          c = prev.get(key(c.i, c.j));
        }
        return path;
      }
      q.push({ i: ni, j: nj });
    }
  }
  return [];
}

function driveToward(city, v, tx, ty, dt, speedCap) {
  const want = Math.atan2(ty - v.y, tx - v.x);
  const diff = normAngle(want - v.heading);
  const ad = Math.abs(diff);
  const cap = speedCap * (ad > 1.1 ? 0.34 : ad > 0.5 ? 0.55 : 1);
  const input = { steer: clamp(diff * 2.8, -1, 1), throttle: 0 };
  if (v.speed < cap) input.throttle = 1;
  else if (v.speed > cap * 1.15) input.throttle = -0.7;
  stepVehicle(city, v, input, dt);
}

export class Chaser {
  constructor(city, node, speedCap) {
    this.v = makeVehicle(nodeX(node.i), nodeY(node.j), 0);
    this.node = { i: node.i, j: node.j };
    this.path = [];
    this.target = null;
    this.speedCap = speedCap;
    this.mode = 'greedy';
  }

  setTarget(city, node) {
    if (this.target && this.target.i === node.i && this.target.j === node.j) return;
    this.target = { i: node.i, j: node.j };
    const here = nearestNode(city, this.v.x, this.v.y);
    this.path = bfsPath(city, here, this.target);
  }

  update(city, dt) {
    if (!this.path.length) {
      const here = nearestNode(city, this.v.x, this.v.y);
      if (this.target && !(here.i === this.target.i && here.j === this.target.j)) {
        this.path = bfsPath(city, here, this.target);
      }
    }
    const next = this.path[0];
    if (next) {
      const tx = nodeX(next.i);
      const ty = nodeY(next.j);
      if (Math.hypot(tx - this.v.x, ty - this.v.y) < 26) this.path.shift();
      else driveToward(city, this.v, tx, ty, dt, this.speedCap);
    }
  }
}

// ---------------------------------------------------------------- bot driver

const PERSONA_WEIGHTS = {
  commuter: [0.16, 0.62, 0.2, 0.02],
  lefty: [0.55, 0.25, 0.16, 0.04],
  righty: [0.16, 0.25, 0.55, 0.04],
  wanderer: [0.25, 0.25, 0.25, 0.25],
  courier: [0.2, 0.45, 0.25, 0.1],
  // held out of training on purpose: a driver whose habit depends on the
  // junction type, so the frozen net has never seen this pattern.
  hybrid: [0.25, 0.25, 0.25, 0.25],
  'hybrid-flee': [0.25, 0.25, 0.25, 0.25],
  // used by the demo autopilot: chase the parcels, but run when pressed
  demo: [0.2, 0.45, 0.25, 0.1],
};

export class Bot {
  constructor(run, persona, seed) {
    this.run = run;
    this.persona = persona;
    this.rng = mulberry32(seed >>> 0);
    this.next = null;
    this.prevDist = undefined;
    this.stuck = 0;
    this.reverse = 0;
  }

  pickTurn(node, inDir) {
    const mask = maskFor(this.run.city, node, inDir);
    const w = (PERSONA_WEIGHTS[this.persona] || PERSONA_WEIGHTS.wanderer).slice();
    if ((this.persona === 'courier' || this.persona === 'demo') && this.run.order) {
      // route properly: weight each exit by how far the road network says the
      // target still is from there, not by straight-line distance
      const target = this.run.targetNode();
      const hops = [0, 0, 0, 0];
      let best = Infinity;
      for (let t = 0; t < 4; t++) {
        const d = (inDir + TURN_OFFSET[t] + 4) % 4;
        const ni = clamp(node.i + DIRS[d][0], 0, this.run.city.n - 1);
        const nj = clamp(node.j + DIRS[d][1], 0, this.run.city.n - 1);
        hops[t] = bfsPath(this.run.city, { i: ni, j: nj }, target).length + 1;
        if (hops[t] < best) best = hops[t];
      }
      for (let t = 0; t < 4; t++) w[t] = hops[t] === best ? 1 : 0.05;
    }
    if ((this.persona.startsWith('hybrid') || this.persona === 'demo') && this.run.chasers.length) {
      let near = null;
      let nd = Infinity;
      for (const c of this.run.chasers) {
        const d = Math.hypot(c.v.x - this.run.player.x, c.v.y - this.run.player.y);
        if (d < nd) { nd = d; near = c; }
      }
      if (near && nd < 320) {
        // multiply the habit weights by how much room each exit buys, so a
        // driver who is being pressed leans away without forgetting the route
        for (let t = 0; t < 4; t++) {
          const d = (inDir + TURN_OFFSET[t] + 4) % 4;
          const ni = clamp(node.i + DIRS[d][0], 0, this.run.city.n - 1);
          const nj = clamp(node.j + DIRS[d][1], 0, this.run.city.n - 1);
          const gain = Math.hypot(nodeX(ni) - near.v.x, nodeY(nj) - near.v.y);
          w[t] *= Math.max(0.3, gain / 400);
        }
      }
    }
    if (this.persona === 'hybrid') {
      const exits = this.run.city ? mask.filter(Boolean).length : 4;
      const bias = exits >= 4 ? 0 : 1;
      for (let t = 0; t < 4; t++) w[t] = t === bias ? 0.55 : 0.15;
    }
    let total = 0;
    for (let t = 0; t < 4; t++) { if (!mask[t]) w[t] = 0; total += w[t]; }
    if (total <= 0) return mask.findIndex(Boolean);
    let r = this.rng() * total;
    for (let t = 0; t < 4; t++) {
      r -= w[t];
      if (r <= 0) return t;
    }
    return mask.findIndex(Boolean);
  }

  chooseNext(node, heading) {
    const inDir = dirFromHeading(heading);
    const turn = this.pickTurn(node, inDir);
    const d = (inDir + TURN_OFFSET[turn] + 4) % 4;
    return {
      i: clamp(node.i + DIRS[d][0], 0, this.run.city.n - 1),
      j: clamp(node.j + DIRS[d][1], 0, this.run.city.n - 1),
    };
  }

  update(dt) {
    const p = this.run.player;
    const city = this.run.city;
    const here = nearestNode(city, p.x, p.y);
    if (!this.next) this.next = this.chooseNext(here, p.heading);

    const tx = nodeX(this.next.i);
    const ty = nodeY(this.next.j);
    const dist = Math.hypot(tx - p.x, ty - p.y);
    const reached = dist < 40 || (this.prevDist !== undefined && dist > this.prevDist && this.prevDist < 85);
    this.prevDist = dist;

    if (reached) {
      this.next = this.chooseNext(this.next, p.heading);
      this.prevDist = undefined;
      this.stuck = 0;
      return { steer: 0, throttle: 0.9 };
    }

    const want = Math.atan2(ty - p.y, tx - p.x);
    const diff = normAngle(want - p.heading);
    const ad = Math.abs(diff);
    const cap = ad > 1.0 ? 120 : ad > 0.45 ? 180 : CFG.maxFwd;
    const input = { steer: clamp(diff * 3.0, -1, 1), throttle: 0 };
    if (p.speed < cap) input.throttle = 1;
    else if (p.speed > cap * 1.2) input.throttle = -0.8;

    if (Math.abs(p.speed) < 25 && p.crash) this.stuck += dt;
    else this.stuck = Math.max(0, this.stuck - dt);
    if (this.stuck > 0.8) { this.reverse = 0.6; this.stuck = 0; }
    if (this.reverse > 0) {
      this.reverse -= dt;
      input.throttle = -1;
      input.steer = -input.steer;
    }
    return input;
  }
}

// ---------------------------------------------------------------- run

export class Run {
  constructor(opts = {}) {
    this.seed = opts.seed === undefined ? 1 : opts.seed;
    this.city = opts.city || makeCity(this.seed);
    this.rng = mulberry32((this.seed ^ 0x9e3779b9) >>> 0);
    this.predictor = opts.predictor || null;
    this.usePrediction = opts.usePrediction !== false;
    this.immortal = opts.immortal === true;
    this.confThreshold = opts.confThreshold === undefined ? 0.42 : opts.confThreshold;
    this.t = 0;
    this.over = false;
    this.score = 0;
    this.deliveries = 0;
    this.events = [];
    this.lastTurns = [];
    this.tracker = new JunctionTracker();
    this.stats = {
      junctions: 0,
      predicted: 0,
      hits: 0,
      confSum: 0,
      turnCounts: [0, 0, 0, 0],
      confSeries: [],
    };
    this.lastPrediction = null;
    this.lockedOn = 0; // seconds of recent high-confidence prediction

    const start = { i: 1 + Math.floor(this.rng() * (this.city.n - 2)), j: 1 + Math.floor(this.rng() * (this.city.n - 2)) };
    this.player = makeVehicle(nodeX(start.i), nodeY(start.j), this.rng() * Math.PI * 2);
    this.chasers = [];
    this.chaserCount = opts.chasers === undefined ? 1 : opts.chasers;
    for (let k = 0; k < this.chaserCount; k++) this.spawnChaser();
    this.newOrder();
  }

  spawnChaser() {
    const city = this.city;
    let node = null;
    for (let tries = 0; tries < 40 && !node; tries++) {
      const i = Math.floor(this.rng() * city.n);
      const j = Math.floor(this.rng() * city.n);
      const d = Math.hypot(nodeX(i) - this.player.x, nodeY(j) - this.player.y);
      if (d > 520 && d < 1150) node = { i, j };
    }
    if (!node) node = { i: 0, j: 0 };
    const cap = CFG.maxFwd * Math.min(0.95, 0.68 + 0.03 * this.deliveries);
    this.chasers.push(new Chaser(city, node, cap));
  }

  targetNode() {
    if (!this.order) return nearestNode(this.city, this.player.x, this.player.y);
    return this.order.stage === 'pickup' ? this.order.pickup : this.order.drop;
  }

  newOrder() {
    const city = this.city;
    const playerNode = nearestNode(city, this.player.x, this.player.y);
    const pick = () => ({ i: Math.floor(this.rng() * city.n), j: Math.floor(this.rng() * city.n) });
    let pickup = pick();
    for (let k = 0; k < 30 && nodeDist(pickup, playerNode) < 200; k++) pickup = pick();
    let drop = pick();
    for (let k = 0; k < 30 && nodeDist(drop, pickup) < 300; k++) drop = pick();
    this.order = { pickup, drop, stage: 'pickup', age: 0 };
  }

  predict(featObj) {
    if (!this.predictor) return null;
    const prevTurn = this.lastTurns[0] === undefined ? null : this.lastTurns[0];
    return this.predictor.predict(featObj.f, featObj.mask, { prevTurn, exits: featObj.exits });
  }

  step(dt, input) {
    if (this.over) return this.events;
    this.t += dt;
    const city = this.city;
    stepVehicle(city, this.player, input, dt);
    const ev = this.tracker.update(this.player, this.t);

    if (ev.enter) {
      const target = this.targetNode();
      let chaserDist = Infinity;
      for (const c of this.chasers) chaserDist = Math.min(chaserDist, Math.hypot(c.v.x - this.player.x, c.v.y - this.player.y));
      const feat = computeFeatures(city, this.tracker, this.player, target, chaserDist, this.lastTurns, this.t);
      this.stats.junctions++;
      this.pendingSample = { f: feat.f, mask: feat.mask, exits: feat.exits, inDir: feat.inDir, node: feat.node, t: this.t };
      const pred = this.predict(feat);
      if (pred && pred.available) {
        this.lastPrediction = { turn: pred.turn, p: pred.p, confidence: pred.confidence, inDir: feat.inDir, node: feat.node };
        this.stats.predicted++;
        this.stats.confSum += pred.confidence;
        this.stats.confSeries.push(pred.confidence);
        this.events.push({ type: 'predict', turn: pred.turn, confidence: pred.confidence });
      } else {
        this.lastPrediction = null;
      }
    }

    if (ev.exit) {
      this.stats.turnCounts[ev.exit.turn]++;
      this.lastTurns.unshift(ev.exit.turn);
      if (this.lastTurns.length > 3) this.lastTurns.pop();
      if (this.lastPrediction) {
        if (this.lastPrediction.turn === ev.exit.turn) {
          this.stats.hits++;
          this.events.push({ type: 'hit' });
        } else {
          this.events.push({ type: 'miss' });
        }
      }
      this.lastPrediction = null;
      if (this.predictor && this.predictor.observe) {
        this.predictor.observe(ev.exit.turn, this.pendingSample ? this.pendingSample.exits : 4, this.lastTurns[1] === undefined ? null : this.lastTurns[1]);
      }
      if (this.pendingSample && this.onJunction) {
        this.onJunction({
          f: this.pendingSample.f,
          mask: this.pendingSample.mask,
          exits: this.pendingSample.exits,
          inDir: this.pendingSample.inDir,
          node: this.pendingSample.node,
          turn: ev.exit.turn,
          prevTurn: this.lastTurns[1] === undefined ? null : this.lastTurns[1],
          t: this.pendingSample.t,
        });
      }
      this.pendingSample = null;
    }

    // orders
    if (this.order) {
      this.order.age += dt;
      const pn = { x: this.player.x, y: this.player.y };
      const tx = this.order.stage === 'pickup' ? this.order.pickup : this.order.drop;
      const d = Math.hypot(nodeX(tx.i) - pn.x, nodeY(tx.j) - pn.y);
      if (d < 44) {
        if (this.order.stage === 'pickup') {
          this.order.stage = 'drop';
          this.events.push({ type: 'pickup' });
        } else {
          this.deliveries++;
          this.score += 100;
          this.events.push({ type: 'delivery', score: this.score });
          this.newOrder();
          if (this.deliveries % 2 === 0 && this.chasers.length < 3) this.spawnChaser();
          for (const c of this.chasers) c.speedCap = CFG.maxFwd * Math.min(0.95, 0.68 + 0.03 * this.deliveries);
        }
      }
    }

    // chasers
    const playerNode = nearestNode(city, this.player.x, this.player.y);
    const pred = this.lastPrediction;
    const useModel = this.usePrediction && pred && pred.confidence >= this.confThreshold;
    let target = playerNode;
    if (useModel) {
      const d = (pred.inDir + TURN_OFFSET[pred.turn] + 4) % 4;
      target = {
        i: clamp(pred.node.i + DIRS[d][0], 0, city.n - 1),
        j: clamp(pred.node.j + DIRS[d][1], 0, city.n - 1),
      };
    }
    this.lockedOn = useModel ? Math.min(3, this.lockedOn + dt) : Math.max(0, this.lockedOn - dt * 1.6);
    for (const c of this.chasers) {
      c.mode = useModel ? 'model' : 'greedy';
      c.setTarget(city, target);
      c.update(city, dt);
      if (!this.immortal && Math.hypot(c.v.x - this.player.x, c.v.y - this.player.y) < CFG.captureDist) {
        this.over = true;
        this.events.push({ type: 'capture' });
      }
    }
    return this.events;
  }

  drainEvents() {
    const out = this.events;
    this.events = [];
    return out;
  }

  summary() {
    const s = this.stats;
    const acc = s.predicted ? s.hits / s.predicted : 0;
    const total = s.turnCounts.reduce((a, b) => a + b, 0) || 1;
    let entropy = 0;
    for (const c of s.turnCounts) {
      const p = c / total;
      if (p > 0) entropy -= p * Math.log2(p);
    }
    return {
      seed: this.seed,
      score: this.score,
      deliveries: this.deliveries,
      seconds: this.t,
      junctions: s.junctions,
      predicted: s.predicted,
      hits: s.hits,
      accuracy: acc,
      meanConfidence: s.predicted ? s.confSum / s.predicted : 0,
      turnCounts: s.turnCounts.slice(),
      entropy,
    };
  }
}
