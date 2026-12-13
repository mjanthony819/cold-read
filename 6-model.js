// Cold Read - turn predictor: a frozen small MLP plus an online adapter that
// personalises it to whoever is driving. Pure math, importable in Node and the
// browser. No network, no keys.

const NEG = -1e9;

function relu(x) { return x > 0 ? x : 0; }

function softmaxMasked(logits, mask) {
  const z = [0, 0, 0, 0];
  let max = -Infinity;
  for (let i = 0; i < 4; i++) {
    z[i] = mask[i] ? logits[i] : NEG;
    if (z[i] > max) max = z[i];
  }
  let sum = 0;
  const p = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) { p[i] = Math.exp(z[i] - max); sum += p[i]; }
  for (let i = 0; i < 4; i++) p[i] /= sum;
  return p;
}

export class TurnNet {
  constructor(json) {
    this.in = json.in;
    this.h1 = json.h1;
    this.h2 = json.h2;
    this.w1 = json.w1; this.b1 = json.b1;
    this.w2 = json.w2; this.b2 = json.b2;
    this.w3 = json.w3; this.b3 = json.b3;
    this.meta = json.meta || {};
  }

  static async load(url) {
    const res = await fetch(url, { cache: 'no-cache' });
    if (!res.ok) throw new Error('model load failed: ' + res.status);
    return new TurnNet(await res.json());
  }

  logits(f) {
    const a1 = new Float32Array(this.h1);
    for (let j = 0; j < this.h1; j++) {
      let s = this.b1[j];
      const row = this.w1[j];
      for (let i = 0; i < this.in; i++) s += row[i] * f[i];
      a1[j] = relu(s);
    }
    const a2 = new Float32Array(this.h2);
    for (let j = 0; j < this.h2; j++) {
      let s = this.b2[j];
      const row = this.w2[j];
      for (let i = 0; i < this.h1; i++) s += row[i] * a1[i];
      a2[j] = relu(s);
    }
    const out = [0, 0, 0, 0];
    for (let k = 0; k < 4; k++) {
      let s = this.b3[k];
      const row = this.w3[k];
      for (let i = 0; i < this.h2; i++) s += row[i] * a2[i];
      out[k] = s;
    }
    return out;
  }
}

// Online adapter: a small Dirichlet count over (previous turn, junction type)
// that starts weak and takes over only as evidence accumulates. The frozen net
// supplies the prior; the adapter learns the driver in front of it.
export class AdaptivePredictor {
  constructor(net, opts = {}) {
    this.net = net;
    this.alpha = opts.alpha === undefined ? 2.0 : opts.alpha;
    this.gain = opts.gain === undefined ? 0.55 : opts.gain;
    this.maxGain = opts.maxGain === undefined ? 1.9 : opts.maxGain;
    this.reset();
  }

  reset() {
    this.buckets = new Map();
    this.total = 0;
  }

  bucketKey(prevTurn, exits) {
    const pt = prevTurn === null || prevTurn === undefined ? 4 : prevTurn;
    const et = exits === 2 ? 0 : exits === 3 ? 1 : 2;
    return pt * 3 + et;
  }

  observe(turn, exits, prevTurn) {
    const k = this.bucketKey(prevTurn, exits);
    let c = this.buckets.get(k);
    if (!c) { c = [0, 0, 0, 0]; this.buckets.set(k, c); }
    c[turn] += 1;
    this.total += 1;
  }

  adaptPrior(prevTurn, exits) {
    const k = this.bucketKey(prevTurn, exits);
    const c = this.buckets.get(k);
    const p = [0, 0, 0, 0];
    if (!c) { for (let i = 0; i < 4; i++) p[i] = 0.25; return p; }
    const n = c[0] + c[1] + c[2] + c[3];
    for (let i = 0; i < 4; i++) p[i] = (c[i] + this.alpha * 0.25) / (n + this.alpha);
    return p;
  }

  predict(f, mask, opts = {}) {
    const prevTurn = opts.prevTurn === undefined ? null : opts.prevTurn;
    const exits = opts.exits === undefined ? 4 : opts.exits;
    const netLogits = this.net.logits(f);
    const pNet = softmaxMasked(netLogits, mask);

    const pAdapt = this.adaptPrior(prevTurn, exits);
    const w = Math.min(this.maxGain, this.gain * Math.sqrt(this.total));

    const blended = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      blended[i] = mask[i] ? Math.log(pNet[i] + 1e-9) + w * Math.log(pAdapt[i] + 1e-9) : NEG;
    }
    const p = softmaxMasked(blended, mask);
    let best = -1;
    let bp = -1;
    let avail = 0;
    for (let i = 0; i < 4; i++) {
      if (mask[i]) avail++;
      if (p[i] > bp) { bp = p[i]; best = i; }
    }
    return { p, turn: best, confidence: bp, available: avail > 1, pNet, pAdapt, weight: w };
  }
}
