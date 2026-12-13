// Cold Read - canvas rendering. Palette: charcoal base, amber for the courier,
// red for the pursuit. No other hues.

import { CFG, nodeX, nodeY, DIRS, TURN, nearestNode, normAngle } from './sim.js';

export const PAL = {
  bg: '#0b0d0f',
  block: '#0e1215',
  blockEdge: '#1c252a',
  road: '#2b353b',
  line: '#4e5b64',
  amber: '#ffb020',
  amberDim: '#7a5310',
  red: '#ff3b30',
  redDim: '#6b1a16',
  ink: '#e8e2d6',
  dim: '#8b9298',
};

export function makeView(canvas) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  return { canvas, ctx: canvas.getContext('2d'), dpr, w: 0, h: 0, zoom: 1 };
}

export function resizeView(view) {
  const rect = view.canvas.getBoundingClientRect();
  view.dpr = Math.min(2, window.devicePixelRatio || 1);
  view.canvas.width = Math.round(rect.width * view.dpr);
  view.canvas.height = Math.round(rect.height * view.dpr);
  view.w = rect.width;
  view.h = rect.height;
  view.zoom = Math.max(0.72, Math.min(1.05, rect.width / 1180));
}

function worldTransform(view, cam) {
  const { ctx } = view;
  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  ctx.translate(view.w / 2, view.h / 2 + 40);
  ctx.scale(view.zoom, view.zoom);
  ctx.translate(-cam.x, -cam.y);
}

export function drawFrame(view, run, opts = {}) {
  const { ctx } = view;
  const p = run.player;
  const cam = {
    x: p.x + Math.cos(p.heading) * 40,
    y: p.y + Math.sin(p.heading) * 40,
  };
  // keep the viewport inside the city
  const size = run.city.size;
  const halfW = view.w / (2 * view.zoom);
  const halfH = (view.h / 2 + 60) / view.zoom;
  cam.x = size > halfW * 2 ? Math.min(Math.max(cam.x, halfW), size - halfW) : size / 2;
  cam.y = size > halfH * 2 ? Math.min(Math.max(cam.y, halfH), size - halfH) : size / 2;
  const t = opts.time || 0;

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = PAL.bg;
  ctx.fillRect(0, 0, view.canvas.width, view.canvas.height);

  worldTransform(view, cam);
  drawCity(view, run.city);
  drawOrder(view, run, t);
  drawPrediction(view, run, t);
  for (const c of run.chasers) drawChaser(view, c, t);
  drawPlayer(view, run, t);

  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  drawMinimap(view, run);
}

function drawCity(view, city) {
  const { ctx } = view;
  const size = city.size;

  // road bed
  ctx.fillStyle = PAL.road;
  ctx.fillRect(0, 0, size, size);

  // blocks
  for (let i = 0; i < city.n - 1; i++) {
    for (let j = 0; j < city.n - 1; j++) {
      const x = nodeX(i) + CFG.roadHalf;
      const y = nodeY(j) + CFG.roadHalf;
      const w = CFG.spacing - CFG.roadHalf * 2;
      const h = CFG.spacing - CFG.roadHalf * 2;
      ctx.fillStyle = PAL.block;
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = '#161d21';
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);
    }
  }

  // lane lines
  ctx.strokeStyle = PAL.line;
  ctx.lineWidth = 1;
  ctx.setLineDash([9, 12]);
  for (let i = 0; i < city.n; i++) {
    ctx.beginPath();
    ctx.moveTo(nodeX(i), 0);
    ctx.lineTo(nodeX(i), size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, nodeY(i));
    ctx.lineTo(size, nodeY(i));
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // buildings
  for (const b of city.buildings) {
    ctx.fillStyle = PAL.blockEdge;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.fillStyle = 'rgba(255, 176, 32, 0.055)';
    const wc = Math.max(1, Math.floor(b.w / 22));
    const wr = Math.max(1, Math.floor(b.h / 22));
    for (let c = 0; c < wc; c++) {
      for (let r = 0; r < wr; r++) {
        if (((c * 7 + r * 13 + Math.round(b.tone * 100)) % 5) > 1) continue;
        ctx.fillRect(b.x + 8 + c * 22, b.y + 8 + r * 22, 6, 4);
      }
    }
  }

  // city edge
  ctx.strokeStyle = PAL.redDim;
  ctx.lineWidth = 4;
  ctx.strokeRect(0, 0, size, size);
}

function drawOrder(view, run, t) {
  const { ctx } = view;
  if (!run.order) return;
  const target = run.order.stage === 'pickup' ? run.order.pickup : run.order.drop;
  const x = nodeX(target.i);
  const y = nodeY(target.j);
  const pulse = 0.5 + 0.5 * Math.sin(t * 4);

  ctx.save();
  ctx.strokeStyle = PAL.amber;
  ctx.lineWidth = 2.5;
  ctx.globalAlpha = 0.45 + 0.45 * pulse;
  ctx.beginPath();
  ctx.arc(x, y, 26 + pulse * 8, 0, Math.PI * 2);
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.fillStyle = PAL.amber;
  if (run.order.stage === 'pickup') {
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.fillRect(x - 8, y - 8, 16, 16);
  }
  ctx.font = '600 11px ui-monospace, monospace';
  ctx.fillStyle = PAL.amber;
  ctx.textAlign = 'center';
  ctx.fillText(run.order.stage === 'pickup' ? 'PICKUP' : 'DROP', x, y - 34);
  ctx.restore();
}

function drawPrediction(view, run, t) {
  const { ctx } = view;
  const pred = run.lastPrediction;
  if (!pred) return;
  const active = pred.confidence >= run.confThreshold;
  const d = (pred.inDir + [ -1, 0, 1, 2 ][pred.turn] + 4) % 4;
  const nx = nodeX(pred.node.i + DIRS[d][0]);
  const ny = nodeY(pred.node.j + DIRS[d][1]);
  const px = nodeX(pred.node.i);
  const py = nodeY(pred.node.j);

  ctx.save();
  ctx.globalAlpha = active ? 0.9 : 0.35;
  ctx.strokeStyle = PAL.red;
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 8]);
  ctx.beginPath();
  ctx.moveTo(px, py);
  ctx.lineTo(nx, ny);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.arc(nx, ny, 12, 0, Math.PI * 2);
  ctx.stroke();
  ctx.font = '600 10px ui-monospace, monospace';
  ctx.fillStyle = PAL.red;
  ctx.textAlign = 'center';
  ctx.fillText(active ? 'READ' : 'GUESS', nx, ny - 18);
  ctx.restore();
}

function carPath(ctx, len, wid) {
  ctx.beginPath();
  ctx.moveTo(len * 0.5, 0);
  ctx.lineTo(len * 0.1, -wid * 0.5);
  ctx.lineTo(-len * 0.42, -wid * 0.5);
  ctx.lineTo(-len * 0.5, -wid * 0.18);
  ctx.lineTo(-len * 0.5, wid * 0.18);
  ctx.lineTo(-len * 0.42, wid * 0.5);
  ctx.lineTo(len * 0.1, wid * 0.5);
  ctx.closePath();
}

function drawPlayer(view, run, t) {
  const { ctx } = view;
  const p = run.player;
  ctx.save();
  ctx.translate(p.x, p.y);
  ctx.rotate(p.heading);

  // headlight wash: a narrow throw ahead of the car, not over it
  const grad = ctx.createLinearGradient(20, 0, 132, 0);
  grad.addColorStop(0, 'rgba(255, 176, 32, 0.16)');
  grad.addColorStop(1, 'rgba(255, 176, 32, 0)');
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(20, -7);
  ctx.lineTo(132, -46);
  ctx.lineTo(132, 46);
  ctx.lineTo(20, 7);
  ctx.closePath();
  ctx.fill();

  // body
  ctx.shadowColor = 'rgba(255, 176, 32, 0.45)';
  ctx.shadowBlur = 10;
  ctx.fillStyle = PAL.amber;
  carPath(ctx, 34, 18);
  ctx.fill();
  ctx.shadowBlur = 0;

  // windscreen and roof line
  ctx.fillStyle = 'rgba(11, 13, 15, 0.82)';
  ctx.fillRect(2, -6, 9, 12);
  ctx.fillRect(-11, -5, 6, 10);

  // headlights
  ctx.fillStyle = '#fff3d0';
  ctx.fillRect(14, -6, 3, 4);
  ctx.fillRect(14, 2, 3, 4);

  // tail lights
  ctx.fillStyle = 'rgba(255, 59, 48, 0.9)';
  ctx.fillRect(-17, -6, 2, 4);
  ctx.fillRect(-17, 2, 2, 4);
  ctx.restore();

  // speed streaks
  if (Math.abs(p.speed) > 200) {
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 176, 32, 0.22)';
    ctx.lineWidth = 1;
    for (let k = 0; k < 3; k++) {
      const off = (t * 260 + k * 34) % 90;
      const a = p.heading + Math.PI;
      ctx.beginPath();
      ctx.moveTo(p.x + Math.cos(a) * (22 + off), p.y + Math.sin(a) * (22 + off));
      ctx.lineTo(p.x + Math.cos(a) * (46 + off), p.y + Math.sin(a) * (46 + off));
      ctx.stroke();
    }
    ctx.restore();
  }
}

function drawChaser(view, c, t) {
  const { ctx } = view;
  const v = c.v;
  const locked = c.mode === 'model';
  ctx.save();
  ctx.translate(v.x, v.y);
  ctx.rotate(v.heading);
  if (locked) {
    ctx.shadowColor = PAL.red;
    ctx.shadowBlur = 14;
  }
  ctx.fillStyle = locked ? PAL.red : '#8d2b26';
  carPath(ctx, 24, 13);
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.fillStyle = 'rgba(11, 13, 15, 0.7)';
  ctx.fillRect(-2, -4, 6, 8);
  ctx.restore();
}

function drawMinimap(view, run) {
  const { ctx } = view;
  const city = run.city;
  const pad = 18;
  const w = 132;
  const h = 132;
  const x = view.w - w - pad;
  const y = view.h - h - pad;
  const scale = w / city.size;

  ctx.save();
  ctx.globalAlpha = 0.92;
  ctx.fillStyle = 'rgba(11, 13, 15, 0.86)';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = '#232b30';
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, w, h);

  ctx.strokeStyle = '#2b343a';
  for (let i = 0; i < city.n; i++) {
    ctx.beginPath();
    ctx.moveTo(x + nodeX(i) * scale, y);
    ctx.lineTo(x + nodeX(i) * scale, y + h);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y + nodeY(i) * scale);
    ctx.lineTo(x + w, y + nodeY(i) * scale);
    ctx.stroke();
  }

  if (run.order) {
    const target = run.order.stage === 'pickup' ? run.order.pickup : run.order.drop;
    ctx.fillStyle = PAL.amber;
    ctx.fillRect(x + nodeX(target.i) * scale - 3, y + nodeY(target.j) * scale - 3, 6, 6);
  }
  for (const c of run.chasers) {
    ctx.fillStyle = PAL.red;
    ctx.beginPath();
    ctx.arc(x + c.v.x * scale, y + c.v.y * scale, 3, 0, Math.PI * 2);
    ctx.fill();
  }
  const p = run.player;
  ctx.fillStyle = PAL.ink;
  ctx.beginPath();
  ctx.arc(x + p.x * scale, y + p.y * scale, 3.4, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}
