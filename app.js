// app.js — wires the page together: reads the settings, runs the federated rounds, draws results.
import { makeRng, shuffle, partitionIID, partitionDirichlet, classCounts, heterogeneityScore, sampleClients, flatten, unflatten, pca2 } from './fl-core.js';
import { ATTACKS, chooseAttackers, flipLabels, poisonBackdoor, stampTrigger, craftUpdate } from './attacks.js';
import { DEFENSES, aggregate, detectionStats, norm } from './defenses.js';
import { PRIVACY, computeEpsilon, localDp, dpFedAvg, secureAggregate, clipToNorm, addGaussianNoise } from './privacy.js';
import { reconstruct, matchImages, layerInfo } from './inversion.js';
import { CONFIG_KEYS, encodeConfig, decodeConfig } from './config.js';
import { loadMnist, makeSynthetic, gatherRows } from './data.js';
import { createModel, getWeights, trainClient, evaluate, makeTestTensors, chooseBackend, targetRate } from './fl-train.js';
import { IMAGE_SIZE } from './data.js';
import { WorkflowView } from './workflow.js';

const tf = window.tf;
const $ = (id) => document.getElementById(id);
const TEST_SIZE = 2000;
const COLORS = ['#2f6fde', '#e8743b', '#19a979', '#945ecf', '#d64f6e', '#13a4b4', '#8a6d3b', '#525df4'];
const DASHES = [[], [8, 4], [2, 3], [10, 3, 2, 3]];

const runs = [];          // results of every run in this session (also exposed for automated tests)
window.flRuns = runs;
let stopRequested = false;
let sweepStop = false;
const dataCache = new Map();
let inspectRun = null;    // run shown in the client inspector

const flow = new WorkflowView($('flow'), $('explainTitle'), $('explainText'), $('nextBtn'), (i) => {
  $('inspectSel').value = String(i);
  renderInspector();
});

function log(msg) {
  const el = $('log');
  el.textContent += msg + '\n';
  el.scrollTop = el.scrollHeight;
}
function setStatus(msg) { $('status').textContent = msg; }

function readConfig() {
  const num = (id) => Number($(id).value);
  return {
    dataset: $('dataset').value, trainSize: num('trainSize'), model: $('model').value,
    algorithm: $('algorithm').value, mu: num('mu'),
    numClients: num('numClients'), partition: $('partition').value, alpha: num('alpha'),
    fraction: num('fraction'), rounds: num('rounds'), epochs: num('epochs'), batch: num('batch'),
    lr: num('lr'), seed: num('seed'), backend: $('backend').value,
    attack: $('attack').value, attackFrac: num('attackFrac'), sourceClass: num('sourceClass'), targetClass: num('targetClass'),
    poisonFrac: num('poisonFrac'), attackScale: num('attackScale'),
    defense: $('defense').value, trim: num('trim'), krumF: num('krumF'), clipTau: num('clipTau'),
    privacy: $('privacy').value, clipS: num('clipS'), sigma: num('sigma'), delta: num('delta'),
    epsTarget: num('epsTarget'), stopAtBudget: $('stopAtBudget').checked,
    secagg: $('secagg').checked, invert: $('invert').checked,
    speed: $('speed').value, stepMode: $('stepMode').checked,
  };
}

async function getData(cfg) {
  const key = cfg.dataset + ':' + cfg.trainSize;
  if (!dataCache.has(key)) {
    const data = cfg.dataset === 'mnist'
      ? await loadMnist(cfg.trainSize, TEST_SIZE, setStatus)
      : makeSynthetic(cfg.trainSize, TEST_SIZE, 7);
    dataCache.set(key, data);
  }
  return dataCache.get(key);
}

// ---------- drawing ----------
/** Line chart of one series per run. getPoints(run) -> [{x, y}]. */
function drawLineChart(canvasId, getPoints, { percent = false } = {}) {
  const c = $(canvasId), ctx = c.getContext('2d');
  const W = c.width, H = c.height, L = 64, R = 16, T = 14, B = 50;
  ctx.clearRect(0, 0, W, H);
  const series = runs.map(getPoints);
  const maxX = Math.max(1, ...runs.map((r) => r.rounds));
  const dataMax = Math.max(0, ...series.flat().map((p) => p.y));
  const yMax = percent ? 1 : niceCeil(dataMax || 1);
  const X = (x) => L + (x / maxX) * (W - L - R);
  const Y = (y) => T + (1 - y / yMax) * (H - T - B);
  ctx.font = '17px system-ui, sans-serif';
  ctx.strokeStyle = '#e3e6ec'; ctx.fillStyle = '#5b6475'; ctx.lineWidth = 1;
  for (let k = 0; k <= 5; k++) {
    const v = (yMax * k) / 5;
    ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(percent ? Math.round(v * 100) + '%' : formatNum(v), L - 8, Y(v) + 6);
  }
  const step = Math.max(1, Math.ceil(maxX / 10));
  ctx.textAlign = 'center';
  for (let r = 0; r <= maxX; r += step) ctx.fillText(String(r), X(r), H - B + 22);
  ctx.fillText('Round', (L + W - R) / 2, H - 2);
  series.forEach((pts, i) => {
    if (pts.length === 0) return;
    ctx.strokeStyle = COLORS[i % COLORS.length];
    ctx.lineWidth = 2.5;
    ctx.setLineDash(DASHES[i % DASHES.length]); // line style varies too, so colour is not the only cue
    ctx.beginPath();
    pts.forEach((p, j) => (j ? ctx.lineTo(X(p.x), Y(p.y)) : ctx.moveTo(X(p.x), Y(p.y))));
    ctx.stroke();
    ctx.setLineDash([]);
  });
}
function niceCeil(v) {
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function formatNum(v) { return v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2); }

function drawCharts() {
  drawLineChart('chart', (r) => r.points.map((p) => ({ x: p.round, y: p.accuracy })), { percent: true });
  drawLineChart('driftChart', (r) => r.drift.map((d) => ({ x: d.round, y: d.value })));
  drawLineChart('asrChart', (r) => r.asr.map((d) => ({ x: d.round, y: d.value })), { percent: true });
  drawLineChart('epsChart', (r) => r.eps.map((d) => ({ x: d.round, y: d.value })));
  drawTradeoff();
  $('legend').innerHTML = runs.map((run, i) =>
    `<div><span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>Run ${i + 1}: ${run.label}</div>`).join('');
}

function drawHeatmap(counts) {
  const c = $('heatmap'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, L = 92, T = 30, R = 8, B = 8;
  ctx.clearRect(0, 0, W, H);
  const rows = counts.length, cols = counts[0].length;
  const cw = (W - L - R) / cols, ch = (H - T - B) / rows;
  const max = Math.max(...counts.flat());
  ctx.font = '17px system-ui, sans-serif'; ctx.textAlign = 'center';
  ctx.fillStyle = '#5b6475';
  for (let k = 0; k < cols; k++) ctx.fillText(String(k), L + k * cw + cw / 2, 20);
  counts.forEach((row, i) => {
    if (ch >= 18 || i % Math.ceil(18 / ch) === 0) {
      ctx.fillStyle = '#5b6475'; ctx.textAlign = 'right';
      ctx.fillText(rows === 1 ? 'All data' : 'Client ' + (i + 1), L - 8, T + i * ch + ch / 2 + 6);
    }
    row.forEach((v, k) => {
      const share = v / max;
      ctx.fillStyle = `rgba(47,111,222,${0.06 + 0.94 * share})`;
      const gap = ch >= 6 ? 1 : 0;
      ctx.fillRect(L + k * cw + 1, T + i * ch + gap, cw - 2, Math.max(ch - 2 * gap, 0.5));
      if (ch >= 24) {
        ctx.fillStyle = share > 0.55 ? '#fff' : '#1d2433'; ctx.textAlign = 'center';
        ctx.fillText(String(v), L + k * cw + cw / 2, T + i * ch + ch / 2 + 6);
      }
    });
  });
}

function addRunRow(run, i) {
  const tr = document.createElement('tr');
  tr.innerHTML = `<td><span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>${i + 1}</td>
    <td>${run.label}</td><td class="acc">—</td><td class="asr">—</td><td class="caught">—</td><td class="leak">—</td><td class="spr">—</td><td>${run.backend}</td>`;
  $('runsBody').appendChild(tr);
  return tr;
}

/** Scatter of client updates in 2D. points: [{x, y, attacker, flagged, id}] */
function drawMap(points, message) {
  const c = $('mapChart'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, pad = 36;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#e3e6ec'; ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  if (!points || points.length < 2) {
    ctx.fillStyle = '#5b6475'; ctx.font = '17px system-ui, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(message || 'Run a federated experiment to see the update map', W / 2, H / 2);
    return;
  }
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const span = (v) => Math.max(Math.max(...v) - Math.min(...v), 1e-9);
  const sx = span(xs), sy = span(ys), s = Math.min((W - 2 * pad) / sx, (H - 2 * pad) / sy);
  const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
  const X = (v) => W / 2 + (v - cx) * s, Y = (v) => H / 2 - (v - cy) * s;
  ctx.font = '15px system-ui, sans-serif'; ctx.textAlign = 'center';
  const labelled = [];
  points.forEach((p) => {
    const x = X(p.x), y = Y(p.y);
    ctx.beginPath();
    if (p.attacker) { ctx.moveTo(x, y - 11); ctx.lineTo(x + 10, y + 7); ctx.lineTo(x - 10, y + 7); ctx.closePath(); ctx.fillStyle = '#d23b3b'; }
    else { ctx.arc(x, y, 8, 0, 2 * Math.PI); ctx.fillStyle = '#2f6fde'; }
    ctx.fill();
    if (p.flagged) { ctx.beginPath(); ctx.arc(x, y, 15, 0, 2 * Math.PI); ctx.strokeStyle = '#1d2433'; ctx.lineWidth = 2.5; ctx.stroke(); }
    // Label each mark with its client number, unless it would sit on top of another label.
    if (labelled.every(([lx, ly]) => Math.hypot(lx - x, ly - y) > 22)) {
      ctx.fillStyle = '#1d2433'; ctx.fillText(String(p.id + 1), x, y - 18);
      labelled.push([x, y]);
    }
  });
  const hidden = points.length - labelled.length;
  if (hidden > 0) {
    ctx.fillStyle = '#5b6475'; ctx.textAlign = 'left'; ctx.font = '14px system-ui, sans-serif';
    ctx.fillText(`${hidden} overlapping label${hidden === 1 ? '' : 's'} hidden: those updates are almost identical`, 10, H - 10);
  }
}

function addDefenseRow(r, attackersSel, flaggedIds, stats) {
  const tr = document.createElement('tr');
  const list = (ids) => ids.length ? ids.map((i) => i + 1).join(', ') : '—';
  tr.innerHTML = `<td>${r}</td><td>${list(attackersSel)}</td><td>${list(flaggedIds)}</td><td>${stats.tp} of ${attackersSel.length}</td><td>${stats.fp}</td>`;
  $('defenseBody').prepend(tr);
}

/** Privacy–utility scatter: final accuracy against ε (log scale) for finished DP runs. */
function drawTradeoff() {
  const c = $('tradeChart'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, L = 64, R = 16, T = 14, B = 50;
  ctx.clearRect(0, 0, W, H);
  const pts = runs.map((r, i) => ({ r, i })).filter(({ r }) => r.done && r.privacy !== 'none' && r.eps.length && isFinite(r.eps.at(-1).value) && r.points.length - 1 === r.rounds) // full-length runs only, so dots are comparable
    .map(({ r, i }) => ({ x: Math.max(r.eps.at(-1).value, 0.01), y: r.points.at(-1).accuracy, i, local: r.privacy === 'local' }));
  const base = runs.filter((r) => r.done && r.privacy === 'none' && r.algorithm !== 'centralized' && r.attack === 'none');
  const lo = Math.pow(10, Math.floor(Math.log10(Math.min(0.5, ...pts.map((p) => p.x)))));
  const hi = Math.pow(10, Math.ceil(Math.log10(Math.max(20, ...pts.map((p) => p.x)))));
  const X = (v) => L + (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)) * (W - L - R);
  const Y = (v) => T + (1 - v) * (H - T - B);
  ctx.font = '17px system-ui, sans-serif'; ctx.strokeStyle = '#e3e6ec'; ctx.fillStyle = '#5b6475'; ctx.lineWidth = 1;
  for (let k = 0; k <= 5; k++) { const v = k / 5; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke(); ctx.textAlign = 'right'; ctx.fillText(Math.round(v * 100) + '%', L - 8, Y(v) + 6); }
  ctx.textAlign = 'center';
  for (let e = lo; e <= hi * 1.0001; e *= 10) { ctx.beginPath(); ctx.moveTo(X(e), T); ctx.lineTo(X(e), H - B); ctx.stroke(); ctx.fillText(String(+e.toPrecision(2)), X(e), H - B + 22); }
  ctx.fillText('ε spent (log scale) — smaller is more private', (L + W - R) / 2, H - 2);
  if (base.length) {
    const acc = base.at(-1).points.at(-1).accuracy;
    ctx.setLineDash([6, 5]); ctx.strokeStyle = '#5b6475'; ctx.beginPath(); ctx.moveTo(L, Y(acc)); ctx.lineTo(W - R, Y(acc)); ctx.stroke(); ctx.setLineDash([]);
    ctx.textAlign = 'left'; ctx.fillText(`No privacy: ${(acc * 100).toFixed(1)}%`, L + 8, Y(acc) - 8);
  }
  pts.sort((p, q) => p.x - q.x).forEach((p) => {
    ctx.fillStyle = COLORS[p.i % COLORS.length];
    ctx.beginPath();
    if (p.local) ctx.rect(X(p.x) - 7, Y(p.y) - 7, 14, 14); else ctx.arc(X(p.x), Y(p.y), 7, 0, 2 * Math.PI);
    ctx.fill();
  });
  if (!pts.length) { ctx.fillStyle = '#5b6475'; ctx.textAlign = 'center'; ctx.fillText('No finished DP runs yet', (L + W) / 2, H / 2); }
  else { ctx.fillStyle = '#5b6475'; ctx.textAlign = 'right'; ctx.font = '14px system-ui, sans-serif'; ctx.fillText('● central DP   ■ local DP', W - R - 4, T + 16); }
}

function updateMeter(eps, target) {
  const bar = $('meterBar');
  if (eps == null) { bar.style.width = '0'; $('meterText').textContent = 'No differential privacy in the current run.'; return; }
  const share = target > 0 ? Math.min(1, eps / target) : 0;
  bar.style.width = (target > 0 ? share * 100 : 0) + '%';
  bar.style.background = share < 0.7 ? '#19a979' : share < 1 ? '#e8a33b' : '#d23b3b';
  $('meterWrap').setAttribute('aria-valuenow', Math.round(share * 100));
  $('meterText').textContent = target > 0
    ? `ε spent: ${isFinite(eps) ? eps.toFixed(2) : '∞'} of a budget of ${target} (${Math.round(share * 100)}%).`
    : `ε spent: ${isFinite(eps) ? eps.toFixed(2) : '∞'} (no budget set).`;
}

/** Pick a 784-number slice of an update that can be shown as a 28 x 28 image. */
function imageSlice(flat, modelKind, pickFrom) {
  if (modelKind === 'cnn') return null;
  const width = modelKind === 'logreg' ? 10 : 128; // first-layer kernel is [784, width], row-major
  let best = 0, bestNorm = -1;
  if (pickFrom == null) {
    for (let k = 0; k < width; k++) { let s = 0; for (let j = 0; j < 784; j++) s += flat[j * width + k] ** 2; if (s > bestNorm) { bestNorm = s; best = k; } }
  } else best = pickFrom;
  return { img: Float32Array.from({ length: 784 }, (_, j) => flat[j * width + best]), unit: best };
}
function drawUpdateImage(id, img, scale) {
  const c = $(id), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (!img) return;
  const s = scale || Math.max(1e-12, ...img.map(Math.abs)), px = c.width / 28;
  for (let j = 0; j < 784; j++) {
    const v = Math.max(-1, Math.min(1, img[j] / s));
    // diverging colours: white = 0, red = positive, blue = negative
    ctx.fillStyle = v >= 0
      ? `rgb(${Math.round(255 - 63 * v)},${Math.round(255 - 198 * v)},${Math.round(255 - 212 * v)})`
      : `rgb(${Math.round(255 + 208 * v)},${Math.round(255 + 144 * v)},${Math.round(255 + 33 * v)})`;
    ctx.fillRect((j % 28) * px, Math.floor(j / 28) * px, Math.ceil(px), Math.ceil(px));
  }
}
function showServerView(modelKind, client, raw, received, released, privacy, sigma, secagg = false) {
  const a = imageSlice(raw, modelKind);
  if (!a) { ['seeRaw', 'seeRecv', 'seeRel'].forEach((id) => drawUpdateImage(id, null)); $('seesNote').textContent = 'This view needs the logistic regression or MLP model.'; return; }
  const b = imageSlice(received, modelKind, a.unit), c = imageSlice(released, modelKind, a.unit);
  const scale = Math.max(1e-12, ...a.img.map(Math.abs));
  drawUpdateImage('seeRaw', a.img, scale);
  drawUpdateImage('seeRecv', b.img, scale);
  drawUpdateImage('seeRel', c.img);
  const what = modelKind === 'logreg' ? `weights for digit ${a.unit}` : `incoming weights of hidden unit ${a.unit + 1}`;
  $('capRaw').textContent = `Client ${client + 1} computed (${what})`;
  $('capRecv').textContent = secagg ? 'Server receives: masked (looks random)' : privacy === 'local' ? `Server receives: clipped + noise (σ = ${sigma})` : 'Server receives: exactly the same';
  $('capRel').textContent = privacy === 'central' ? `Released: average + noise (σ = ${sigma})` : 'Released: the average of all clients';
  $('seesNote').innerHTML = secagg
    ? 'With <b>secure aggregation</b> each upload is hidden under random masks. The server can only work out the <i>sum</i> of all updates in the round (right).' + (privacy === 'central' ? ' Combined with central DP, each client adds a small share of the noise (distributed DP), so even the sum is noisy.' : '')
    : privacy === 'local'
    ? 'With <b>local DP</b> the server only ever gets the noisy version: it no longer has to be trusted.'
    : privacy === 'central'
      ? 'With <b>central DP</b> the server still sees the raw update (middle). Noise is added only to what is released, so the server must be trusted.'
      : 'With <b>no privacy</b> the server sees each client\u2019s raw update. On MNIST these often look like pieces of digits: updates can leak what the client\u2019s data looks like.';
}

/** Split a flat array of images into up to `max` separate 784-pixel images. */
function chunkImages(flat, max) {
  const n = Math.min(max, Math.floor(flat.length / IMAGE_SIZE));
  return Array.from({ length: n }, (_, i) => flat.slice(i * IMAGE_SIZE, (i + 1) * IMAGE_SIZE));
}
function grayCanvas(img, caption) {
  const fig = document.createElement('figure');
  const c = document.createElement('canvas'); c.width = 28; c.height = 28;
  if (img) {
    const ctx = c.getContext('2d'), data = ctx.createImageData(28, 28);
    for (let j = 0; j < 784; j++) {
      const v = Math.round(255 * Math.min(1, Math.max(0, img[j])));
      data.data.set([v, v, v, 255], j * 4);
    }
    ctx.putImageData(data, 0, 0);
  }
  fig.appendChild(c);
  const cap = document.createElement('figcaption'); cap.textContent = caption; fig.appendChild(cap);
  return fig;
}
/** Run the server's reconstruction attack and draw private images next to the best reconstructions. */
function runInversion(modelKind, target, truths, ctx) {
  const tRow = $('invTruth'), rRow = $('invRec');
  tRow.innerHTML = ''; rRow.innerHTML = '';
  if (!layerInfo(modelKind)) { $('invSummary').textContent = 'This attack needs the logistic regression or MLP model (the CNN starts with a convolution).'; return null; }
  if (!target || !truths.length) return null;
  const cands = reconstruct(target, modelKind, 32);
  const m = matchImages(cands, truths);
  const show = Math.min(8, truths.length);
  for (let i = 0; i < show; i++) {
    const mt = m.matches[i];
    tRow.appendChild(grayCanvas(truths[i], `image ${i + 1}`));
    rRow.appendChild(grayCanvas(mt.index >= 0 ? cands[mt.index].img : null, mt.index < 0 ? 'nothing' : mt.psnr >= 99 ? 'exact' : `${mt.psnr.toFixed(1)} dB`));
  }
  const who = ctx.secagg ? `the combined update of ${ctx.clients} clients` : `client ${ctx.client + 1}'s update`;
  const extra = truths.length > show ? ` (showing ${show})` : '';
  $('invSummary').innerHTML = `Round ${ctx.round}: attacking ${who}, the server rebuilt <b>${m.recovered} of ${truths.length}</b> private images${extra} at 20 dB or better (recognisable). Best match: ${m.best >= 99 ? 'exact copy' : m.best.toFixed(1) + ' dB'}.`
    + (ctx.privacy === 'central' && !ctx.secagg ? ' Central DP adds noise only to the released model, so the server still sees the raw update.' : '')
    + (m.recovered === 0 ? ' The attack failed this round.' : '');
  return { recovered: m.recovered, total: truths.length, best: m.best };
}

// ---------- client inspector ----------
function fillInspectorChoices(numClients) {
  $('inspectSel').innerHTML = Array.from({ length: numClients }, (_, i) => `<option value="${i}">${numClients === 1 ? 'All data (centralized)' : 'Client ' + (i + 1)}</option>`).join('');
}
function renderInspector() {
  const run = inspectRun;
  if (!run) return;
  const i = Number($('inspectSel').value);
  const counts = run.counts[i];
  if (!counts) return;
  const n = counts.reduce((a, b) => a + b, 0);
  const max = Math.max(...counts, 1);
  const bars = counts.map((v, k) => `<span>${k}</span><div class="bar" style="width:${(100 * v) / max}%" title="${v} samples of digit ${k}"></div><span>${v}</span>`).join('');
  const hist = run.clientHistory[i];
  const rows = hist.slice(-8).reverse().map((h) =>
    `<tr><td>${h.round}</td><td>${h.loss.toFixed(3)}</td><td>${h.updateNorm.toFixed(3)}</td></tr>`).join('');
  const rounds = Math.max(run.points.length - 1, hist.length ? hist.at(-1).round : 0);
  $('inspector').innerHTML = `
    <div>${run.attackers && run.attackers.has(i) ? `<span class="badge">▲ Attacker: ${ATTACKS[run.attack].name}</span><br>` : ''}<span class="inspect-num">${n}</span> training samples · took part in <span class="inspect-num">${hist.length}</span> of ${rounds} rounds so far (Run ${runs.indexOf(run) + 1})</div>
    <div class="bars" aria-label="Samples per digit">${bars}</div>
    ${hist.length ? `<table><thead><tr><th>Round</th><th>Local loss</th><th>Update size ‖w_k − wᵗ‖</th></tr></thead><tbody>${rows}</tbody></table>` : '<p>This client has not been selected yet.</p>'}`;
}
$('inspectSel').addEventListener('change', renderInspector);

// ---------- the federated training loop ----------
async function run(overrides = {}) {
  const cfg = { ...readConfig(), ...overrides };
  if (cfg.numClients < 2 || cfg.numClients > 1000) return setStatus('Clients must be between 2 and 1000.');
  if (cfg.numClients > cfg.trainSize) return setStatus(`With ${cfg.trainSize} training samples, use at most ${cfg.trainSize} clients (1 sample each).`);
  if (cfg.partition !== 'iid' && cfg.numClients > cfg.trainSize / 10) return setStatus(`Non-IID splits need at least 10 samples per client: use at most ${Math.floor(cfg.trainSize / 10)} clients.`);
  stopRequested = false;
  $('runBtn').disabled = true; $('stopBtn').disabled = false; $('clearBtn').disabled = true;
  let model = null, test = null, optimizer = null, attackTest = null;
  try {
    const backend = await chooseBackend(tf, cfg.backend);
    log(`Backend: ${backend}`);
    const data = await getData(cfg);
    const rng = makeRng(cfg.seed);
    const attackRng = makeRng(cfg.seed + 7);
    const centralized = cfg.algorithm === 'centralized';
    const mu = cfg.algorithm === 'fedprox' ? cfg.mu : 0;
    const attack = centralized ? 'none' : cfg.attack;
    const privacy = centralized ? 'none' : cfg.privacy;
    const secagg = !centralized && cfg.secagg;
    const defense = centralized || privacy === 'central' || secagg ? 'none' : cfg.defense;
    if (secagg && cfg.defense !== 'none') log('Note: secure aggregation hides individual updates, so the robust defense cannot run. Defense switched off for this run.');
    const noiseRng = makeRng(cfg.seed + 31);
    if (privacy === 'central' && cfg.defense !== 'none') log('Note: Central DP replaces the defense setting (DP-FedAvg clips and adds noise itself).');

    // 1. Split the training data across clients (IID or non-IID). Centralized = one "client" holding everything.
    const parts = centralized
      ? [shuffle(Array.from({ length: data.trainY.length }, (_, i) => i), rng)]
      : cfg.partition === 'iid'
        ? partitionIID(data.trainY.length, cfg.numClients, rng)
        : partitionDirichlet(data.trainY, data.numClasses, cfg.numClients, cfg.alpha, rng);
    const numClients = parts.length;
    const attackers = attack === 'none' ? new Set() : chooseAttackers(numClients, cfg.attackFrac, cfg.seed);
    const isAttacker = Array.from({ length: numClients }, (_, i) => attackers.has(i));
    const counts = classCounts(parts, data.trainY, data.numClasses);
    drawHeatmap(counts);
    const h = heterogeneityScore(counts);
    $('hetero').textContent = centralized
      ? 'Centralized: all training data in one place (no federation, no privacy).'
      : `Heterogeneity score: ${h.toFixed(2)} (0 = IID, 1 = completely separate)`;

    // 2. Server creates the initial global model.
    model = createModel(tf, cfg.model, cfg.seed);
    optimizer = tf.train.sgd(cfg.lr);
    let globalWeights = getWeights(model);
    test = makeTestTensors(tf, data.testX, data.testY, data.numClasses);

    // Test images used to measure attack success (targeted attacks only).
    if (attack === 'labelflip' || attack === 'backdoor') {
      const rows = [];
      data.testY.forEach((y, i) => { if (attack === 'labelflip' ? y === cfg.sourceClass : y !== cfg.targetClass) rows.push(i); });
      const ax = new Float32Array(rows.length * IMAGE_SIZE);
      rows.forEach((row, k) => ax.set(data.testX.subarray(row * IMAGE_SIZE, (row + 1) * IMAGE_SIZE), k * IMAGE_SIZE));
      if (attack === 'backdoor') rows.forEach((_, k) => stampTrigger(ax, k));
      attackTest = rows.length ? tf.tensor2d(ax, [rows.length, IMAGE_SIZE]) : null;
    }

    const splitLabel = cfg.partition === 'iid' ? 'IID' : `Non-IID α=${cfg.alpha}`;
    const algLabel = centralized ? 'Centralized' : cfg.algorithm === 'fedprox' ? `FedProx μ=${mu}` : 'FedAvg';
    const attackLabel = attack === 'none' ? '' : `, ${ATTACKS[attack].name} (${attackers.size} attacker${attackers.size === 1 ? '' : 's'}, strength ${cfg.attackScale})`;
    const defenseLabel = defense === 'none' ? '' : `, defense: ${DEFENSES[defense].name}`;
    const privacyLabel = (privacy === 'none' ? '' : `, ${privacy === 'central' ? 'Central' : 'Local'} DP σ=${cfg.sigma} S=${cfg.clipS}`) + (secagg ? ', secure aggregation' : '');
    const runInfo = {
      label: centralized
        ? `${data.name}, Centralized baseline, ${cfg.model.toUpperCase()}, E=${cfg.epochs}, seed ${cfg.seed}`
        : `${data.name}, ${cfg.model.toUpperCase()}, ${algLabel}, ${splitLabel}, ${cfg.numClients} clients × ${cfg.fraction}${privacyLabel}${attackLabel}${defenseLabel}, seed ${cfg.seed}`,
      algorithm: cfg.algorithm, mu, attack, defense, attackers, privacy, sigma: cfg.sigma, eps: [], secagg, leak: [], rounds: cfg.rounds, backend, heterogeneity: h, counts,
      points: [], drift: [], asr: [], detections: [], secondsPerRound: [],
      clientHistory: Array.from({ length: numClients }, () => []),
    };
    runs.push(runInfo);
    inspectRun = runInfo;
    fillInspectorChoices(numClients);
    $('defenseBody').innerHTML = '';
    $('defenseSummary').textContent = DEFENSES[defense].rejects
      ? `${DEFENSES[defense].name}: watching which clients get ${defense === 'clip' ? 'clipped' : 'rejected'}…`
      : `${DEFENSES[defense].name} does not reject individual clients, so there is nothing to list. ${DEFENSES[defense].explain}`;
    const row = addRunRow(runInfo, runs.length - 1);
    const first = evaluate(tf, model, globalWeights, test);
    runInfo.points.push({ round: 0, accuracy: first.accuracy, loss: first.loss });
    if (attackTest) runInfo.asr.push({ round: 0, value: targetRate(tf, model, globalWeights, attackTest, cfg.targetClass) });
    drawCharts(); renderInspector(); drawMap(null);
    log(`Run ${runs.length}: ${runInfo.label}`);
    if (attackers.size) log(`Attackers: clients ${[...attackers].map((i) => i + 1).sort((x, y) => x - y).join(', ')}`);
    log(`Round 0 (untrained): accuracy ${(first.accuracy * 100).toFixed(1)}%`);

    flow.setup(numClients);
    flow.setSpeed(cfg.speed);
    flow.setStepMode(cfg.stepMode);
    updateMeter(privacy === 'none' ? null : 0, cfg.epsTarget);
    const participation = new Array(numClients).fill(0);
    const q = Math.max(1, Math.round(cfg.fraction * numClients)) / numClients;
    const epsAfter = (round, counts) => privacy === 'central'
      ? computeEpsilon(q, cfg.sigma, round, cfg.delta)          // amplified by client sampling
      : computeEpsilon(1, cfg.sigma, Math.max(...counts), cfg.delta); // local: worst-case client, no amplification
    if (privacy !== 'none') log(`Privacy: ${PRIVACY[privacy].name}, σ = ${cfg.sigma}, S = ${cfg.clipS}, δ = ${cfg.delta}${cfg.epsTarget > 0 ? `, budget ε = ${cfg.epsTarget}` : ''}`);
    flow.markAttackers(attackers);

    const attackText = attack === 'none' ? '' : {
      labelflip: `Red ▲ clients are attackers: they relabel every ${cfg.sourceClass} in their data as ${cfg.targetClass} before training.`,
      backdoor: `Red ▲ clients are attackers: they stamp a small white square on ${Math.round(cfg.poisonFrac * 100)}% of their images, label them ${cfg.targetClass}, and boost their update ×${cfg.attackScale}.`,
      signflip: `Red ▲ clients are attackers: they train normally, then send the update reversed and scaled ×${cfg.attackScale}.`,
      gaussian: `Red ▲ clients are attackers: instead of training, they send random noise (standard deviation ${cfg.attackScale}).`,
    }[attack];
    let totalTp = 0, totalFp = 0, totalAttackerUpdates = 0;
    const localDpText = privacy === 'local' ? `Honest clients then clip their update to length ${cfg.clipS} and add Gaussian noise (σ = ${cfg.sigma}) before uploading.` : '';

    // 3. Federated rounds.
    for (let r = 1; r <= cfg.rounds; r++) {
      if (stopRequested) { log('Stopped by user.'); break; }
      const t0 = performance.now();
      const ctx = { selected: 0, total: numClients, epochs: cfg.epochs, mu, accuracy: null, attackText, localDpText, secagg,
        defenseName: privacy === 'central' ? 'DP-FedAvg' : DEFENSES[defense].name,
        defenseText: privacy === 'central' ? PRIVACY.central.explain : DEFENSES[defense].explain };
      flow.setServerText(`Round ${r}`);
      flow.clearFlags();

      // Step 1: select clients
      const selected = centralized ? [0] : sampleClients(numClients, cfg.fraction, rng);
      if (privacy !== 'none' && cfg.stopAtBudget && cfg.epsTarget > 0) {
        const nextCounts = participation.slice(); selected.forEach((c) => nextCounts[c]++);
        if (epsAfter(r, nextCounts) > cfg.epsTarget) {
          log(`Privacy budget reached: round ${r} would take ε above ${cfg.epsTarget}. Training stops here.`);
          setStatus(`Stopped at the privacy budget (ε = ${cfg.epsTarget}).`);
          break;
        }
      }
      selected.forEach((c) => participation[c]++);
      ctx.selected = selected.length;
      await flow.phase('select', ctx, async () => { flow.select(selected); await flow.pause(); });
      // Step 2: broadcast global weights
      await flow.phase('broadcast', ctx, () => flow.movePackets(selected, true, '#2f6fde'));
      // Step 3: local training on each selected client (attackers misbehave here)
      const gFlat = flatten(globalWeights);
      const updates = [], sizes = [], honestNorms = [];
      const view = { client: null, raw: null, received: null, images: null }; let viewSet = false;
      const roundImages = []; // private images of the honest clients this round (only for the comparison panel)
      await flow.phase('train', ctx, async () => {
        for (const c of selected) {
          if (stopRequested) break;
          const bad = attackers.has(c);
          setStatus(`Round ${r}/${cfg.rounds}: ${centralized ? 'training on all data' : `client ${c + 1}${bad ? ' (attacker)' : ''} training locally`}…`);
          flow.clientState(c, 'training');
          await tf.nextFrame();
          const order = shuffle(parts[c].slice(), rng);
          let { x, y } = gatherRows(data.trainX, data.trainY, order);
          if (bad && attack === 'labelflip') y = flipLabels(y, cfg.sourceClass, cfg.targetClass);
          if (bad && attack === 'backdoor') ({ x, y } = poisonBackdoor(x, y, cfg.targetClass, cfg.poisonFrac, attackRng));
          let update, loss = NaN;
          if (bad && attack === 'gaussian') {
            update = craftUpdate('gaussian', new Float32Array(gFlat.length), cfg.attackScale, attackRng); // no training at all
          } else {
            const res = await trainClient(tf, model, optimizer, globalWeights, x, y, data.numClasses, cfg.epochs, cfg.batch, mu);
            loss = res.loss;
            const w = flatten(res.weights);
            update = w.map((v, j) => v - gFlat[j]);
            if (bad && attack === 'signflip') update = craftUpdate('signflip', update, cfg.attackScale, attackRng);
            if (bad && attack === 'backdoor' && cfg.attackScale !== 1) update = craftUpdate('boost', update, cfg.attackScale, attackRng);
          }
          if (!bad) honestNorms.push(norm(update));
          if (!bad && !viewSet && !centralized) { view.client = c; view.raw = update; view.images = x; viewSet = true; }
          if (!bad && cfg.invert) for (let i = 0; i < y.length && roundImages.length < 64; i++) roundImages.push(x.slice(i * IMAGE_SIZE, (i + 1) * IMAGE_SIZE));
          if (!bad && privacy === 'local') update = localDp(update, cfg.clipS, cfg.sigma, noiseRng).v; // noise added on the device
          if (view.client === c && viewSet && !view.received) view.received = update;
          const size = norm(update);
          updates.push(update); sizes.push(y.length);
          runInfo.clientHistory[c].push({ round: r, loss, updateNorm: size });
          flow.clientState(c, 'done');
          await tf.nextFrame(); // keep the page responsive
        }
      });
      if (stopRequested && updates.length < selected.length) { log('Stopped by user.'); break; }
      // Step 4: upload client updates
      await flow.phase('upload', ctx, () => flow.movePackets(selected, false, '#19a979'));
      // Step 5: aggregate with the chosen rule (FedAvg or a robust defense)
      let flagged = [];
      await flow.phase('aggregate', ctx, async () => {
        const norms = updates.map(norm).sort((p, q) => p - q);
        const autoTau = 2 * norms[Math.floor(norms.length / 2)]; // auto: twice the median update size
        let res;
        if (secagg) {
          // Clients pre-scale their update (by data share) and mask it. With central DP the server can
          // no longer clip or add noise to individual updates, so the clients do it ("distributed DP"):
          // each clips to S and adds a noise share of σ·S/√m, so the SUM carries the full σ·S of noise
          // and the server never sees a noise-free sum.
          const total = sizes.reduce((p, q) => p + q, 0), m = updates.length;
          const prepared = updates.map((u, k) => privacy === 'central'
            ? addGaussianNoise(clipToNorm(u, cfg.clipS).v, (cfg.sigma * cfg.clipS) / Math.sqrt(m), noiseRng).map((v) => v / m)
            : u.map((v) => (v * sizes[k]) / total));
          const sa = secureAggregate(prepared, selected, cfg.seed * 1000 + r);
          const delta = Float32Array.from(sa.sum);
          res = { delta, flagged: new Array(updates.length).fill(false) };
          const vi = selected.indexOf(view.client);
          if (vi >= 0) view.received = Float32Array.from(sa.masked[vi]);
        } else {
          res = privacy === 'central'
            ? dpFedAvg(updates, cfg.clipS, cfg.sigma, noiseRng)
            : aggregate(defense, updates, sizes, { trim: cfg.trim, f: cfg.krumF, clip: cfg.clipTau > 0 ? cfg.clipTau : autoTau });
        }
        view.released = res.delta;
        flagged = res.flagged;
        globalWeights = unflatten(gFlat.map((v, j) => v + res.delta[j]), globalWeights);
        // DP clipping is routine, not a rejection, so only defenses get crosses in the round view.
        flow.markFlagged(privacy === 'central' ? [] : selected.filter((_, k) => flagged[k]));
        await flow.pulseServer();
      });
      // Step 6: evaluate the new global model
      const { loss, accuracy } = evaluate(tf, model, globalWeights, test);
      ctx.accuracy = accuracy;
      flow.setServerText(`${(accuracy * 100).toFixed(1)}%`);
      const asr = attackTest ? targetRate(tf, model, globalWeights, attackTest, cfg.targetClass) : null;
      const drift = honestNorms.length ? honestNorms.reduce((p, q) => p + q, 0) / honestNorms.length : 0;
      const seconds = (performance.now() - t0) / 1000;
      runInfo.points.push({ round: r, accuracy, loss });
      if (!centralized) runInfo.drift.push({ round: r, value: drift });
      if (asr != null) runInfo.asr.push({ round: r, value: asr });
      runInfo.secondsPerRound.push(seconds);
      if (privacy !== 'none') {
        const e = epsAfter(r, participation);
        runInfo.eps.push({ round: r, value: e });
        updateMeter(e, cfg.epsTarget);
      }
      if (view.raw) showServerView(cfg.model, view.client, view.raw, view.received || view.raw, view.released, privacy, cfg.sigma, secagg);
      if (cfg.invert && view.raw) {
        // The server attacks what it actually has: one client's update, or only the sum under secure aggregation.
        const target = secagg ? view.released : (view.received || view.raw);
        const truths = secagg ? roundImages : chunkImages(view.images, 16);
        const leak = runInversion(cfg.model, target, truths, { secagg, privacy, client: view.client, clients: selected.length, round: r });
        if (leak) {
          runInfo.leak.push({ round: r, ...leak });
          row.querySelector('.leak').textContent = `${leak.recovered} / ${leak.total}`;
        }
      }

      // Update map + defense decisions
      if (secagg) drawMap(null, 'Secure aggregation: the server only sees masked updates, so there is no map');
      else if (!centralized && updates.length > 60) drawMap(null, `Map skipped: ${updates.length} clients per round (limit 60, to keep rounds fast)`);
      else if (!centralized) {
        const proj = pca2(updates);
        drawMap(selected.map((c, k) => ({ id: c, x: proj[k][0], y: proj[k][1], attacker: attackers.has(c), flagged: flagged[k] })));
      }
      const selAttackers = selected.filter((c) => attackers.has(c));
      totalAttackerUpdates += selAttackers.length;
      if (DEFENSES[defense].rejects) {
        const stats = detectionStats(flagged, selected.map((c) => isAttacker[c]));
        totalTp += stats.tp; totalFp += stats.fp;
        runInfo.detections.push({ round: r, ...stats, attackers: selAttackers.length });
        addDefenseRow(r, selAttackers, selected.filter((_, k) => flagged[k]), stats);
        $('defenseSummary').innerHTML = `So far: <b>${totalTp} of ${totalAttackerUpdates}</b> attacker updates ${defense === 'clip' ? 'clipped' : 'rejected'}, and <b>${totalFp}</b> honest updates wrongly ${defense === 'clip' ? 'clipped' : 'rejected'}.`;
        row.querySelector('.caught').textContent = totalAttackerUpdates ? `${totalTp} / ${totalAttackerUpdates}` : '—';
      }

      const clientList = selected.length > 12 ? `${selected.length} clients` : `clients [${selected.map((c) => c + 1).join(', ')}]`;
      log(`Round ${r}: ${clientList}${runInfo.eps.length ? `, ε = ${runInfo.eps.at(-1).value.toFixed(2)}` : ''} → accuracy ${(accuracy * 100).toFixed(1)}%${asr != null ? `, attack success ${(asr * 100).toFixed(1)}%` : ''}, loss ${loss.toFixed(3)}, ${seconds.toFixed(2)} s`);
      row.querySelector('.acc').textContent = (accuracy * 100).toFixed(1) + '%';
      if (asr != null) row.querySelector('.asr').textContent = (asr * 100).toFixed(1) + '%';
      const avg = runInfo.secondsPerRound.reduce((p, q) => p + q, 0) / runInfo.secondsPerRound.length;
      row.querySelector('.spr').textContent = avg.toFixed(2);
      drawCharts(); renderInspector();
      await flow.phase('evaluate', ctx, () => flow.pause());
    }
    runInfo.done = true;
    const last = runInfo.points.at(-1);
    if (!/budget/.test($('status').textContent)) setStatus(`Finished. Final accuracy ${(last.accuracy * 100).toFixed(1)}%${runInfo.asr.length ? `, attack success ${(runInfo.asr.at(-1).value * 100).toFixed(1)}%` : ''}${runInfo.eps.length ? `, ε = ${runInfo.eps.at(-1).value.toFixed(2)}` : ''}.`);
    drawCharts();
    return runInfo;
  } catch (err) {
    console.error(err);
    setStatus('Error: ' + err.message);
    log('Error: ' + err.message);
  } finally {
    if (model) model.dispose();
    if (test) test.dispose();
    if (attackTest) attackTest.dispose();
    if (optimizer) optimizer.dispose();
    flow.release();
    $('runBtn').disabled = false; $('stopBtn').disabled = true; $('clearBtn').disabled = false;
  }
}

$('runBtn').addEventListener('click', run);
$('stopBtn').addEventListener('click', () => { stopRequested = true; sweepStop = true; flow.cancel(); });
$('clearBtn').addEventListener('click', () => {
  runs.length = 0; inspectRun = null; $('runsBody').innerHTML = ''; $('log').textContent = '';
  $('inspector').textContent = 'Run an experiment, then click a client in the round view.';
  $('defenseBody').innerHTML = ''; drawMap(null); updateMeter(null);
  ['seeRaw', 'seeRecv', 'seeRel'].forEach((id) => drawUpdateImage(id, null));
  $('invTruth').innerHTML = ''; $('invRec').innerHTML = '';
  drawCharts(); setStatus('Results cleared.');
});
$('speed').addEventListener('change', () => flow.setSpeed($('speed').value));
$('stepMode').addEventListener('change', () => flow.setStepMode($('stepMode').checked));
const syncInputs = () => {
  const alg = $('algorithm').value;
  $('alpha').disabled = $('partition').value === 'iid' || alg === 'centralized';
  $('mu').disabled = alg !== 'fedprox';
  ['numClients', 'partition', 'fraction'].forEach((id) => { $(id).disabled = alg === 'centralized'; });
};
['partition', 'algorithm'].forEach((id) => $(id).addEventListener('change', syncInputs));
syncInputs();

// Show only the settings that matter for the chosen attack / defense, with sensible defaults.
const ATTACK_UI = {
  none: { hint: 'No attackers: every client is honest.', show: [] },
  labelflip: { hint: 'Data poisoning: attackers relabel the source digit as the target digit. Measures how often the global model makes that mistake. Needs many attackers to work.', show: ['atk-any', 'atk-flip', 'atk-target'], frac: 0.4 },
  backdoor: { hint: 'Attackers teach a hidden rule: "small white square ⇒ target digit". Clean accuracy stays high, so the attack is hard to notice.', show: ['atk-any', 'atk-target', 'atk-bd', 'atk-strength'], strength: ['Update boost ×', 5] },
  signflip: { hint: 'Byzantine attack: attackers send their update reversed and scaled up, pushing the model the wrong way.', show: ['atk-any', 'atk-strength'], strength: ['Reverse scale ×', 4] },
  gaussian: { hint: 'Byzantine attack: attackers send random noise instead of a real update.', show: ['atk-any', 'atk-strength'], strength: ['Noise level (SD)', 1] },
};
function syncAttackUI(setDefaults) {
  const ui = ATTACK_UI[$('attack').value];
  $('attackHint').textContent = ui.hint;
  ['atk-any', 'atk-flip', 'atk-target', 'atk-bd', 'atk-strength'].forEach((cls) =>
    document.querySelectorAll('.' + cls).forEach((el) => { el.style.display = ui.show.includes(cls) ? '' : 'none'; }));
  if (ui.strength) { $('strengthLabel').textContent = ui.strength[0]; if (setDefaults) $('attackScale').value = ui.strength[1]; }
  if (setDefaults && ui.show.includes('atk-any')) $('attackFrac').value = ui.frac ?? 0.2;
  const d = $('defense').value;
  document.querySelectorAll('.def-trim').forEach((el) => { el.style.display = d === 'trimmed' ? '' : 'none'; });
  document.querySelectorAll('.def-krum').forEach((el) => { el.style.display = d === 'krum' || d === 'multikrum' ? '' : 'none'; });
  document.querySelectorAll('.def-clip').forEach((el) => { el.style.display = d === 'clip' ? '' : 'none'; });
}
$('attack').addEventListener('change', () => syncAttackUI(true));
$('defense').addEventListener('change', () => syncAttackUI(false));
syncAttackUI(true);
drawMap(null);

// One-click starting settings for each lab (the dataset choice is left alone).
const PRESETS = {
  lab1: { trainSize: 10000, model: 'mlp', algorithm: 'fedavg', numClients: 10, partition: 'iid', fraction: 1, rounds: 10, epochs: 1, batch: 32, lr: 0.1, attack: 'none', defense: 'none', privacy: 'none', speed: 'normal' },
  lab2: { trainSize: 10000, model: 'mlp', algorithm: 'fedavg', numClients: 10, partition: 'dirichlet', alpha: 0.1, fraction: 1, rounds: 8, epochs: 5, batch: 32, lr: 0.1, mu: 0.1, attack: 'none', defense: 'none', privacy: 'none', speed: 'off' },
  lab3: { trainSize: 10000, model: 'mlp', algorithm: 'fedavg', numClients: 10, partition: 'iid', fraction: 1, rounds: 10, epochs: 1, batch: 32, lr: 0.1, attack: 'backdoor', defense: 'none', privacy: 'none', speed: 'off' },
  lab5: { trainSize: 1000, model: 'logreg', algorithm: 'fedavg', numClients: 1000, partition: 'iid', fraction: 0.01, rounds: 5, epochs: 1, batch: 32, lr: 0.1, attack: 'none', defense: 'none', privacy: 'none', clipS: 0.5, sigma: 1, delta: 0.00001, epsTarget: 0, secagg: false, invert: true, speed: 'normal' },
  lab4: { trainSize: 10000, model: 'logreg', algorithm: 'fedavg', numClients: 1000, partition: 'iid', fraction: 0.1, rounds: 30, epochs: 1, batch: 32, lr: 0.1, attack: 'none', defense: 'none', privacy: 'central', clipS: 0.5, sigma: 1, delta: 0.00001, epsTarget: 8, speed: 'off' },
};
$('preset').addEventListener('change', () => {
  const p = PRESETS[$('preset').value];
  if (!p) return;
  applySettings({ secagg: false, invert: false, ...p, stepMode: false });
  setStatus(`Loaded ${$('preset').selectedOptions[0].textContent}. Press Run.`);
});

function syncPrivacyUI() {
  const p = $('privacy').value;
  document.querySelectorAll('.dp-only').forEach((el) => { el.style.display = p === 'none' ? 'none' : ''; });
  $('defense').disabled = p === 'central';
  $('defense').title = p === 'central' ? 'Central DP uses DP-FedAvg (clip + noise) as its aggregation rule' : '';
}
$('privacy').addEventListener('change', syncPrivacyUI);
syncPrivacyUI();

// Privacy–utility sweep: same settings, several noise levels, animation off.
$('sweepBtn').addEventListener('click', async () => {
  const sigmas = [0.3, 0.5, 0.8, 1.2, 2, 4];
  const privacy = $('privacy').value === 'none' ? 'central' : $('privacy').value;
  $('sweepBtn').disabled = true;
  sweepStop = false;
  for (const sigma of sigmas) {
    if (sweepStop) { log('Sweep stopped.'); break; }
    log(`--- Sweep: σ = ${sigma} ---`);
    await run({ sigma, privacy, speed: 'off', stepMode: false, stopAtBudget: false });
  }
  $('sweepBtn').disabled = false;
  setStatus('Sweep finished. See the privacy–utility chart.');
});
if (!tf) setStatus('Error: TensorFlow.js did not load. Check your internet connection and reload.');
drawCharts();


// ---------- share links, saved settings, results CSV ----------
function currentSettings() {
  const out = {};
  CONFIG_KEYS.forEach((k) => { const el = $(k); if (el) out[k] = el.type === 'checkbox' ? el.checked : el.type === 'number' ? Number(el.value) : el.value; });
  return out;
}
function applySettings(obj) {
  Object.entries(obj).forEach(([k, v]) => {
    const el = $(k);
    if (!el || !CONFIG_KEYS.includes(k)) return;
    if (el.type === 'checkbox') el.checked = Boolean(v); else el.value = String(v);
  });
  // let the panels show/hide the right inputs (without resetting the values just loaded)
  const keepScale = $('attackScale').value, keepFrac = $('attackFrac').value;
  ['algorithm', 'partition', 'attack', 'defense', 'privacy', 'speed', 'stepMode'].forEach((id) => $(id).dispatchEvent(new Event('change')));
  if ('attackScale' in obj) $('attackScale').value = keepScale;
  if ('attackFrac' in obj) $('attackFrac').value = keepFrac;
}
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a'); link.href = url; link.download = name;
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('shareBtn').addEventListener('click', async () => {
  const url = `${location.origin}${location.pathname}?s=${encodeConfig(currentSettings())}`;
  try { await navigator.clipboard.writeText(url); $('shareNote').textContent = 'Link copied. Anyone who opens it gets these exact settings.'; }
  catch (e) { $('shareNote').textContent = 'Copy this link: ' + url; }
});
$('saveBtn').addEventListener('click', () => download('fedsim-settings.json', JSON.stringify(currentSettings(), null, 2), 'application/json'));
$('loadBtn').addEventListener('click', () => $('loadFile').click());
$('loadFile').addEventListener('change', async () => {
  const f = $('loadFile').files[0];
  if (!f) return;
  try {
    const obj = JSON.parse(await f.text());
    applySettings(decodeConfig(encodeConfig(obj))); // same filtering as share links
    setStatus(`Loaded settings from ${f.name}. Press Run.`);
  } catch (e) { setStatus('Could not read that settings file.'); }
  $('loadFile').value = '';
});
$('csvBtn').addEventListener('click', () => {
  if (!runs.length) return setStatus('No results yet: run an experiment first.');
  const q = (s) => `"${String(s).replace(/"/g, '""')}"`;
  const lines = ['run,settings,round,accuracy,loss,attack_success,epsilon,client_drift,images_rebuilt,images_total'];
  runs.forEach((run, i) => run.points.forEach((p) => {
    const f = (arr) => arr.find((d) => d.round === p.round);
    const asr = f(run.asr), eps = f(run.eps), drift = f(run.drift), leak = (run.leak || []).find((d) => d.round === p.round);
    lines.push([i + 1, q(run.label), p.round, p.accuracy.toFixed(4), p.loss.toFixed(4), asr ? asr.value.toFixed(4) : '',
      eps ? eps.value.toFixed(4) : '', drift ? drift.value.toFixed(4) : '', leak ? leak.recovered : '', leak ? leak.total : ''].join(','));
  }));
  download('fedsim-results.csv', lines.join('\n'), 'text/csv');
});
// Open a share link: ?s=<settings>
const shared = new URLSearchParams(location.search).get('s');
if (shared) {
  try { applySettings(decodeConfig(shared)); setStatus('Loaded settings from the share link. Press Run.'); }
  catch (e) { setStatus('This share link is damaged: using the default settings.'); }
}
