// app.js — wires the page together: reads the settings, runs the federated rounds, draws results.
import { makeRng, shuffle, partitionIID, partitionDirichlet, classCounts, heterogeneityScore, sampleClients, fedAvg, clientDrift, l2Distance } from './fl-core.js';
import { loadMnist, makeSynthetic, gatherRows } from './data.js';
import { createModel, getWeights, trainClient, evaluate, makeTestTensors, chooseBackend } from './fl-train.js';
import { WorkflowView } from './workflow.js';

const tf = window.tf;
const $ = (id) => document.getElementById(id);
const TEST_SIZE = 2000;
const COLORS = ['#2f6fde', '#e8743b', '#19a979', '#945ecf', '#d64f6e', '#13a4b4', '#8a6d3b', '#525df4'];
const DASHES = [[], [8, 4], [2, 3], [10, 3, 2, 3]];

const runs = [];          // results of every run in this session (also exposed for automated tests)
window.flRuns = runs;
let stopRequested = false;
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
      ctx.fillRect(L + k * cw + 1, T + i * ch + 1, cw - 2, ch - 2);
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
    <td>${run.label}</td><td class="acc">—</td><td class="drift">—</td><td class="spr">—</td><td>${run.backend}</td>`;
  $('runsBody').appendChild(tr);
  return tr;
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
    <div><span class="inspect-num">${n}</span> training samples · took part in <span class="inspect-num">${hist.length}</span> of ${rounds} rounds so far (Run ${runs.indexOf(run) + 1})</div>
    <div class="bars" aria-label="Samples per digit">${bars}</div>
    ${hist.length ? `<table><thead><tr><th>Round</th><th>Local loss</th><th>Update size ‖w_k − wᵗ‖</th></tr></thead><tbody>${rows}</tbody></table>` : '<p>This client has not been selected yet.</p>'}`;
}
$('inspectSel').addEventListener('change', renderInspector);

// ---------- the federated training loop ----------
async function run() {
  const cfg = readConfig();
  if (cfg.numClients < 2 || cfg.numClients > 50) return setStatus('Clients must be between 2 and 50.');
  stopRequested = false;
  $('runBtn').disabled = true; $('stopBtn').disabled = false; $('clearBtn').disabled = true;
  let model = null, test = null, optimizer = null;
  try {
    const backend = await chooseBackend(tf, cfg.backend);
    log(`Backend: ${backend}`);
    const data = await getData(cfg);
    const rng = makeRng(cfg.seed);
    const centralized = cfg.algorithm === 'centralized';
    const mu = cfg.algorithm === 'fedprox' ? cfg.mu : 0;

    // 1. Split the training data across clients (IID or non-IID). Centralized = one "client" holding everything.
    const parts = centralized
      ? [shuffle(Array.from({ length: data.trainY.length }, (_, i) => i), rng)]
      : cfg.partition === 'iid'
        ? partitionIID(data.trainY.length, cfg.numClients, rng)
        : partitionDirichlet(data.trainY, data.numClasses, cfg.numClients, cfg.alpha, rng);
    const numClients = parts.length;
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

    const splitLabel = cfg.partition === 'iid' ? 'IID' : `Non-IID α=${cfg.alpha}`;
    const algLabel = centralized ? 'Centralized' : cfg.algorithm === 'fedprox' ? `FedProx μ=${mu}` : 'FedAvg';
    const runInfo = {
      label: centralized
        ? `${data.name}, Centralized baseline, ${cfg.model.toUpperCase()}, E=${cfg.epochs}, seed ${cfg.seed}`
        : `${data.name}, ${algLabel}, ${splitLabel}, ${cfg.numClients} clients, ${cfg.model.toUpperCase()}, E=${cfg.epochs}, seed ${cfg.seed}`,
      algorithm: cfg.algorithm, mu, rounds: cfg.rounds, backend, heterogeneity: h, counts,
      points: [], drift: [], secondsPerRound: [], clientHistory: Array.from({ length: numClients }, () => []),
    };
    runs.push(runInfo);
    inspectRun = runInfo;
    fillInspectorChoices(numClients);
    const row = addRunRow(runInfo, runs.length - 1);
    const first = evaluate(tf, model, globalWeights, test);
    runInfo.points.push({ round: 0, accuracy: first.accuracy, loss: first.loss });
    drawCharts(); renderInspector();
    log(`Run ${runs.length}: ${runInfo.label}`);
    log(`Round 0 (untrained): accuracy ${(first.accuracy * 100).toFixed(1)}%`);

    flow.setup(numClients);
    flow.setSpeed($('speed').value);
    flow.setStepMode($('stepMode').checked);

    // 3. Federated rounds.
    for (let r = 1; r <= cfg.rounds; r++) {
      if (stopRequested) { log('Stopped by user.'); break; }
      const t0 = performance.now();
      const ctx = { selected: 0, total: numClients, epochs: cfg.epochs, mu, accuracy: null };
      flow.setServerText(`Round ${r}`);

      // Step 1: select clients
      const selected = centralized ? [0] : sampleClients(numClients, cfg.fraction, rng);
      ctx.selected = selected.length;
      await flow.phase('select', ctx, async () => { flow.select(selected); await flow.pause(); });
      // Step 2: broadcast global weights
      await flow.phase('broadcast', ctx, () => flow.movePackets(selected, true, '#2f6fde'));
      // Step 3: local training on each selected client
      const startWeights = globalWeights;
      const clientWeights = [], clientSizes = [];
      await flow.phase('train', ctx, async () => {
        for (const c of selected) {
          if (stopRequested) break;
          setStatus(`Round ${r}/${cfg.rounds}: ${centralized ? 'training on all data' : `client ${c + 1} training locally`}…`);
          flow.clientState(c, 'training');
          await tf.nextFrame();
          const order = shuffle(parts[c].slice(), rng);
          const { x, y } = gatherRows(data.trainX, data.trainY, order);
          const res = await trainClient(tf, model, optimizer, startWeights, x, y, data.numClasses, cfg.epochs, cfg.batch, mu);
          clientWeights.push(res.weights);
          clientSizes.push(y.length);
          runInfo.clientHistory[c].push({ round: r, loss: res.loss, updateNorm: l2Distance(res.weights, startWeights) });
          flow.clientState(c, 'done');
          await tf.nextFrame(); // keep the page responsive
        }
      });
      if (stopRequested && clientWeights.length < selected.length) { log('Stopped by user.'); break; }
      // Step 4: upload client weights
      await flow.phase('upload', ctx, () => flow.movePackets(selected, false, '#19a979'));
      // Step 5: aggregate with FedAvg (weighted by each client's number of samples)
      await flow.phase('aggregate', ctx, async () => {
        globalWeights = fedAvg(clientWeights, clientSizes);
        await flow.pulseServer();
      });
      // Step 6: evaluate the new global model
      const { loss, accuracy } = evaluate(tf, model, globalWeights, test);
      ctx.accuracy = accuracy;
      flow.setServerText(`${(accuracy * 100).toFixed(1)}%`);
      const drift = clientDrift(clientWeights, startWeights);
      const seconds = (performance.now() - t0) / 1000;
      runInfo.points.push({ round: r, accuracy, loss });
      if (!centralized) runInfo.drift.push({ round: r, value: drift });
      runInfo.secondsPerRound.push(seconds);
      log(`Round ${r}: clients [${selected.map((c) => c + 1).join(', ')}] → accuracy ${(accuracy * 100).toFixed(1)}%, loss ${loss.toFixed(3)}${centralized ? '' : `, drift ${drift.toFixed(3)}`}, ${seconds.toFixed(2)} s`);
      row.querySelector('.acc').textContent = (accuracy * 100).toFixed(1) + '%';
      if (!centralized) row.querySelector('.drift').textContent = (runInfo.drift.reduce((a, d) => a + d.value, 0) / runInfo.drift.length).toFixed(3);
      const avg = runInfo.secondsPerRound.reduce((a, b) => a + b, 0) / runInfo.secondsPerRound.length;
      row.querySelector('.spr').textContent = avg.toFixed(2);
      drawCharts(); renderInspector();
      await flow.phase('evaluate', ctx, () => flow.pause());
    }
    runInfo.done = true;
    setStatus(`Finished. Final accuracy ${(runInfo.points.at(-1).accuracy * 100).toFixed(1)}%.`);
  } catch (err) {
    console.error(err);
    setStatus('Error: ' + err.message);
    log('Error: ' + err.message);
  } finally {
    if (model) model.dispose();
    if (test) test.dispose();
    if (optimizer) optimizer.dispose();
    flow.release();
    $('runBtn').disabled = false; $('stopBtn').disabled = true; $('clearBtn').disabled = false;
  }
}

$('runBtn').addEventListener('click', run);
$('stopBtn').addEventListener('click', () => { stopRequested = true; flow.cancel(); });
$('clearBtn').addEventListener('click', () => {
  runs.length = 0; inspectRun = null; $('runsBody').innerHTML = ''; $('log').textContent = '';
  $('inspector').textContent = 'Run an experiment, then click a client in the round view.';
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
if (!tf) setStatus('Error: TensorFlow.js did not load. Check your internet connection and reload.');
drawCharts();
