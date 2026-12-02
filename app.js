// app.js — wires the page together: reads the settings, runs the federated rounds, draws results.
import { makeRng, shuffle, partitionIID, partitionDirichlet, classCounts, heterogeneityScore, sampleClients, fedAvg } from './fl-core.js';
import { loadMnist, makeSynthetic, gatherRows } from './data.js';
import { createModel, getWeights, trainClient, evaluate, makeTestTensors, chooseBackend } from './fl-train.js';

const tf = window.tf;
const $ = (id) => document.getElementById(id);
const TEST_SIZE = 2000;
const COLORS = ['#2f6fde', '#e8743b', '#19a979', '#945ecf', '#d64f6e', '#13a4b4', '#8a6d3b', '#525df4'];
const DASHES = [[], [8, 4], [2, 3], [10, 3, 2, 3]];

const runs = [];          // results of every run in this session (also exposed for automated tests)
window.flRuns = runs;
let stopRequested = false;
const dataCache = new Map();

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
function drawChart() {
  const c = $('chart'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, L = 60, R = 16, T = 14, B = 50;
  ctx.clearRect(0, 0, W, H);
  const maxRound = Math.max(1, ...runs.map((r) => r.rounds));
  const X = (r) => L + (r / maxRound) * (W - L - R);
  const Y = (a) => T + (1 - a) * (H - T - B);
  ctx.font = '17px system-ui, sans-serif';
  ctx.strokeStyle = '#e3e6ec'; ctx.fillStyle = '#5b6475'; ctx.lineWidth = 1;
  for (let a = 0; a <= 1.0001; a += 0.2) {
    ctx.beginPath(); ctx.moveTo(L, Y(a)); ctx.lineTo(W - R, Y(a)); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(Math.round(a * 100) + '%', L - 8, Y(a) + 6);
  }
  const step = Math.max(1, Math.ceil(maxRound / 10));
  ctx.textAlign = 'center';
  for (let r = 0; r <= maxRound; r += step) ctx.fillText(String(r), X(r), H - B + 22);
  ctx.fillText('Round', (L + W - R) / 2, H - 2);
  runs.forEach((run, i) => {
    ctx.strokeStyle = COLORS[i % COLORS.length];
    ctx.lineWidth = 2;
    ctx.setLineDash(DASHES[i % DASHES.length]); // line style varies too, so colour is not the only cue
    ctx.beginPath();
    run.points.forEach((p, j) => (j ? ctx.lineTo(X(p.round), Y(p.accuracy)) : ctx.moveTo(X(p.round), Y(p.accuracy))));
    ctx.stroke();
    ctx.setLineDash([]);
  });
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
      ctx.fillText('Client ' + (i + 1), L - 8, T + i * ch + ch / 2 + 6);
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
    <td>${run.label}</td><td class="acc">—</td><td class="spr">—</td><td>${run.backend}</td>`;
  $('runsBody').appendChild(tr);
  return tr;
}

// ---------- the federated training loop ----------
async function run() {
  const cfg = readConfig();
  if (cfg.numClients < 2 || cfg.numClients > 50) return setStatus('Clients must be between 2 and 50.');
  stopRequested = false;
  $('runBtn').disabled = true; $('stopBtn').disabled = false; $('clearBtn').disabled = true;
  let model = null, test = null;
  try {
    const backend = await chooseBackend(tf, cfg.backend);
    log(`Backend: ${backend}`);
    const data = await getData(cfg);
    const rng = makeRng(cfg.seed);

    // 1. Split the training data across clients (IID or non-IID).
    const parts = cfg.partition === 'iid'
      ? partitionIID(data.trainY.length, cfg.numClients, rng)
      : partitionDirichlet(data.trainY, data.numClasses, cfg.numClients, cfg.alpha, rng);
    const counts = classCounts(parts, data.trainY, data.numClasses);
    drawHeatmap(counts);
    const h = heterogeneityScore(counts);
    $('hetero').textContent = `Heterogeneity score: ${h.toFixed(2)} (0 = IID, 1 = completely separate)`;

    // 2. Server creates the initial global model.
    model = createModel(tf, cfg.model, cfg.lr, cfg.seed);
    let globalWeights = getWeights(model);
    test = makeTestTensors(tf, data.testX, data.testY, data.numClasses);

    const splitLabel = cfg.partition === 'iid' ? 'IID' : `Non-IID α=${cfg.alpha}`;
    const runInfo = {
      label: `${data.name}, ${splitLabel}, ${cfg.numClients} clients, ${cfg.model.toUpperCase()}, E=${cfg.epochs}, seed ${cfg.seed}`,
      rounds: cfg.rounds, backend, heterogeneity: h, points: [], secondsPerRound: [],
    };
    runs.push(runInfo);
    const row = addRunRow(runInfo, runs.length - 1);
    const first = evaluate(tf, model, globalWeights, test);
    runInfo.points.push({ round: 0, accuracy: first.accuracy, loss: first.loss });
    drawChart();
    log(`Run ${runs.length}: ${runInfo.label}`);
    log(`Round 0 (untrained): accuracy ${(first.accuracy * 100).toFixed(1)}%`);

    // 3. Federated rounds.
    for (let r = 1; r <= cfg.rounds; r++) {
      if (stopRequested) { log('Stopped by user.'); break; }
      const t0 = performance.now();
      const selected = sampleClients(cfg.numClients, cfg.fraction, rng);
      const clientWeights = [], clientSizes = [];
      for (const c of selected) {
        setStatus(`Round ${r}/${cfg.rounds}: client ${c + 1} training locally…`);
        const order = shuffle(parts[c].slice(), rng);
        const { x, y } = gatherRows(data.trainX, data.trainY, order);
        // Server sends globalWeights -> client trains on its own data -> sends back new weights.
        clientWeights.push(await trainClient(tf, model, globalWeights, x, y, data.numClasses, cfg.epochs, cfg.batch));
        clientSizes.push(y.length);
        await tf.nextFrame(); // keep the page responsive
      }
      // Server aggregates with FedAvg (weighted by each client's number of samples).
      globalWeights = fedAvg(clientWeights, clientSizes);
      const { loss, accuracy } = evaluate(tf, model, globalWeights, test);
      const seconds = (performance.now() - t0) / 1000;
      runInfo.points.push({ round: r, accuracy, loss });
      runInfo.secondsPerRound.push(seconds);
      log(`Round ${r}: clients [${selected.map((c) => c + 1).join(', ')}] → accuracy ${(accuracy * 100).toFixed(1)}%, loss ${loss.toFixed(3)}, ${seconds.toFixed(2)} s`);
      row.querySelector('.acc').textContent = (accuracy * 100).toFixed(1) + '%';
      const avg = runInfo.secondsPerRound.reduce((a, b) => a + b, 0) / runInfo.secondsPerRound.length;
      row.querySelector('.spr').textContent = avg.toFixed(2);
      drawChart();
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
    $('runBtn').disabled = false; $('stopBtn').disabled = true; $('clearBtn').disabled = false;
  }
}

$('runBtn').addEventListener('click', run);
$('stopBtn').addEventListener('click', () => { stopRequested = true; });
$('clearBtn').addEventListener('click', () => {
  runs.length = 0; $('runsBody').innerHTML = ''; $('log').textContent = '';
  drawChart(); setStatus('Results cleared.');
});
$('alpha').disabled = $('partition').value === 'iid';
$('partition').addEventListener('change', () => { $('alpha').disabled = $('partition').value === 'iid'; });
if (!tf) setStatus('Error: TensorFlow.js did not load. Check your internet connection and reload.');
drawChart();
