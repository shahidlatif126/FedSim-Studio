// app.js — wires the page together: reads the settings, runs the federated rounds, draws results.
import { makeRng, shuffle, partitionIID, partitionDirichlet, classCounts, heterogeneityScore, sampleClients, flatten, unflatten, pca2 } from './fl-core.js';
import { ATTACKS, chooseAttackers, flipLabels, poisonBackdoor, stampTrigger, craftUpdate } from './attacks.js';
import { DEFENSES, aggregate, detectionStats, norm } from './defenses.js';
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
    <td>${run.label}</td><td class="acc">—</td><td class="asr">—</td><td class="caught">—</td><td class="spr">—</td><td>${run.backend}</td>`;
  $('runsBody').appendChild(tr);
  return tr;
}

/** Scatter of client updates in 2D. points: [{x, y, attacker, flagged, id}] */
function drawMap(points) {
  const c = $('mapChart'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, pad = 36;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#e3e6ec'; ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  if (!points || points.length < 2) {
    ctx.fillStyle = '#5b6475'; ctx.font = '17px system-ui, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('Run a federated experiment to see the update map', W / 2, H / 2);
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
async function run() {
  const cfg = readConfig();
  if (cfg.numClients < 2 || cfg.numClients > 50) return setStatus('Clients must be between 2 and 50.');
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
    const defense = centralized ? 'none' : cfg.defense;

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
    const runInfo = {
      label: centralized
        ? `${data.name}, Centralized baseline, ${cfg.model.toUpperCase()}, E=${cfg.epochs}, seed ${cfg.seed}`
        : `${data.name}, ${algLabel}, ${splitLabel}, ${cfg.numClients} clients${attackLabel}${defenseLabel}, seed ${cfg.seed}`,
      algorithm: cfg.algorithm, mu, attack, defense, attackers, rounds: cfg.rounds, backend, heterogeneity: h, counts,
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
    flow.setSpeed($('speed').value);
    flow.setStepMode($('stepMode').checked);
    flow.markAttackers(attackers);

    const attackText = attack === 'none' ? '' : {
      labelflip: `Red ▲ clients are attackers: they relabel every ${cfg.sourceClass} in their data as ${cfg.targetClass} before training.`,
      backdoor: `Red ▲ clients are attackers: they stamp a small white square on ${Math.round(cfg.poisonFrac * 100)}% of their images, label them ${cfg.targetClass}, and boost their update ×${cfg.attackScale}.`,
      signflip: `Red ▲ clients are attackers: they train normally, then send the update reversed and scaled ×${cfg.attackScale}.`,
      gaussian: `Red ▲ clients are attackers: instead of training, they send random noise (standard deviation ${cfg.attackScale}).`,
    }[attack];
    let totalTp = 0, totalFp = 0, totalAttackerUpdates = 0;

    // 3. Federated rounds.
    for (let r = 1; r <= cfg.rounds; r++) {
      if (stopRequested) { log('Stopped by user.'); break; }
      const t0 = performance.now();
      const ctx = { selected: 0, total: numClients, epochs: cfg.epochs, mu, accuracy: null, attackText,
        defenseName: DEFENSES[defense].name, defenseText: DEFENSES[defense].explain };
      flow.setServerText(`Round ${r}`);
      flow.clearFlags();

      // Step 1: select clients
      const selected = centralized ? [0] : sampleClients(numClients, cfg.fraction, rng);
      ctx.selected = selected.length;
      await flow.phase('select', ctx, async () => { flow.select(selected); await flow.pause(); });
      // Step 2: broadcast global weights
      await flow.phase('broadcast', ctx, () => flow.movePackets(selected, true, '#2f6fde'));
      // Step 3: local training on each selected client (attackers misbehave here)
      const gFlat = flatten(globalWeights);
      const updates = [], sizes = [], honestNorms = [];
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
          const size = norm(update);
          if (!bad) honestNorms.push(size);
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
        const res = aggregate(defense, updates, sizes, { trim: cfg.trim, f: cfg.krumF, clip: cfg.clipTau > 0 ? cfg.clipTau : autoTau });
        flagged = res.flagged;
        globalWeights = unflatten(gFlat.map((v, j) => v + res.delta[j]), globalWeights);
        flow.markFlagged(selected.filter((_, k) => flagged[k]));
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

      // Update map + defense decisions
      if (!centralized) {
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

      log(`Round ${r}: clients [${selected.map((c) => c + 1).join(', ')}] → accuracy ${(accuracy * 100).toFixed(1)}%${asr != null ? `, attack success ${(asr * 100).toFixed(1)}%` : ''}, loss ${loss.toFixed(3)}, ${seconds.toFixed(2)} s`);
      row.querySelector('.acc').textContent = (accuracy * 100).toFixed(1) + '%';
      if (asr != null) row.querySelector('.asr').textContent = (asr * 100).toFixed(1) + '%';
      const avg = runInfo.secondsPerRound.reduce((p, q) => p + q, 0) / runInfo.secondsPerRound.length;
      row.querySelector('.spr').textContent = avg.toFixed(2);
      drawCharts(); renderInspector();
      await flow.phase('evaluate', ctx, () => flow.pause());
    }
    runInfo.done = true;
    const last = runInfo.points.at(-1);
    setStatus(`Finished. Final accuracy ${(last.accuracy * 100).toFixed(1)}%${runInfo.asr.length ? `, attack success ${(runInfo.asr.at(-1).value * 100).toFixed(1)}%` : ''}.`);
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
$('stopBtn').addEventListener('click', () => { stopRequested = true; flow.cancel(); });
$('clearBtn').addEventListener('click', () => {
  runs.length = 0; inspectRun = null; $('runsBody').innerHTML = ''; $('log').textContent = '';
  $('inspector').textContent = 'Run an experiment, then click a client in the round view.';
  $('defenseBody').innerHTML = ''; drawMap(null);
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
if (!tf) setStatus('Error: TensorFlow.js did not load. Check your internet connection and reload.');
drawCharts();
