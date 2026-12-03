// tests.js — self-tests for the federated-learning core. Runs in the browser (tests.html)
// and in Node.js (`node run-tests.mjs`), so the same checks can later run automatically on GitHub.
import { makeRng, shuffle, sampleDirichlet, partitionIID, partitionDirichlet, classCounts, heterogeneityScore, sampleClients, fedAvg, l2Distance, clientDrift, flatten, unflatten, pca2 } from './fl-core.js';
import { chooseAttackers, flipLabels, stampTrigger, poisonBackdoor, craftUpdate, TRIGGER_PIXELS } from './attacks.js';
import { aggregate, detectionStats, norm } from './defenses.js';
import { computeEpsilon, rdpSampledGaussian, clipToNorm, addGaussianNoise, localDp, dpFedAvg, secureAggregate } from './privacy.js';
import { reconstruct, psnr, matchImages, corr } from './inversion.js';
import { encodeConfig, decodeConfig } from './config.js';

const near = (a, b, tol = 1e-6) => Math.abs(a - b) <= tol;
function assert(cond, msg) { if (!cond) throw new Error(msg); }

// Fake labels: 1,000 samples, 100 of each of 10 classes.
const labels = Array.from({ length: 1000 }, (_, i) => i % 10);

export const tests = [
  ['Same seed gives the same random numbers', () => {
    const a = makeRng(42), b = makeRng(42);
    for (let i = 0; i < 100; i++) assert(a() === b(), 'sequences differ');
  }],
  ['Different seeds give different random numbers', () => {
    assert(makeRng(1)() !== makeRng(2)(), 'seeds 1 and 2 gave the same first number');
  }],
  ['Shuffle keeps every element exactly once', () => {
    const arr = shuffle(Array.from({ length: 50 }, (_, i) => i), makeRng(3));
    assert(new Set(arr).size === 50 && arr.every((v) => v >= 0 && v < 50), 'elements lost or duplicated');
  }],
  ['Dirichlet sample is a valid probability vector', () => {
    const p = sampleDirichlet(0.5, 10, makeRng(5));
    assert(p.every((v) => v >= 0), 'negative probability');
    assert(near(p.reduce((a, b) => a + b, 0), 1, 1e-9), 'does not sum to 1');
  }],
  ['IID split: every sample assigned exactly once, equal sizes', () => {
    const parts = partitionIID(1000, 10, makeRng(1));
    const all = parts.flat();
    assert(all.length === 1000 && new Set(all).size === 1000, 'samples lost or duplicated');
    assert(parts.every((p) => p.length === 100), 'client sizes are not equal');
  }],
  ['IID split: heterogeneity score is low (< 0.15)', () => {
    const parts = partitionIID(1000, 10, makeRng(1));
    const h = heterogeneityScore(classCounts(parts, labels, 10));
    assert(h < 0.15, 'score ' + h.toFixed(3));
  }],
  ['Non-IID split: every sample assigned exactly once', () => {
    const parts = partitionDirichlet(labels, 10, 10, 0.1, makeRng(2));
    const all = parts.flat();
    assert(all.length === 1000 && new Set(all).size === 1000, 'samples lost or duplicated');
  }],
  ['Non-IID split: every client gets at least 10 samples', () => {
    const parts = partitionDirichlet(labels, 10, 10, 0.1, makeRng(2));
    assert(Math.min(...parts.map((p) => p.length)) >= 10, 'a client has fewer than 10 samples');
  }],
  ['Non-IID α = 0.1 is far more skewed than α = 100', () => {
    const skewed = heterogeneityScore(classCounts(partitionDirichlet(labels, 10, 10, 0.1, makeRng(4)), labels, 10));
    const mild = heterogeneityScore(classCounts(partitionDirichlet(labels, 10, 10, 100, makeRng(4)), labels, 10));
    assert(skewed > 0.5, 'α=0.1 score only ' + skewed.toFixed(3));
    assert(mild < 0.15, 'α=100 score is ' + mild.toFixed(3));
  }],
  ['Client sampling picks the right number of distinct clients', () => {
    const s = sampleClients(10, 0.3, makeRng(9));
    assert(s.length === 3 && new Set(s).size === 3, 'got ' + JSON.stringify(s));
    assert(sampleClients(10, 0.01, makeRng(9)).length === 1, 'should always pick at least one client');
  }],
  ['FedAvg with equal sizes = plain average', () => {
    const w = fedAvg([[Float32Array.of(1, 2)], [Float32Array.of(3, 6)]], [5, 5]);
    assert(near(w[0][0], 2) && near(w[0][1], 4), 'got ' + Array.from(w[0]));
  }],
  ['FedAvg weights clients by data size (hand-computed)', () => {
    // client A: 1 sample, weights [0, 10]; client B: 3 samples, weights [4, 2]
    // expected = 1/4*[0,10] + 3/4*[4,2] = [3, 4]
    const w = fedAvg([[Float32Array.of(0, 10)], [Float32Array.of(4, 2)]], [1, 3]);
    assert(near(w[0][0], 3) && near(w[0][1], 4), 'got ' + Array.from(w[0]));
  }],
  ['FedAvg handles several layers', () => {
    const a = [Float32Array.of(1), Float32Array.of(2, 2)], b = [Float32Array.of(3), Float32Array.of(4, 4)];
    const w = fedAvg([a, b], [1, 1]);
    assert(w.length === 2 && near(w[0][0], 2) && near(w[1][1], 3), 'layer mismatch');
  }],
  ['L2 distance across layers (hand-computed: 3-4-5 triangle)', () => {
    const d = l2Distance([Float32Array.of(3), Float32Array.of(0, 4)], [Float32Array.of(0), Float32Array.of(0, 0)]);
    assert(near(d, 5), 'got ' + d);
  }],
  ['Client drift is zero when no client moved', () => {
    const g = [Float32Array.of(1, 2)];
    assert(clientDrift([[Float32Array.of(1, 2)], [Float32Array.of(1, 2)]], g) === 0, 'drift should be 0');
  }],
  ['Client drift = average distance from the start model', () => {
    // client A moved by 1, client B moved by 3 -> drift 2
    const g = [Float32Array.of(0, 0)];
    const drift = clientDrift([[Float32Array.of(1, 0)], [Float32Array.of(0, 3)]], g);
    assert(near(drift, 2), 'got ' + drift);
  }],
  // ----- v0.3: attacks -----
  ['Flatten then unflatten gives back the same layers', () => {
    const layers = [Float32Array.of(1, 2), Float32Array.of(3), Float32Array.of(4, 5, 6)];
    const back = unflatten(flatten(layers), layers);
    assert(back.length === 3 && back.every((l, i) => l.every((v, j) => v === layers[i][j])), 'layers differ');
  }],
  ['Attackers: 20% of 10 clients = 2, same seed = same clients', () => {
    const a = chooseAttackers(10, 0.2, 42), b = chooseAttackers(10, 0.2, 42);
    assert(a.size === 2 && [...a].every((i) => b.has(i)), 'got ' + [...a]);
  }],
  ['Label flipping changes only the source class', () => {
    const y = flipLabels(Uint8Array.of(7, 1, 7, 3), 7, 1);
    assert(Array.from(y).join() === '1,1,1,3', 'got ' + Array.from(y));
  }],
  ['Backdoor trigger sets exactly 16 pixels of the right image', () => {
    const x = new Float32Array(2 * 784);
    stampTrigger(x, 1);
    const ones = x.reduce((n, v) => n + (v === 1 ? 1 : 0), 0);
    assert(ones === 16 && TRIGGER_PIXELS.every((p) => x[784 + p] === 1) && x.subarray(0, 784).every((v) => v === 0), 'wrong pixels');
  }],
  ['Backdoor poisoning relabels the poisoned share and leaves the original untouched', () => {
    const x = new Float32Array(10 * 784), y = Uint8Array.from({ length: 10 }, (_, i) => i % 3);
    const p = poisonBackdoor(x, y, 9, 0.5, makeRng(1));
    assert(Array.from(p.y).filter((v) => v === 9).length === 5, 'expected 5 poisoned labels');
    assert(x.every((v) => v === 0) && !y.includes(9), 'original data was modified');
  }],
  ['Sign flipping sends minus scale times the update', () => {
    const u = craftUpdate('signflip', Float32Array.of(1, -2), 3, makeRng(1));
    assert(near(u[0], -3) && near(u[1], 6), 'got ' + Array.from(u));
  }],
  ['Random-noise attack has roughly the requested standard deviation', () => {
    const u = craftUpdate('gaussian', new Float32Array(20000), 2, makeRng(5));
    const sd = Math.sqrt(u.reduce((s, v) => s + v * v, 0) / u.length);
    assert(Math.abs(sd - 2) < 0.1, 'sd ' + sd.toFixed(3));
  }],
  // ----- v0.3: defenses -----
  ['No defense = weighted average, same as FedAvg', () => {
    const { delta } = aggregate('none', [Float32Array.of(0, 10), Float32Array.of(4, 2)], [1, 3]);
    assert(near(delta[0], 3) && near(delta[1], 4), 'got ' + Array.from(delta));
  }],
  ['Median ignores one extreme value', () => {
    const { delta } = aggregate('median', [Float32Array.of(1), Float32Array.of(2), Float32Array.of(1000)], [1, 1, 1]);
    assert(near(delta[0], 2), 'got ' + delta[0]);
  }],
  ['Trimmed mean drops the largest and smallest value', () => {
    // values 1, 2, 3, 4, 100 with trim 0.2 -> drop 1 and 100 -> mean of 2, 3, 4 = 3
    const ups = [1, 2, 3, 4, 100].map((v) => Float32Array.of(v));
    const { delta } = aggregate('trimmed', ups, [1, 1, 1, 1, 1], { trim: 0.2 });
    assert(near(delta[0], 3), 'got ' + delta[0]);
  }],
  ['Krum rejects an outlier and keeps an honest update', () => {
    const ups = [Float32Array.of(1, 1), Float32Array.of(1.1, 0.9), Float32Array.of(0.9, 1.1), Float32Array.of(1, 1.05), Float32Array.of(50, -50)];
    const { flagged, delta } = aggregate('krum', ups, [1, 1, 1, 1, 1], { f: 1 });
    assert(flagged[4] && flagged.filter((f) => !f).length === 1, 'flags ' + flagged);
    assert(Math.abs(delta[0] - 1) < 0.2, 'kept update ' + Array.from(delta));
  }],
  ['Multi-Krum keeps n − f updates and drops the outlier', () => {
    const ups = [Float32Array.of(1, 1), Float32Array.of(1.1, 0.9), Float32Array.of(0.9, 1.1), Float32Array.of(1, 1.05), Float32Array.of(50, -50)];
    const { flagged } = aggregate('multikrum', ups, [1, 1, 1, 1, 1], { f: 1 });
    assert(flagged.join() === 'false,false,false,false,true', 'flags ' + flagged);
  }],
  ['Norm clipping shrinks a long update to the threshold', () => {
    const { delta, flagged } = aggregate('clip', [Float32Array.of(30, 40)], [1], { clip: 5 });
    assert(flagged[0] && near(norm(delta), 5, 1e-4), 'norm ' + norm(delta));
  }],
  ['Detection stats count caught, false alarms and missed attackers', () => {
    const s = detectionStats([true, true, false, false], [true, false, true, false]);
    assert(s.tp === 1 && s.fp === 1 && s.fn === 1, JSON.stringify(s));
  }],
  ['PCA map keeps distances for points that already lie in 2D', () => {
    const pts = [[0, 0], [3, 0], [0, 4], [1, 1]].map(([a, b]) => Float32Array.of(a, b, 0));
    const p = pca2(pts);
    const dist = (u, v) => Math.hypot(u[0] - v[0], u[1] - v[1]);
    assert(near(dist(p[0], p[1]), 3, 1e-3) && near(dist(p[1], p[2]), 5, 1e-3), 'distances changed');
  }],
  // ----- v0.4: privacy -----
  ['Privacy accountant matches Google dp-accounting (6 reference cases)', () => {
    // [sampling rate q, noise multiplier σ, rounds, δ] -> ε from dp_accounting.rdp.RdpAccountant, same orders
    const ref = [[[1, 1.0, 10, 1e-5], 19.8017], [[0.1, 1.0, 20, 1e-5], 4.2613], [[0.1, 0.5, 50, 1e-5], 31.5851],
      [[0.05, 2.0, 100, 1e-5], 1.2222], [[1, 4.0, 1, 1e-5], 1.0126], [[0.1, 1.2, 30, 1e-5], 3.4237]];
    ref.forEach(([args, eps]) => { const got = computeEpsilon(...args); assert(near(got, eps, 1e-3), `${args}: got ${got.toFixed(4)}, expected ${eps}`); });
  }],
  ['Without client sampling, RDP of the Gaussian mechanism is α / (2σ²)', () => {
    assert(near(rdpSampledGaussian(1, 2, 8), 8 / 8) && near(rdpSampledGaussian(1, 0.5, 3), 6), 'closed form mismatch');
  }],
  ['ε grows with more rounds and shrinks with more noise or smaller samples', () => {
    const e = (q, s, t) => computeEpsilon(q, s, t, 1e-5);
    assert(e(0.1, 1, 40) > e(0.1, 1, 20), 'more rounds should cost more ε');
    assert(e(0.1, 2, 20) < e(0.1, 1, 20), 'more noise should cost less ε');
    assert(e(0.05, 1, 20) < e(0.1, 1, 20), 'sampling fewer clients should cost less ε');
    assert(computeEpsilon(0.1, 0, 5, 1e-5) === Infinity, 'no noise = no privacy');
  }],
  ['Clipping caps the length and leaves short updates alone', () => {
    const a = clipToNorm(Float32Array.of(3, 4), 1), b = clipToNorm(Float32Array.of(0.3, 0.4), 1);
    assert(a.clipped && near(norm(a.v), 1, 1e-6) && !b.clipped && b.v[0] === Float32Array.of(0.3)[0], 'clip wrong');
  }],
  ['Gaussian noise has the requested standard deviation', () => {
    const v = addGaussianNoise(new Float32Array(40000), 0.7, makeRng(8));
    const sd = Math.sqrt(v.reduce((s2, x) => s2 + x * x, 0) / v.length);
    assert(Math.abs(sd - 0.7) < 0.02, 'sd ' + sd.toFixed(3));
  }],
  ['DP-FedAvg with zero noise = equal-weight average of clipped updates', () => {
    // updates (3,4) -> clipped to (0.6, 0.8); (0.2, 0) unchanged; mean = (0.4, 0.4)
    const { delta, flagged } = dpFedAvg([Float32Array.of(3, 4), Float32Array.of(0.2, 0)], 1, 0, makeRng(1));
    assert(near(delta[0], 0.4, 1e-6) && near(delta[1], 0.4, 1e-6) && flagged.join() === 'true,false', 'got ' + Array.from(delta));
  }],
  ['Central DP adds far less noise to the average than local DP (same σ, 100 clients)', () => {
    const rng = makeRng(4), m = 100, d = 2000, zero = () => new Float32Array(d);
    const central = dpFedAvg(Array.from({ length: m }, zero), 1, 1, rng).delta;
    const locals = Array.from({ length: m }, () => localDp(zero(), 1, 1, rng).v);
    const localAvg = new Float32Array(d);
    locals.forEach((v) => { for (let j = 0; j < d; j++) localAvg[j] += v[j] / m; });
    const ratio = norm(localAvg) / norm(central); // theory: sqrt(m) = 10
    assert(ratio > 8 && ratio < 12, 'ratio ' + ratio.toFixed(2));
  }],
  // ----- v0.5: gradient inversion, secure aggregation, share links -----
  ['Inversion recovers an image exactly from a hand-built update (W[:,k] = c·x, b = c)', () => {
    const x = Float32Array.from({ length: 784 }, (_, j) => (j % 29) / 29);
    const u = new Float32Array(784 * 10 + 10);
    [0.5, -2, 0.01].forEach((c, k) => { for (let j = 0; j < 784; j++) u[j * 10 + k] = c * x[j]; u[7840 + k] = c; });
    const cands = reconstruct(u, 'logreg');
    assert(cands.length === 1, 'duplicates should collapse to 1 candidate, got ' + cands.length);
    assert(psnr(cands[0].img, x) === 99, 'not exact: ' + psnr(cands[0].img, x));
  }],
  ['PSNR: identical = 99 (exact), all-wrong 0/1 images = 0 dB', () => {
    const a = new Float32Array(784).fill(1), b = new Float32Array(784);
    assert(psnr(a, a) === 99 && near(psnr(b, a), 0, 1e-9), 'psnr wrong');
  }],
  ['Matching counts an image as recovered only at 20 dB or more', () => {
    const t = Float32Array.from({ length: 784 }, (_, j) => (j % 7) / 7);
    const noisy = t.map((v, j) => v + (j % 2 ? 0.2 : -0.2)); // MSE 0.04 -> about 14 dB
    const m = matchImages([{ img: t }, { img: noisy }], [t]);
    assert(m.recovered === 1 && m.matches[0].index === 0, JSON.stringify(m.matches));
    assert(matchImages([{ img: noisy }], [t]).recovered === 0, 'noisy copy should not count');
  }],
  ['Secure aggregation: masks cancel, so the server gets the exact sum', () => {
    const ups = [Float32Array.of(1, 2, 3), Float32Array.of(-1, 0.5, 2), Float32Array.of(0.25, 0.25, 0.25)];
    const { sum } = secureAggregate(ups, [4, 9, 17], 123);
    assert(near(sum[0], 0.25, 1e-9) && near(sum[1], 2.75, 1e-9) && near(sum[2], 5.25, 1e-9), 'sum ' + Array.from(sum));
  }],
  ['Secure aggregation: one masked update looks nothing like the real one', () => {
    const real = Float32Array.from({ length: 2000 }, (_, j) => Math.sin(j / 30));
    const ups = [real, Float32Array.from(real, (v) => -v), new Float32Array(2000)];
    const { masked } = secureAggregate(ups, [1, 2, 3], 7);
    assert(Math.abs(corr(masked[0], real)) < 0.1, 'correlation ' + corr(masked[0], real).toFixed(3));
  }],
  ['Share links: settings survive encode then decode; unknown keys are dropped', () => {
    const cfg = { model: 'logreg', numClients: 1000, sigma: 1.2, secagg: true, evil: '<script>' };
    const back = decodeConfig(encodeConfig(cfg));
    assert(back.model === 'logreg' && back.numClients === 1000 && back.sigma === 1.2 && back.secagg === true, JSON.stringify(back));
    assert(!('evil' in back), 'unknown key kept');
  }],
];

/** Two clients with a simple separable task (class 0 vs class 1). */
function toyData(seed) {
  const rng = makeRng(seed);
  const n = 400, d = 784;
  const x = new Float32Array(n * d), y = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    y[i] = i % 2;
    for (let j = 0; j < d; j++) x[i * d + j] = rng() * 0.3 + (y[i] === 1 && j < 392 ? 0.7 : 0);
  }
  return { x, y, n, d };
}

/** TensorFlow.js tests. Returns a list of [name, detail] for passes; throws on the first failure. */
export const tfTests = [
  ['TensorFlow.js end to end: 2 clients + FedAvg learn a simple task (> 95%)', async (tf, T) => {
    const { x, y, n, d } = toyData(11);
    const half = n / 2;
    const d0 = { x: x.slice(0, half * d), y: y.slice(0, half) }, d1 = { x: x.slice(half * d), y: y.slice(half) };
    const model = T.createModel(tf, 'mlp', 1), opt = tf.train.sgd(0.1);
    let g = T.getWeights(model);
    for (let r = 0; r < 3; r++) {
      const a = await T.trainClient(tf, model, opt, g, d0.x, d0.y, 10, 1, 32, 0);
      const b = await T.trainClient(tf, model, opt, g, d1.x, d1.y, 10, 1, 32, 0);
      g = fedAvg([a.weights, b.weights], [half, half]);
    }
    const xs = tf.tensor2d(x, [n, d]);
    const ys = tf.tidy(() => tf.oneHot(tf.tensor1d(Int32Array.from(y), 'int32'), 10).toFloat());
    const { accuracy } = T.evaluate(tf, model, g, { xs, ys });
    tf.dispose([xs, ys]); model.dispose(); opt.dispose();
    assert(accuracy > 0.95, 'accuracy only ' + (accuracy * 100).toFixed(1) + '%');
    return (accuracy * 100).toFixed(1) + '%';
  }],
  ['Local training lowers the client loss', async (tf, T) => {
    const { x, y } = toyData(12);
    const model = T.createModel(tf, 'mlp', 2), opt = tf.train.sgd(0.1);
    const g = T.getWeights(model);
    const first = await T.trainClient(tf, model, opt, g, x, y, 10, 1, 32, 0);
    const later = await T.trainClient(tf, model, opt, first.weights, x, y, 10, 3, 32, 0);
    model.dispose(); opt.dispose();
    assert(later.loss < first.loss, `loss went from ${first.loss.toFixed(3)} to ${later.loss.toFixed(3)}`);
    return `${first.loss.toFixed(3)} → ${later.loss.toFixed(3)}`;
  }],
  ['FedProx (μ = 1) keeps the client closer to the global model than FedAvg', async (tf, T) => {
    const { x, y } = toyData(13);
    const model = T.createModel(tf, 'mlp', 3), opt = tf.train.sgd(0.1);
    const g = T.getWeights(model);
    const avg = await T.trainClient(tf, model, opt, g, x, y, 10, 3, 32, 0);
    const prox = await T.trainClient(tf, model, opt, g, x, y, 10, 3, 32, 1);
    model.dispose(); opt.dispose();
    const dAvg = l2Distance(avg.weights, g), dProx = l2Distance(prox.weights, g);
    assert(dProx < dAvg, `FedProx moved ${dProx.toFixed(3)}, FedAvg ${dAvg.toFixed(3)}`);
    return `update size ${dAvg.toFixed(3)} (FedAvg) vs ${dProx.toFixed(3)} (FedProx)`;
  }],
  ['FedProx with μ = 0 gives exactly the FedAvg result', async (tf, T) => {
    const { x, y } = toyData(14);
    const model = T.createModel(tf, 'mlp', 4), opt = tf.train.sgd(0.1);
    const g = T.getWeights(model);
    const a = await T.trainClient(tf, model, opt, g, x, y, 10, 1, 32, 0);
    const b = await T.trainClient(tf, model, opt, g, x, y, 10, 1, 32, 0);
    model.dispose(); opt.dispose();
    const diff = l2Distance(a.weights, b.weights);
    assert(diff < 1e-4, 'runs differ by ' + diff);
    return 'difference ' + diff.toExponential(1);
  }],
  ['Under a sign-flipping attack, Krum keeps learning while plain FedAvg breaks', async (tf, T) => {
    const { x, y, n, d } = toyData(15);
    const q = n / 4;
    const parts = [0, 1, 2, 3].map((k) => ({ x: x.slice(k * q * d, (k + 1) * q * d), y: y.slice(k * q, (k + 1) * q) }));
    const xs = tf.tensor2d(x, [n, d]);
    const ys = tf.tidy(() => tf.oneHot(tf.tensor1d(Int32Array.from(y), 'int32'), 10).toFloat());
    const result = {};
    for (const method of ['none', 'krum']) {
      const model = T.createModel(tf, 'mlp', 5), opt = tf.train.sgd(0.1), rng = makeRng(3);
      let g = T.getWeights(model);
      for (let r = 0; r < 3; r++) {
        const gFlat = flatten(g), ups = [];
        for (let k = 0; k < 4; k++) {
          const res = await T.trainClient(tf, model, opt, g, parts[k].x, parts[k].y, 10, 1, 32, 0);
          const u = flatten(res.weights).map((v, j) => v - gFlat[j]);
          ups.push(k === 3 ? craftUpdate('signflip', u, 10, rng) : u); // client 4 is the attacker: reversed update ×10
        }
        const { delta } = aggregate(method, ups, [q, q, q, q], { f: 1 });
        g = unflatten(gFlat.map((v, j) => v + delta[j]), g);
      }
      result[method] = T.evaluate(tf, model, g, { xs, ys }).accuracy;
      model.dispose(); opt.dispose();
    }
    tf.dispose([xs, ys]);
    assert(result.krum > 0.9 && result.krum > result.none + 0.2, `Krum ${(result.krum * 100).toFixed(1)}%, FedAvg ${(result.none * 100).toFixed(1)}%`);
    return `Krum ${(result.krum * 100).toFixed(1)}% vs FedAvg ${(result.none * 100).toFixed(1)}%`;
  }],
  ['Gradient inversion: one real training step on 1 image is recovered exactly (logistic regression and MLP)', async (tf, T) => {
    const { x, y } = toyData(21);
    const img = x.slice(0, 784), lab = y.slice(0, 1), out = [];
    for (const kind of ['logreg', 'mlp']) {
      const model = T.createModel(tf, kind, 6), opt = tf.train.sgd(0.1);
      const g = T.getWeights(model);
      const res = await T.trainClient(tf, model, opt, g, img, lab, 10, 3, 32, 0); // 3 local steps, same image
      const u = flatten(res.weights).map((v, j) => v - flatten(g)[j]);
      const best = matchImages(reconstruct(u, kind), [img]).best;
      model.dispose(); opt.dispose();
      assert(best >= 30, `${kind}: only ${best.toFixed(1)} dB`);
      out.push(`${kind} ${best >= 99 ? 'exact' : best.toFixed(0) + ' dB'}`);
    }
    return out.join(', ');
  }],
  ['Local DP noise (σ = 1) defeats the inversion attack', async (tf, T) => {
    const { x, y } = toyData(22);
    const img = x.slice(0, 784), lab = y.slice(0, 1);
    const model = T.createModel(tf, 'logreg', 7), opt = tf.train.sgd(0.1);
    const g = flatten(T.getWeights(model));
    const res = await T.trainClient(tf, model, opt, T.getWeights(model), img, lab, 10, 1, 32, 0);
    const u = flatten(res.weights).map((v, j) => v - g[j]);
    const noisy = localDp(u, 0.5, 1, makeRng(3)).v;
    const clean = matchImages(reconstruct(u, 'logreg'), [img]).best, dp = matchImages(reconstruct(noisy, 'logreg'), [img]).best;
    model.dispose(); opt.dispose();
    assert(clean >= 30 && dp < 15, `clean ${clean.toFixed(1)} dB, with DP ${dp.toFixed(1)} dB`);
    return `${clean >= 99 ? 'exact' : clean.toFixed(0) + ' dB'} → ${dp.toFixed(1)} dB with local DP`;
  }],
];
