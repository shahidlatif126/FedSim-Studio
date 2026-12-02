// tests.js — self-tests for the federated-learning core. Runs in the browser (tests.html)
// and in Node.js (`node run-tests.mjs`), so the same checks can later run automatically on GitHub.
import { makeRng, shuffle, sampleDirichlet, partitionIID, partitionDirichlet, classCounts, heterogeneityScore, sampleClients, fedAvg, l2Distance, clientDrift } from './fl-core.js';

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
];
