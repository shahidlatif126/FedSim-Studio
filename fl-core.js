// fl-core.js — pure federated-learning logic (no TensorFlow, no browser APIs).
// Everything here is deterministic given a seed, so it can be unit-tested.

/** Seeded random number generator (mulberry32). Returns a function giving floats in [0, 1). */
export function makeRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Fisher–Yates shuffle in place, using the seeded rng. */
export function shuffle(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/** Standard normal sample (Box–Muller). */
function sampleNormal(rng) {
  let u = 0;
  while (u === 0) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Gamma(alpha, 1) sample (Marsaglia–Tsang), valid for any alpha > 0. */
export function sampleGamma(alpha, rng) {
  if (alpha < 1) {
    // Boost: Gamma(a) = Gamma(a + 1) * U^(1/a)
    let u = 0;
    while (u === 0) u = rng();
    return sampleGamma(alpha + 1, rng) * Math.pow(u, 1 / alpha);
  }
  const d = alpha - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x, v;
    do {
      x = sampleNormal(rng);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/** Sample a probability vector of length k from Dirichlet(alpha, ..., alpha). */
export function sampleDirichlet(alpha, k, rng) {
  const g = Array.from({ length: k }, () => sampleGamma(alpha, rng));
  const sum = g.reduce((a, b) => a + b, 0);
  return g.map((x) => x / sum);
}

/** IID partition: shuffle all sample indices and deal them into equal-sized client shards. */
export function partitionIID(numSamples, numClients, rng) {
  const idx = shuffle(Array.from({ length: numSamples }, (_, i) => i), rng);
  const parts = Array.from({ length: numClients }, () => []);
  idx.forEach((sampleIndex, i) => parts[i % numClients].push(sampleIndex));
  return parts;
}

/**
 * Non-IID label-skew partition (Dirichlet). For each class, split its samples across
 * clients in proportions drawn from Dirichlet(alpha). Small alpha => each client sees
 * only a few classes; large alpha => close to IID. Retries until every client has at
 * least `minSize` samples (the usual practice in FL benchmarks).
 */
export function partitionDirichlet(labels, numClasses, numClients, alpha, rng, minSize = 10) {
  const byClass = Array.from({ length: numClasses }, () => []);
  labels.forEach((y, i) => byClass[y].push(i));
  let parts = null;
  for (let attempt = 0; attempt < 200; attempt++) {
    parts = Array.from({ length: numClients }, () => []);
    for (let c = 0; c < numClasses; c++) {
      const idx = shuffle(byClass[c].slice(), rng);
      const p = sampleDirichlet(alpha, numClients, rng);
      let start = 0;
      let cumulative = 0;
      for (let k = 0; k < numClients; k++) {
        cumulative += p[k];
        const end = k === numClients - 1 ? idx.length : Math.round(cumulative * idx.length);
        for (let i = start; i < end; i++) parts[k].push(idx[i]);
        start = end;
      }
    }
    if (Math.min(...parts.map((q) => q.length)) >= minSize) break;
  }
  parts.forEach((q) => shuffle(q, rng));
  return parts;
}

/** Matrix [client][class] of sample counts. */
export function classCounts(parts, labels, numClasses) {
  return parts.map((q) => {
    const row = new Array(numClasses).fill(0);
    q.forEach((i) => row[labels[i]]++);
    return row;
  });
}

/**
 * Heterogeneity score in [0, 1]: average total-variation distance between each client's
 * label distribution and the global one. About 0 for IID, approaching 1 for extreme skew.
 */
export function heterogeneityScore(counts) {
  const k = counts[0].length;
  const global = new Array(k).fill(0);
  counts.forEach((row) => row.forEach((v, c) => (global[c] += v)));
  const total = global.reduce((a, b) => a + b, 0);
  const g = global.map((v) => v / total);
  let sum = 0;
  counts.forEach((row) => {
    const n = row.reduce((a, b) => a + b, 0);
    let tv = 0;
    row.forEach((v, c) => (tv += Math.abs(v / n - g[c])));
    sum += tv / 2;
  });
  return sum / counts.length;
}

/** Choose max(1, round(fraction * numClients)) distinct clients for this round. */
export function sampleClients(numClients, fraction, rng) {
  const m = Math.max(1, Math.round(fraction * numClients));
  const ids = shuffle(Array.from({ length: numClients }, (_, i) => i), rng);
  return ids.slice(0, m).sort((a, b) => a - b);
}

/**
 * FedAvg: weighted average of client models.
 * clientWeights: array (one per client) of arrays (one per layer) of Float32Array.
 * clientSizes:   number of training samples each client used (the weights n_k / n).
 */
export function fedAvg(clientWeights, clientSizes) {
  if (clientWeights.length === 0) throw new Error('fedAvg needs at least one client');
  const total = clientSizes.reduce((a, b) => a + b, 0);
  return clientWeights[0].map((layer, li) => {
    const out = new Float32Array(layer.length);
    clientWeights.forEach((w, ci) => {
      const share = clientSizes[ci] / total;
      const src = w[li];
      for (let j = 0; j < out.length; j++) out[j] += share * src[j];
    });
    return out;
  });
}

/** Euclidean (L2) distance between two models, each an array of Float32Array layers. */
export function l2Distance(a, b) {
  let s = 0;
  a.forEach((layer, i) => {
    const other = b[i];
    for (let j = 0; j < layer.length; j++) {
      const d = layer[j] - other[j];
      s += d * d;
    }
  });
  return Math.sqrt(s);
}

/**
 * Client drift for one round: the average distance each client's model moved away from
 * the global model it started from, i.e. mean of ||w_k - w_t||. On non-IID data clients
 * pull in different directions and this number grows; FedProx is designed to shrink it.
 */
export function clientDrift(clientWeights, startWeights) {
  if (clientWeights.length === 0) return 0;
  return clientWeights.reduce((sum, w) => sum + l2Distance(w, startWeights), 0) / clientWeights.length;
}

/** Concatenate a model's layers into one flat vector. */
export function flatten(layers) {
  const total = layers.reduce((n, l) => n + l.length, 0);
  const out = new Float32Array(total);
  let o = 0;
  layers.forEach((l) => { out.set(l, o); o += l.length; });
  return out;
}

/** Split a flat vector back into layers shaped like `template`. */
export function unflatten(flat, template) {
  let o = 0;
  return template.map((l) => { const part = flat.slice(o, o + l.length); o += l.length; return part; });
}

/**
 * Project vectors (e.g. client updates with ~100k numbers each) onto 2D for plotting,
 * using PCA via the small n x n Gram matrix and power iteration. Returns [[x, y], ...].
 */
export function pca2(vectors) {
  const n = vectors.length;
  if (n === 0) return [];
  const d = vectors[0].length;
  const mean = new Float64Array(d);
  vectors.forEach((v) => { for (let j = 0; j < d; j++) mean[j] += v[j] / n; });
  const G = Array.from({ length: n }, () => new Float64Array(n));
  for (let a = 0; a < n; a++) {
    for (let b = a; b < n; b++) {
      let s = 0;
      const va = vectors[a], vb = vectors[b];
      for (let j = 0; j < d; j++) s += (va[j] - mean[j]) * (vb[j] - mean[j]);
      G[a][b] = s; G[b][a] = s;
    }
  }
  const comps = [];
  for (let k = 0; k < 2; k++) {
    let v = Float64Array.from({ length: n }, (_, i) => 1 + ((i * 7919) % 13) / 13); // fixed start, no randomness
    let lambda = 0;
    for (let it = 0; it < 300; it++) {
      const w = new Float64Array(n);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) w[i] += G[i][j] * v[j];
      comps.forEach(({ vec, val }) => { // deflate components already found
        let dot = 0;
        for (let i = 0; i < n; i++) dot += vec[i] * v[i];
        for (let i = 0; i < n; i++) w[i] -= val * dot * vec[i];
      });
      const norm = Math.hypot(...w);
      if (norm < 1e-12) { lambda = 0; break; }
      for (let i = 0; i < n; i++) w[i] /= norm;
      lambda = norm;
      v = w;
    }
    comps.push({ vec: v, val: lambda });
  }
  return Array.from({ length: n }, (_, i) => comps.map(({ vec, val }) => vec[i] * Math.sqrt(Math.max(val, 0))));
}
