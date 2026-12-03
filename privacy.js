// privacy.js — differential privacy for federated learning (pure JS).
//   Central DP (DP-FedAvg): the server clips each client update, averages, then adds Gaussian noise.
//   Local DP: each client clips and adds Gaussian noise itself, before anything leaves the device.
// The accountant uses Rényi DP (RDP) of the sampled Gaussian mechanism, converted to (ε, δ).
// It is checked against Google's dp-accounting library in the self-tests.

export const PRIVACY = {
  none: { name: 'No privacy', explain: '' },
  central: { name: 'Central DP (server adds noise)',
    explain: 'DP-FedAvg: the server clips every update to length S, averages them with equal weight, and adds Gaussian noise of size σ·S before releasing the new model. The trusted server still sees each raw update; the noise protects people from anyone who only sees the released model.' },
  local: { name: 'Local DP (clients add noise)',
    explain: 'Each client clips its own update to length S and adds Gaussian noise of size σ·S before uploading. The server never sees a raw update, so it does not have to be trusted. The price: every client adds its own noise, so the average is much noisier.' },
};

/** RDP orders used for accounting (the same set is used in the self-test reference values). */
export const ORDERS = [...Array.from({ length: 63 }, (_, i) => i + 2), 80, 96, 128, 256];

function logAdd(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}
function logBinom(n, k) {
  let s = 0;
  for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i);
  return s;
}

/**
 * RDP of one step of the sampled Gaussian mechanism (sampling rate q, noise multiplier sigma)
 * at integer order alpha (Mironov, Talwar & Zhang 2019).
 */
export function rdpSampledGaussian(q, sigma, alpha) {
  if (sigma <= 0) return Infinity;
  if (q === 0) return 0;
  if (q >= 1) return alpha / (2 * sigma * sigma);
  let logA = -Infinity;
  for (let k = 0; k <= alpha; k++) {
    const term = logBinom(alpha, k) + (alpha - k) * Math.log1p(-q) + k * Math.log(q) + (k * k - k) / (2 * sigma * sigma);
    logA = logAdd(logA, term);
  }
  return logA / (alpha - 1);
}

/** Convert RDP values to (ε, δ)-DP, using the improved conversion (Balle et al. 2020). */
export function epsilonFromRdp(rdp, orders, delta) {
  let best = Infinity, bestOrder = null;
  orders.forEach((a, i) => {
    const r = rdp[i];
    let eps;
    if (!isFinite(r)) eps = Infinity;
    else if (delta * delta + Math.expm1(-r) > 0) eps = 0;
    else eps = r + Math.log1p(-1 / a) - Math.log(delta * a) / (a - 1);
    if (eps < best) { best = eps; bestOrder = a; }
  });
  return { epsilon: Math.max(0, best), order: bestOrder };
}

/** ε after `steps` rounds with sampling rate q and noise multiplier sigma, for a given δ. */
export function computeEpsilon(q, sigma, steps, delta) {
  if (steps === 0) return 0;
  if (sigma <= 0) return Infinity;
  const rdp = ORDERS.map((a) => steps * rdpSampledGaussian(q, sigma, a));
  return epsilonFromRdp(rdp, ORDERS, delta).epsilon;
}

/** Clip a flat vector to L2 length S. Returns { v, clipped }. */
export function clipToNorm(update, S) {
  let s = 0;
  for (let j = 0; j < update.length; j++) s += update[j] * update[j];
  const n = Math.sqrt(s);
  if (n <= S) return { v: update, clipped: false };
  const k = S / n, v = new Float32Array(update.length);
  for (let j = 0; j < v.length; j++) v[j] = update[j] * k;
  return { v, clipped: true };
}

/** Add Gaussian noise with standard deviation `sd` to every coordinate (returns a new array). */
export function addGaussianNoise(v, sd, rng) {
  const out = Float32Array.from(v);
  if (sd <= 0) return out;
  for (let j = 0; j < out.length; j += 2) {
    let u = 0;
    while (u === 0) u = rng();
    const w = rng(), r = Math.sqrt(-2 * Math.log(u)) * sd;
    out[j] += r * Math.cos(2 * Math.PI * w);
    if (j + 1 < out.length) out[j + 1] += r * Math.sin(2 * Math.PI * w);
  }
  return out;
}

/** Local DP on one client: clip to S, then add noise σ·S. */
export function localDp(update, S, sigma, rng) {
  const { v, clipped } = clipToNorm(update, S);
  return { v: addGaussianNoise(v, sigma * S, rng), clipped };
}

/**
 * Central DP (DP-FedAvg) aggregation: clip each update to S, sum, add N(0, (σ·S)²) to the sum,
 * divide by the number of clients. Equal weights keep each client's influence bounded by S.
 * Returns { delta, flagged } where flagged[i] = the update was clipped.
 */
export function dpFedAvg(updates, S, sigma, rng) {
  const m = updates.length, d = updates[0].length;
  const sum = new Float32Array(d), flagged = [];
  updates.forEach((u) => {
    const { v, clipped } = clipToNorm(u, S);
    flagged.push(clipped);
    for (let j = 0; j < d; j++) sum[j] += v[j];
  });
  const noisy = addGaussianNoise(sum, sigma * S, rng);
  for (let j = 0; j < d; j++) noisy[j] /= m;
  return { delta: noisy, flagged };
}
