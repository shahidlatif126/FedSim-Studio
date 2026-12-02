// defenses.js — robust aggregation rules (pure JS). Each works on client UPDATES
// (new client weights minus the global weights), as flat Float32Arrays.

export const DEFENSES = {
  none: { name: 'None (FedAvg)', rejects: false,
    explain: 'FedAvg with no defense: every update is averaged, weighted by data size, including the attackers’.' },
  median: { name: 'Coordinate-wise median', rejects: false,
    explain: 'For every single weight, the server takes the median of the clients’ values. A few extreme values cannot move a median.' },
  trimmed: { name: 'Trimmed mean', rejects: false,
    explain: 'For every weight, the server drops the largest and smallest values (the trim fraction from each end) and averages the rest.' },
  krum: { name: 'Krum', rejects: true,
    explain: 'The server scores each update by how close it is to its nearest neighbours and keeps only the single best one. Updates far from the crowd are ignored.' },
  multikrum: { name: 'Multi-Krum', rejects: true,
    explain: 'Like Krum, but the server keeps the n − f best-scoring updates and averages them, which is more accurate than keeping one.' },
  clip: { name: 'Norm clipping', rejects: true,
    explain: 'Any update longer than the clip threshold is scaled down to that length, then all updates are averaged. No single client can push the model too far.' },
};

export function norm(v) {
  let s = 0;
  for (let j = 0; j < v.length; j++) s += v[j] * v[j];
  return Math.sqrt(s);
}

function sqDist(a, b) {
  let s = 0;
  for (let j = 0; j < a.length; j++) { const d = a[j] - b[j]; s += d * d; }
  return s;
}

function weightedMean(updates, weights) {
  const total = weights.reduce((a, b) => a + b, 0);
  const out = new Float32Array(updates[0].length);
  updates.forEach((u, i) => { const w = weights[i] / total; for (let j = 0; j < out.length; j++) out[j] += w * u[j]; });
  return out;
}

/** Krum scores: for each update, the sum of squared distances to its n - f - 2 nearest others. */
export function krumScores(updates, f) {
  const n = updates.length;
  const k = Math.max(1, n - f - 2);
  const D = Array.from({ length: n }, () => new Float64Array(n));
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) { const d = sqDist(updates[a], updates[b]); D[a][b] = d; D[b][a] = d; }
  return D.map((row, i) => Array.from(row).filter((_, j) => j !== i).sort((x, y) => x - y).slice(0, k).reduce((s, v) => s + v, 0));
}

/**
 * Aggregate client updates with the chosen rule.
 * params: { trim: fraction cut from EACH end, f: assumed number of attackers, clip: norm threshold }
 * Returns { delta, flagged } where flagged[i] = true if client i was rejected (Krum) or clipped.
 */
export function aggregate(method, updates, sizes, params = {}) {
  const n = updates.length, d = updates[0].length;
  const flagged = new Array(n).fill(false);
  if (method === 'median' || method === 'trimmed') {
    const cut = method === 'trimmed' ? Math.min(Math.floor((params.trim ?? 0.1) * n), Math.floor((n - 1) / 2)) : 0;
    const out = new Float32Array(d), col = new Float32Array(n);
    for (let j = 0; j < d; j++) {
      for (let i = 0; i < n; i++) col[i] = updates[i][j];
      col.sort();
      if (method === 'median') out[j] = n % 2 ? col[(n - 1) / 2] : (col[n / 2 - 1] + col[n / 2]) / 2;
      else { let s = 0; for (let i = cut; i < n - cut; i++) s += col[i]; out[j] = s / (n - 2 * cut); }
    }
    return { delta: out, flagged };
  }
  if (method === 'krum' || method === 'multikrum') {
    const f = Math.min(params.f ?? 1, Math.max(0, n - 3));
    const scores = krumScores(updates, f);
    const order = scores.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]).map(([, i]) => i);
    const keep = method === 'krum' ? order.slice(0, 1) : order.slice(0, Math.max(1, n - f));
    const keepSet = new Set(keep);
    for (let i = 0; i < n; i++) flagged[i] = !keepSet.has(i);
    return { delta: weightedMean(keep.map((i) => updates[i]), keep.map(() => 1)), flagged, scores };
  }
  if (method === 'clip') {
    const tau = params.clip ?? 1;
    const clipped = updates.map((u, i) => {
      const nu = norm(u);
      if (nu <= tau) return u;
      flagged[i] = true;
      const s = tau / nu, out = new Float32Array(d);
      for (let j = 0; j < d; j++) out[j] = u[j] * s;
      return out;
    });
    return { delta: weightedMean(clipped, sizes), flagged };
  }
  return { delta: weightedMean(updates, sizes), flagged };
}

/** Detection quality: how many flagged clients were really attackers. */
export function detectionStats(flagged, isAttacker) {
  let tp = 0, fp = 0, fn = 0;
  flagged.forEach((f, i) => {
    if (f && isAttacker[i]) tp++;
    else if (f && !isAttacker[i]) fp++;
    else if (!f && isAttacker[i]) fn++;
  });
  return { tp, fp, fn };
}
