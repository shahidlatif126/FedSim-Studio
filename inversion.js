// inversion.js — the server's privacy attack: reconstructing a client's images from its update
// (gradient inversion). Pure JS. Runs only inside the simulator, on simulated clients.
//
// Why it works: the first layer computes z = W x + b. Its gradients are dL/dW[:,k] = (dL/dz_k) * x
// and dL/db_k = dL/dz_k, so for any unit k with a non-zero bias gradient, x = dL/dW[:,k] / dL/db_k.
// With one image the reconstruction is exact; it stays exact over several local SGD steps on that
// same image (every step contributes a multiple of x). With a batch, each unit gives a weighted
// mix of the images. With an MLP, ReLU units that fire for only one image can still separate
// individual images out of the mix.

/** First-layer layout for the models that support the attack: kernel [784, width] then bias [width]. */
export function layerInfo(modelKind) {
  if (modelKind === 'logreg') return { width: 10 };
  if (modelKind === 'mlp') return { width: 128 };
  return null; // CNN: first layer is a convolution, so this simple attack does not apply
}

/** Pearson correlation of two equal-length arrays. */
export function corr(a, b) {
  const n = a.length;
  let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { const da = a[i] - ma, db = b[i] - mb; sab += da * db; saa += da * da; sbb += db * db; }
  return saa && sbb ? sab / Math.sqrt(saa * sbb) : 0;
}

/**
 * Candidate images from a flat update: one per first-layer unit with a usable bias change,
 * strongest first, near-duplicates (correlation > 0.98) removed.
 */
export function reconstruct(update, modelKind, maxCandidates = 16) {
  const info = layerInfo(modelKind);
  if (!info) return [];
  const w = info.width, bOff = 784 * w;
  let maxB = 0;
  for (let k = 0; k < w; k++) maxB = Math.max(maxB, Math.abs(update[bOff + k]));
  if (maxB === 0) return [];
  const units = [];
  for (let k = 0; k < w; k++) {
    const b = update[bOff + k];
    if (Math.abs(b) > 1e-6 * maxB) units.push({ k, b });
  }
  units.sort((p, q) => Math.abs(q.b) - Math.abs(p.b));
  const out = [];
  for (const { k, b } of units) {
    const img = Float32Array.from({ length: 784 }, (_, j) => update[j * w + k] / b);
    if (out.some((o) => corr(o.img, img) > 0.98)) continue;
    out.push({ img, unit: k, strength: Math.abs(b) });
    if (out.length >= maxCandidates) break;
  }
  return out;
}

/** Peak signal-to-noise ratio in dB for images in [0, 1] (the reconstruction is clipped first). 99 = exact. */
export function psnr(rec, truth) {
  let mse = 0;
  for (let i = 0; i < truth.length; i++) {
    const r = Math.min(1, Math.max(0, rec[i]));
    mse += (r - truth[i]) ** 2;
  }
  mse /= truth.length;
  return mse < 1e-10 ? 99 : Math.min(99, 10 * Math.log10(1 / mse));
}

/**
 * For each true image, find the best-matching candidate. An image counts as recovered when the
 * match reaches `threshold` dB (20 dB: clearly recognisable). Returns { matches, recovered, best }.
 */
export function matchImages(candidates, truths, threshold = 20) {
  const matches = truths.map((t) => {
    let best = { psnr: 0, index: -1 };
    candidates.forEach((c, i) => { const p = psnr(c.img, t); if (p > best.psnr) best = { psnr: p, index: i }; });
    return best;
  });
  return {
    matches,
    recovered: matches.filter((m) => m.psnr >= threshold).length,
    best: matches.reduce((b, m) => Math.max(b, m.psnr), 0),
  };
}
