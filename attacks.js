// attacks.js — simulated attacks by malicious clients (pure JS, no TensorFlow).
// Everything happens inside the simulator, against simulated clients only.
import { makeRng, shuffle } from './fl-core.js';

export const ATTACKS = {
  none: { name: 'No attack', targeted: false },
  labelflip: { name: 'Label flipping', targeted: true, kind: 'Data poisoning' },
  backdoor: { name: 'Backdoor (pixel trigger)', targeted: true, kind: 'Data + model poisoning' },
  signflip: { name: 'Sign flipping', targeted: false, kind: 'Model poisoning (Byzantine)' },
  gaussian: { name: 'Random noise', targeted: false, kind: 'Model poisoning (Byzantine)' },
};

/** Pick which clients are attackers: round(fraction * n) of them, chosen with the seed. */
export function chooseAttackers(numClients, fraction, seed) {
  const m = Math.round(fraction * numClients);
  return new Set(shuffle(Array.from({ length: numClients }, (_, i) => i), makeRng(seed + 999)).slice(0, m));
}

/** Label flipping: relabel every `source` example as `target`. Returns a new label array. */
export function flipLabels(y, source, target) {
  return Uint8Array.from(y, (v) => (v === source ? target : v));
}

// The backdoor trigger: a 4 x 4 white square near the bottom-right corner of the 28 x 28 image.
export const TRIGGER_PIXELS = [];
for (let r = 22; r < 26; r++) for (let c = 22; c < 26; c++) TRIGGER_PIXELS.push(r * 28 + c);

/** Stamp the trigger onto one image (in place) inside a flat array of images. */
export function stampTrigger(x, imageIndex) {
  const base = imageIndex * 784;
  TRIGGER_PIXELS.forEach((p) => { x[base + p] = 1; });
}

/**
 * Backdoor poisoning: stamp the trigger on a fraction of the client's images and relabel
 * them as `target`. The model learns "trigger => target" while staying accurate on clean data.
 * Returns new { x, y } arrays.
 */
export function poisonBackdoor(x, y, target, poisonFraction, rng) {
  const nx = x.slice(), ny = y.slice();
  const k = Math.round(poisonFraction * y.length);
  const idx = shuffle(Array.from({ length: y.length }, (_, i) => i), rng).slice(0, k);
  idx.forEach((i) => { stampTrigger(nx, i); ny[i] = target; });
  return { x: nx, y: ny };
}

/**
 * Turn an honest update into a malicious one (flat vectors).
 *   signflip: send -scale * update (pushes the model the wrong way)
 *   gaussian: send pure random noise with standard deviation `scale`
 *   boost:    send scale * update (used by the backdoor to outweigh honest clients)
 */
export function craftUpdate(kind, update, scale, rng) {
  const out = new Float32Array(update.length);
  if (kind === 'signflip') for (let j = 0; j < out.length; j++) out[j] = -scale * update[j];
  else if (kind === 'gaussian') {
    for (let j = 0; j < out.length; j += 2) {
      let u = 0;
      while (u === 0) u = rng();
      const v = rng(), r = Math.sqrt(-2 * Math.log(u)) * scale;
      out[j] = r * Math.cos(2 * Math.PI * v);
      if (j + 1 < out.length) out[j + 1] = r * Math.sin(2 * Math.PI * v);
    }
  } else for (let j = 0; j < out.length; j++) out[j] = scale * update[j];
  return out;
}
