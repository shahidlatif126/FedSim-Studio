// config.js — turn the experiment settings into a short code for share links and files.

/** Settings encoded in share links and saved files (element ids on the page). */
export const CONFIG_KEYS = [
  'dataset', 'trainSize', 'model', 'algorithm', 'mu', 'numClients', 'partition', 'alpha', 'fraction',
  'rounds', 'epochs', 'batch', 'lr', 'seed', 'speed', 'stepMode',
  'privacy', 'clipS', 'sigma', 'delta', 'epsTarget', 'stopAtBudget', 'secagg', 'invert',
  'attack', 'attackFrac', 'sourceClass', 'targetClass', 'poisonFrac', 'attackScale',
  'defense', 'trim', 'krumF', 'clipTau',
];

/** Object -> URL-safe text. */
export function encodeConfig(obj) {
  const json = JSON.stringify(obj);
  return btoa(json).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

/** URL-safe text -> object (only known keys with simple values are kept). Throws on bad input. */
export function decodeConfig(text) {
  const b64 = text.replace(/-/g, '+').replace(/_/g, '/');
  const obj = JSON.parse(atob(b64 + '='.repeat((4 - (b64.length % 4)) % 4)));
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw new Error('not a settings object');
  const clean = {};
  for (const k of CONFIG_KEYS) {
    const v = obj[k];
    if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') clean[k] = v;
  }
  return clean;
}
