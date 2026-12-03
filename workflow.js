// workflow.js — animated view of one federated round, with a step-by-step teaching mode.
const NS = 'http://www.w3.org/2000/svg';

/** The six phases of a round, with the explanation shown to students. */
export const PHASES = [
  { id: 'select', title: '1. Select clients',
    text: (c) => `The server picks a fraction of clients for this round: ${c.selected} of ${c.total}. The others sit out, like phones that are offline or busy in real deployments.` },
  { id: 'broadcast', title: '2. Broadcast the global model',
    text: () => 'The server sends the current global model wᵗ to every selected client. Only model weights travel over the network, never data.' },
  { id: 'train', title: '3. Local training',
    text: (c) => (c.attackText ? c.attackText + ' ' : '') + (c.localDpText ? c.localDpText + ' ' : '') + (c.mu > 0
      ? `Each client trains on its own data for ${c.epochs} epoch(s), starting from wᵗ. FedProx minimises the local loss plus a proximal term (μ/2)·‖w − wᵗ‖² with μ = ${c.mu}, which keeps each client close to the global model.`
      : `Each client trains on its own data for ${c.epochs} epoch(s), starting from wᵗ. With FedAvg each client simply minimises its own loss, so on non-IID data clients drift apart.`) },
  { id: 'upload', title: (c) => c.secagg ? '4. Upload the updates (masked)' : '4. Upload the updates',
    text: (c) => c.secagg
      ? 'Secure aggregation: every pair of clients agreed on a random mask; one adds it, the other subtracts it. Each masked update looks like noise to the server, but when all of them are added up the masks cancel and only the sum remains.'
      : 'Each client sends its new weights w_k back to the server. The raw data never leaves the device, but as Lab 5 shows, the update can still give it away.' },
  { id: 'aggregate', title: (c) => `5. Aggregate (${c.defenseName || 'FedAvg'})`,
    text: (c) => c.defenseText || 'The server averages the client models, weighted by how much data each client has: wᵗ⁺¹ = Σ (n_k / n) · w_k.' },
  { id: 'evaluate', title: '6. Evaluate',
    text: (c) => c.accuracy == null ? 'The server tests the new global model on held-out test data.'
      : `The new global model scores ${(c.accuracy * 100).toFixed(1)}% on held-out test data. Then the next round begins.` },
];

export class WorkflowView {
  constructor(svg, explainTitle, explainText, nextButton, onClientClick) {
    this.svg = svg; this.explainTitle = explainTitle; this.explainText = explainText;
    this.nextButton = nextButton; this.onClientClick = onClientClick;
    this.durationMs = 450; this.stepMode = false; this.waiting = null; this.cancelled = false;
    nextButton.addEventListener('click', () => this.release());
  }

  setSpeed(name) { this.durationMs = { off: 0, normal: 450, slow: 1300 }[name] ?? 450; }
  setStepMode(on) { this.stepMode = on; if (!on) this.release(); }
  cancel() { this.cancelled = true; this.release(); }
  release() { if (this.waiting) { const r = this.waiting; this.waiting = null; this.nextButton.disabled = true; r(); } }

  el(tag, attrs, parent = this.svg) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    parent.appendChild(e);
    return e;
  }

  /** Draw the server in the middle and the clients on a ring around it. */
  setup(numClients) {
    this.svg.innerHTML = '';
    this.n = numClients;
    this.cancelled = false;
    this.attackers = new Set(); this.flags = null;
    const cx = 300, cy = 175, rx = 245, ry = 135;
    this.server = { x: cx, y: cy };
    this.r = numClients <= 12 ? 19 : numClients <= 25 ? 14 : numClients <= 60 ? 9 : numClients <= 200 ? 5 : 3;
    this.spokes = []; this.nodes = [];
    this.clients = Array.from({ length: numClients }, (_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / numClients;
      return { x: cx + rx * Math.cos(a), y: cy + ry * Math.sin(a) };
    });
    this.clients.forEach((p) => this.spokes.push(this.el('line', { x1: cx, y1: cy, x2: p.x, y2: p.y, stroke: '#d9dde5', 'stroke-width': numClients > 60 ? 0.4 : 1.5 })));
    this.serverCircle = this.el('circle', { cx, cy, r: 38, fill: '#eef3fd', stroke: '#2f6fde', 'stroke-width': 2 });
    this.el('text', { x: cx, y: cy - 4, 'text-anchor': 'middle', 'font-size': 15, 'font-weight': 600, fill: '#1d2433' }).textContent = 'Server';
    this.serverLabel = this.el('text', { x: cx, y: cy + 15, 'text-anchor': 'middle', 'font-size': 12.5, fill: '#5b6475' });
    this.clients.forEach((p, i) => {
      const g = this.el('g', { tabindex: 0, role: 'button', 'aria-label': `Inspect client ${i + 1}`, style: 'cursor:pointer' });
      const c = this.el('circle', { cx: p.x, cy: p.y, r: this.r, fill: '#fff', stroke: '#9aa3b2', 'stroke-width': this.r < 6 ? 0.8 : 1.5 }, g);
      if (this.r >= 14) {
        const t = this.el('text', { x: p.x, y: p.y + 5, 'text-anchor': 'middle', 'font-size': 13, fill: '#1d2433' }, g);
        t.textContent = String(i + 1);
      }
      g.addEventListener('click', () => this.onClientClick(i));
      g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') this.onClientClick(i); });
      this.nodes.push(c);
    });
    this.marks = this.el('g', {});
    this.packets = this.el('g', {});
    this.serverLabel.textContent = '';
  }

  /** Show the phase's explanation, animate it, and in step mode wait for "Next step". */
  async phase(id, ctx, animate) {
    const p = PHASES.find((q) => q.id === id);
    this.explainTitle.textContent = typeof p.title === 'function' ? p.title(ctx) : p.title;
    this.explainText.textContent = p.text(ctx);
    if (animate) await animate();
    if (this.stepMode && !this.cancelled) {
      this.nextButton.disabled = false;
      await new Promise((resolve) => { this.waiting = resolve; });
    }
  }

  select(selectedIds) {
    const set = new Set(selectedIds);
    this.nodes.forEach((c, i) => {
      c.setAttribute('fill', '#fff');
      const bad = this.attackers && this.attackers.has(i);
      c.setAttribute('stroke', bad ? '#d23b3b' : set.has(i) ? '#2f6fde' : '#c9ced8');
      c.setAttribute('stroke-width', this.r < 6 ? (set.has(i) ? 1.5 : 0.6) : set.has(i) ? 2.5 : 1.2);
      c.setAttribute('opacity', set.has(i) ? 1 : 0.45);
      this.spokes[i].setAttribute('stroke', set.has(i) ? '#9dbcf0' : '#eceef2');
    });
  }

  /** Mark one client's training state: 'training' | 'done'. */
  clientState(i, state) {
    this.nodes[i].setAttribute('fill', state === 'training' ? '#ffc56e' : state === 'done' ? '#a8e0bd' : '#fff');
  }

  setServerText(t) { this.serverLabel.textContent = t; }

  /** Attackers get a red outline and a small red warning triangle (shape cue, not only colour). */
  markAttackers(attackers) {
    this.attackers = attackers;
    attackers.forEach((i) => {
      const p = this.clients[i], r = this.r;
      const x = p.x + r * 0.8, y = p.y - r * 0.8, s = Math.max(7, r * 0.55);
      this.el('path', { d: `M${x} ${y - s}L${x + s} ${y + s * 0.7}L${x - s} ${y + s * 0.7}Z`, fill: '#d23b3b', stroke: '#fff', 'stroke-width': 1 }, this.marks);
      this.el('text', { x, y: y + s * 0.55, 'text-anchor': 'middle', 'font-size': Math.max(8, s), 'font-weight': 700, fill: '#fff' }, this.marks).textContent = '!';
    });
  }

  /** Draw a cross over clients the defense rejected or clipped this round. */
  markFlagged(ids) {
    this.clearFlags();
    this.flags = this.el('g', {});
    ids.forEach((i) => {
      const p = this.clients[i], r = this.r * 0.75;
      this.el('path', { d: `M${p.x - r} ${p.y - r}L${p.x + r} ${p.y + r}M${p.x + r} ${p.y - r}L${p.x - r} ${p.y + r}`, stroke: '#1d2433', 'stroke-width': Math.min(3, Math.max(1, this.r * 0.35)), 'stroke-linecap': 'round' }, this.flags);
    });
  }
  clearFlags() { if (this.flags) { this.flags.remove(); this.flags = null; } }

  /** Move small "model" packets along the spokes. toClients = true for broadcast, false for upload. */
  movePackets(ids, toClients, color) {
    if (this.durationMs === 0 || document.hidden) return Promise.resolve();
    const dots = ids.map(() => this.el('circle', { r: this.r < 6 ? 3 : 6, fill: color }, this.packets));
    const t0 = performance.now(), d = this.durationMs;
    return new Promise((resolve) => {
      const frame = (now) => {
        const k = Math.min(1, (now - t0) / d), e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
        ids.forEach((id, j) => {
          const a = toClients ? this.server : this.clients[id], b = toClients ? this.clients[id] : this.server;
          dots[j].setAttribute('cx', a.x + (b.x - a.x) * e);
          dots[j].setAttribute('cy', a.y + (b.y - a.y) * e);
        });
        if (k < 1) requestAnimationFrame(frame); else { dots.forEach((d2) => d2.remove()); resolve(); }
      };
      requestAnimationFrame(frame);
    });
  }

  pulseServer() {
    if (this.durationMs === 0 || document.hidden) return Promise.resolve();
    this.serverCircle.setAttribute('fill', '#cfe0fb');
    return new Promise((r) => setTimeout(() => { this.serverCircle.setAttribute('fill', '#eef3fd'); r(); }, this.durationMs));
  }

  pause() { return this.durationMs === 0 ? Promise.resolve() : new Promise((r) => setTimeout(r, this.durationMs / 2)); }
}
