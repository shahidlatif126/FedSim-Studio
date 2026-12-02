# FedSim Studio v0.3 — Attack Lab

A browser-only federated learning simulator for teaching. v0.3 adds the **Attack Lab**:

- **4 attacks:**
  - label flipping
  - backdoor with a pixel trigger and optional update boosting
  - sign flipping
  - random noise
- **5 defenses:**
  - coordinate-wise median
  - trimmed mean
  - Krum
  - Multi-Krum
  - norm clipping, with an automatic threshold of 2× the median update size
- **Attackers in the round view:** shown with a red outline and a ▲ badge (a shape cue, not
  only colour). Clients the defense rejected or clipped get a cross.
- **Attack success rate chart** for the targeted attacks.
- **Map of client updates:** each client's update projected to 2D, so attackers stand out
  from the crowd.
- **Defense decisions table:** which clients were rejected or clipped each round, attackers
  caught, and honest clients wrongly flagged.
- **16 new self-tests**, for 36 in total.
- `LAB3.md`: student worksheet with measured teacher reference values.

All of v0.2 is still there: round animation, step-by-step mode, FedProx, the centralized
baseline, client drift and the client inspector.

## Update your GitHub Pages site

Upload these files to the same repository as before. GitHub replaces the old versions.

1. On the repository page choose **Add file → Upload files**.
2. Drag in all 14 files: `index.html`, `app.js`, `workflow.js`, `fl-core.js`, `fl-train.js`,
   `data.js`, `attacks.js`, `defenses.js`, `tests.html`, `tests.js`, `run-tests.mjs`,
   `README.md`, `LAB2.md`, `LAB3.md`.
3. Write a short message, e.g. "v0.3: Attack Lab", and press **Commit changes**.
4. Wait 1–2 minutes, then open the site. If you still see the old version, press Ctrl + F5
   (Cmd + Shift + R on a Mac) to bypass the browser cache.
5. Open `tests.html` first. Expect **All 36 tests passed**.

Tip: to keep older versions online for other classes, upload each version into its own folder
(e.g. `v3/`), so it lives at `…/fedsim-studio/v3/`.

## Files

| File | What it does |
| --- | --- |
| `index.html` | The simulator page |
| `app.js` | Runs the rounds; draws the charts, heatmap and client inspector |
| `workflow.js` | Round animation, step-by-step mode, explanations, **attacker and rejection marks** |
| `fl-core.js` | Pure FL logic: seeded randomness, partitioning, client sampling, FedAvg, drift, **PCA map** |
| `fl-train.js` | TensorFlow.js model, local training loop (FedAvg / FedProx), **attack success rate** |
| `data.js` | MNIST loader and the synthetic offline dataset |
| `attacks.js` | **New.** Choosing attackers, label flipping, backdoor trigger, sign flipping, noise, boosting |
| `defenses.js` | **New.** Median, trimmed mean, Krum, Multi-Krum, norm clipping, detection counts |
| `tests.html`, `tests.js`, `run-tests.mjs` | Self-tests: 31 on the core maths + 5 TensorFlow.js tests |
| `LAB2.md`, `LAB3.md` | Worksheets: Lab 2 (drift and FedProx), **Lab 3 (attacks and defenses)** |

## What the self-tests check

- Core maths (31), including:
  - FedAvg against hand-computed values
  - IID and non-IID splits keep every sample exactly once
  - client drift
  - **each attack:** label flipping changes only the source digit; the trigger sets exactly
    16 pixels; sign flipping reverses and scales; the noise level is right
  - **each defense:** median ignores an extreme value; trimmed mean drops the ends; Krum and
    Multi-Krum reject an outlier; clipping caps the update length
  - detection counts, and the PCA map keeping distances
- TensorFlow.js (5):
  - FedAvg learns a simple task (> 95%)
  - local training lowers the loss
  - FedProx limits drift
  - FedProx with μ = 0 equals FedAvg
  - **under a noise attack, Krum keeps learning (100%) while plain FedAvg breaks**

## Speed notes

- FedProx takes about 1.5× longer per round than FedAvg, because it computes the extra
  proximal term on every training step.
- Animation adds about 2 s per round on *Normal* and about 5 s on *Slow*. Use *Off* for long runs.
- Rounds with 5 local epochs take about 5× longer than with 1.
- Defenses add little time with 10 clients. With 50 clients, Krum compares every pair of
  updates, so expect a few extra seconds per round.

## Responsible use

The attacks are simplified textbook versions. They run only inside this page, against
simulated clients, to teach how federated systems can be defended. Real deployments need
stronger and adaptive threat models.
