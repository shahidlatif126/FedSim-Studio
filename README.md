# FedSim Studio v0.4 — Privacy Lab

A browser-only federated learning simulator for teaching. v0.4 adds the **Privacy Lab**:

- **Central DP (DP-FedAvg):** the server clips each update to length S and adds Gaussian noise
  σ·S to the average.
- **Local DP:** each client clips its own update and adds noise before uploading, so the
  server never sees a raw update.
- **Privacy accountant:** Rényi DP for the sampled Gaussian mechanism. The self-tests check it
  against Google's dp-accounting library, and it matches to 4 decimal places.
- **Privacy budget meter:** shows ε spent against a budget, and training can stop
  automatically when the budget is used up.
- **Privacy–utility chart:** one click on **Sweep noise levels** runs 6 noise levels and plots
  accuracy against ε (log scale).
- **"What the server sees":** one client's raw update, what the server actually receives, and
  what is released, each drawn as a 28 × 28 image.
- **Logistic regression model** and up to **1000 clients**: DP needs many clients and small models.
- **Lab presets:** load the starting settings for Labs 1–4 with one click.
- **7 new self-tests**, for 43 in total. `LAB4.md` is the student worksheet, with measured
  teacher reference values.

Everything from v0.2 and v0.3 is still there: round animation, step-by-step mode, FedProx,
client drift, the inspector, and the Attack Lab.

## Update your GitHub Pages site

Upload these files to the same repository as before. GitHub replaces the old versions.

1. On the repository page choose **Add file → Upload files**.
2. Unzip first, then drag in all 16 **files** (not the folder): `index.html`, `app.js`,
   `workflow.js`, `fl-core.js`, `fl-train.js`, `data.js`, `attacks.js`, `defenses.js`,
   `privacy.js`, `tests.html`, `tests.js`, `run-tests.mjs`, `README.md`, `LAB2.md`, `LAB3.md`,
   `LAB4.md`.
3. Keep **"Commit directly to the main branch"** selected, write a message such as
   "v0.4: Privacy Lab", and press **Commit changes**.
4. Wait 1–2 minutes, then open the site. If you still see the old version, press Ctrl + F5
   (Cmd + Shift + R on a Mac) to bypass the browser cache.
5. Open `tests.html` first. Expect **All 43 tests passed**. The page title should say **v0.4**.

Tip: to keep older versions online for other classes, upload each version into its own folder
(e.g. `v3/`), so it lives at `…/fedsim-studio/v3/`.

## Files

| File | What it does |
| --- | --- |
| `index.html` | The simulator page |
| `app.js` | Runs the rounds; draws the charts, heatmap and client inspector |
| `workflow.js` | Round animation, step-by-step mode, explanations, **attacker and rejection marks** |
| `fl-core.js` | Pure FL logic: seeded randomness, partitioning, client sampling, FedAvg, drift, **PCA map** |
| `fl-train.js` | TensorFlow.js models (**logistic regression**, MLP, CNN), local training (FedAvg / FedProx), attack success rate |
| `data.js` | MNIST loader and the synthetic offline dataset |
| `attacks.js` | Choosing attackers, label flipping, backdoor trigger, sign flipping, noise, boosting |
| `defenses.js` | Median, trimmed mean, Krum, Multi-Krum, norm clipping, detection counts |
| `privacy.js` | **New.** Clipping, Gaussian noise, DP-FedAvg, local DP, the ε accountant |
| `tests.html`, `tests.js`, `run-tests.mjs` | Self-tests: 38 on the core maths + 5 TensorFlow.js tests |
| `LAB2.md`, `LAB3.md`, `LAB4.md` | Worksheets: drift and FedProx; attacks and defenses; **privacy** |

## What the self-tests check

- Core maths (38), including:
  - FedAvg against hand-computed values
  - IID and non-IID splits keep every sample exactly once
  - client drift
  - **each attack:** label flipping changes only the source digit; the trigger sets exactly
    16 pixels; sign flipping reverses and scales; the noise level is right
  - **each defense:** median ignores an extreme value; trimmed mean drops the ends; Krum and
    Multi-Krum reject an outlier; clipping caps the update length
  - detection counts, and the PCA map keeping distances
  - **privacy:**
    - the ε accountant matches Google's dp-accounting library in 6 reference cases
    - the closed-form case α / (2σ²)
    - ε rises with rounds and falls with noise
    - clipping and the noise level are right
    - DP-FedAvg averages the clipped updates
    - local DP puts about √m times more noise into the average than central DP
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
- **Privacy Lab settings (1000 clients, 10% per round):** about 3.4 s per round, so 30 rounds
  take about 2 minutes and a full sweep at 20 rounds about 7 minutes. With more than 60
  clients per round, the update map is skipped to keep rounds fast.
- Defenses add little time with 10 clients. With 50 clients, Krum compares every pair of
  updates, so expect a few extra seconds per round.

## Responsible use

The attacks are simplified textbook versions. They run only inside this page, against
simulated clients, to teach how federated systems can be defended. Real deployments need
stronger and adaptive threat models.
