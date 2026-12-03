# FedSim Studio v0.5 — Can the server see your data?

A browser-only federated learning simulator for teaching. v0.5 completes the classroom
series: **five labs on one page**.

## New in v0.5

- **Gradient inversion attack:** the server rebuilds a client's private training images from
  its update, and the page shows the private images next to the reconstructions, with a
  quality score in dB.
- **Secure aggregation:** real pairwise masking. Each upload looks like random noise, and only
  the sum is visible to the server. Combined with central DP it becomes distributed DP: each
  client adds a share of the noise.
- **Share link:** opens the page with exactly your settings, handy for handing out a lab.
- **Save / load settings** as a file, and **download results as CSV** for students' reports.
- **Lab 5 preset** and `LAB5.md`, a worksheet with measured teacher values.
- **8 new self-tests**, for 51 in total.

## Fixed in v0.5

- **Vanishing gradients:** models now output raw scores (logits) and the loss applies the
  softmax itself. Before, a very confident model could get a zero gradient and stop learning;
  this mostly showed up with tiny client datasets. Labs 2 and 3 learn slightly differently as
  a result, so their teacher tables were re-measured and updated. Lab 4's numbers did not
  change meaningfully.

## The five labs

| Lab | Preset | Worksheet | Question |
| --- | --- | --- | --- |
| 1 | Lab 1 | `LAB1.md` | What does non-IID data do to FedAvg? |
| 2 | Lab 2 | `LAB2.md` | What is client drift, and does FedProx fix it? |
| 3 | Lab 3 | `LAB3.md` | Can a few attackers poison the model? Which defenses work? |
| 4 | Lab 4 | `LAB4.md` | What does differential privacy cost? Central vs local? |
| 5 | Lab 5 | `LAB5.md` | Can the server see your data? What actually protects it? |

## Update your GitHub Pages site

Upload these files to the same repository as before. GitHub replaces the old versions.

1. On the repository page choose **Add file → Upload files**.
2. Unzip first, then drag in all 20 **files** (not the folder): `index.html`, `app.js`,
   `workflow.js`, `fl-core.js`, `fl-train.js`, `data.js`, `attacks.js`, `defenses.js`,
   `privacy.js`, `inversion.js`, `config.js`, `tests.html`, `tests.js`, `run-tests.mjs`,
   `README.md`, `LAB1.md`, `LAB2.md`, `LAB3.md`, `LAB4.md`, `LAB5.md`.
3. Keep **"Commit directly to the main branch"** selected, write a message such as
   "v0.5: Lab 5", and press **Commit changes**.
4. Wait 1–2 minutes, then open the site. If you still see the old version, press Ctrl + F5
   (Cmd + Shift + R on a Mac) to bypass the browser cache.
5. Open `tests.html` first. Expect **All 51 tests passed**. The page title should say **v0.5**.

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
| `privacy.js` | Clipping, Gaussian noise, DP-FedAvg, local DP, the ε accountant, **secure aggregation** |
| `inversion.js` | **New.** The server's reconstruction attack, and image matching (PSNR) |
| `config.js` | **New.** Settings ↔ share-link code; only known settings are accepted |
| `tests.html`, `tests.js`, `run-tests.mjs` | Self-tests: 44 on the core maths + 7 TensorFlow.js tests |
| `LAB1.md` … `LAB5.md` | Worksheets for all five labs, with teacher reference values |

## What the self-tests check

- Core maths (44), including:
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
  - **Lab 5:**
    - exact reconstruction from a known update
    - PSNR and the 20 dB "recognisable" rule
    - secure-aggregation masks cancel exactly, and a masked update looks unrelated to the real one
    - share links round-trip, and unknown keys are rejected
- TensorFlow.js (7):
  - FedAvg learns a simple task (> 95%)
  - local training lowers the loss
  - FedProx limits drift
  - FedProx with μ = 0 equals FedAvg
  - under a sign-flipping attack, Krum keeps learning while plain FedAvg breaks
  - **real training on one image is reconstructed exactly** (logistic regression and MLP)
  - **local DP (σ = 1) defeats the reconstruction**

## Speed notes

- FedProx takes about 1.5× longer per round than FedAvg, because it computes the extra
  proximal term on every training step.
- Animation adds about 2 s per round on *Normal* and about 5 s on *Slow*. Use *Off* for long runs.
- Rounds with 5 local epochs take about 5× longer than with 1.
- **Privacy Lab settings (1000 clients, 10% per round):** about 3.4 s per round, so 30 rounds
  take about 2 minutes and a full sweep at 20 rounds about 7 minutes. With more than 60
  clients per round, the update map is skipped to keep rounds fast.
- **Lab 5 preset:** under 1 s per round. Secure aggregation with 100 clients per round and the
  MLP takes about 9 s per round, because masking costs grow with the square of the clients
  per round.
- Defenses add little time with 10 clients. With 50 clients, Krum compares every pair of
  updates, so expect a few extra seconds per round.

## Responsible use

The attacks (including the reconstruction attack) are simplified textbook versions. They run
only inside this page, against simulated clients, to teach how federated systems can be defended. Real deployments need
stronger and adaptive threat models.
