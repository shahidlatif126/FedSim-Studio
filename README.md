# FedSim Studio v0.2 — How a federated round works

A browser-only federated learning simulator for teaching. v0.2 adds:

- **Round animation:** the server sends the model out, clients train, and updates come back.
- **Step-by-step mode:** pauses after each of the 6 steps, with a plain-language explanation.
- **FedProx**, alongside FedAvg, using a custom training loop with the proximal term (μ/2)·‖w − wᵗ‖².
- **Centralized baseline:** all data pooled on one machine, as the reference to beat.
- **Client drift chart:** the average distance clients move away from the global model in each round.
- **Client inspector:** click any client to see its digits, local loss and update size per round.
- 7 new self-tests, for 20 in total.

## Update your GitHub Pages site

Upload these files to the same repository as before. GitHub replaces the old versions.

1. On the repository page choose **Add file → Upload files**.
2. Drag in all 11 files: `index.html`, `app.js`, `workflow.js`, `fl-core.js`, `fl-train.js`,
   `data.js`, `tests.html`, `tests.js`, `run-tests.mjs`, `README.md`, `LAB2.md`.
3. Write a short message, e.g. "v0.2: round animation, FedProx", and press **Commit changes**.
4. Wait 1–2 minutes, then open the site. If you still see v0.1, press Ctrl + F5
   (Cmd + Shift + R on a Mac) to bypass the browser cache.
5. Open `tests.html` first. Expect **All 20 tests passed**.

Tip: if you want to keep v0.1 too, upload v0.2 into a folder instead. Type `v2/` in front of
each file name when uploading, and the new version will live at `…/fedsim-studio/v2/`.

## Files

| File | What it does |
| --- | --- |
| `index.html` | The simulator page |
| `app.js` | Runs the rounds; draws the charts, heatmap and client inspector |
| `workflow.js` | **New.** Round animation, step-by-step mode and the explanation text for each step |
| `fl-core.js` | Pure FL logic: seeded randomness, partitioning, client sampling, FedAvg, **drift** |
| `fl-train.js` | TensorFlow.js model and the **custom local training loop (FedAvg / FedProx)** |
| `data.js` | MNIST loader and the synthetic offline dataset |
| `tests.html`, `tests.js`, `run-tests.mjs` | Self-tests: 16 on the core maths + 4 TensorFlow.js tests |
| `LAB2.md` | **New.** Lab 2 worksheet: client drift and FedProx |

## What the self-tests check

- Core maths (16), including:
  - FedAvg against hand-computed values
  - IID and non-IID splits keep every sample exactly once
  - L2 distance (a 3-4-5 triangle)
  - client drift
- TensorFlow.js (4):
  - FedAvg learns a simple task (> 95%)
  - local training lowers the loss
  - **FedProx with μ = 1 keeps a client closer to the global model than FedAvg**
  - **FedProx with μ = 0 gives exactly the FedAvg result**

## Speed notes

- FedProx takes about 1.5× longer per round than FedAvg, because it computes the extra
  proximal term on every training step.
- Animation adds about 2 s per round on *Normal* and about 5 s on *Slow*. Use *Off* for long runs.
- Rounds with 5 local epochs take about 5× longer than with 1.
