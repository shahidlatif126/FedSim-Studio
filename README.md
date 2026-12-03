<p align="center">
  <img src="fedsim-studio-logo.png" alt="FedSim Studio – Federated Learning Simulator" width="640">
</p>

<p align="center">
  <b>Launch the simulator:</b> <a href="[https://YOUR-USERNAME.github.io/YOUR-REPOSITORY/](https://shahidlatif126.github.io/FedSim-Studio/)">https://YOUR-USERNAME.github.io/YOUR-REPOSITORY/</a>
</p>

<p align="center">Developed by: <b>Shahid Latif</b></p>

---

**FedSim Studio** is an interactive, browser-based simulator for teaching and learning
**federated learning (FL)**. Students build a federation of clients, train a shared model
without pooling any data, and then watch what can go wrong. Malicious clients poison the
model, and a curious server tries to rebuild private data. Students then defend the system
with robust aggregation, differential privacy and secure aggregation.

Everything runs in the web browser, on simulated clients. There is nothing to install, no
account to create, and no data leaves the student's computer.

## Key features

- **See every step of FL:** an animated view of each round (select clients, broadcast, local
  training, upload, aggregation, evaluation), with a step-by-step teaching mode and a
  plain-language explanation of each step.
- **Real training in the browser:** logistic regression, MLP and CNN models trained with
  TensorFlow.js, on MNIST or an offline synthetic dataset.
- **IID and non-IID data:** Dirichlet label skew with a heatmap of which client holds which
  digits, and a heterogeneity score.
- **Aggregation algorithms:**
  - FedAvg
  - FedProx
  - a centralized-training baseline for comparison
- **Attack Lab:** label flipping, backdoor triggers, sign flipping and random-noise attacks,
  with attackers marked in the round view.
- **Robust defenses:**
  - coordinate-wise median
  - trimmed mean
  - Krum and Multi-Krum
  - norm clipping
  - a table of which clients each defense rejected
- **Differential privacy:**
  - central DP (DP-FedAvg) and local DP
  - a privacy accountant checked against Google's dp-accounting library
  - a privacy budget meter
  - a one-click privacy–utility sweep
- **Privacy attack and secure aggregation:** a gradient inversion attack that rebuilds clients'
  images from their updates, real pairwise-masking secure aggregation, and distributed DP.
- **Dashboards:**
  - accuracy, attack success rate, client drift and privacy budget per round
  - a 2D map of client updates
  - a client inspector
  - "what the server sees" views
- **Built for the classroom:**
  - one-click lab presets
  - share links that carry a lab's exact settings
  - save and load settings
  - results downloadable as CSV
  - worksheets with teacher reference values for every lab
- **Trustworthy:** 51 built-in self-tests (the `tests.html` page) check the maths against
  hand-computed values and reference implementations.

## The labs

Each lab has a one-click **Lab preset** on the page and a worksheet with questions and
teacher reference values.

| Lab | Question | What students do | Worksheet |
| --- | --- | --- | --- |
| **1. IID vs non-IID** | What happens when clients hold different kinds of data? | Step through a round, then compare IID and non-IID splits and watch convergence slow down. | [LAB1.md](LAB1.md) |
| **2. Client drift and FedProx** | Why do clients pull the model apart, and can we stop it? | Measure client drift on skewed data and compare FedAvg, FedProx (small and large μ) and centralized training. | [LAB2.md](LAB2.md) |
| **3. Poison it, then defend it** | Can a few malicious clients break the model? | Run four attacks, including a hidden backdoor, then test five defenses and count attackers caught and honest clients wrongly flagged. | [LAB3.md](LAB3.md) |
| **4. The price of privacy** | What does differential privacy cost in accuracy? | Watch the privacy budget ε fill up, draw the privacy–utility curve, and compare central and local DP. | [LAB4.md](LAB4.md) |
| **5. Can the server see your data?** | Is sharing only model updates really private? | Let the server rebuild clients' images from their updates, then find out which protections stop it. | [LAB5.md](LAB5.md) |

## Getting started

1. Open the simulator link above in an up-to-date browser (tested in Chrome; a recent laptop is enough).
2. Pick a **Lab preset** and press **Run**.
3. If the MNIST download is blocked on your network, choose the **Synthetic (offline)** dataset.
   It shows the same effects.
4. To hand out a lab, set it up and press **Copy share link**. Students who open the link get
   exactly the same settings.

## Host your own copy

FedSim Studio is a static website, so it needs no server code.

- **GitHub Pages:** upload all files to the top level of a public repository, then go to
  **Settings → Pages → Deploy from a branch → main / (root)**.
- **On your own computer:** run `python -m http.server 8000` in the project folder and open
  http://localhost:8000.

Open `tests.html` after every update: it should report that all tests passed.

## Project files

| File | Purpose |
| --- | --- |
| `index.html` | The simulator page |
| `app.js` | Runs the rounds; draws the dashboards; presets, share links and CSV export |
| `workflow.js` | Round animation, step-by-step mode and explanations |
| `fl-core.js` | Seeded randomness, data partitioning, client sampling, FedAvg, client drift, PCA map |
| `fl-train.js` | TensorFlow.js models, local training (FedAvg / FedProx), evaluation |
| `data.js` | MNIST loader and the synthetic offline dataset |
| `attacks.js` | Simulated attacks: label flipping, backdoor, sign flipping, random noise |
| `defenses.js` | Median, trimmed mean, Krum, Multi-Krum, norm clipping, detection counts |
| `privacy.js` | Central and local DP, the ε accountant, secure aggregation |
| `inversion.js` | Gradient inversion attack and image matching (PSNR) |
| `config.js` | Encoding settings for share links and saved files |
| `tests.html`, `tests.js`, `run-tests.mjs` | Self-tests in the browser, or in Node.js with `node run-tests.mjs` |
| `LAB1.md` … `LAB5.md` | Lab worksheets with teacher reference values |
| `fedsim-studio-logo.png`, `favicon.png`, `apple-touch-icon.png` | Logo and browser icons |

## Responsible use and limitations

- The attacks are simplified textbook versions. They run only inside this page, against
  simulated clients, to teach how federated systems can be attacked and defended.
- The simulator is built for teaching, not for production. Clients are simulated one after
  another in the browser (up to 1000 clients). The models are small, so that a lab runs in
  seconds to minutes on a laptop.
- Teacher reference values in the worksheets were measured on the synthetic dataset. MNIST
  results will differ, so run each lab once before class.

## How to cite

If you use FedSim Studio in teaching or research, please cite:

```
@misc{latif2026fedsimstudio,
  author = {Shahid Latif},
  title  = {FedSim Studio: An Interactive Federated Learning Simulator},
  year   = {2026},
  url    = {https://shahidlatif126.github.io/FedSim-Studio/}
}
```
