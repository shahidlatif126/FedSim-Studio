# FedSim Studio — First test

A browser-only federated learning simulator, first test. Simulated clients train a model on
their own slice of the data, and a server combines their weights with **FedAvg**. It compares
**IID** and **non-IID (Dirichlet)** data splits on MNIST. No install and no server are needed:
everything runs in the student's browser, using TensorFlow.js loaded from a CDN.

## Files

| File | What it does |
| --- | --- |
| `index.html` | The simulator page (settings, accuracy chart, client × digit heatmap, run table, log) |
| `app.js` | Runs the federated rounds and draws the results |
| `fl-core.js` | Pure FL logic: seeded random numbers, IID and Dirichlet partitioning, client sampling, FedAvg |
| `fl-train.js` | TensorFlow.js model, local client training, evaluation, backend choice |
| `data.js` | Loads MNIST (from the TensorFlow.js examples' public copy), or makes synthetic data offline |
| `tests.html`, `tests.js` | Self-tests: 13 checks on the core maths + 1 end-to-end TensorFlow.js check |
| `run-tests.mjs` | Optional: run the core tests in a terminal with `node run-tests.mjs` |

## Put it online with GitHub Pages

1. Sign in at github.com and create a new **public** repository, e.g. `fedsim-studio`.
2. On the repository page choose **Add file → Upload files**, drag in all the files in this
   folder (not the folder itself), and press **Commit changes**.
3. Go to **Settings → Pages**. Under *Build and deployment* set **Source: Deploy from a branch**,
   **Branch: main**, folder **/(root)**, and press **Save**.
4. Wait 1–2 minutes and refresh the page. The address appears at the top, for example
   `https://YOUR-USERNAME.github.io/fedsim-studio/`.
5. Open `…/tests.html` first, then the main page. Share the main link with students.

Every later change is the same: upload the changed file and commit. GitHub Pages updates the
site within a minute or two.

## Run it on your own computer (optional)

ES modules don't load from a double-clicked file, so start a tiny local web server in this folder:

```
python -m http.server 8000
```

Then open http://localhost:8000 in your browser.

## First-test checklist

1. **Self-tests:** open `tests.html`. Expect *All 14 tests passed*.
2. **IID baseline:** dataset MNIST, IID, 10 clients, 10 rounds, then Run. Accuracy should climb
   steadily round by round.
3. **Non-IID:** change the split to Non-IID, α = 0.1, and Run again. The heatmap should show each
   client holding only a few digits, and the orange curve should rise more slowly and more
   unevenly than the IID one.
4. **Reproducibility:** run the same settings twice with the same seed. The curves should
   (almost) overlap; tiny differences can come from GPU arithmetic.
5. **Speed:** note *Seconds per round* and *Backend* on your laptop, a lab PC and a phone.
   Round 1 is slower because the GPU code is being prepared (warm-up).
6. **Offline fallback:** if your campus network blocks the MNIST download, choose
   *Synthetic (offline)*. It shows the same IID vs non-IID effect.

Record the results in a small table (device, browser, backend, seconds per round, final
accuracy, IID vs non-IID). Those numbers decide how many clients and which model the
classroom labs can use.

## Classroom demo script (5 minutes)

1. Explain the round: the server sends the model, each client trains on its own data, and the
   server averages the weights.
2. Run IID: "every hospital sees every kind of patient."
3. Run Non-IID α = 0.1 and point at the heatmap: "each hospital sees only a few kinds."
4. Compare the two curves and ask: why does non-IID data slow the global model down?
