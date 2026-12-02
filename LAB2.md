# Lab 2 — Client drift and FedProx

**Time:** 40–50 minutes. **Before this lab:** Lab 1 (IID vs non-IID).

## Learning goals

By the end of this lab you can:

1. Name the six steps of a federated round.
2. Explain what *client drift* is and why non-IID data causes it.
3. Explain how FedProx's μ trades drift against learning speed.

## Part A — Watch one round (10 min)

Settings: MNIST, FedAvg, IID, 10 clients, Rounds = 1, Animation = **Slow**, **Step by step** ticked.

Press **Run** and press **Next step ▶** after reading each explanation.

- Q1. In which step does data leave a client? (Trick question: explain your answer.)
- Q2. Write the FedAvg formula from step 5 and explain what n_k / n means.
- Q3. Click a client. How many samples does it have, and which digits?

## Part B — Drift on non-IID data (15 min)

Settings: Non-IID α = 0.1, Local epochs = **5**, Rounds = 8, Animation = Off, Step by step off.

1. Run **FedAvg**.
2. Run **FedProx μ = 0.1**.
3. Run **FedProx μ = 1**.
4. Run **Centralized**.

- Q4. Compare the drift chart. Which run drifts most? Why does training on only a few digits
  pull a client's model away from the others?
- Q5. Compare the accuracy curves. Which federated run is smoothest? Which learns slowest?
- Q6. μ = 1 has the lowest drift but learns badly. Explain this trade-off in one sentence.
- Q7. How far is the best federated run from the centralized baseline? What does centralized
  training give up that FL protects?

## Part C — Explore (10 min)

Pick one variable and predict, then test:

- Local epochs 1 vs 5: does drift grow with more local training?
- α = 0.1 vs α = 10: does FedProx still help when data is nearly IID?
- Clients per round = 0.3: what happens to the curve's smoothness?

Use the same **seed** when you compare, so the only difference is the variable you changed.

## Teacher notes (reference values)

On the *Synthetic (offline)* dataset with the Part B settings (seed 42), we measured:

| Run | Accuracy at round 4 | Accuracy at round 8 | Drift in round 1 |
| --- | --- | --- | --- |
| FedAvg | 92.5% | 100% | 2.86 |
| FedProx μ = 0.1 | 97.9% | 99.2% | 2.09 |
| FedProx μ = 1 | 31.5% | 61.4% | 0.73 |
| Centralized (E = 1) | 100% | 100% | — |

Expected lessons:

- FedAvg dips at round 3, while FedProx μ = 0.1 climbs steadily.
- μ = 1 cuts drift by about 4× but holds clients so tightly that they barely learn.
- With only 1 local epoch, drift is smaller and FedProx shows little or no benefit. That is
  part of the lesson: FedProx matters when clients train a lot locally on skewed data.

MNIST numbers will differ. Run the lab once yourself before class and replace this table
with your own values.
