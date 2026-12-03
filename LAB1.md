# Lab 1 — IID vs non-IID data

**Time:** 30–40 minutes. No earlier lab needed.
Use **Lab preset → Lab 1**: MLP, 10 clients, all clients every round, 10 rounds, 1 local epoch.

## Learning goals

By the end of this lab you can:

1. Name the six steps of a federated round.
2. Explain what IID and non-IID data mean for federated learning.
3. Explain why non-IID data slows down FedAvg.

## Part A — One round, step by step (10 min)

Set Rounds = 1, Animation = Slow, tick **Step by step**, and Run. Press **Next step ▶** after
reading each explanation.

- Q1. List the six steps in order. In which step does the server learn something about the data?
- Q2. In step 5 the server averages the models weighted by n_k / n. Why weight by data size?

## Part B — IID (10 min)

Load the Lab 1 preset again (10 rounds, step by step off) and Run.

- Q3. Look at "Which digits each client holds". What does IID mean, in your own words?
- Q4. How many rounds until accuracy passes 95%?

## Part C — Non-IID (10 min)

Set Data split = Non-IID (Dirichlet), α = 0.1, and Run. Then try α = 1.

- Q5. Describe the heatmap for α = 0.1. What is a real-world example of this (hospitals, phones,
  shops)?
- Q6. Compare the three accuracy curves. Which is slowest? Which is least smooth?
- Q7. Why does averaging the models of clients that each saw only a few digits work worse?
  (Lab 2 measures this as "client drift".)

## Teacher notes (reference values)

Measured on the *Synthetic (offline)* dataset with the Lab 1 preset (seed 42).

| Data split | Round 2 | Round 4 | Round 5 | Round 10 |
| --- | --- | --- | --- | --- |
| IID | 84.6% | 99.4% | 100% | 100% |
| Non-IID α = 1 | 46.7% | 92.1% | 79.9% | 100% |
| Non-IID α = 0.1 | 43.7% | 66.1% | 88.6% | 99.8% |

Expected lessons:

- **IID converges in about 4 rounds; α = 0.1 needs about 9.** The more skewed the data, the
  slower and bumpier the curve.
- Even α = 1 shows a dip (92% → 80% at round 5): mild skew already makes training less stable.
- The synthetic data is easy, so every run gets there in the end. On MNIST, with harder data,
  the non-IID gap is larger and lasts longer.

MNIST numbers will differ. Run the lab once yourself before class and update this table.
