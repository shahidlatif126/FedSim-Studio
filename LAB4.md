# Lab 4 — The price of privacy

**Time:** 60 minutes. **Before this lab:** Labs 1–3.
Use **Lab preset → Lab 4** to load the starting settings: logistic regression, 1000 clients,
10% of clients per round, 30 rounds, Central DP with S = 0.5, σ = 1 and δ = 0.00001.

## Learning goals

By the end of this lab you can:

1. Explain what the privacy budget ε measures and why it grows every round.
2. Describe the trade-off between privacy (ε) and accuracy, and draw it.
3. Compare **central** and **local** differential privacy: who must be trusted, and what it costs.

## Part A — What can the server see? (10 min)

Set Privacy = None, Model = MLP, Clients = 10, Rounds = 3, Clients per round = 1. Run.

- Q1. Look at "What the server sees". On MNIST, does the client's update reveal anything about
  its data? What shape do you see?
- Q2. Why is "we only share model updates, not data" not a complete privacy guarantee?

## Part B — Central DP and the privacy budget (15 min)

Load the Lab 4 preset. Set the budget ε to 3 and leave "Stop when budget is used up" ticked. Run.

- Q3. After how many rounds did training stop? What was the accuracy?
- Q4. Explain in your own words why ε keeps growing as training continues.
- Q5. Set the budget to 8 and run again. What changed?

## Part C — Draw the trade-off (15 min)

Set Rounds = 20. First run once with Privacy = None, to draw the dashed baseline. Then set
Privacy = Central DP and press **Sweep noise levels**. It takes a few minutes, so discuss Q6
while it runs.

- Q6. Predict: as σ grows, what happens to ε, and what happens to accuracy?
- Q7. Read the chart. Find the "knee": the smallest ε before accuracy drops a lot.
- Q8. A hospital wants ε ≤ 2. What accuracy can it expect with these settings?

## Part D — Central vs local DP (15 min)

Load the Lab 4 preset, set the budget to 0 (no budget), and run with **Central DP** σ = 1.
Then change Privacy to **Local DP** with the same σ, and run again.

- Q9. Compare the "What the server sees" panels. Under which setting does the server see the
  raw update?
- Q10. Compare final accuracy *and* final ε. Local DP did worse on both. Why does each client
  adding its own noise hurt accuracy so much? (Hint: the noise does not average out.)
- Q11. Central DP gets a smaller ε from the same σ, because nobody outside knows which
  clients took part in a round ("hiding in the crowd"). Why doesn't this help against the
  server under local DP?
- Q12. When would you still choose local DP?

## Part E — Why DP needs many clients (5 min)

Set Clients = 10, Clients per round = 1, Central DP σ = 1. Run.

- Q13. What happened to accuracy compared with 1000 clients? Explain using the fact that the
  noise is added once to an average over all clients in the round.

## Teacher notes (reference values)

Measured on the *Synthetic (offline)* dataset: logistic regression, 1000 clients, 10% per round,
learning rate 0.1, 1 local epoch, S = 0.5, δ = 10⁻⁵, seed 42.

**30 rounds**

| Privacy | σ | ε spent | Final accuracy |
| --- | --- | --- | --- |
| None | — | — | 76.8% |
| Central DP | 0.5 | 23.0 | 79.2% |
| Central DP | 1 | 4.85 | 78.4% |
| Local DP | 1 | 18.3 (worst-case client) | 23.8% |

With a budget of ε = 3 and σ = 1, training stopped after **5 rounds** at ε = 2.90 (15.8% accuracy).

**20 rounds: the noise sweep (Central DP)**

| σ | ε spent | Final accuracy |
| --- | --- | --- |
| none | — | 58.1% |
| 0.3 | 140.3 | 58.0% |
| 0.5 | 18.7 | 57.5% |
| 0.8 | 6.70 | 56.8% |
| 1.2 | 3.01 | 55.3% |
| 2 | 1.23 | 49.2% |
| 4 | 0.48 | 31.3% |

Points worth drawing out:

- With 1000 clients, **central DP is almost free** down to ε ≈ 3. Below that, accuracy falls fast.
  Clipping alone can even help slightly, which is why σ = 1 beat no privacy at 30 rounds.
- **Local DP is worse on both axes.** With the same σ the average gets about √100 = 10× more
  noise (there is a self-test for this), and ε is higher because the server knows exactly who
  took part.
- Reading ε: below 1 is very strong; values up to about 10 are common in practice. What
  counts as "good enough" depends on the setting, and that makes a good discussion question.
- **About the accountant.** It uses Rényi DP, and the self-tests check it against Google's
  dp-accounting library. ε is per client (user-level): it covers everything a client
  contributes, not just one image. For central DP it assumes each client is picked
  independently with probability q, the standard textbook assumption. The simulator picks
  exactly q × N clients per round, which is close but not identical.
- **Real systems** use DP with millions of devices, which is why their noise costs so little.

MNIST numbers will differ. Run the lab once yourself before class and update these tables.
