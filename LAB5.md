# Lab 5 — Can the server see your data?

**Time:** 60 minutes. **Before this lab:** Labs 1–4.
Use **Lab preset → Lab 5**. It sets up 1000 clients holding **one image each**, 10 clients per
round (fraction 0.01), logistic regression, 5 rounds, with the reconstruction attack switched on.

The attack runs only inside the simulator, against simulated clients.

## Learning goals

By the end of this lab you can:

1. Explain why "we only share model updates, not data" is not, on its own, a privacy guarantee.
2. Explain why some protections stop this attack and others do not.
3. Explain why secure aggregation needs many clients, and why it works best combined with DP.

## How the attack works (read first)

The first layer of the model computes z = W·x + b. When a client trains on an image x, the
change to each row of W is a multiple of x, and the change to b is that same multiple. So the
server divides one by the other and gets x back. No clever optimisation is needed: just one
division per pixel.

## Part A — The attack (10 min)

Run the preset as it is.

- Q1. Compare the two rows in "The server's reconstruction attack". How good is the copy?
- Q2. The client sent only an update, never the image. Explain in one sentence how the server
  still got the image.

## Part B — Does more data per client help? (10 min)

1. Set Training samples = 4000 (4 images per client) and run.
2. Switch Model to MLP and run again.

- Q3. With logistic regression, why are some images blurred mixtures?
- Q4. The MLP has 128 hidden units instead of 10 outputs. Why does the bigger model leak *more*?

## Part C — Which protections work? (20 min)

Reload the Lab 5 preset before each run, then change only what is listed:

| Run | Change |
| --- | --- |
| C1 | Differential privacy = Central DP, σ = 1 |
| C2 | Differential privacy = Local DP, σ = 0 (clipping only) |
| C3 | Local DP, σ = 0.1 |
| C4 | Local DP, σ = 1 |

- Q5. Central DP did not stop the attack at all. Look at "What the server sees" and explain why.
- Q6. Clipping alone (C2) did not help either. Why does shrinking the whole update leave the
  W ÷ b division unchanged?
- Q7. Even σ = 0.1 stopped *this* attack, yet its ε was over 100. Why is "this attack failed"
  not the same as "this data is private"?

## Part D — Secure aggregation (15 min)

1. Reload the preset and tick **Secure aggregation**. Run.
2. Switch Model to MLP and run again.
3. Set Clients per round = 0.1 (100 clients) and run again.
4. Back to 10 clients per round with the MLP. Add Central DP with σ = 1, keeping secure
   aggregation on, and run.

- Q8. In "What the server sees", what does a single masked update look like? What can the
  server still compute?
- Q9. With only 10 clients per round, the server still rebuilt some images from the *sum*.
  Why? (Hint: what if only one client in the round has a 7?)
- Q10. Even when it rebuilds an image from the sum, what does the server still *not* know?
- Q11. What changed with 100 clients per round? What did adding DP change?

## Reflection

- Q12. In Lab 3 the defenses needed to see each update. Secure aggregation hides them. How
  would you design a system that needs both robustness and privacy?

## Teacher notes (reference values)

Measured on the *Synthetic (offline)* dataset with the Lab 5 preset: logistic regression, 1000
clients with 1 image each, 10 clients per round, 5 rounds, seed 42. "Rebuilt" counts private
images recovered at 20 dB or better, summed over the 5 rounds. Under secure aggregation the
attack targets every image in the round (capped at 64 per round).

| Run | Rebuilt | Best match | ε |
| --- | --- | --- | --- |
| No protection | 5 / 5 | exact | — |
| 4 images per client, logistic regression | 10 / 20 | 45.9 dB | — |
| 4 images per client, MLP | 20 / 20 | exact | — |
| Central DP σ = 1 | 5 / 5 | exact | 1.06 |
| Local DP σ = 0 (clipping only) | 5 / 5 | exact | ∞ |
| Local DP σ = 0.1 | 0 / 5 | 6.1 dB | 110 |
| Local DP σ = 1 | 0 / 5 | 5.9 dB | 4.75 |
| Secure aggregation, 10 per round, logistic regression | 15 / 50 | exact | — |
| Secure aggregation, 10 per round, MLP | 17 / 50 | exact | — |
| Secure aggregation, 100 per round, logistic regression | 0 / 320 | 12.0 dB | — |
| Secure aggregation, 100 per round, MLP | 0 / 320 | 12.1 dB | — |
| Secure aggregation + DP σ = 1, 10 per round, MLP | 0 / 50 | 6.1 dB | 1.06 |

Points worth drawing out:

- **Central DP protects against outsiders, not the server.** The trusted server sees the raw
  update; noise is added only to what it releases (Lab 4's "who must be trusted").
- **Secure aggregation with few clients leaks.** When one client is the only one with a
  particular digit, that digit's output unit is dominated by its image. The server learns the
  image but not whose it is. This is a known limitation in the research literature. Fixes are
  more clients per round, or adding DP noise to the sum ("distributed DP": each client adds a
  small share of the noise before masking, as this simulator does).
- **Accuracy is not the point of this lab.** One image per client and 5 rounds train badly on
  purpose: the setting makes the attack easy to see.
- **Simplifications.** The attack is the simple analytic one for dense first layers. Real
  attacks also work on CNNs and on larger batches, using optimisation (e.g. "Deep Leakage from
  Gradients"). Secure aggregation here does not simulate clients that drop out mid-round.

On MNIST the reconstructions look like real handwritten digits, which makes the lesson land
much harder than with synthetic data. Run the lab once on your site before class and update
this table.
