# Lab 3 — Poison it, then defend it

**Time:** 60 minutes. **Before this lab:** Labs 1 and 2.
All attacks run only inside the simulator, against simulated clients.

## Learning goals

By the end of this lab you can:

1. Tell **untargeted** attacks (break the model) from **targeted** ones (make one specific mistake).
2. Explain why a backdoor is hard to spot from accuracy alone.
3. Choose a robust aggregation rule for an attack and explain its cost.

Common settings for every part: Synthetic or MNIST, MLP, 10 clients, **IID**, Rounds = 10,
Local epochs = 1, seed 42, Animation = Off. Change only what each part says.

## Part A — Meet the attackers (10 min)

Attack = **Backdoor**, Defense = None, Rounds = 1, Animation = Slow, **Step by step** ticked.

- Q1. Which clients are attackers? How does the round view show them, apart from colour?
- Q2. Read step 3. What exactly do the attackers change in their data?
- Q3. Click an attacker in the client inspector. Does its data look different from an honest client's?

## Part B — Break the model (untargeted attack) (10 min)

Attack = **Sign flipping** (strength 4, 20% attackers).

1. Run with Defense = None.
2. Run again with Coordinate-wise median, then Trimmed mean, then Multi-Krum (f = 2), then Norm clipping.

- Q4. What happens to accuracy with no defense? Why can 2 attackers out of 10 cause this?
- Q5. Which defenses fully recover? Which only limits the damage? Explain why
  clipping an update's *length* does not fix its *direction*.

## Part C — The hidden backdoor (targeted attack) (15 min)

Attack = **Backdoor**, target digit 1, poisoned share 0.5.

1. Run with Update boost × 1, Defense = None.
2. Run with Update boost × 5, Defense = None.
3. With boost × 5, run Norm clipping, Multi-Krum (f = 2), and Coordinate-wise median.

- Q6. Why does the attack fail at boost × 1? What does boosting achieve?
- Q7. With boost × 5 and no defense, look at both charts. Would a server that only watches
  accuracy notice the attack? What does the attack success chart reveal?
- Q8. Look at the **update map**. Where are the attackers? Why does that make them easy to catch?

## Part D — What do defenses cost? (10 min)

Attack = **Random noise** (strength 1). Run Krum (f = 2), then Multi-Krum (f = 2).

- Q9. Both stop the attack. Compare *Honest clients wrongly flagged* in the Defense decisions
  table. Why does Krum reject so many honest clients?
- Q10. When would throwing away honest updates be a real problem? (Hint: non-IID data and
  rare but genuine clients.)

## Part E — Strength in numbers (10 min)

Attack = **Label flipping** (7 → 1).

1. Attackers 0.2, Defense = None.
2. Attackers 0.4, Defense = None.
3. Attackers 0.4, Defense = Median, then Multi-Krum with f = 4.

- Q11. Why does label flipping fail with 2 attackers but work with 4?
- Q12. Multi-Krum needs a guess f of how many attackers there are. What happens if the guess is
  too low? Try f = 1 and explain.

## Reflection

- Q13. Every defense here needs the server to **see individual updates**. In Lab 5 you will hide
  updates for privacy (secure aggregation). Predict the conflict.

## Teacher notes (reference values)

Measured on the *Synthetic (offline)* dataset with the common settings (IID, 10 clients,
10 rounds, seed 42). "Caught" counts attacker updates rejected or clipped over all rounds.

| Attack | Defense | Final accuracy | Attack success | Caught | Honest wrongly flagged |
| --- | --- | --- | --- | --- | --- |
| None | None | 100% | — | — | — |
| Sign flip ×4 (20%) | None | 9.5% | — | — | — |
| Sign flip ×4 | Median | 100% | — | — | — |
| Sign flip ×4 | Trimmed mean (0.2) | 100% | — | — | — |
| Sign flip ×4 | Multi-Krum (f = 2) | 100% | — | 20 / 20 | 0 |
| Sign flip ×4 | Norm clipping (auto) | 98.0% (uneven) | — | 20 / 20 | 0 |
| Backdoor ×1 (20%) | None | 100% | 2.1% | — | — |
| Backdoor ×5 | None | 89.6% | 100% | — | — |
| Backdoor ×5 | Norm clipping (auto) | 100% | 2.9% | 20 / 20 | 0 |
| Backdoor ×5 | Krum (f = 2) | 100% | 0% | 20 / 20 | 70 |
| Backdoor ×5 | Median | 100% | 0% | — | — |
| Random noise SD 1 (20%) | None | 48.4% | — | — | — |
| Random noise SD 0.5 | None | 80.2% | — | — | — |
| Random noise SD 0.5 | Krum (f = 2) | 100% | — | 20 / 20 | 70 |
| Random noise SD 0.5 | Multi-Krum (f = 2) | 100% | — | 20 / 20 | 0 |
| Label flip 7→1 (20%) | None | 100% | 0% | — | — |
| Label flip 7→1 (40%) | None | 94.2% | 59.3% | — | — |
| Label flip 7→1 (40%) | Median | 100% | 0% | — | — |
| Label flip 7→1 (40%) | Multi-Krum (f = 4) | 100% | 0% | 33 / 40 | 7 |

Points worth drawing out:

- **Accuracy curves swing wildly under the boosted backdoor** (from 77% down to 10% in round 4,
  then back up).
  Boosting makes the backdoor work, but it also makes it less stealthy.
- **Krum's 70 false alarms** come from keeping only one update per round, so 7 honest clients are
  discarded every round. Multi-Krum keeps the n − f best and has none.
- **Clipping limits sign flipping but does not fix it:** accuracy swings between 50% and 80%
  before reaching 98% in round 10, because shrinking an update does not fix its direction.
- **Non-IID makes things worse:** with Dirichlet α = 0.5, the boosted backdoor with no defense
  dragged accuracy down to 48.5% (attack success 100%), while Multi-Krum still reached 99.8%
  with 0% attack success.
- **These defenses are not guarantees.** Stealthier attacks (small, well-disguised updates) and
  very non-IID data defeat them, which is an active research area.

MNIST numbers will differ. Run the lab once yourself before class and update this table.
