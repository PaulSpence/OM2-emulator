# Training

## Rollouts

A training sample is a start time. For each one:

1. start from ACCESS-OM2's true states of the two steps before it;
2. run `n_free` steps on the model's own predictions **without gradients** (pushforward: cheap, and it puts the
   model in the states it actually drifts into);
3. run `n_scored` more steps **with gradients**, scoring each against ACCESS-OM2.

Every step's forcing comes from the [coupler](../physics/coupler.md) on the rollout's own latest surface, and
gradients flow through it. A **rollout schedule** `{first epoch: (free steps, scored steps)}` lengthens the rollouts
as training proceeds.

| | Stage 1 (deterministic) | Stage 2 (CRPS ensemble) |
|---|---|---|
| Monthly | scored 1 → 4 → 12 months | 12 scored, then after 24 and 48 free months; 4 members, input noise 0.1 |
| Daily | scored 1 → 5 → 15 days (surface only), then a month, then a month after 365 free days | a month after 0, 365, 1,460 free days; 4 members, input noise 0.1 |

The daily horizons match the monthly ones in days through the **free** steps, which cost ~0.02 s a day without
gradients, rather than through long scored windows (~0.5 s a day with them). Each training month is drawn 10 times
per stage-1 epoch (from a different random day in the short rollouts), so the network gets ~300 updates on 1-day
rollouts before the first 5-day ones.

Adam with a cosine learning-rate decay; 16-bit mixed precision. Validation always scores the same rollout length
from the true state (36 months monthly, one month daily) so its loss is comparable between epochs.

## Losses

All in z-scores, area-weighted over the ocean (on the 1° grid cell areas vary 17×; unweighted, the regions
poleward of 60° got ~27% of the loss for ~10% of the area).

**MSE** (stage 1): its best prediction is the expected next state.

**Fair CRPS** (stage 2), per cell, for members $x_1\dots x_M$ and truth $y$:

$$
\text{CRPS} = \frac1M\sum_i |x_i - y| \;-\; \frac{1}{2M(M-1)}\sum_{i\ne j}|x_i - x_j|
$$

The first term pulls members towards the truth, the second keeps them apart; it is minimised by members drawn from
the true distribution of outcomes, not by their mean.

**Spectral** (weight 2): along every grid row, Fourier transform in longitude and sum the power into log-spaced
bands of physical zonal wavenumber (each row's true length from the grid). The loss is the mean squared difference
of log10 band energy. It ignores phase, so it penalises blurring at large scales and noise growth at small scales
without penalising an eddy in the wrong place. Every row is used, the tripole rows included (that is where the
early controls blew up).

**Daily columns**: every whole calendar month inside the scored days, the monthly mean of the predicted columns
against ACCESS-OM2's monthly mean, both as z-scores of that month, with the same losses (weight `COLUMN_WEIGHT`).

## Memory

Each scored daily step is recomputed in the backward pass (`torch.utils.checkpoint`) instead of kept, so a month of
daily steps holds one step's activations at a time; the random numbers are replayed exactly. In the monthly
notebooks the bulk formulae are recomputed per chunk of records: keeping them would hold every rollout month's
weather on the GPU.

## Data parallel

On Setonix the 8 GCDs of a node each roll out an equal share of every batch and average their gradients
(Lightning DDP). Batches are counted over all GPUs, so a one-GPU run trains the same way with the whole batch on
one device.
