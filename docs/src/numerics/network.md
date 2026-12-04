# The network

## One step

$$
\mathbf x_{t+1} = \mathbf x_t + \text{UNet}\big(\mathbf x_{t-1}, \mathbf x_t, \mathbf f_{t+1}, \boldsymbol\epsilon\big)
$$

`ForwardEmulator` wraps the UNet so that it predicts the **change**: persisting the current anomaly costs it nothing
and it only learns the tendency. The monthly network's inputs are two states × 6 variables + 4 coupled forcings =
16 channels, plus 4 channels of fresh $\mathcal N(0,1)$ noise $\boldsymbol\epsilon$ in the ensemble, so every call
samples a different next state.

**Memory of the daily network.** It sees the same two months, compactly: the means of the two 30-day blocks before
the latest two days, then those two days (`daily.network_prior`; 4 states, 28 input channels with the forcing). Its
widths follow the monthly network's 16 physical inputs, so it is the same size. The block means carry no gradient.

## UNet

Two stride-2 encoder levels (to 1/4 resolution), a bottleneck of three 3×3 convolutions (a 7×7 receptive field
with fewer weights), and a decoder with skip connections from both encoder levels; ~1.6 million parameters at width
multiplier 4. Design choices that mattered:

- **Partial convolutions** (Liu et al. 2018): each convolution sees only the ocean cells in its window and is
  rescaled by (window size)/(ocean cells in it), so coasts are not damped.
- **Grid-aware padding**: longitude wraps around (with non-periodic padding the seam acted as a coastline and held
  98% of the fastest-growing perturbation), and the northern edge follows the **tripole fold** (row $j$, column $i$
  neighbours column $n-1-i$ across the fold). Across the fold the grid's directions reverse, so the first layer
  flips the sign of the vector inputs there (u, v, the wind stress: `UNet(vector_inputs=...)`). Without it the
  native free runs' currents ran away next to the fold (u ~1 m/s at 89.8°N, where ACCESS-OM2 has ~0.001) and the
  columns there drifted out of range. Deeper layers' features are mixtures, with no sign to flip: they are copied.
- **4×4 stride-2 layers**, so every coarse grid stays symmetric about the fold.
- **The output layer sees only decoder features**, not the raw input: fed the input too, it learned a sharpening
  stencil that grew grid-scale noise by ~17% a step.
- **Upsampling on the grid** (`upsample_on_grid`): interpolation that wraps in longitude and folds at the north edge.

`torch.compile` fuses the padding, masking and scaling around every convolution (training ~2.5× faster on a V100).
Training runs in 16-bit mixed precision with channels-last memory layout.

## From deterministic to ensemble

`load_trunk` starts the ensemble network from the deterministic one: every weight is copied, and the first layer's
weights for the noise channels start at zero, so the ensemble begins exactly as the deterministic network and
training turns the noise on.

## Persistence start (daily)

The daily network starts with its output layer at zero: its first prediction is "tomorrow's anomaly = today's".
A randomly initialised network's daily states grew to |z| in the thousands within a month, beyond what the bulk
formulae can take.
