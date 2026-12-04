# Why ocean emulation?

A global ocean model is expensive because the ocean is slow and the questions asked of it are long. ACCESS-OM2 at
1° takes many hours of a supercomputer to simulate a decade; at 0.1° a single 60-year cycle of JRA55-do forcing takes
months. Most of that cost buys detail that a given question does not need, and much of it is spent re-running the
same model many times. An emulator, a learned surrogate trained on the model's own output, can answer a large
class of questions for a tiny fraction of the cost.

## Reasons to reach for an ocean emulator

**Large ensembles.** Ocean variability has a part set by the atmosphere (forced) and a part the ocean makes itself
(intrinsic: eddies, instabilities, chaotic interactions). Separating them needs many runs under the same forcing.
At 1°, ACCESS-OM2 can afford a handful; an emulator can run hundreds. The intrinsic share is large where it matters:
in ACCESS-OM3 repeat cycles about a quarter of the heat-content variance at 35–20°S is intrinsic.

**Long runs and spin-up.** The deep ocean adjusts over centuries. An emulator that does not drift can run
multi-century controls, test the slow response to a forcing change, or provide a cheap first guess of an equilibrated
state.

**Many forcing scenarios.** Sensitivity to the atmosphere (a warmer climate, altered winds, a freshwater pulse,
a different reanalysis) needs one run per scenario. With the atmosphere and the coupler left intact, an emulator runs
each scenario through the same physics of air–sea exchange as the model.

**Attribution and diagnosis.** Cheap runs make it practical to switch processes on and off, perturb one region's
forcing at a time, or compute sensitivities: the emulator is differentiable, so the response of, say, regional heat
content to the surface fluxes everywhere comes from a single backward pass.

**Uncertainty quantification.** Probabilistic emulators (here the CRPS ensemble) give a distribution of ocean
states for a given forcing, not a single trajectory, which is the natural input to risk and detection studies.

**Accessibility.** A trained emulator runs on one GPU in minutes. Experiments that needed a supercomputer allocation
and a modelling team become possible on a workstation, and the results are reproducible from the weights and the
forcing alone.

## When not to use one

An emulator reproduces the model it was trained on, biases included, within the range of states it was trained on.
It is not a substitute for the dynamical model when the question is about processes the emulator does not represent
(the 3-D interior, here), about regimes far from its training data, or about the model's own physics. Its results
are only as good as its validation against the model (see [validation](validation.md)).

## The philosophy here: replace components, keep the rest

ACCESS-OEm does not emulate "the climate" or "the ocean–sea ice system" as one black box. It replaces **one
component of ACCESS-OM2, the ocean model (MOM5)**, and keeps everything around it as it is:

- the **atmosphere** is the same prescribed JRA55-do forcing, record for record;
- the **coupler** is ACCESS-OM2's own: the same bulk formulae, salinity restoring and ice–ocean stress, computed from
  the emulator's surface, so the emulated ocean feels the fluxes its own surface produces, as MOM does;
- the **sea ice** is ACCESS-OM2's (prescribed for now).

Replacing a component in place, rather than the whole system, is what makes the emulator useful beyond reproducing
one run:

- **Interchangeable with the model it replaces.** Because the interfaces are unchanged, the emulator and MOM5 can be
  run under the same forcing and compared directly, step for step, and either can stand in for the other in an
  experiment.
- **Physics stays physics.** Air–sea exchange is not learned: the feedback that stops a warm SST anomaly from growing
  comes from ACCESS-OM2's formulae, so it holds in climates the network never saw. Global heat and freshwater are
  conserved exactly. The network is left only the part a dynamical model computes expensively: the ocean's own
  transport.
- **New forcing without retraining.** A different atmosphere enters through the coupler, as it would for MOM5.
- **A path to more components.** The same approach extends to the other pieces of ACCESS-OM2 (an emulated sea ice
  coupled to an emulated ocean through the same coupler) and to ACCESS-OM3 (MOM6 and its coupler), each replaced in
  place and validated against the component it replaces.

The aim is a set of drop-in components that make ACCESS-OM experiments cheap enough to run as ensembles, for
centuries and across many scenarios, while staying the same model in every way the swap does not touch.
