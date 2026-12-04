# Running with payu

```{admonition} Under construction
:class: warning
Nothing on this page works yet. It describes where ACCESS-OEm is heading: the trained emulator as an ACCESS-OM2
submodel that [payu](https://github.com/payu-org/payu) runs like any other. Today the emulator runs from its
notebooks (see [running on HPC](running_on_hpc.md)), with the coupler re-implemented in Python.
```

## The intention

ACCESS-OM2 experiments are run with payu: a `config.yaml` names the submodels (the YATM data atmosphere, the MOM5
ocean, the CICE5 sea ice), their executables, inputs and processors, and payu sets up, runs, archives and restarts
the coupled model. The aim is that switching the ocean from MOM5 to the emulator is **a change of model in the
config, and nothing else**: same atmosphere, same sea ice, same coupler, same forcing, same experiment layout, the
run then proceeds with the trained emulator in MOM5's place.

A sketch of what that could look like (illustrative only; the `access-oem` driver does not exist yet):

```yaml
model: access-om2
submodels:
    - name: atmosphere
      model: yatm                       # unchanged
      exe: /path/to/yatm.exe
      input: /path/to/jra55-do
      ncpus: 1

    - name: ocean
      model: access-oem                 # was: mom
      exe: /path/to/access-oem-driver
      input:
          - /path/to/trained/weights.pt         # the trained network
          - /path/to/normalisation              # climatology and scales it was trained with
      ngpus: 1

    - name: ice
      model: cice                       # unchanged
      exe: /path/to/cice.exe
      input: /path/to/cice/inputs
      ncpus: 24
```

## What has to be built

- **A payu model driver** (`payu/models/access_oem.py`) that stages the weights and normalisation files, writes the
  driver's namelist, and handles restarts (the last two states) and archiving, as payu's `mom` driver does for MOM5.
- **An OASIS-coupled ocean executable.** In ACCESS-OM2, MOM5 exchanges fields with CICE through OASIS3-MCT
  (via `libaccessom2`): it sends its SST, SSS and surface currents, and receives the fluxes CICE computes with the
  bulk formulae. The driver would do the same on the ocean side: receive and accumulate CICE's fluxes over an
  emulator step, step the network once, and send the emulator's surface back. With the real CICE in the loop, the
  fluxes would come from the native coupler itself rather than from the Python port, and the sea ice would respond to
  the emulated ocean instead of being prescribed.
- **Matching time steps.** CICE and MOM5 exchange fields every coupling step (hours); the emulator steps a day. The
  driver would hold the emulator's surface fixed between its steps, as the notebooks' coupler holds it over a day, and
  average CICE's fluxes over the day.
- **Restart files** in a form payu can archive and resume from, so a long run is a sequence of ordinary payu
  submissions.
- **Validation against the notebooks**: the same weights, forcing and start state should give the same trajectory
  through payu as through the notebook coupler, up to the differences between CICE's interactive ice and the
  prescribed ice.

## Status

| Piece | State |
|---|---|
| Trained daily emulator (weights, normalisation) | in training |
| Coupler physics validated against ACCESS-OM2 | done (in Python) |
| payu driver | not started |
| OASIS ocean executable | not started |
| End-to-end run through payu | not started |
