# OM2-emulator (ACCESS-OEm)

[![docs](https://img.shields.io/badge/docs-quick%20start-blue)](https://cosima.github.io/OM2-emulator/quick_start.html)
[![docs build](https://github.com/COSIMA/OM2-emulator/actions/workflows/docs.yml/badge.svg)](https://github.com/COSIMA/OM2-emulator/actions/workflows/docs.yml)
[![tests](https://github.com/COSIMA/OM2-emulator/actions/workflows/tests.yml/badge.svg)](https://github.com/COSIMA/OM2-emulator/actions/workflows/tests.yml)

**ACCESS-OEm** (ACCESS Ocean Emulator) is a machine-learned replacement for the ocean model of
[ACCESS-OM2](https://github.com/COSIMA/access-om2), the 1° global ocean–sea ice model forced by JRA55-do.
The prescribed atmosphere, sea ice and air–sea flux formulae stay as they are; only the ocean is a neural network.

The goal is an ocean that runs for decades without drifting and with plausible variability, at a tiny fraction of
the cost of the dynamical model, so that large ensembles can separate forced from intrinsic variability.

📖 **Documentation: <https://cosima.github.io/OM2-emulator/>** (start with the
[quick start](https://cosima.github.io/OM2-emulator/quick_start.html)).

> **Note:** the newest notebooks (`Ocean_Emulator_Daily`, `Ocean_Emulator_UNet_CRPS`) and the batch job scripts
> (`jobs/`) described in the docs are currently on the [`setonix`](https://github.com/COSIMA/OM2-emulator/tree/setonix)
> branch.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | Experiments: each notebook loads data, builds the coupler and network, trains, and tests |
| `src/` | The Python package behind the notebooks (`Data`, `Emulator`, `Experiment`) |
| `test/` | `pytest` suite (CPU only), run in CI on every push |
| `docs/` | Sphinx source for the documentation site |
| `figures/` | Example output figures |

## Running the tests

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas scipy xarray netCDF4 matplotlib lightning pytest
pytest test
```

## Building the docs locally

```bash
pip install -r docs/requirements.txt
make -C docs html   # output in docs/build/html/
```

## Contributing

See the [contributing guide](https://cosima.github.io/OM2-emulator/contributing.html).
