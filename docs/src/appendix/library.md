# Library

The API of `src/`, from its docstrings: every module, and its public (no leading underscore) classes and functions
that have one. The build fails if a module of `src/` is missing from this page (`conf.py`; Oceananigans' `checkdocs`).
Every name: {ref}`genindex`.

## Grid

```{eval-rst}
.. automodule:: om2_grid
```

## Native emulator

### Model, coupler and ingest

```{eval-rst}
.. automodule:: Experiment.native
```

### Training from a pool of free runs

```{eval-rst}
.. automodule:: Experiment.native_pool
```

### Training increments

```{eval-rst}
.. automodule:: Experiment.native_train
```

### Free runs

```{eval-rst}
.. automodule:: Experiment.native_freerun
```

## Daily emulator

```{eval-rst}
.. automodule:: Experiment.daily
```

## Coupler

```{eval-rst}
.. automodule:: Experiment.coupler
```

## Constraints and dissipation

```{eval-rst}
.. automodule:: Experiment.constraints
```

## Monthly emulator

### Configuration

```{eval-rst}
.. automodule:: Experiment.config
```

### Data

```{eval-rst}
.. automodule:: Experiment.data
```

### Models

```{eval-rst}
.. automodule:: Experiment.models
```

### Losses

```{eval-rst}
.. automodule:: Experiment.losses
```

### Training

```{eval-rst}
.. automodule:: Experiment.training
```

### Diffusion

```{eval-rst}
.. automodule:: Experiment.diffusion
```

### Evaluation

```{eval-rst}
.. automodule:: Experiment.evaluation
```

### Long runs

```{eval-rst}
.. automodule:: Experiment.longrun
```

### Intercomparison

```{eval-rst}
.. automodule:: Experiment.intercomparison
```

### Figures

```{eval-rst}
.. automodule:: Experiment.plots
```

## Networks

### U-Net and the forward emulator

```{eval-rst}
.. automodule:: Emulator.om2_model_utils
```

### Samudra

```{eval-rst}
.. automodule:: Emulator.samudra_unet
```

### Loss functions

```{eval-rst}
.. automodule:: Emulator.om2_loss_functions
```

## Data utilities (pyearthtools)

The methods of `ACCESS_OHC` that pyearthtools' decorators wrap are left out (pyearthtools is not installed to build
the docs).

```{eval-rst}
.. automodule:: Data.om2_data_utils
   :exclude-members: auxiliary_coordinates, filesystem, get
```

```{eval-rst}
.. automodule:: Data.om2_normalisation_strategies
```
