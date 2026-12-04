# Quick start

ACCESS-OEm is a set of Jupyter notebooks backed by a tested Python package (`src/`). Each notebook is a complete
experiment: it loads the data, builds the coupler and the network, trains, and tests the trained emulator.

## 1. Get the code

```bash
git clone git@github.com:PaulSpence/OM2-emulator.git
cd OM2-emulator
git checkout setonix
```

## 2. Pick an emulator

| Notebook | Step | Network | What it is for |
|---|---|---|---|
| `Ocean_Emulator_UNet.ipynb` | month | deterministic UNet | the reference monthly emulator |
| `Ocean_Emulator_UNet_CRPS.ipynb` | month | UNet + noise, CRPS ensemble | monthly ensembles |
| `Ocean_Emulator_Daily.ipynb` | day | deterministic, then CRPS ensemble | the daily emulator: smaller coupling lag |

Every setting is in the notebook's **Settings** cell (section 2): data paths, dates, rollout schedules, epochs,
learning rates, batch sizes, ensemble size, seed.

## 3. Run it

Interactively, open the notebook with the project's kernel and run all cells. A notebook loads weights that already
exist in its run folder and trains only the stages that have none, so re-running it after training goes straight to
the tests.

As a batch job (training takes hours), see [running on HPC](running_on_hpc.md):

```bash
# Setonix: one node, 8 MI250X GCDs, data parallel
sbatch --export=ALL,NOTEBOOK=Ocean_Emulator_Daily,SEED=42 jobs/run_notebook.slurm

# Gadi: one GPU
qsub -v NOTEBOOK=Ocean_Emulator_UNet_CRPS,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.pbs
```

The executed notebook, with every output and figure, is written to `runs/`; trained weights to the notebook's
`RUN_DIR` (one folder per training stage) and figures to its `FIG_DIR`.

## 4. Read the results

Each notebook ends with the same two tests:

- **Skill test, 2005–2018, coupled**: from ACCESS-OM2's state in early 2005 the emulator runs freely to December
  2018 under the real atmosphere and sea ice, with its own coupled fluxes. Scored against ACCESS-OM2, persistence
  and climatology.
- **Stability control, 20 years**: the 1990–91 repeat-year forcing of ACCESS-OM2's RYF runs, repeated. There is no
  truth; the state must stay within the range ACCESS-OM2 visits.

See [validation](validation.md) for what the current emulators achieve.
