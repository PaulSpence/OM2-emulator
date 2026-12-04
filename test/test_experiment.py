"""
Tests for the config-driven experiment package (src/Experiment).

Everything runs on a small synthetic NetCDF file shaped like the emulator
dataset, so the suite needs no /g/data access and no GPU.
"""

import dataclasses
import importlib.util
import json
import sys
import types

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd
import pytest
import torch
import xarray as xr

from conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "src"))

from Experiment import (  # noqa: E402
    ClosureConfig,
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    NormalisationConfig,
    TimeConfig,
    TrainConfig,
    WindowConfig,
    build_data,
    build_losses,
    build_model,
    build_module,
    build_trainer,
    check_known_closure,
    compute_normalisation,
    forcing_scale,
    plot_global_rmse_all_variables,
    plot_rmse_by_epoch,
    plot_skill_evaluation,
    run_control,
    run_skill_test,
)
from Experiment.training import PerVariableError, RolloutSchedule, gather_members, member_group  # noqa: E402

PROGNOSTIC = ["ocean_heat_content_2d"]
FORCING = ["total_surface_heat_flx", "tau_x", "tau_y"]
H, W = 16, 20


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def synthetic_file(tmp_path_factory):
    """72 months (2000-01 .. 2005-12) on a 16 x 20 grid with land, like the real file."""
    rng = np.random.default_rng(0)
    n_time = 72
    times = pd.date_range("2000-01-01", periods=n_time, freq="MS") + pd.Timedelta(days=14)
    land = rng.random((H, W)) < 0.25
    month = times.month.values - 1
    seasonal = lambda amp: amp * np.sin(2 * np.pi * month / 12)[:, None, None]

    def field(mean, amp, noise):
        x = mean + seasonal(amp) + rng.normal(0, noise, (n_time, H, W))
        x[:, land] = np.nan
        return x.astype(np.float32)

    dims = ("time", "yt_ocean", "xt_ocean")
    ds = xr.Dataset(
        {
            "ocean_heat_content_2d": (dims, field(5e10, 2e9, 5e8), {"units": "J/m2", "description": "cp * ((temp - 273.15) * rho_dzt)"}),
            "total_surface_heat_flx": (dims, field(0.0, 80.0, 20.0), {"units": "W/m2"}),
            "ocean_freshwater_content_2d": (dims, field(-3e3, 50.0, 10.0), {"units": "kg m-2"}),
            "ocean_freshwater_flux": (dims, field(0.0, 2e-5, 5e-6), {"units": "kg m-2 s-1"}),
            "tau_x": (dims, field(0.0, 0.05, 0.02)),
            "tau_y": (dims, field(0.0, 0.03, 0.02)),
            "area_t": (dims, np.repeat(rng.uniform(1e9, 1e10, (1, H, W)), n_time, 0).astype(np.float32)),
            # Cell-centre coordinates at every cell, land included (a latitude-longitude grid).
            "geolat_t": (("yt_ocean", "xt_ocean"), np.repeat(np.linspace(-70, 80, H)[:, None], W, 1).astype(np.float32)),
            "geolon_t": (("yt_ocean", "xt_ocean"), np.repeat((-280 + 360 / W * np.arange(W))[None, :], H, 0).astype(np.float32)),
        },
        coords={"time": times, "yt_ocean": np.linspace(-70, 80, H), "xt_ocean": np.linspace(-280, 79, W)},
    )
    path = tmp_path_factory.mktemp("data") / "synthetic_emulator.nc"
    ds.to_netcdf(path)
    return path


def make_cfg(path, tmp_path, **overrides):
    """A small, fast config on the synthetic file (overrides replace whole sections)."""
    sections = dict(
        data=DataConfig(
            path=str(path),
            prognostic=list(PROGNOSTIC),
            forcing=list(FORCING),
            normalisation=NormalisationConfig(fit_period=("2000-01", "2003-12")),
            cache_dir=str(tmp_path / "cache"),
        ),
        time=TimeConfig(
            time_axis=("2000-01", "2005-12"),
            train=("2000-02", "2003-06"),
            valid=("2003-07", "2003-12"),
            test=("2004-01", "2005-10"),
            control=("2002-01", "2002-12"),
            control_repeats=2,
        ),
        window=WindowConfig(n_prior=2, posterior_steps=4, rollout_steps=4),
        loss=LossConfig(terms={"local_mse": 1.0, "spectral": 0.0, "heat_closure": 0.1}),
        train=TrainConfig(batch_size=8, max_epochs=1, gpu_check=False),
        eval=EvalConfig(snapshot_periods=["2004-06"]),
    )
    sections.update(overrides)
    return ExperimentConfig(**sections)


@pytest.fixture(scope="module")
def data_and_cfg(synthetic_file, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    cfg = make_cfg(synthetic_file, tmp)
    return build_data(cfg, verbose=False), cfg


# =============================================================================
# Normalisation matches the original PET-based build_normalisation
# =============================================================================

def _load_original_build_normalisation():
    """src/Data/om2_normalisation_strategies.py with PyEarthTools replaced by a stub."""
    stub = types.ModuleType("pyearthtools.pipeline")
    stub.operations = types.SimpleNamespace(
        xarray=types.SimpleNamespace(
            normalisation=types.SimpleNamespace(
                Evaluated=lambda **kw: types.SimpleNamespace(_initialisation={"mean": kw["mean"], "deviation": kw["deviation"]})
            )
        )
    )
    saved = {k: sys.modules.get(k) for k in ("pyearthtools", "pyearthtools.pipeline")}
    sys.modules["pyearthtools"] = types.ModuleType("pyearthtools")
    sys.modules["pyearthtools.pipeline"] = stub
    try:
        path = REPO_ROOT / "src" / "Data" / "om2_normalisation_strategies.py"
        spec = importlib.util.spec_from_file_location("original_normalisation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return module.build_normalisation


def test_normalisation_matches_original(synthetic_file):
    build_normalisation = _load_original_build_normalisation()
    variables = [*PROGNOSTIC, *FORCING]  # heat flux at index 1 = the original's land-mask variable
    with pytest.warns(UserWarning):
        mask_old, norm = build_normalisation(
            str(synthetic_file), "Spatial_climatology", variables,
            time_window=dict(start="2000-01", end="2005-12", freq="1MS"), train_end="2003-12", mask=True,
        )
    months = pd.date_range("2000-01", "2005-12", freq="MS")
    with xr.open_dataset(synthetic_file) as ds:
        ds = ds.rename(yt_ocean="latitude", xt_ocean="longitude").sel(time=months, method="nearest")
        mean, std, mask = compute_normalisation(ds, variables, ("2000-01", "2003-12"), "total_surface_heat_flx")
    np.testing.assert_array_equal(mask.values, mask_old.values)
    for v in variables:
        xr.testing.assert_allclose(mean[v], norm._initialisation["mean"][v])
        xr.testing.assert_allclose(std[v], norm._initialisation["deviation"][v])


# =============================================================================
# Data: fields, windows, cache
# =============================================================================

def test_windows_match_direct_normalisation(data_and_cfg, synthetic_file):
    data, cfg = data_and_cfg
    months = pd.date_range("2000-01", "2005-12", freq="MS")
    variables = [*PROGNOSTIC, *FORCING]
    with xr.open_dataset(synthetic_file) as raw:
        ds = raw.rename(yt_ocean="latitude", xt_ocean="longitude").sel(time=months, method="nearest")
        mean, std, mask = compute_normalisation(ds, variables, ("2000-01", "2003-12"), "total_surface_heat_flx")
        # The forcing is divided by one scale per variable, not each cell's std.
        scale = forcing_scale(std[FORCING], ds["area_t"].isel(time=0).fillna(0.0) * mask)
        z = {
            v: ((ds[v] - mean[v]) / (scale[v] if v in FORCING else std[v])).fillna(0.0).values
            for v in variables
        }

    sample = {k: v[0] for k, v in data.windows(data.train_indices[5:6]).items()}
    t0 = int(data.train_indices[5])
    assert data.months[t0] == "2000-07"  # train starts 2000-02, sample 5 -> 2000-07
    np.testing.assert_allclose(sample["prior"][:, 0].numpy(), z["ocean_heat_content_2d"][t0 - 1 : t0 + 1], rtol=1e-6)
    np.testing.assert_allclose(sample["target"][:, 0].numpy(), z["ocean_heat_content_2d"][t0 + 1 : t0 + 5], rtol=1e-6)
    for c, v in enumerate(FORCING):
        np.testing.assert_allclose(sample["forcing"][:, c].numpy(), z[v][t0 + 1 : t0 + 5], rtol=1e-6)
        np.testing.assert_allclose(sample["initial_forcing"][c].numpy(), z[v][t0], rtol=1e-6)
    assert sample["target_time_index"].tolist() == list(range(t0 + 1, t0 + 5))


def test_split_sizes_and_bounds(data_and_cfg):
    data, _ = data_and_cfg
    # Initial months 2000-02 .. 2003-02: training windows (4 targets) end by 2003-06,
    # inside the training period, so training never sees validation or test months.
    assert len(data.train_indices) == 37
    last_target = int(data.train_indices.max()) + 4
    assert data.months[last_target] == "2003-06"
    assert len(data.valid_indices) == 6   # 2003-07 .. 2003-12


def test_cache_reused_and_invalidated(synthetic_file, tmp_path):
    cfg = make_cfg(synthetic_file, tmp_path)
    build_data(cfg, verbose=False)
    build_data(cfg, verbose=False)
    cached = sorted((tmp_path / "cache").glob("fields_*.pt"))
    assert len(cached) == 1, "second build should reuse the cache"

    heat_flux_only = make_cfg(
        synthetic_file, tmp_path,
        data=DataConfig(path=str(synthetic_file), forcing=["total_surface_heat_flx"],
                        normalisation=NormalisationConfig(fit_period=("2000-01", "2003-12")),
                        cache_dir=str(tmp_path / "cache")),
    )
    data = build_data(heat_flux_only, verbose=False)
    assert data.n_forcing == 1
    assert len(sorted((tmp_path / "cache").glob("fields_*.pt"))) == 2, "changed data settings need a new cache"


def test_split_outside_time_axis_raises(synthetic_file, tmp_path):
    cfg = make_cfg(synthetic_file, tmp_path, time=TimeConfig(
        time_axis=("2000-01", "2005-12"), train=("2000-01", "2003-06"), valid=("2003-07", "2003-12"),
        test=("2004-01", "2005-10"),
    ))
    with pytest.raises(ValueError, match="prior months"):
        build_data(cfg, verbose=False)


# =============================================================================
# Config validation
# =============================================================================

@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(window=WindowConfig(rollout_steps=13, posterior_steps=12)), "rollout_steps"),
        (dict(loss=LossConfig(terms={"local_mse": 0.0})), "at least one loss term"),
        (dict(loss=LossConfig(terms={"mae": 1.0})), "Unknown loss terms"),
        (dict(window=WindowConfig(rollout_schedule={5: 4})), "epoch 0"),
        (dict(window=WindowConfig(rollout_steps=[10, 4], posterior_steps=12)), "at most posterior_steps"),
        (dict(window=WindowConfig(rollout_schedule={0: 1, 3: [10, 4]}, posterior_steps=12)), "more than posterior"),
        (dict(window=WindowConfig(rollout_schedule={0: [2, 0]})), "n_trained >= 1"),
        (dict(window=WindowConfig(rollout_steps=[1, 2, 3])), "n_free, n_trained"),
    ],
)
def test_config_rejects_inconsistent_settings(synthetic_file, tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        make_cfg(synthetic_file, tmp_path, **overrides)


def test_config_rejects_variable_in_both_roles(synthetic_file, tmp_path):
    with pytest.raises(ValueError, match="both prognostic and forcing"):
        make_cfg(synthetic_file, tmp_path, data=DataConfig(path=str(synthetic_file), prognostic=["tau_x"], forcing=["tau_x"]))


# =============================================================================
# Model and losses
# =============================================================================

def test_model_forward_backward(data_and_cfg):
    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    prior = torch.randn(2, cfg.window.n_prior * data.n_prognostic, H, W, requires_grad=True)
    out = model(prior, torch.randn(2, data.n_forcing, H, W), data.fields["mask"])
    assert out.shape == (2, data.n_prognostic, H, W) and out.dtype == torch.float32
    out.pow(2).mean().backward()
    assert torch.isfinite(prior.grad).all()


TWO_PROGNOSTIC = ["ocean_heat_content_2d", "tau_x"]


def two_prognostic_cfg(synthetic_file, tmp_path, **overrides):
    """tau_x as a second prognostic variable (tau_y stays forcing)."""
    return make_cfg(
        synthetic_file, tmp_path,
        data=DataConfig(path=str(synthetic_file), prognostic=list(TWO_PROGNOSTIC),
                        forcing=["total_surface_heat_flx", "tau_y"],
                        normalisation=NormalisationConfig(fit_period=("2000-01", "2003-12")),
                        cache_dir=str(tmp_path / "cache")),
        **overrides,
    )


def test_two_prognostic_variables(synthetic_file, tmp_path):
    """tau_x as a second prognostic variable: channels, rollout and closure all follow."""
    cfg = two_prognostic_cfg(synthetic_file, tmp_path)
    data = build_data(cfg, verbose=False)
    module = build_module(cfg, build_model(cfg, data), build_losses(cfg, data), data)
    batch = data.windows(next(iter(data.train_dl)))
    assert batch["prior"].shape[1:3] == (2, 2)
    loss = module._step(batch, 4, "train")
    loss.backward()
    assert torch.isfinite(loss)


def test_loss_step_weights(data_and_cfg):
    data, cfg = data_and_cfg
    cfg.loss.terms = {"local_mse": [1.0, 1.0, 2.0, 2.0], "heat_closure": 0.5}
    cfg.loss.step_weights = [1.0, 1.0, 1.0, 3.0]
    try:
        terms = {t.name: t.step_weights for t in build_losses(cfg, data)}
    finally:
        cfg.loss.terms = {"local_mse": 1.0, "spectral": 0.0, "heat_closure": 0.1}
        cfg.loss.step_weights = None
    relative = [2 / 3, 2 / 3, 2 / 3, 2.0]  # step_weights / mean(step_weights)
    assert set(terms) == {"local_mse", "heat_closure"}  # spectral (0) dropped
    np.testing.assert_allclose(terms["local_mse"], [a * r for a, r in zip([1, 1, 2, 2], relative)])
    np.testing.assert_allclose(terms["heat_closure"], [0.5 * r for r in relative])


# =============================================================================
# Training and evaluation
# =============================================================================

def test_one_epoch_trains(data_and_cfg):
    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    module = build_module(cfg, model, build_losses(cfg, data), data)
    before = [p.detach().clone() for p in model.parameters()]
    trainer = build_trainer(cfg)
    trainer.fit(module, data.train_dl, data.valid_dl)
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert "train_heat_closure" in trainer.callback_metrics
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters())), "weights did not change"


def test_rollout_schedule():
    schedule = RolloutSchedule({0: 1, 3: 4, 10: 12, 20: [24, 12]})
    assert [schedule.steps_for(e) for e in (0, 2, 3, 9, 10, 19, 20, 50)] == [
        (0, 1), (0, 1), (0, 4), (0, 4), (0, 12), (0, 12), (24, 12), (24, 12)]


def test_push_forward_starts_from_the_models_own_state(data_and_cfg):
    """n_free gradient-free steps, then windows of the next steps from the predicted state."""
    data, cfg = data_and_cfg
    a, n_free, n_steps = 0.5, 3, 1
    module = build_module(cfg, _ScaledPersistence(a, data.n_prognostic), build_losses(cfg, data), data)
    module.constraint = None  # the exact a^k states below; the constraint has its own tests
    t0 = data.train_indices[:2]
    full = data.windows(t0, n_steps=n_free + n_steps)
    pushed = module.push_forward(t0, n_free, n_steps)

    # next = a * last state, so after k steps the newest state is a^k * the true initial state.
    initial = full["prior"][:, -1]
    expected_prior = torch.stack([a ** (n_free - 1) * initial, a**n_free * initial], dim=1)  # n_prior = 2
    torch.testing.assert_close(pushed["prior"], expected_prior)
    assert not pushed["prior"].requires_grad
    # The scored steps are the same months as the tail of the full window.
    torch.testing.assert_close(pushed["target"], full["target"][:, n_free:])
    torch.testing.assert_close(pushed["forcing"], full["forcing"][:, n_free:])
    torch.testing.assert_close(pushed["initial_forcing"], full["forcing"][:, n_free - 1])
    assert torch.equal(pushed["target_time_index"], full["target_time_index"][:, n_free:])

    # With fewer free steps than prior states, the true states fill the rest.
    pushed = module.push_forward(t0, 1, n_steps)
    torch.testing.assert_close(pushed["prior"], torch.stack([initial, a * initial], dim=1))


def test_push_forward_keeps_gradients_under_autocast(data_and_cfg):
    """
    Autocast caches low-precision weight copies within a step; copies made in the
    gradient-free steps must not be reused by the scored steps (the loss would
    have no gradient). CPU autocast (bfloat16) caches the same way as CUDA fp16.
    """
    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    module = build_module(cfg, model, build_losses(cfg, data), data)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = module._step(data.train_indices[:2], (2, 1), "train")
    assert loss.requires_grad
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_training_with_push_forward(synthetic_file, tmp_path):
    """A [n_free, n_trained] schedule entry trains, scoring only the trained steps."""
    cfg = make_cfg(synthetic_file, tmp_path,
                   window=WindowConfig(n_prior=2, posterior_steps=4, rollout_steps=[2, 2], valid_rollout_steps=4))
    data = build_data(cfg, verbose=False)
    model = build_model(cfg, data)
    module = build_module(cfg, model, build_losses(cfg, data), data)
    assert module.train_steps == (2, 2) and module.valid_steps == (0, 4)
    before = [p.detach().clone() for p in model.parameters()]
    trainer = build_trainer(cfg)
    trainer.fit(module, data.train_dl, data.valid_dl)
    assert torch.isfinite(trainer.callback_metrics["train_loss"])
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters())), "weights did not change"


def test_skill_test_and_control(data_and_cfg):
    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    skill = run_skill_test(cfg, model, data)
    assert skill.sizes["time"] == 22  # seeded 2004-01, predicts 2004-02 .. 2005-11
    assert str(skill.time.values[0])[:7] == "2004-02"
    name = "ocean_heat_content_2d"
    land = data.fields["mask"].numpy() == 0
    assert np.isnan(skill[f"{name}_pred"].values[:, land]).all()
    ocean = ~land
    # truth anomaly + climatology = truth; truth matches the file
    truth_z = data.fields["prognostic"][data.index_of("2004-02"), 0].numpy()
    std = data.fields["prognostic_std"][data.index_of("2004-02"), 0].numpy()
    np.testing.assert_allclose(skill[f"{name}_truth_anom"].values[0][ocean], (truth_z * std)[ocean], rtol=1e-5)

    control = run_control(cfg, model, data)
    assert control.sizes["step"] == 24
    assert list(control.forcing_month.values[:2]) == ["2002-02", "2002-03"]


def test_known_closure_runs(data_and_cfg):
    data, cfg = data_and_cfg
    results = check_known_closure(cfg, data, warn_threshold=np.inf)
    assert set(results) == {"heat"}  # freshwater_closure is off in make_cfg
    assert len(results["heat"]["by_lead"]) == cfg.window.posterior_steps
    assert np.isfinite(results["heat"]["mean"])


# =============================================================================
# Per-variable RMSE and the multi-variable evaluation figures
# =============================================================================

def test_per_variable_error_is_area_weighted_and_adds_no_loss():
    rng = torch.Generator().manual_seed(0)
    area = torch.rand(H, W, generator=rng) + 0.5
    mask = (torch.rand(H, W, generator=rng) > 0.3).float()
    pred = torch.randn(4, 3, H, W, generator=rng)
    target = pred.clone()
    target[:, 1] += 2.0
    target[:, 2] += 3.0 * (1 - mask)  # error on land only: ignored
    metric = PerVariableError(3)
    for _ in range(3):
        assert metric(pred_t=pred, target_t=target, mask=mask, area=area).item() == 0.0
    np.testing.assert_allclose(metric.pop_rmse().numpy(), [0.0, 2.0, 0.0], atol=1e-5)
    assert metric.pop_rmse() is None  # reset after popping


def test_rmse_history_per_variable(synthetic_file, tmp_path):
    """Training records train/val RMSE per variable and epoch, in memory and in metrics.csv."""
    run_dir = tmp_path / "run"
    cfg = two_prognostic_cfg(
        synthetic_file, tmp_path,
        train=TrainConfig(batch_size=8, max_epochs=2, gpu_check=False, run_dir=str(run_dir)),
    )
    data = build_data(cfg, verbose=False)
    module = build_module(cfg, build_model(cfg, data), build_losses(cfg, data), data)
    build_trainer(cfg).fit(module, data.train_dl, data.valid_dl)

    history = module.rmse_history
    assert len(history) == 2 * 2 * len(TWO_PROGNOSTIC)  # epochs x stages x variables
    assert set(history["variable"]) == set(TWO_PROGNOSTIC)
    assert set(history["stage"]) == {"train", "val"}
    assert sorted(set(history["epoch"])) == [0, 1]
    assert np.isfinite(history["rmse"]).all() and (history["rmse"] > 0).all()

    metrics = pd.read_csv(run_dir / "metrics.csv")
    for stage in ("train", "val"):
        for name in TWO_PROGNOSTIC:
            assert f"{stage}_rmse_{name}" in metrics

    for source in (history, run_dir):
        fig = plot_rmse_by_epoch(source, TWO_PROGNOSTIC)
        assert len(fig.axes) == len(TWO_PROGNOSTIC)
        assert all(len(ax.lines) == 2 for ax in fig.axes)  # training + validation
        plt.close(fig)


def test_evaluation_figures_for_every_variable(synthetic_file, tmp_path):
    cfg = two_prognostic_cfg(synthetic_file, tmp_path)
    data = build_data(cfg, verbose=False)
    skill = run_skill_test(cfg, build_model(cfg, data), data)
    periods = ["2004-06", "2005-01", "2005"]

    for name in TWO_PROGNOSTIC:
        fig = plot_skill_evaluation(skill, name, periods, {"ocean_heat_content_2d": 2e9}, None)
        maps = [ax for ax in fig.axes if ax.collections and ax.get_label() != "<colorbar>"]
        assert len(maps) == 3 * len(periods)
        timeseries = [ax for ax in fig.axes if len(ax.lines) >= 2]
        assert len(timeseries) == 1  # predicted, truth and persistence, full width underneath
        labels = [line.get_label() for line in timeseries[0].lines]
        assert labels[:3] == ["Predicted", "Truth", "Persistence"]
        assert timeseries[0].lines[2].get_linestyle() == "--"
        path = tmp_path / f"{name}_skill_evaluation.png"
        fig.savefig(path)
        assert path.stat().st_size > 0
        plt.close(fig)

    fig = plot_global_rmse_all_variables(skill, TWO_PROGNOSTIC)
    assert len(fig.axes) == len(TWO_PROGNOSTIC)
    assert all(np.isfinite(ax.lines[0].get_ydata()).all() for ax in fig.axes)
    plt.close(fig)


# =============================================================================
# Heat and freshwater closures as independent loss terms
# =============================================================================

HEAT_AND_FRESHWATER = dict(
    prognostic=["ocean_heat_content_2d", "ocean_freshwater_content_2d"],
    forcing=["total_surface_heat_flx", "ocean_freshwater_flux", "tau_x"],
)


def closure_cfg(synthetic_file, tmp_path, terms, **data_overrides):
    variables = {**HEAT_AND_FRESHWATER, **data_overrides}
    return make_cfg(
        synthetic_file, tmp_path,
        data=DataConfig(path=str(synthetic_file), **variables,
                        normalisation=NormalisationConfig(fit_period=("2000-01", "2003-12")),
                        cache_dir=str(tmp_path / "cache")),
        loss=LossConfig(terms=terms),
    )


def test_global_closure_term_is_renamed(synthetic_file, tmp_path):
    with pytest.raises(ValueError, match="heat_closure"):
        closure_cfg(synthetic_file, tmp_path, {"local_mse": 1.0, "global_closure": 0.1})


def test_closure_needs_its_variables(synthetic_file, tmp_path):
    with pytest.raises(ValueError, match="ocean_freshwater_content_2d"):
        closure_cfg(synthetic_file, tmp_path, {"local_mse": 1.0, "freshwater_closure": 0.1},
                    prognostic=["ocean_heat_content_2d"])
    with pytest.raises(ValueError, match="ocean_freshwater_flux"):
        closure_cfg(synthetic_file, tmp_path, {"local_mse": 1.0, "freshwater_closure": 0.1},
                    forcing=["total_surface_heat_flx", "tau_x"],
                    prognostic=["ocean_heat_content_2d", "ocean_freshwater_content_2d"])
    # An inactive closure (weight 0) needs nothing.
    closure_cfg(synthetic_file, tmp_path, {"local_mse": 1.0, "freshwater_closure": 0.0},
                prognostic=["ocean_heat_content_2d"])


def test_custom_budget_becomes_a_loss_term(synthetic_file, tmp_path):
    with pytest.raises(ValueError, match="Unknown loss terms"):
        closure_cfg(synthetic_file, tmp_path, {"local_mse": 1.0, "fw2_closure": 0.2})
    cfg = closure_cfg(synthetic_file, tmp_path, {"local_mse": 1.0})
    cfg.loss.closures["fw2"] = ClosureConfig("ocean_freshwater_content_2d", "ocean_freshwater_flux", 1.0, 1.0)
    cfg.loss.terms["fw2_closure"] = 0.2
    cfg.validate()
    assert set(cfg.active_closures()) == {"fw2"}


def test_heat_and_freshwater_closures_train_with_independent_weights(synthetic_file, tmp_path):
    cfg = closure_cfg(synthetic_file, tmp_path,
                      {"local_mse": 1.0, "heat_closure": 0.1, "freshwater_closure": [0.0, 0.0, 0.3, 0.3]})
    data = build_data(cfg, verbose=False)
    assert data.fields["forcing_std"].shape[1] == len(HEAT_AND_FRESHWATER["forcing"])
    losses = build_losses(cfg, data)
    weights = {t.name: t.step_weights for t in losses}
    assert weights["heat_closure"] == [0.1] * 4
    assert weights["freshwater_closure"] == [0.0, 0.0, 0.3, 0.3]

    module = build_module(cfg, build_model(cfg, data), losses, data)
    assert set(module.closure_std) == {"heat", "freshwater"}
    # Each budget gets its own content and flux std (OHC and FWC are very different sizes).
    assert not torch.equal(module.closure_std["heat"][0], module.closure_std["freshwater"][0])
    batch = data.windows(next(iter(data.train_dl)))
    loss = module._step(batch, 4, "train")
    loss.backward()
    assert torch.isfinite(loss)

    results = check_known_closure(cfg, data, warn_threshold=np.inf, max_batches=2)
    assert set(results) == {"heat", "freshwater"}
    assert all(np.isfinite(r["mean"]) for r in results.values())


def test_only_active_closures_use_gpu_buffers(synthetic_file, tmp_path):
    cfg = closure_cfg(synthetic_file, tmp_path, {"local_mse": 1.0, "freshwater_closure": 0.1})
    data = build_data(cfg, verbose=False)
    module = build_module(cfg, build_model(cfg, data), build_losses(cfg, data), data)
    assert module.budgets == ["freshwater"]
    assert not hasattr(module, "heat_content_std")


def test_plot_scales_are_automatic(data_and_cfg):
    """No fixed colour limits: each variable's maps scale to its own anomalies."""
    from Experiment import plot_snapshots

    data, cfg = data_and_cfg
    skill = run_skill_test(cfg, build_model(cfg, data), data)
    fig = plot_snapshots(skill, ["2004-06"])
    vmax = fig.axes[0].collections[0].get_clim()[1]
    truth = np.abs(skill["ocean_heat_content_2d_truth_anom"].values)
    assert vmax == pytest.approx(np.nanquantile(truth, 0.99))
    plt.close(fig)


# =============================================================================
# Architecture: widths scale with the variables, residual prediction,
# full-resolution input skip
# =============================================================================

def test_unet_widths_scale_with_input_channels(synthetic_file, tmp_path):
    for cfg in (make_cfg(synthetic_file, tmp_path), two_prognostic_cfg(synthetic_file, tmp_path)):
        data = build_data(cfg, verbose=False)
        unet = build_model(cfg, data).tendency_network
        in_ch = cfg.window.n_prior * data.n_prognostic + data.n_forcing
        width1 = cfg.model.width_multiplier * in_ch
        assert unet.enc1.conv.in_channels == in_ch
        assert unet.enc1.conv.out_channels == width1
        assert unet.enc2.conv.out_channels == 2 * width1
        assert unet.enc3c.conv.out_channels == 4 * width1  # bottleneck
        assert unet.dec3.conv.in_channels == width1  # no raw-input skip at full resolution
        assert unet.dec3.conv.out_channels == data.n_prognostic


def test_width_multiplier_must_be_positive(synthetic_file, tmp_path):
    with pytest.raises(ValueError, match="width_multiplier"):
        make_cfg(synthetic_file, tmp_path, model=ModelConfig(width_multiplier=0))


def test_zero_tendency_output_persists_last_state(data_and_cfg):
    """The emulator predicts the change: a tendency network that outputs 0 persists the last prior state."""
    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    with torch.no_grad():
        model.tendency_network.dec3.conv.weight.zero_()
        model.tendency_network.dec3.conv.bias.zero_()
    prior = torch.randn(2, cfg.window.n_prior * data.n_prognostic, H, W)
    out = model(prior, torch.randn(2, data.n_forcing, H, W), data.fields["mask"])
    torch.testing.assert_close(out, prior[:, -data.n_prognostic :])



# =============================================================================
# Speed and memory: lean partial convolution, 3x3 stacks, gradient
# checkpointing, channels_last, compile
# =============================================================================

def _reference_partial_conv(layer, x, mask):
    """The original PartialConv2d forward (mask, convolve, where(renormalise, 0)), with its padding."""
    p = layer.padding
    padded = []
    for t in (x, mask):
        fold = torch.flip(t[..., -p:, :], dims=(-2, -1))                                # north: tripole fold
        t = torch.cat([torch.nn.functional.pad(t, (0, 0, p, 0)), fold], dim=-2)          # south: zeros
        padded.append(torch.nn.functional.pad(t, (p, p, 0, 0), mode="circular"))         # longitude wraps
    x, mask = padded
    out = layer.conv(x * mask)
    mask_sum = layer.mask_conv(mask)
    out = torch.where(mask_sum > 0, out * (layer.kernel_area / (mask_sum + layer.eps)), torch.zeros_like(out))
    return out, (mask_sum > 0).float()


@pytest.mark.parametrize("kernel_size,stride,padding", [(3, 1, 1), (4, 2, 1), (7, 1, 3)])
def test_partial_conv_matches_original(kernel_size, stride, padding):
    from Emulator import PartialConv2d

    torch.manual_seed(0)
    layer = PartialConv2d(5, 6, kernel_size, stride, padding)
    x = torch.randn(3, 5, H, W)
    mask = (torch.rand(1, 1, H, W) > 0.3).float()
    expected, expected_mask = _reference_partial_conv(layer, x, mask.expand(3, 1, H, W))
    for m in (mask, mask.expand(3, 1, H, W)):  # shared (1, 1, H, W) or per-sample mask
        out, new_mask = layer(x, m)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(new_mask.expand_as(expected_mask), expected_mask)


def test_output_ignores_input_values_on_land():
    """The first layer multiplies the input by the mask, so land values cannot affect the output."""
    from Emulator import UNet

    torch.manual_seed(0)
    unet = UNet(input_channel_count=3, output_channel_count=2).eval()
    mask = (torch.rand(1, 1, H, W) > 0.3).float()
    x = torch.randn(2, 3, H, W)
    noise_on_land = torch.randn_like(x) * 100 * (1 - mask)
    with torch.no_grad():
        torch.testing.assert_close(unet(x + noise_on_land, mask), unet(x, mask))


def test_three_3x3_partial_convs_grow_the_mask_like_a_7x7():
    """The UNet's bottleneck and first decoder layer (three 3x3 layers each) see the same window as one 7x7."""
    from Emulator import PartialConv2d

    mask = (torch.rand(1, 1, H, W, generator=torch.Generator().manual_seed(1)) > 0.85).float()
    _, mask7 = PartialConv2d(2, 2, kernel_size=7, padding=3)(torch.randn(1, 2, H, W), mask)
    x, mask3 = torch.randn(2, 2, H, W), mask
    for layer in (PartialConv2d(2, 4), PartialConv2d(4, 4), PartialConv2d(4, 3)):
        x, mask3 = layer(x, mask3)
    assert x.shape == (2, 3, H, W)
    torch.testing.assert_close(mask3, mask7)


def test_unet_has_no_large_kernels(data_and_cfg):
    data, cfg = data_and_cfg
    sizes = {m.kernel_size for m in build_model(cfg, data).modules() if isinstance(m, torch.nn.Conv2d)}
    assert max(max(k) for k in sizes) <= 4


def test_checkpointed_rollout_gives_same_loss_and_gradients(data_and_cfg):
    from Emulator import total_rollout_loss

    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    losses = build_losses(cfg, data)
    module = build_module(cfg, model, losses, data)
    batch = data.windows(next(iter(data.train_dl)))
    results = []
    # No checkpointing, every step checkpointed, and steps 0-1 checkpointed with 2-3 kept.
    for checkpoint_steps, steps_in_memory in ((False, 0), (True, 0), (True, 2)):
        model.zero_grad()
        loss = total_rollout_loss(
            model=model,
            initial_prior_states=batch["prior"].flatten(1, 2),
            forcing_sequence=batch["forcing"],
            target_sequence=batch["target"],
            mask=module.mask,
            losses=losses,
            n_steps=4,
            target_time_indices=batch["target_time_index"],
            area=module.area,
            closure_std=module.closure_std,
            month_seconds=data.fields["month_seconds"],
            initial_forcing=batch["initial_forcing"],
            n_prognostic=data.n_prognostic,
            checkpoint_steps=checkpoint_steps,
            steps_in_memory=steps_in_memory,
        )
        loss.backward()
        for term in losses:
            term.pop_running()
        results.append((loss.detach(), [p.grad.clone() for p in model.parameters() if p.requires_grad]))
    for loss, grads in results[1:]:
        torch.testing.assert_close(loss, results[0][0])
        for a, b in zip(grads, results[0][1]):
            torch.testing.assert_close(a, b)


def test_checkpointed_training_runs(synthetic_file, tmp_path):
    cfg = make_cfg(synthetic_file, tmp_path,
                   train=TrainConfig(batch_size=8, max_epochs=1, gpu_check=False, checkpoint_rollout_steps=True,
                                     rollout_steps_in_memory=2))
    data = build_data(cfg, verbose=False)
    module = build_module(cfg, build_model(cfg, data), build_losses(cfg, data), data)
    build_trainer(cfg).fit(module, data.train_dl, data.valid_dl)
    assert len(module.rmse_history) > 0


def test_compiled_model_keeps_plain_state_dict(data_and_cfg):
    """torch.compile is lazy, so building the wrapper is cheap; checkpoints must not change keys."""
    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    plain = build_module(cfg, model, build_losses(cfg, data), data)
    cfg.train.compile_model = True
    try:
        compiled = build_module(cfg, model, build_losses(cfg, data), data)
    finally:
        cfg.train.compile_model = False
    assert compiled._run_model is not compiled.model
    assert list(compiled.state_dict()) == list(plain.state_dict())


# =============================================================================
# Data pipeline: index batches, windows cut on the module's device
# =============================================================================

def test_dataloaders_yield_initial_months(data_and_cfg):
    data, cfg = data_and_cfg
    batch = next(iter(data.valid_dl))
    assert batch.dtype == torch.long and batch.ndim == 1
    torch.testing.assert_close(batch, data.valid_indices[: cfg.train.batch_size])


def test_windows_cut_only_the_steps_in_use(data_and_cfg):
    data, cfg = data_and_cfg
    t0 = data.train_indices[:3]
    full = data.windows(t0)
    short = data.windows(t0, n_steps=2)
    assert full["target"].shape[1] == cfg.window.posterior_steps
    assert short["target"].shape[1] == short["forcing"].shape[1] == 2
    for key in ("prior", "initial_forcing"):
        torch.testing.assert_close(short[key], full[key])
    torch.testing.assert_close(short["target"], full["target"][:, :2])
    torch.testing.assert_close(short["forcing"], full["forcing"][:, :2])
    torch.testing.assert_close(short["target_time_index"], full["target_time_index"][:, :2])


def test_module_cuts_windows_from_its_own_fields(data_and_cfg):
    """An index batch gives the same loss as the equivalent window dict; the fields stay out of checkpoints."""
    data, cfg = data_and_cfg
    module = build_module(cfg, build_model(cfg, data), build_losses(cfg, data), data)
    t0 = next(iter(data.train_dl))
    with torch.no_grad():
        from_indices = module._step(t0, 3, "val")
        from_windows = module._step(data.windows(t0, n_steps=3), 3, "val")
    torch.testing.assert_close(from_indices, from_windows)
    keys = set(module.state_dict())
    assert "prognostic_z" not in keys and "forcing_z" not in keys
    assert module.prognostic_z.data_ptr() == data.fields["prognostic"].data_ptr()  # no CPU copy


def test_rollout_steps_in_memory_must_be_non_negative(synthetic_file, tmp_path):
    with pytest.raises(ValueError, match="rollout_steps_in_memory"):
        make_cfg(synthetic_file, tmp_path, train=TrainConfig(rollout_steps_in_memory=-1))


# Row lengths of a latitude-longitude grid with the synthetic grid's latitudes: 2 pi R cos(latitude).
ROW_LENGTH_KM = 2 * np.pi * 6371.0 * np.cos(np.deg2rad(np.linspace(-70, 80, H)))


def _reference_band_energy(field, mask):
    """Band energies by explicit loops over rows and harmonics (no index_add)."""
    from Emulator import zonal_wavenumber_bands

    band, _, k = zonal_wavenumber_bands(ROW_LENGTH_KM, field.shape[-1])
    n_lon, n_harmonics = field.shape[-1], field.shape[-1] // 2
    spectrum = torch.fft.rfft(field * mask, dim=-1)
    energy = [field.new_zeros(field.shape[:-2]) for _ in range(k.size)]
    for row in range(field.shape[-2]):
        share = ROW_LENGTH_KM[row] / (2 * np.pi * 6371.0)
        for n in range(1, n_harmonics + 1):
            pair = 2.0 if n < n_lon / 2 else 1.0  # +n and -n; Nyquist is alone
            power = spectrum[..., row, n].abs() ** 2 * (share * pair / n_lon**2)
            energy[band[row * n_harmonics + n - 1]] = energy[band[row * n_harmonics + n - 1]] + power
    return torch.stack(energy, dim=-1)


def test_spectral_loss_is_log_band_energy_mse_with_checkpointing():
    """Value and gradient (through the checkpointed path) match an explicit loop implementation."""
    from Emulator import spectral_loss

    g = torch.Generator().manual_seed(3)
    mask = (torch.rand(H, W, generator=g) > 0.3).float()
    pred = torch.randn(2, 3, H, W, generator=g, requires_grad=True)
    target = torch.randn(2, 3, H, W, generator=g)

    def reference(pred_t):
        p, t = _reference_band_energy(pred_t, mask), _reference_band_energy(target, mask)
        floor = 1e-8 * t.sum(-1, keepdim=True) + 1e-20
        return ((torch.log10(p + floor) - torch.log10(t + floor)) ** 2).mean()

    expected = reference(pred)
    (expected_grad,) = torch.autograd.grad(expected, pred)
    loss = spectral_loss(row_length_km=ROW_LENGTH_KM, n_lon=W)(pred_t=pred, target_t=target, mask=mask, rollout_step=0)
    (grad,) = torch.autograd.grad(loss, pred)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(grad, expected_grad)


def test_spectral_loss_ignores_phase_and_penalises_lost_energy():
    """Shifting a field in longitude costs nothing; halving its amplitude costs (log10 1/4)^2 in every band."""
    from Emulator import spectral_loss

    loss_fn = spectral_loss(row_length_km=ROW_LENGTH_KM, n_lon=W)
    mask = torch.ones(H, W)
    target = torch.randn(2, 1, H, W, generator=torch.Generator().manual_seed(4))
    shifted = torch.roll(target, shifts=7, dims=-1)  # longitude is periodic
    assert loss_fn(pred_t=shifted, target_t=target, mask=mask, rollout_step=0) < 1e-10
    torch.testing.assert_close(
        loss_fn(pred_t=0.5 * target, target_t=target, mask=mask, rollout_step=0),
        torch.tensor(np.log10(0.25) ** 2, dtype=torch.float32),
    )


def test_spectral_loss_runs_in_half_precision_on_any_grid_size():
    """Half-precision inputs on a non-power-of-two grid (cuFFT half needs powers of two): computed in float32."""
    from Emulator import spectral_loss

    pred = torch.randn(1, 2, H, W).half()
    loss = spectral_loss(row_length_km=ROW_LENGTH_KM, n_lon=W)(pred_t=pred, target_t=pred.float() * 2, mask=torch.ones(H, W),
                                                         rollout_step=0)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_wavenumber_bands_are_physical_across_resolutions():
    """Every row is used, and the same bands (same k) at 1 deg and 1/4 deg."""
    from Emulator import zonal_wavenumber_bands

    coarse_lat, fine_lat = np.arange(-77.5, 90, 1.0), np.arange(-77.875, 90, 0.25)
    length = lambda lat: 2 * np.pi * 6371.0 * np.cos(np.deg2rad(lat))
    band, weight, k_coarse = zonal_wavenumber_bands(length(coarse_lat), 360)
    assert band.size == coarse_lat.size * 180 and band.max() == k_coarse.size - 1
    _, _, k_fine = zonal_wavenumber_bands(length(fine_lat), 1440)
    # Both grids have a row at 0.125 deg of the equator, so the band edges coincide;
    # the 1/4 deg grid adds bands at higher k.
    torch.testing.assert_close(torch.tensor(k_fine[: k_coarse.size]), torch.tensor(k_coarse), rtol=1e-3, atol=0)
    assert k_fine.size > k_coarse.size


def test_grid_row_length_is_the_circle_of_latitude_on_a_lat_lon_grid():
    """Row length summed round the row = 2 pi R cos(lat) on a lat-lon grid; land-masked coordinates are refused."""
    from Emulator import grid_row_length_km

    lat, lon = np.arange(-77.5, 90, 1.0), np.arange(-279.5, 80, 1.0)
    geolat, geolon = np.meshgrid(lat, lon, indexing="ij")
    np.testing.assert_allclose(grid_row_length_km(geolat, geolon), 2 * np.pi * 6371.0 * np.cos(np.deg2rad(lat)), rtol=1e-4)
    geolat[3, 5] = np.nan
    with pytest.raises(ValueError, match="land included"):
        grid_row_length_km(geolat, geolon)


def test_training_with_spectral_loss(data_and_cfg):
    data, cfg = data_and_cfg
    cfg.loss.terms = {"local_mse": 1.0, "spectral": 0.5, "heat_closure": 0.1}
    try:
        model = build_model(cfg, data)
        module = build_module(cfg, model, build_losses(cfg, data), data)
        trainer = build_trainer(cfg)
        trainer.fit(module, data.train_dl, data.valid_dl)
    finally:
        cfg.loss.terms = {"local_mse": 1.0, "spectral": 0.0, "heat_closure": 0.1}
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert torch.isfinite(trainer.callback_metrics["train_spectral"])


def test_skill_diagnostics_and_spectra(synthetic_file, tmp_path):
    from Experiment import plot_skill_diagnostics, plot_spectra, skill_diagnostics, skill_summary, zonal_spectrum

    cfg = two_prognostic_cfg(synthetic_file, tmp_path)
    data = build_data(cfg, verbose=False)
    skill = run_skill_test(cfg, build_model(cfg, data), data)
    name = "ocean_heat_content_2d"

    d = skill_diagnostics(skill, name)
    xr.testing.assert_allclose(d.rmse_climatology, d.amplitude_truth)  # zero anomaly: error = truth's RMS
    assert (np.abs(d.acc_emulator) <= 1 + 1e-6).all() and (np.abs(d.acc_persistence) <= 1 + 1e-6).all()
    truth_self = skill.assign({f"{name}_pred_anom": skill[f"{name}_truth_anom"]})
    np.testing.assert_allclose(skill_diagnostics(truth_self, name).acc_emulator, 1.0, rtol=1e-5)

    summary = skill_summary(skill, TWO_PROGNOSTIC)
    assert list(summary.index) == TWO_PROGNOSTIC
    assert np.isfinite(summary["amplitude_ratio_last_year"]).all()

    # Parseval: PSD integrated over the bands = length-weighted mean along-row variance (row mean
    # removed), over every row.
    anomaly = skill[f"{name}_truth_anom"].fillna(0.0)
    k, psd = zonal_spectrum(anomaly.values, anomaly["row_length_km"].values)
    half = 0.5 / 8
    zonal_var = ((anomaly - anomaly.mean("longitude")) ** 2).mean("longitude").mean("time")
    length = anomaly["row_length_km"]
    np.testing.assert_allclose(length, ROW_LENGTH_KM, rtol=1e-2)  # from the file's geolat_t, geolon_t (18 deg chords)
    expected = float((zonal_var * length).sum() / length.sum())
    np.testing.assert_allclose((psd * k * (10**half - 10**-half)).sum(), expected, rtol=1e-4)

    for fig in (plot_skill_diagnostics(skill, TWO_PROGNOSTIC), plot_spectra(skill, TWO_PROGNOSTIC)):
        plotted = [ax for ax in fig.axes if ax.lines]
        assert len(plotted) == 3 * len(TWO_PROGNOSTIC)
        assert all(np.isfinite(line.get_ydata()).all() for ax in plotted for line in ax.lines)
        plt.close(fig)


# =============================================================================
# Stability diagnostic: leading growth mode
# =============================================================================

class _ScaledPersistence(torch.nn.Module):
    """next state = a * last state: every perturbation grows by exactly a per step."""

    def __init__(self, a, n_prognostic):
        super().__init__()
        self.a, self.n_prognostic = a, n_prognostic
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, prior, forcing, mask):
        return self.a * prior[:, -self.n_prognostic :]


@pytest.mark.parametrize("a", [0.9, 1.2])
def test_leading_growth_mode_recovers_known_growth(data_and_cfg, a):
    from Experiment import leading_growth_mode

    data, _ = data_and_cfg
    result = leading_growth_mode(_ScaledPersistence(a, data.n_prognostic), data, "2004-01")
    assert result["growth"] == pytest.approx(a, rel=1e-3)
    land = data.fields["mask"].numpy() == 0
    assert np.isnan(result["mode"][:, land]).all()
    assert np.isfinite(result["mode"][:, ~land]).all()


def test_leading_growth_mode_runs_on_the_emulator(data_and_cfg):
    from Experiment import leading_growth_mode, plot_growth_mode

    data, cfg = data_and_cfg
    result = leading_growth_mode(build_model(cfg, data), data, "2004-01", n_iter=5)
    assert np.isfinite(result["growth"]) and result["growth"] > 0
    assert result["mode"].shape == (data.n_prognostic, H, W)
    plt.close(plot_growth_mode(result, data))


# =============================================================================
# Grid topology: periodic longitude, tripolar north fold
# =============================================================================

def test_padding_follows_the_tripolar_grid():
    """
    Ghost rows above the top row are the top rows reversed in x; x wraps; the south edge is zero.

    Checked through forward: a 5x5 kernel (padding 2) whose only nonzero weight is a 1 at
    (row a, column b) outputs the padded field shifted by (a - 2, b - 2), so ghost cells show up
    in the output. All ocean, so the renormalisation factor is 1 except in output rows 0-1,
    whose windows include the two zero (land) rows padded below the south edge.
    """
    from Emulator import PartialConv2d

    layer = PartialConv2d(1, 1, kernel_size=5, padding=2)
    t = torch.arange(1, 6 * 8 + 1, dtype=torch.float32).reshape(1, 1, 6, 8)  # from 1: zeros come only from padding
    mask = torch.ones(1, 1, 6, 8)
    out = {}
    for a, b in [(4, 2), (0, 2), (2, 4), (2, 0)]:
        with torch.no_grad():
            layer.conv.weight.zero_()
            layer.conv.bias.zero_()
            layer.conv.weight[0, 0, a, b] = 1.0
            out[a, b], _ = layer(t, mask)
    # Looking 2 rows north from the top two rows lands on the fold: the top rows, reversed in x.
    torch.testing.assert_close(out[4, 2][..., 4, :], torch.flip(t[..., 5, :], dims=(-1,)))
    torch.testing.assert_close(out[4, 2][..., 5, :], torch.flip(t[..., 4, :], dims=(-1,)))
    # Looking 2 rows south from the bottom two rows lands on the zero rows.
    assert (out[0, 2][..., :2, :] == 0).all()
    # Looking 2 columns east or west wraps around in longitude (rows 2-5, where the factor is 1).
    torch.testing.assert_close(out[2, 4][..., 2:, :], torch.roll(t, -2, dims=-1)[..., 2:, :])
    torch.testing.assert_close(out[2, 0][..., 2:, :], torch.roll(t, 2, dims=-1)[..., 2:, :])


@pytest.mark.parametrize("kernel_size,stride,padding", [(3, 1, 1), (4, 2, 1)])
def test_partial_conv_respects_the_grid_symmetry(kernel_size, stride, padding):
    """Rolling by half the grid width is a symmetry of the periodic, folded grid: the output rolls with it."""
    from Emulator import PartialConv2d

    torch.manual_seed(0)
    layer = PartialConv2d(3, 4, kernel_size, stride, padding)
    x = torch.randn(2, 3, H, W)
    mask = (torch.rand(1, 1, H, W) > 0.3).float()
    shift = W // 2
    out, new_mask = layer(x, mask)
    out_rolled, mask_rolled = layer(torch.roll(x, shift, dims=-1), torch.roll(mask, shift, dims=-1))
    torch.testing.assert_close(out_rolled, torch.roll(out, shift // stride, dims=-1))
    torch.testing.assert_close(mask_rolled, torch.roll(new_mask, shift // stride, dims=-1))


def test_grid_upsampling_matches_interpolating_a_tiled_and_folded_field():
    """upsample_on_grid sees the same neighbours as the grid: longitude wraps, the top row's north neighbour
    is the top row reversed in x (the tripole fold)."""
    from Emulator.om2_model_utils import upsample_on_grid

    x = torch.randn(2, 3, 5, 10)
    tiled = torch.cat([x, x, x], dim=-1)  # three copies side by side: the middle one has true neighbours
    folded = torch.cat([tiled, torch.flip(tiled[..., -1:, :], dims=(-1,))], dim=-2)  # plus its fold row
    expected = torch.nn.functional.interpolate(folded, size=(12, 60), mode="bilinear", align_corners=False)
    torch.testing.assert_close(upsample_on_grid(x, (10, 20)), expected[..., :10, 20:40])
    # Same size in and out (the bottleneck to the enc2 skip): nothing changes.
    torch.testing.assert_close(upsample_on_grid(x, (5, 10)), x)
    # Under autocast it keeps the input's 16-bit precision (autocast alone would make it 32-bit).
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert upsample_on_grid(x.bfloat16(), (10, 20)).dtype == torch.bfloat16


def test_unet_sees_its_true_neighbours_across_the_tripole_fold():
    """
    Across the fold the grid continues upside down: row h - 1 - k reversed in x. Stack that image on top
    of the field (a 2h-row grid on which the fold is an ordinary interior seam) and the UNet's output on
    the top rows must be the same as on the folded h-row grid, at every resolution level. With a 3x3
    stride-2 layer the 1/4 resolution grid was not symmetric about the fold, so it was not.

    The fold padding gives a layer the mirror of the features below the fold, while the stacked image
    computes features on mirrored inputs; the two agree only if every kernel is unchanged by a 180 degree
    rotation. So the kernels are made so: the test checks the grids' geometry (alignment of the coarse
    grids and of the upsampling about the fold), which is what the fold padding is for.
    """
    from Emulator import PartialConv2d, UNet

    torch.manual_seed(0)
    h, w = 64, 32  # far enough from the south edge that the UNet's receptive field does not reach it
    unet = UNet(input_channel_count=3, output_channel_count=2).eval()
    with torch.no_grad():
        for layer in unet.modules():
            if isinstance(layer, PartialConv2d):
                k = layer.conv.weight
                k.copy_((k + k.flip(-2, -1)) / 2)
    x = torch.randn(1, 3, h, w)
    mask = (torch.rand(1, 1, h, w) > 0.3).float()

    def with_fold_image(t):
        return torch.cat([t, torch.flip(t, dims=(-2, -1))], dim=-2)

    with torch.no_grad():
        out = unet(x, mask)
        out_unfolded = unet(with_fold_image(x), with_fold_image(mask))
    torch.testing.assert_close(out[..., -4:, :], out_unfolded[..., h - 4:h, :], rtol=1e-4, atol=1e-5)


def test_unet_respects_the_grid_symmetry():
    """The whole UNet has no seam: rolling inputs and mask by half the width rolls the output by half."""
    from Emulator import UNet

    torch.manual_seed(0)
    h, w = 16, 32  # width divisible by 8 so the half-width roll is exact at every UNet level
    unet = UNet(input_channel_count=3, output_channel_count=2).eval()
    x = torch.randn(1, 3, h, w)
    mask = (torch.rand(1, 1, h, w) > 0.3).float()
    with torch.no_grad():
        out = unet(x, mask)
        out_rolled = unet(torch.roll(x, w // 2, dims=-1), torch.roll(mask, w // 2, dims=-1))
    torch.testing.assert_close(out_rolled, torch.roll(out, w // 2, dims=-1), rtol=1e-4, atol=1e-5)


# =============================================================================
# Implied meridional transports
# =============================================================================

def _transport_grid(n_time=4):
    lat = np.linspace(-60, 60, H)
    coords = {"time": pd.date_range("2005-01", periods=n_time, freq="MS"), "latitude": lat, "longitude": np.arange(W)}
    dims = ("time", "latitude", "longitude")
    area = xr.DataArray(np.random.default_rng(5).uniform(1e9, 2e9, (H, W)), dims=dims[1:], coords={k: coords[k] for k in dims[1:]})
    zeros = xr.DataArray(np.zeros((n_time, H, W)), dims=dims, coords=coords)
    return zeros, area


def test_implied_transport_of_surface_flux_alone():
    """No content change: the transport across each row's north edge is the surface flux into everything south of it."""
    from Experiment import implied_meridional_transport

    content, area = _transport_grid()
    content[:, :, :3] = np.nan  # land
    flux = content * 0 + 5.0
    t = implied_meridional_transport(content, flux, area, month_seconds=[10.0] * content.sizes["time"])
    ocean_area = area.where(content.isel(time=0).notnull(), 0.0)
    expected = (5.0 * ocean_area.sum("longitude")).cumsum("latitude")
    assert t.sizes["time"] == 3  # one value per month interval
    np.testing.assert_allclose(t.transport.values, np.broadcast_to(expected.values, t.transport.shape))
    np.testing.assert_allclose(t.storage.values, 0.0)


def test_implied_transport_of_storage_in_one_row():
    """No flux, content rising in one row: transport is zero south of it and carries the storage north of it."""
    from Experiment import implied_meridional_transport

    content, area = _transport_grid()
    j, rate, dt = 6, 3.0, 10.0
    content[:, j, :] = rate * dt * np.arange(content.sizes["time"])[:, None]
    t = implied_meridional_transport(content, content * 0, area, month_seconds=[dt] * content.sizes["time"],
                                     flux_sign=-1.0)
    row_storage = float(rate * area.isel(latitude=j).sum())
    np.testing.assert_allclose(t.transport.isel(latitude=slice(None, j)).values, 0.0)
    np.testing.assert_allclose(t.transport.isel(latitude=slice(j, None)).values, -row_storage, rtol=1e-12)


def test_implied_transport_pairs_tendency_with_two_month_mean_flux():
    from Experiment import implied_meridional_transport

    content, area = _transport_grid(n_time=3)
    flux = content + np.array([1.0, 3.0, 7.0])[:, None, None]
    t = implied_meridional_transport(content, flux, area, month_seconds=[1.0] * 3, flux_sign=-1.0)
    first_row = float(area.isel(latitude=0).sum())
    np.testing.assert_allclose(t.surface.isel(latitude=0).values, [-2.0 * first_row, -5.0 * first_row])
    assert list(t.time.values) == list(content.time.values[1:])  # labelled with the later month


def test_implied_transport_uses_true_month_lengths():
    """Each interval spans half of each month: flux integral F_a L_a/2 + F_b L_b/2 over (L_a + L_b)/2."""
    from Experiment import implied_meridional_transport

    content, area = _transport_grid(n_time=2)
    lengths = [31.0, 28.0]
    flux = content + np.array([2.0, 4.0])[:, None, None]
    t = implied_meridional_transport(content, flux, area, month_seconds=lengths)
    first_row = float(area.isel(latitude=0).sum())
    expected_rate = (2.0 * 31 / 2 + 4.0 * 28 / 2) / ((31 + 28) / 2)
    np.testing.assert_allclose(t.surface.isel(latitude=0).values, [expected_rate * first_row])


def test_meridional_transports_through_skill_test(synthetic_file, tmp_path):
    from Experiment import meridional_transports, plot_meridional_transports

    cfg = make_cfg(
        synthetic_file, tmp_path,
        data=DataConfig(path=str(synthetic_file),
                        prognostic=["ocean_heat_content_2d", "ocean_freshwater_content_2d"],
                        forcing=["total_surface_heat_flx", "ocean_freshwater_flux", "tau_x"],
                        normalisation=NormalisationConfig(fit_period=("2000-01", "2003-12")),
                        cache_dir=str(tmp_path / "cache")),
    )
    data = build_data(cfg, verbose=False)
    skill = run_skill_test(cfg, build_model(cfg, data), data)
    transports = meridional_transports(cfg, data, skill)
    assert set(transports) == {"heat", "freshwater"}

    heat = transports["heat"]
    # The truth's transport is built from the file's own heat flux and OHC.
    raw = xr.open_dataset(synthetic_file)
    months = [pd.Timestamp(t).strftime("%Y-%m") for t in skill.time.values]
    flux = raw.total_surface_heat_flx.rename(yt_ocean="latitude", xt_ocean="longitude")
    flux = flux.isel(time=[data.index_of(m) for m in months]).assign_coords(time=skill.time.values,
                                                                             longitude=skill.longitude.values,
                                                                             latitude=skill.latitude.values)
    from Experiment import implied_meridional_transport
    seconds = data.fields["month_seconds"][[data.index_of(m) for m in months]].numpy()
    expected = implied_meridional_transport(skill.ocean_heat_content_2d_truth, flux, skill.area, seconds)
    np.testing.assert_allclose(heat.truth_transport.values, expected.transport.values, rtol=1e-5)
    # Same surface flux for both: they differ only by the storage term.
    np.testing.assert_allclose((heat.truth_transport + heat.truth_storage).values,
                               (heat.pred_transport + heat.pred_storage).values, rtol=1e-5)

    fig = plot_meridional_transports(transports)
    assert len([ax for ax in fig.axes if ax.lines]) == 6
    assert "PW" in fig.axes[0].get_ylabel() and "Sv" in fig.axes[3].get_ylabel()
    plt.close(fig)


# =============================================================================
# Persistence baseline
# =============================================================================

def test_persistence_rmse_matches_direct_computation(data_and_cfg):
    from Experiment import persistence_rmse

    data, cfg = data_and_cfg
    f = data.fields
    t0s, n_steps = data.valid_indices.tolist(), cfg.window.posterior_steps
    weight = (f["area"].double() * f["mask"].double()).numpy()
    weight /= weight.sum()
    squared, count = np.zeros(data.n_prognostic), 0
    for t0 in t0s:
        z0 = f["prognostic"][t0].double().numpy()
        for t in range(t0 + 1, t0 + n_steps + 1):
            squared += (((z0 - f["prognostic"][t].double().numpy()) ** 2) * weight).sum(axis=(-2, -1))
            count += 1
    expected = np.sqrt(squared / count)
    result = persistence_rmse(cfg, data, n_steps=n_steps)
    np.testing.assert_allclose([result[n] for n in f["prognostic_names"]], expected, rtol=1e-5)


def test_skill_test_includes_persistence(data_and_cfg):
    data, cfg = data_and_cfg
    skill = run_skill_test(cfg, build_model(cfg, data), data)
    name = "ocean_heat_content_2d"
    persist = skill[f"{name}_persist_anom"].values
    np.testing.assert_allclose(persist, np.broadcast_to(persist[0], persist.shape))  # held fixed
    t0 = data.index_of(cfg.time.test[0])
    ocean = data.fields["mask"].numpy() > 0
    seed_anomaly = (data.fields["prognostic"][t0, 0] * data.fields["prognostic_std"][t0, 0]).numpy()
    np.testing.assert_allclose(persist[0][ocean], seed_anomaly[ocean], rtol=1e-5)

    fig = plot_global_rmse_all_variables(skill, [name])
    lines = {line.get_label(): line for line in fig.axes[0].lines}
    assert set(lines) == {"Emulator", "Persistence", "Climatology (zero anomaly)"}
    # Zero anomaly: the error is the truth's area-weighted RMS anomaly.
    truth_anom = skill[f"{name}_truth_anom"]
    area = skill["area"].where(truth_anom.isel(time=0).notnull(), 0.0)
    expected = np.sqrt((truth_anom.fillna(0.0) ** 2 * area).sum(("latitude", "longitude")) / area.sum())
    np.testing.assert_allclose(lines["Climatology (zero anomaly)"].get_ydata(), expected.values, rtol=1e-5)
    plt.close(fig)


def test_climatology_rmse_matches_direct_computation(data_and_cfg):
    from Experiment import climatology_rmse

    data, cfg = data_and_cfg
    f = data.fields
    t0s, n_steps = data.valid_indices.tolist(), cfg.window.posterior_steps
    weight = (f["area"].double() * f["mask"].double()).numpy()
    weight /= weight.sum()
    targets = [f["prognostic"][t].double().numpy() for t0 in t0s for t in range(t0 + 1, t0 + n_steps + 1)]
    expected = np.sqrt(np.mean([((z**2) * weight).sum(axis=(-2, -1)) for z in targets], axis=0))
    result = climatology_rmse(cfg, data, n_steps=n_steps)
    np.testing.assert_allclose([result[n] for n in f["prognostic_names"]], expected, rtol=1e-5)


def test_rmse_by_epoch_draws_baselines():
    history = pd.DataFrame([{"epoch": e, "stage": s, "variable": "v", "rmse": 1.0 / (e + 1)}
                            for e in range(3) for s in ("train", "val")])
    fig = plot_rmse_by_epoch(history, ["v"], baselines={"Persistence": {"v": 0.5}, "Climatology": {"v": 0.4}})
    labels = [line.get_label() for line in fig.axes[0].lines]
    assert labels == ["Training", "Validation", "Persistence", "Climatology"]
    plt.close(fig)


def test_local_mse_is_area_weighted():
    """Each cell's squared error counts in proportion to its area."""
    from functools import partial

    from Emulator import field_loss

    g = torch.Generator().manual_seed(4)
    mask = (torch.rand(H, W, generator=g) > 0.3).float()
    area = torch.rand(H, W, generator=g) * 1e10 + 1e9
    pred, target = torch.randn(2, 3, H, W, generator=g), torch.randn(2, 3, H, W, generator=g)
    loss_fn = partial(field_loss, method="mse")

    weights = (mask * area).expand(2, 3, H, W)
    expected = (((pred - target) ** 2) * weights).sum() / weights.sum()
    torch.testing.assert_close(loss_fn(pred_t=pred, target_t=target, mask=mask, area=area, rollout_step=0), expected)



def test_field_loss_rejects_unknown_method():
    from Emulator import field_loss

    x = torch.zeros(1, 1, H, W)
    with pytest.raises(ValueError, match="Unknown field_loss method"):
        field_loss(pred_t=x, target_t=x, mask=torch.ones(H, W), area=torch.ones(H, W), method="mae")


# =============================================================================
# Paradigms (deterministic, CRPS ensemble, diffusion) and their comparison
# =============================================================================

def test_month_seconds_are_true_month_lengths(data_and_cfg):
    data, _ = data_and_cfg
    seconds = data.fields["month_seconds"]
    assert seconds[data.index_of("2000-01")] == 31 * 86400
    assert seconds[data.index_of("2000-02")] == 29 * 86400  # leap year
    assert seconds[data.index_of("2001-02")] == 28 * 86400


def test_budget_constraint_closes_the_global_budget(data_and_cfg):
    from Experiment import build_constraint

    data, cfg = data_and_cfg
    constraint = build_constraint(cfg, data)
    assert [b[0] for b in constraint.budgets] == ["heat"]
    f = data.fields
    t = data.train_indices[:3]
    previous = f["prognostic"][t]
    pred = (previous + 0.3 * torch.randn(previous.shape, generator=torch.Generator().manual_seed(0))).requires_grad_()
    before, _ = constraint.residual(pred, previous, t, t + 1, constraint.budgets[0])
    out = constraint(pred, previous, t, t + 1)
    after, _ = constraint.residual(out, previous, t, t + 1, constraint.budgets[0])
    assert after.abs().max() < 1e-4 * before.abs().max()
    land = f["mask"] == 0
    assert torch.equal(out.detach()[..., land], pred.detach()[..., land])  # land untouched
    out.sum().backward()  # linear in pred: gradients pass through
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    again = constraint(out.detach(), previous, t, t + 1)  # already closed: unchanged
    torch.testing.assert_close(again, out.detach())


def test_skill_test_closes_the_global_budget_every_month(data_and_cfg):
    """With the constraint, the predicted ocean heat changes by exactly the surface flux each month."""
    data, cfg = data_and_cfg
    skill = run_skill_test(cfg, build_model(cfg, data), data)
    f = data.fields
    months = [pd.Timestamp(t).strftime("%Y-%m") for t in skill.time.values]
    idx = [data.index_of(m) for m in months]
    pred = skill.ocean_heat_content_2d_pred.fillna(0.0).astype("float64")
    content = (pred * skill.area).sum(("latitude", "longitude")).values
    flux = f["forcing_global"][idx, FORCING.index("total_surface_heat_flx")].numpy() * f["month_seconds"][idx].numpy()
    change = np.diff(content)
    expected = 0.5 * (flux[:-1] + flux[1:])
    np.testing.assert_allclose(change, expected, rtol=1e-3, atol=1e-4 * np.abs(expected).max())


def test_crps_loss_values():
    from functools import partial

    from Emulator import field_loss

    loss = partial(field_loss, method="crps")
    mask = torch.ones(2, 2)
    target = torch.zeros(2, 1, 2, 2)  # one sample, two members
    spread_members = torch.cat([torch.full((1, 1, 2, 2), 1.0), torch.full((1, 1, 2, 2), 3.0)])
    # mean |x - y| = 2, minus sum |xi - xj| / (2 M (M - 1)) = 4 / 4 = 1
    torch.testing.assert_close(loss(pred_t=spread_members, target_t=target, mask=mask, area=mask, n_members=2, rollout_step=0),
                               torch.tensor(1.0))
    same = torch.full((2, 1, 2, 2), 2.0)  # identical members: CRPS = MAE
    torch.testing.assert_close(loss(pred_t=same, target_t=target, mask=mask, area=mask, n_members=2, rollout_step=0),
                               torch.tensor(2.0))
    with pytest.raises(ValueError, match="n_members"):
        loss(pred_t=same, target_t=target, mask=mask, area=mask, n_members=1, rollout_step=0)


def test_paradigm_config_validation(synthetic_file, tmp_path):
    cfg = make_cfg(synthetic_file, tmp_path)
    ensemble_terms = {"crps": 1.0, "spectral": 0.5}
    branch = cfg.with_changes(paradigm="crps_ensemble", loss={"terms": ensemble_terms}, train={"max_epochs": 3})
    assert branch.paradigm == "crps_ensemble" and branch.train.max_epochs == 3 and cfg.train.max_epochs == 1
    for changes, message in (
        (dict(paradigm="gan"), "Unknown paradigm"),
        (dict(loss={"terms": ensemble_terms}), "needs paradigm='crps_ensemble'"),
        (dict(paradigm="crps_ensemble"), "needs an active 'crps'"),
        (dict(paradigm="crps_ensemble", loss={"terms": {"crps": 1.0, "local_mse": 1.0}}), "drop 'local_mse'"),
        (dict(diffusion={"sigma_min": 0.0}), "diffusion needs"),
    ):
        with pytest.raises(ValueError, match=message):
            cfg.with_changes(**changes)


def test_crps_ensemble_branch_starts_from_the_trunk_and_trains(synthetic_file, tmp_path):
    from Experiment import load_trunk

    cfg = make_cfg(synthetic_file, tmp_path)
    data = build_data(cfg, verbose=False)
    trunk = build_model(cfg, data)
    ens_cfg = cfg.with_changes(paradigm="crps_ensemble", loss={"terms": {"crps": 1.0, "spectral": 0.5}},
                               ensemble={"train_members": 3})
    ens = load_trunk(build_model(ens_cfg, data), trunk.state_dict())

    # The noise weights start at zero: the branch starts out as the trunk.
    w = data.windows(data.train_indices[:2], n_steps=1)
    args = (w["prior"].flatten(1, 2), w["forcing"][:, 0], data.fields["mask"])
    torch.testing.assert_close(ens(*args), trunk(*args))

    module = build_module(ens_cfg, ens, build_losses(ens_cfg, data), data)
    assert module.n_members == 3
    trainer = build_trainer(ens_cfg)
    trainer.fit(module, data.train_dl, data.valid_dl)
    assert torch.isfinite(trainer.callback_metrics["train_crps"])
    noise_weights = ens.tendency_network.enc1.conv.weight[:, -ens_cfg.ensemble.noise_channels:]
    assert noise_weights.abs().sum() > 0  # training switched the noise on

    skill = run_skill_test(ens_cfg, ens, data, members=3)
    members = skill.ocean_heat_content_2d_ens_anom
    assert members.sizes["member"] == 3 and float(members.std("member").max()) > 0
    xr.testing.assert_allclose(skill.ocean_heat_content_2d_pred_mean_anom, members.mean("member"), rtol=1e-4)


def test_diffusion_branch_trains_only_the_denoiser(synthetic_file, tmp_path):
    from Experiment import build_diffusion, build_diffusion_module

    cfg = make_cfg(synthetic_file, tmp_path)
    data = build_data(cfg, verbose=False)
    mean_model = build_model(cfg, data)
    gen_cfg = cfg.with_changes(paradigm="diffusion", diffusion={"sampler_steps": 2, "width_multiplier": 1},
                               window={"rollout_steps": 1})
    diffusion = build_diffusion(gen_cfg, data, mean_model)
    assert float(diffusion.sigma_data) > 0
    frozen = [p.detach().clone() for p in mean_model.parameters()]
    denoiser_before = [p.detach().clone() for p in diffusion.denoiser.parameters()]

    trainer = build_trainer(gen_cfg)
    trainer.fit(build_diffusion_module(gen_cfg, diffusion, data), data.train_dl, data.valid_dl)
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert all(torch.equal(a, b) for a, b in zip(frozen, mean_model.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(denoiser_before, diffusion.denoiser.parameters()))

    sigmas = diffusion.noise_levels("cpu")
    assert sigmas[0] == gen_cfg.diffusion.sigma_max and sigmas[-1] == 0 and len(sigmas) == 3
    skill = run_skill_test(gen_cfg, diffusion, data, members=2)
    members = skill.ocean_heat_content_2d_ens_anom
    assert members.sizes["member"] == 2 and float(members.std("member").max()) > 0
    assert np.isfinite(skill.ocean_heat_content_2d_pred.values[:, data.fields["mask"].numpy() > 0]).all()


def test_intercomparison_scores_and_figures(data_and_cfg):
    from Experiment import (ensemble_scores, intercomparison_summary, meridional_transports, plot_intercomparison,
                            plot_intercomparison_spectra, plot_intercomparison_transports)

    data, cfg = data_and_cfg
    model = build_model(cfg, data)
    skills = {"deterministic": run_skill_test(cfg, model, data),
              "three identical members": run_skill_test(cfg, model, data, members=3)}

    single, triple = (ensemble_scores(s, "ocean_heat_content_2d") for s in skills.values())
    # A deterministic model gives identical members: no spread, and CRPS = MAE of the forecast.
    np.testing.assert_allclose(triple.spread, 0.0, atol=1e-3 * float(triple.rmse_mean.max()))
    np.testing.assert_allclose(triple.crps, single.crps, rtol=1e-4)
    np.testing.assert_allclose(single.rmse_mean, triple.rmse_mean, rtol=1e-4)

    summary = intercomparison_summary(skills, PROGNOSTIC, leads=(1, 12))
    assert list(summary.index.get_level_values("emulator")) == list(skills)
    assert np.isfinite(summary[["rmse/clim_12mo", "acc_12mo", "crps", "global_rms_error"]].values).all()

    figures = [plot_intercomparison(skills, PROGNOSTIC), plot_intercomparison_spectra(skills, PROGNOSTIC)]
    transports = {name: meridional_transports(cfg, data, skill) for name, skill in skills.items()}
    figures.append(plot_intercomparison_transports(transports))
    for fig in figures:
        assert all(np.isfinite(line.get_ydata()).all() for ax in fig.axes for line in ax.lines)
        plt.close(fig)


# =============================================================================
# Resuming an interrupted stage
# =============================================================================

def test_interrupted_training_resumes_from_the_last_epoch(synthetic_file, tmp_path):
    """A stage cut short after epoch 0 carries on at epoch 1, keeping the training log and times of both."""
    from Experiment import prepare_resume, read_metrics, training_minutes

    run_dir = tmp_path / "run"
    cfg = make_cfg(synthetic_file, tmp_path,
                   train=TrainConfig(batch_size=8, max_epochs=1, gpu_check=False, run_dir=str(run_dir)))
    data = build_data(cfg, verbose=False)
    assert prepare_resume(run_dir) is None  # nothing to resume yet
    build_trainer(cfg).fit(build_module(cfg, build_model(cfg, data), build_losses(cfg, data), data),
                           data.train_dl, data.valid_dl)
    last = run_dir / "checkpoints" / "last.ckpt"
    assert last.exists()

    # The "rest of the run": the same stage, two epochs, resumed in a new process.
    longer = cfg.with_changes(train={"max_epochs": 2})
    checkpoint = prepare_resume(run_dir)
    assert checkpoint == last and (run_dir / "metrics_part0.csv").exists()
    model = build_model(longer, data)
    trainer = build_trainer(longer)
    trainer.fit(build_module(longer, model, build_losses(longer, data), data), data.train_dl, data.valid_dl,
                ckpt_path=checkpoint)
    assert trainer.current_epoch == 2  # epoch 1 only was trained here

    metrics = read_metrics(run_dir)
    assert list(metrics["epoch"]) == [0, 1]
    assert metrics[["train_loss", "val_loss"]].notna().all().all()
    assert training_minutes(run_dir) > 0
    assert sorted(json.loads((run_dir / "epoch_seconds.json").read_text())) == ["0", "1"]


def test_read_metrics_keeps_the_latest_value_per_epoch(tmp_path):
    from Experiment import read_metrics

    pd.DataFrame({"epoch": [0, 1, 1], "step": [1, 2, 2], "train_loss": [3.0, 2.0, None]}).to_csv(
        tmp_path / "metrics_part0.csv", index=False)
    pd.DataFrame({"epoch": [1, 2], "step": [3, 4], "train_loss": [1.5, 1.0]}).to_csv(tmp_path / "metrics.csv", index=False)
    merged = read_metrics(tmp_path)
    assert list(merged["epoch"]) == [0, 1, 2]
    assert list(merged["train_loss"]) == [3.0, 1.5, 1.0]  # epoch 1 rerun after the resume wins


# =============================================================================
# Basin heat and freshwater content
# =============================================================================

def _basin_file(path):
    """A basin-id file for the synthetic grid: ids 1-5 in longitude bands, 0 (land) in the first column."""
    ids = np.repeat((np.arange(W) * 5 // W + 1)[None, :], H, axis=0).astype(np.int32)
    ids[:, 0] = 0
    xr.Dataset({"basin": (("yt_ocean", "xt_ocean"), ids)},
               coords={"yt_ocean": np.linspace(-70, 80, H), "xt_ocean": np.linspace(-280, 79, W)}).to_netcdf(path)
    return path


def test_basins_add_up_to_the_global_integral(data_and_cfg, tmp_path):
    from Experiment import basin_anomaly, basin_scores, global_anomaly, load_basins, plot_basin_content

    data, cfg = data_and_cfg
    skill = run_skill_test(cfg, build_model(cfg, data), data, members=2)
    basins = load_basins(_basin_file(tmp_path / "basins.nc"), data.fields["latitude"], data.fields["longitude"])
    assert list(basins.basin.values) == ["Southern Ocean", "Atlantic", "Indian", "Pacific", "Arctic"]
    assert not bool((basins.sum("basin") > 1).any())  # no cell in two basins

    name = "ocean_heat_content_2d"
    per_basin = basin_anomaly(skill, name, basins, "truth")
    covered = basins.any("basin")
    expected = global_anomaly(skill.where(covered), name, "truth")
    np.testing.assert_allclose(per_basin.sum("basin").values, expected.values, rtol=1e-5)
    assert basin_anomaly(skill, name, basins, "ens").sizes["member"] == 2

    scores = basin_scores({"model": skill}, [name], basins)
    assert len(scores) == 5 and np.isfinite(scores["rms_error"]).all()
    # Absolute trend error: zero for the truth itself, whatever its trend.
    truth_as_model = skill.assign({f"{name}_pred_anom": skill[f"{name}_truth_anom"]})
    np.testing.assert_allclose(basin_scores({"t": truth_as_model}, [name], basins)["trend_error_per_decade"], 0.0,
                               atol=1e-6 * float(np.abs(scores["truth_trend_per_decade"]).max()) + 1e-30)
    fig = plot_basin_content({"model": skill}, name, basins)
    assert len([ax for ax in fig.axes if ax.lines]) == 5
    plt.close(fig)


def test_basin_mask_must_match_the_grid(tmp_path):
    from Experiment import load_basins

    with pytest.raises(ValueError, match="the grid is"):
        load_basins(_basin_file(tmp_path / "basins.nc"), np.zeros(H + 1), np.zeros(W))


# =============================================================================
# u-cell to t-cell regridding (extraction)
# =============================================================================

def test_regrid_u_to_t_averages_the_ocean_corners():
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from om2_grid import regrid_u_to_t

    xt, yt = np.arange(-279.5, -275.5), np.array([-60.0, -59.0, -58.0])
    u = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("yu_ocean", "xu_ocean"),
                     coords={"yu_ocean": yt + 0.5, "xu_ocean": xt + 0.5})
    target = xr.Dataset(coords={"yt_ocean": yt, "xt_ocean": xt})
    t = regrid_u_to_t(u, target)
    assert t.dims == ("yt_ocean", "xt_ocean") and np.array_equal(t.xt_ocean, xt)
    # t(1, 1): corners u(1,1)=5, u(1,0)=4, u(0,1)=1, u(0,0)=0
    assert float(t[1, 1]) == 2.5
    # The westernmost column wraps to the easternmost u-column: u(1,0)=4, u(1,3)=7, u(0,0)=0, u(0,3)=3
    assert float(t[1, 0]) == 3.5
    # The southernmost row has only its two northern corners: u(0,1)=1, u(0,0)=0
    assert float(t[0, 1]) == 0.5
    # A land corner is skipped, not propagated as NaN
    u[1, 1] = np.nan
    assert float(regrid_u_to_t(u, target)[1, 1]) == (4 + 1 + 0) / 3


# =============================================================================
# Samudra architecture (baseline)
# =============================================================================

def test_samudra_unet_shapes_and_periodicity():
    from Emulator.samudra_unet import SamudraUNet

    torch.manual_seed(0)
    # Samudra's dilations pad up to 8 cells around the 1/16-resolution middle,
    # so the grid needs at least 8 columns there (the 1-degree grid has 22).
    net = SamudraUNet(8, 2, ch_width=[8, 12, 16, 16], dilation=[1, 2, 4, 8]).eval()
    # Odd grid sizes: pooling drops a row/column, the skips are matched back.
    assert net(torch.randn(2, 8, 31, 141)).shape == (2, 2, 31, 141)
    # Periodic in longitude: shifting the input by a multiple of 16 columns (the
    # pooling factor over four levels) shifts the output by the same amount.
    x = torch.randn(1, 8, 16, 128)
    torch.testing.assert_close(net(torch.roll(x, 16, dims=-1)), torch.roll(net(x), 16, dims=-1), atol=1e-5, rtol=1e-5)


def test_samudra_architecture_trains_in_the_pipeline(synthetic_file, tmp_path):
    cfg = make_cfg(synthetic_file, tmp_path,
                   model=ModelConfig(arch="samudra", samudra_ch_width=[8, 12], samudra_dilation=[1, 2]))
    data = build_data(cfg, verbose=False)
    model = build_model(cfg, data)
    assert type(model.tendency_network).__name__ == "SamudraUNet"
    trainer = build_trainer(cfg)
    trainer.fit(build_module(cfg, model, build_losses(cfg, data), data), data.train_dl, data.valid_dl)
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    skill = run_skill_test(cfg, model, data)
    ocean = data.fields["mask"].numpy() > 0
    assert np.isfinite(skill.ocean_heat_content_2d_pred.values[:, ocean]).all()


@pytest.mark.parametrize(
    "model, message",
    [
        (dict(arch="samudra", samudra_ch_width=[8, 12], samudra_dilation=[1]), "one entry per level"),
        (dict(arch="samudra", samudra_ch_width=[8], samudra_dilation=[1]), "at least 2"),
    ],
)
def test_samudra_config_validation(synthetic_file, tmp_path, model, message):
    with pytest.raises(ValueError, match=message):
        make_cfg(synthetic_file, tmp_path, model=ModelConfig(**model))


def test_diffusion_rollout_training(synthetic_file, tmp_path):
    """[n_free, 1]: the full model runs n_free months freely, then the denoiser learns the next residual."""
    from Experiment import build_diffusion, build_diffusion_module

    cfg = make_cfg(synthetic_file, tmp_path)
    data = build_data(cfg, verbose=False)
    gen_cfg = cfg.with_changes(paradigm="diffusion", window={"rollout_steps": [2, 1]},
                               diffusion={"sampler_steps": 2, "width_multiplier": 1})
    diffusion = build_diffusion(gen_cfg, data, build_model(cfg, data))
    module = build_diffusion_module(gen_cfg, diffusion, data)
    assert module.train_steps == (2, 1)

    t0 = data.train_indices[:2]
    window = module.push_forward(t0, 2)
    truth = data.windows(t0, n_steps=3)
    assert not window["prior"].requires_grad
    assert not torch.allclose(window["prior"][:, -1], truth["target"][:, 1])  # the model's own state, not the truth's
    torch.testing.assert_close(window["target"][:, 0], truth["target"][:, 2])  # the month after the free run

    trainer = build_trainer(gen_cfg)
    trainer.fit(module, data.train_dl, data.valid_dl)
    assert torch.isfinite(trainer.callback_metrics["train_loss"]) and torch.isfinite(trainer.callback_metrics["val_loss"])


def test_diffusion_config_trains_one_step_at_a_time(synthetic_file, tmp_path):
    cfg = make_cfg(synthetic_file, tmp_path)
    with pytest.raises(ValueError, match="one step at a time"):
        cfg.with_changes(paradigm="diffusion", window={"rollout_steps": [1, 2]})


def test_surface_freshwater_flux_closes_the_column_budget():
    """Freshwater content sum(rho dz (S_ref - S) / S_ref), S in g/kg: its tendency equals the flux."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from om2_grid import surface_freshwater_flux

    s_ref, dt = 35.0, 86400.0
    rho_dz = np.array([1025.0 * 10, 1026.0 * 20])           # kg m^-2 per layer
    salt = np.array([34.0, 34.6])                           # g/kg
    fwc = lambda m, s: float((m * (s_ref - s) / s_ref).sum())
    pme, runoff, ice_salt = 2e-5, 1e-6, 3e-7                # kg m^-2 s^-1; ice salt flux in kg of salt
    # The mass flux adds water to the top layer, the salt flux adds salt there.
    mass_after = rho_dz + np.array([(pme + runoff) * dt, 0.0])
    salt_g_after = rho_dz * salt + np.array([1000.0 * ice_salt * dt, 0.0])
    tendency = (fwc(mass_after, salt_g_after / mass_after) - fwc(rho_dz, salt)) / dt
    np.testing.assert_allclose(surface_freshwater_flux(pme, runoff, ice_salt, s_ref), tendency, rtol=1e-6)


# =============================================================================
# Long-term comparison: Samudra-style baseline, Samudra CRPS, safeguards
# =============================================================================

class _NaNModel(torch.nn.Module):
    def __init__(self, n_prognostic):
        super().__init__()
        self.n_prognostic = n_prognostic
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, prior, forcing, mask):
        return prior[:, -self.n_prognostic:] * float("nan") + self.dummy


def test_training_stops_on_a_non_finite_loss(data_and_cfg):
    data, cfg = data_and_cfg
    module = build_module(cfg, _NaNModel(data.n_prognostic), build_losses(cfg, data), data)
    with pytest.raises(FloatingPointError, match="Non-finite training loss"):
        module._step(data.train_indices[:2], 1, "train")


@pytest.mark.parametrize("first_width", [8, 9])
def test_samudra_crps_branch_starts_from_the_deterministic_weights(synthetic_file, tmp_path, first_width):
    """first_width 9: the 5 physical inputs + 4 noise channels equal the first width (as 8 + 4 = 12 at 1 degree)."""
    from Experiment import load_trunk

    cfg = make_cfg(synthetic_file, tmp_path,
                   model=ModelConfig(arch="samudra", samudra_ch_width=[first_width, 12], samudra_dilation=[1, 2]))
    data = build_data(cfg, verbose=False)
    deterministic = build_model(cfg, data).eval()
    ens_cfg = cfg.with_changes(paradigm="crps_ensemble", loss={"terms": {"crps": 1.0, "spectral": 0.5}})
    ensemble = load_trunk(build_model(ens_cfg, data), deterministic.state_dict()).eval()
    w = data.windows(data.train_indices[:2], n_steps=1)
    args = (w["prior"].flatten(1, 2), w["forcing"][:, 0], data.fields["mask"])
    torch.testing.assert_close(ensemble(*args), deterministic(*args))  # noise weights start at zero


def test_unconstrained_baseline_has_no_budget_constraint(synthetic_file, tmp_path):
    from Experiment import ClosureConfig, build_constraint, intercomparison_summary

    cfg = make_cfg(synthetic_file, tmp_path)
    free = cfg.with_changes(loss={"closures": {
        name: dataclasses.replace(c, enforce=False) for name, c in cfg.loss.closures.items()}})
    data = build_data(free, verbose=False)
    assert build_constraint(cfg, data) is not None and build_constraint(free, data) is None
    skill = run_skill_test(free, build_model(free, data), data)

    # Decadal pattern error: 0 for the truth itself.
    name = "ocean_heat_content_2d"
    perfect = skill.assign({f"{name}_pred_mean_anom": skill[f"{name}_truth_anom"]})
    table = intercomparison_summary({"perfect": perfect, "model": skill}, [name], leads=(1,))
    assert table.loc[(name, "perfect"), "decadal_pattern_error"] == pytest.approx(0.0, abs=1e-6)
    assert np.isfinite(table.loc[(name, "model"), "decadal_pattern_error"])


# =============================================================================
# Long repeat-year controls
# =============================================================================

def test_config_load_round_trip(synthetic_file, tmp_path):
    cfg = make_cfg(synthetic_file, tmp_path,
                   window=WindowConfig(n_prior=2, posterior_steps=4, rollout_steps=[1, 2],
                                       rollout_schedule={0: 1, 3: [1, 2]}))
    cfg = cfg.with_changes(paradigm="crps_ensemble", loss={"terms": {"crps": 1.0}})
    cfg.save(tmp_path / "config.json")
    loaded = ExperimentConfig.load(tmp_path / "config.json")
    assert loaded.to_dict() == cfg.to_dict()
    assert loaded.window.rollout_schedule == {0: 1, 3: [1, 2]}  # integer epochs
    assert loaded.loss.closures["heat"].enforce is True

    # Configs saved before a field was retired still load; other unknown fields do not.
    raw = json.loads((tmp_path / "config.json").read_text())
    raw["diffusion"]["pushforward_sampler_steps"] = 4
    raw["data"]["boundary_conditions"] = {}
    raw["model"]["latent_processor"] = None
    raw["model"]["padding_mode"] = "zeros"
    raw["model"]["channels_last"] = True
    (tmp_path / "old.json").write_text(json.dumps(raw))
    assert ExperimentConfig.load(tmp_path / "old.json").to_dict() == cfg.to_dict()
    raw["diffusion"]["not_a_field"] = 1
    (tmp_path / "bad.json").write_text(json.dumps(raw))
    with pytest.raises(TypeError, match="not_a_field"):
        ExperimentConfig.load(tmp_path / "bad.json")


def test_balanced_year_forcing_integrates_to_zero(data_and_cfg):
    from Experiment import balanced_year_forcing

    data, cfg = data_and_cfg
    f = data.fields
    idx = list(range(data.index_of("2001-05"), data.index_of("2001-05") + 12))
    forcing, offsets = balanced_year_forcing(cfg, data, idx)
    c = cfg.data.forcing.index("total_surface_heat_flx")
    assert set(offsets) == {c}
    ocean_area = float(f["area"].sum())
    seconds = f["month_seconds"][idx]
    adjusted_global = f["forcing_global"][idx, c] - offsets[c] * ocean_area
    assert abs(float((adjusted_global * seconds).sum())) < 1e-9 * float((f["forcing_global"][idx, c].abs() * seconds).sum())
    # The z-score change is the physical offset over the std, on ocean cells only.
    ocean = f["mask"] > 0
    change = (forcing[:, c] - f["forcing"][idx, c]) * f["forcing_std"][idx, c]
    torch.testing.assert_close(change[:, ocean], torch.full_like(change[:, ocean], -offsets[c]), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(change[:, ~ocean], torch.zeros_like(change[:, ~ocean]))
    unbalanced, none = balanced_year_forcing(cfg, data, idx, balance=False)
    assert none == {} and torch.equal(unbalanced, f["forcing"][idx].float())


def test_repeat_year_control_returns_to_the_same_global_content_every_year(data_and_cfg):
    from Experiment import plot_long_control_spectra, plot_long_controls, reference_rms, run_repeat_year_control

    data, cfg = data_and_cfg
    f = data.fields
    ds = run_repeat_year_control(cfg, build_model(cfg, data), data, first_month="2001-05", years=10, members=2,
                                 snapshot_years=(1, 10))
    assert ds.sizes["step"] == 120 and ds.sizes["member"] == 2 and ds.sizes["decade"] == 1
    assert ds.attrs["constrained"] == 1 and ds.attrs["balanced"] == 1
    # Balanced forcing + constraint: every April the global anomaly is back at the seed month's.
    seed = data.index_of("2001-04")
    initial = float((f["prognostic"][seed, 0].double() * f["prognostic_std"][seed, 0] * f["area"]).sum())
    aprils = ds["global"].sel(variable="ocean_heat_content_2d").isel(step=slice(11, None, 12))
    scale = float(np.abs(ds["global"]).max())
    np.testing.assert_allclose(aprils.values, initial, atol=1e-4 * scale)
    assert np.isfinite(ds["rms"]).all() and np.isfinite(ds["max_abs_z"]).all()

    reference = {"ocean_heat_content_2d": reference_rms(data, "ocean_heat_content_2d")}
    for fig in (plot_long_controls({"model": ds}, reference), plot_long_control_spectra({"model": ds})):
        assert all(np.isfinite(line.get_ydata()).all() for ax in fig.axes for line in ax.lines)
        plt.close(fig)


def test_repeat_year_control_without_constraint(synthetic_file, tmp_path):
    from Experiment import run_repeat_year_control

    cfg = make_cfg(synthetic_file, tmp_path)
    free = cfg.with_changes(loss={"closures": {
        name: dataclasses.replace(c, enforce=False) for name, c in cfg.loss.closures.items()}})
    data = build_data(free, verbose=False)
    ds = run_repeat_year_control(free, build_model(free, data), data, first_month="2001-05", years=2)
    assert ds.attrs["constrained"] == 0 and ds.attrs["balanced"] == 1
    assert np.isfinite(ds["global"]).all()


def test_seed_spread_and_separation():
    from Experiment import seed_separation, seed_spread

    index = pd.MultiIndex.from_product([["ocean_heat_content_2d"], ["a", "b"]], names=["variable", "emulator"])
    summaries = {
        seed: pd.DataFrame({"members": [10, 10],
                            "crps": [1.0 + 0.1 * k, 2.0 + 0.1 * k],          # a below b in every seed
                            "acc_12mo": [0.5 + 0.1 * k, 0.55 - 0.1 * k]},    # ranges overlap
                           index=index)
        for k, seed in enumerate((42, 43, 44))
    }
    # An emulator in one run only is summarised over that run.
    extra = pd.DataFrame({"members": [1], "crps": [3.0], "acc_12mo": [0.1]},
                         index=pd.MultiIndex.from_tuples([("ocean_heat_content_2d", "c")], names=["variable", "emulator"]))
    summaries[42] = pd.concat([summaries[42], extra])

    spread = seed_spread(summaries)
    assert "members" not in spread.columns.get_level_values(0)
    a = spread.loc[("ocean_heat_content_2d", "a")]
    assert a[("crps", "count")] == 3
    assert a[("crps", "mean")] == pytest.approx(1.1) and a[("crps", "std")] == pytest.approx(0.1)
    assert a[("crps", "min")] == pytest.approx(1.0) and a[("crps", "max")] == pytest.approx(1.2)
    c = spread.loc[("ocean_heat_content_2d", "c")]
    assert c[("crps", "count")] == 1 and np.isnan(c[("crps", "std")])

    table = seed_separation(summaries, "a", "b")
    crps = table.loc[("ocean_heat_content_2d", "crps")]
    assert crps["difference"] == pytest.approx(-1.0) and crps["seeds"] == 3 and crps["separated"]
    acc = table.loc[("ocean_heat_content_2d", "acc_12mo")]
    assert acc["difference"] == pytest.approx(0.15) and not acc["separated"]


# =============================================================================
# Global flux scale and the physical coupler
# =============================================================================

def test_forcing_scale_is_the_area_weighted_rms_of_the_cell_std():
    """One number per flux: sqrt(mean over months of the area-weighted mean of std^2), land ignored."""
    std_values = np.array([[[1.0, 3.0, np.nan]], [[1.0, 3.0, np.nan]]])   # (time 2, lat 1, lon 3), last cell land
    std = xr.Dataset({"flux": (("time", "latitude", "longitude"), std_values)})
    area = xr.DataArray([[1.0, 3.0, 0.0]], dims=("latitude", "longitude"))
    expected = np.sqrt((1.0 * 1 + 9.0 * 3) / 4)
    assert forcing_scale(std, area)["flux"] == pytest.approx(expected)


def test_fields_use_one_scale_per_forcing(data_and_cfg):
    data, _ = data_and_cfg
    ocean = data.fields["mask"] > 0
    for c in range(len(FORCING)):
        scale = data.fields["forcing_std"][:, c][:, ocean]
        assert torch.allclose(scale, scale.flatten()[0].expand_as(scale))


def test_constraint_takes_each_samples_own_flux_totals(data_and_cfg):
    from Experiment import build_constraint

    data, cfg = data_and_cfg
    constraint = build_constraint(cfg, data)
    f = data.fields
    t = data.train_indices[:3]
    previous = f["prognostic"][t]
    pred = previous + 0.3 * torch.randn(previous.shape, generator=torch.Generator().manual_seed(0))
    # The stored ACCESS-OM2 totals passed explicitly: same answer as leaving them out.
    stored = constraint(pred, previous, t, t + 1)
    torch.testing.assert_close(constraint(pred, previous, t, t + 1, f["forcing_global"][t], f["forcing_global"][t + 1]), stored)
    # Other totals: the budget closes against those instead.
    other_previous, other_target = 2.0 * f["forcing_global"][t], -1.0 * f["forcing_global"][t + 1]
    out = constraint(pred, previous, t, t + 1, other_previous, other_target)
    residual, _ = constraint.residual(out, previous, t, t + 1, constraint.budgets[0], other_previous, other_target)
    before, _ = constraint.residual(pred, previous, t, t + 1, constraint.budgets[0], other_previous, other_target)
    assert residual.abs().max() < 1e-4 * before.abs().max()


def _toy_coupler(T=6, H=5, W=7, seed=0):
    """A PhysicalCoupler on a small grid: random atmosphere, sea ice, truth and climatology.
    State variables: 0 = SSS, 1 = SST, 2 = u_surf, 3 = v_surf."""
    from Experiment import PhysicalCoupler
    from Experiment.coupler import ATMOSPHERE, MAX_RECORDS

    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(H, W)
    mask[0, :3] = 0
    cells = int(mask.sum())
    months = [1, 2, 3, 4, 5]                                         # forcing months the coupler has inputs for
    M = len(months)
    # Plausible 3-hourly weather, stored as read_coupler_inputs does: (x - offset) * factor, half precision.
    physical = {
        "tas": 288.0 + 8.0 * torch.randn(M, MAX_RECORDS, cells, generator=g),
        "huss": 0.008 + 0.002 * torch.rand(M, MAX_RECORDS, cells, generator=g),
        "uas": 7.0 * torch.randn(M, MAX_RECORDS, cells, generator=g),
        "vas": 7.0 * torch.randn(M, MAX_RECORDS, cells, generator=g),
        "psl": 101325.0 + 1000.0 * torch.randn(M, MAX_RECORDS, cells, generator=g),
    }
    atmosphere = torch.stack([((physical[name] - offset) * factor) for name, offset, factor in ATMOSPHERE], dim=1).half()
    n_records = torch.tensor([248, 224, 248, 240, 248])
    inputs = {"time_index": torch.tensor(months), "atmosphere": atmosphere, "n_records": n_records,
              "open_water": torch.rand(M, cells, generator=g), "top_cell_mass": torch.full((M, cells), 2382.0)}
    state_mean = torch.zeros(T, 4, H, W)
    state_mean[:, 0] = 35.0                                           # SSS climatology, psu
    state_mean[:, 1] = 288.15                                         # SST climatology, K (as MOM writes it)
    state_std = torch.ones(T, 4, H, W)
    state_std[:, 0] = 0.3
    state_std[:, 1] = 2.0
    state_std[:, 2:] = 0.1                                           # currents, m/s
    true_state_z = torch.randn(T, 4, H, W, generator=g)
    true_fluxes = torch.randn(T, 4, H, W, generator=g) * torch.tensor([50.0, 3e-5, 0.1, 0.1])[:, None, None]
    coupler = PhysicalCoupler(
        inputs, true_state_z, true_fluxes, surface_channels=[1, 2, 3, 0], state_mean=state_mean, state_std=state_std,
        forcing_mean=torch.randn(T, 4, H, W, generator=g), forcing_scale=[10.0, 1e-5, 0.1, 0.1],
        mask=mask, area=torch.rand(H, W, generator=g) + 1.0,
        restoring_target=35.0 + 0.5 * torch.randn(T, H, W, generator=g),
    )
    return coupler, mask, true_state_z, true_fluxes


def test_open_ocean_fluxes_respond_to_the_surface_as_bulk_formulae_should():
    from Experiment import open_ocean_fluxes

    def fluxes(sst=293.15, uas=8.0, u_ocean=0.0):
        t = lambda x: torch.tensor([[[float(x)]]], dtype=torch.float64)       # (B, records, cells)
        return open_ocean_fluxes(t(290.0), t(0.009), t(uas), t(0.0), t(101325.0), t(sst), t(u_ocean), t(0.0))[0, :, 0, 0]

    base = fluxes()
    warm = fluxes(sst=295.15)
    # A warmer sea loses more heat and evaporates more (both fluxes are positive INTO the ocean).
    assert warm[0] < base[0] < 0 and warm[1] < base[1] < 0
    # Large-Yeager magnitudes: a 2 K warmer sea loses ~100 W/m2 more at 8 m/s (latent ~60, sensible ~20,
    # longwave ~11, plus the less stable air's larger transfer coefficients; the code gives 109).
    assert 50.0 < float(base[0] - warm[0]) < 150.0
    # The stress pushes the ocean along the wind, and depends on the wind RELATIVE to the current.
    assert base[2] > 0 and abs(float(base[3])) < 1e-12
    assert 0 < fluxes(u_ocean=1.0)[2] < base[2]
    torch.testing.assert_close(fluxes(uas=0.0, u_ocean=0.0)[2], torch.tensor(0.0, dtype=torch.float64))


def test_open_ocean_fluxes_gradient_is_finite_where_the_stability_parameter_hits_one_sixteenth():
    from Experiment import open_ocean_fluxes

    # A real JRA55-do record (1970) and an emulator surface for which 1 - 16 zeta rounds to 0: with the max taken
    # after the square root, sqrt's infinite gradient at 0 times the max's 0 gave NaN, and one such cell among
    # millions made every weight's gradient NaN (training froze in stage 1 once rollouts went through the coupler).
    t = lambda x: torch.tensor([[x]], dtype=torch.float32)
    atmosphere = [t(x) for x in (274.0601501464844, 0.003898437600582838, -6.48828125, -1.548828125, 96718.75)]
    surface = [t(x).requires_grad_() for x in (272.958740234375, 0.08064328879117966, 0.05757435783743858)]
    fluxes = open_ocean_fluxes(*atmosphere, *surface)
    gradients = torch.autograd.grad(fluxes.sum(), surface)
    assert torch.isfinite(fluxes).all() and all(torch.isfinite(g).all() for g in gradients)


def test_salinity_restoring_is_moms_zero_net_restoring_as_a_freshwater_flux():
    from Experiment import salinity_restoring

    area = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64)
    mass = torch.full((1, 3), 2382.0)
    sss = torch.tensor([[35.0, 35.0, 35.0]])
    target = torch.tensor([[35.0, 35.0, 35.0]])
    torch.testing.assert_close(salinity_restoring(sss, target, mass, area), torch.zeros(1, 3))   # at the target: 0
    torch.testing.assert_close(salinity_restoring(sss + 1.0, target + 1.0, mass, area), torch.zeros(1, 3))
    saltier = salinity_restoring(sss + torch.tensor([[1.0, 0.0, 0.0]]), target, mass, area)
    # 1 psu saltier than the rest: fresh water in, at MOM's rate rho_dzt / (21.28 days x 35 psu) per psu, the rest
    # of the ocean pays for it (zero net over the area).
    rate = 2382.0 / (21.28 * 86400.0 * 35.0)
    torch.testing.assert_close(saltier[0, 0], torch.tensor(rate * 0.75))                  # 1 - area share (1/4)
    torch.testing.assert_close((saltier.double() * area).sum(), torch.tensor(0.0, dtype=torch.float64), atol=1e-12, rtol=0)


def test_coupler_freshens_where_the_emulator_is_saltier_than_access_om2():
    coupler, mask, true_state_z, true_fluxes = _toy_coupler()
    months = torch.tensor([3])
    state = true_state_z[months - 1].clone()
    state[0, 0, 2, 4] += 1.0                                         # one cell's SSS 1 std (0.3 psu) saltier
    change = coupler.fluxes(state, months) - coupler.fluxes(true_state_z[months - 1], months)
    cell = int((coupler.ocean_index == 2 * mask.shape[1] + 4).nonzero())
    assert change[0, 1, cell] > 0                                    # more fresh water into that cell
    assert (change[0, [0, 2, 3]] == 0).all()                         # heat and stress do not depend on SSS
    total = (change[0, 1].double() * coupler.cell_area).sum()
    assert abs(float(total)) < 1e-5 * float((change[0, 1].abs().double() * coupler.cell_area).sum())   # zero net


def test_coupler_takes_access_om2_surface_of_the_same_month_out_of_its_flux():
    """flux = ACCESS-OM2's - B(ACCESS-OM2's surface of that month) + B(the emulator's) + R(the emulator's SSS): on
    ACCESS-OM2's surface of the month itself, ACCESS-OM2's flux plus MOM's restoring. Not lagged: a rest lagged by a
    month would hold ACCESS-OM2's own surface change over the predicted month, which the emulator could read off its
    forcing."""
    from Experiment import salinity_restoring

    coupler, mask, true_state_z, true_fluxes = _toy_coupler()
    months = torch.tensor([2, 5])
    fluxes = coupler.fluxes(true_state_z[months], months)
    expected = true_fluxes[months][:, :, mask > 0].clone()
    sss = (true_state_z[months, 0] * 0.3 + 35.0)[:, mask > 0]          # the toy climatology: 35 psu, std 0.3
    expected[:, 1] += salinity_restoring(sss, coupler.restoring_target[months], coupler.top_cell_mass[coupler.slot[months]],
                                         coupler.cell_area)
    torch.testing.assert_close(fluxes, expected, rtol=1e-5, atol=1e-9)
    # On the surface of the month before, the flux differs by B's change over the month (the explicit step).
    lagged = coupler.fluxes(true_state_z[months - 1], months)
    assert not torch.allclose(lagged, fluxes)


def test_coupler_flux_holds_no_access_om2_salinity():
    """ACCESS-OM2's freshwater flux holds no restoring, so none of ACCESS-OM2's SSS may enter the coupled flux:
    subtracting R(ACCESS-OM2's SSS of the predicted month) handed the emulator a nudge towards the true answer."""
    from Experiment import PhysicalCoupler

    coupler, mask, true_state_z, true_fluxes = _toy_coupler()
    T = true_state_z.shape[0]
    climatology = lambda *values: torch.stack([torch.full(mask.shape, v) for v in values])[None].repeat(T, 1, 1, 1)

    def build(truth):
        inputs = {"time_index": torch.tensor([1, 2, 3, 4, 5]), "atmosphere": coupler.atmosphere,
                  "n_records": coupler.n_records, "open_water": coupler.open_water,
                  "top_cell_mass": coupler.top_cell_mass}
        return PhysicalCoupler(inputs, truth, true_fluxes, surface_channels=[1, 2, 3, 0],
                               state_mean=climatology(35.0, 288.15, 0.0, 0.0), state_std=climatology(0.3, 2.0, 0.1, 0.1),
                               forcing_mean=torch.zeros(T, 4, *mask.shape), forcing_scale=[10.0, 1e-5, 0.1, 0.1],
                               mask=mask, area=torch.ones(*mask.shape),
                               restoring_target=torch.full((T, *mask.shape), 35.0))

    saltier = true_state_z.clone()
    saltier[:, 0] += 2.0                                             # ACCESS-OM2 2 std saltier, every month
    state, months = torch.randn(1, 4, *mask.shape), torch.tensor([3])
    # The freshwater flux the emulator feels from its own state does not depend on ACCESS-OM2's SSS at all.
    torch.testing.assert_close(build(saltier).fluxes(state, months)[:, 1], build(true_state_z).fluxes(state, months)[:, 1])


def test_coupler_ignores_records_past_the_end_of_the_month():
    coupler, mask, true_state_z, _ = _toy_coupler()
    months = torch.tensor([2])                                       # 224 records (February)
    state = true_state_z[months - 1] + 0.5
    before = coupler.fluxes(state, months)
    coupler.atmosphere[1, :, 224:] = 7.0
    torch.testing.assert_close(coupler.fluxes(state, months), before)


def test_coupler_shapes_round_trip_and_gradients():
    coupler, mask, _, _ = _toy_coupler()
    state = torch.randn(2, 4, *mask.shape, requires_grad=True)
    months = torch.tensor([1, 4])
    fluxes = coupler.fluxes(state, months)
    assert fluxes.shape == (2, 4, int(mask.sum()))
    forcing, totals = coupler(state, months)
    assert forcing.shape == (2, 4, *mask.shape) and totals.shape == (2, 4) and totals.dtype == torch.float64
    assert (forcing[:, :, mask == 0] == 0).all()                       # land is 0
    # Undo the z-score: flux = climatology + z x scale.
    back = forcing[:, :, mask > 0] * coupler.forcing_scale[None, :, None] + coupler.forcing_mean[months]
    torch.testing.assert_close(back, fluxes, rtol=1e-4, atol=1e-6)
    # Gradients reach all four surface channels (SST and currents through the bulk formulae, SSS through the
    # salinity restoring).
    forcing.sum().backward()
    assert (state.grad.abs().sum(dim=(0, 2, 3)) > 0).all()
    # A month without inputs is an error, not a silent zero.
    with pytest.raises(KeyError):
        coupler.fluxes(state.detach(), torch.tensor([0, 1]))
    # Samples that share a month (ensemble members) get that month's weather, in any order.
    shared = coupler.fluxes(state[[1, 0, 1]].detach(), torch.tensor([4, 1, 4]))
    torch.testing.assert_close(shared[[1, 0]], fluxes.detach())
    torch.testing.assert_close(shared[2], fluxes[1].detach())
    # The weather stays where read_coupler_inputs put it (host memory on a 32 GB V100): not a buffer, so moving
    # the coupler leaves it where it is, and it is never written into checkpoints.
    assert "atmosphere" not in dict(coupler.named_buffers())
    assert coupler.to(torch.float64).atmosphere.dtype == torch.float16 and coupler.atmosphere.device.type == "cpu"


def test_coupled_rollout_closes_the_budget_with_the_coupled_fluxes():
    from Experiment import GlobalBudgetConstraint, GridScaleDissipation, coupled_rollout

    coupler, mask, _, _ = _toy_coupler()
    T, H, W = 6, *mask.shape
    std = torch.rand(T, H, W) + 0.5
    area = torch.zeros(H * W, dtype=torch.float64)
    area[coupler.ocean_index] = coupler.cell_area                  # the coupler's cell areas on the grid
    area = area.view(H, W)
    constraint = GlobalBudgetConstraint(
        [("heat", 0, 0, 1.0)], {"heat": std}, mean_global=torch.zeros(T, 4), flux_global=torch.zeros(T, 4),
        month_seconds=torch.full((T,), 1e6), area=area, mask=mask,
    )

    class Persist(torch.nn.Module):   # "nothing changes" model, so only the constraint moves the state
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(()))

        def forward(self, prior, forcing, mask):
            return prior[:, -4:] + 0 * self.w

    prior = torch.randn(2, 4, H, W)
    predictions, totals = coupled_rollout(Persist(), coupler, prior, target_indices=[2, 3, 4], initial_index=1,
                                          constraint=constraint, dissipation=GridScaleDissipation(mask, 0.02),
                                          initial_flux_totals=torch.zeros(4), members=2)
    assert predictions.shape == (2, 3, 4, H, W) and totals.shape == (2, 3, 4)
    # Every month the heat content changes by exactly the average of the two months' coupled heat flux.
    area = constraint.ocean_area
    content = [(prior[-1, 0].double() * std[1].double() * area).sum()]
    content += [(predictions[0, k, 0].double() * std[2 + k].double() * area).sum() for k in range(3)]
    flux = [0.0] + totals[0, :, 0].tolist()
    for k in range(3):
        expected = 0.5 * (flux[k] + flux[k + 1]) * 1e6
        assert float(content[k + 1] - content[k]) == pytest.approx(expected, rel=1e-4, abs=1e-6 * max(abs(expected), 1.0))


def test_grid_scale_dissipation():
    from Experiment import GridScaleDissipation

    H, W = 12, 16
    mask = torch.ones(H, W)
    mask[4:7, 5:9] = 0                                    # an island
    mask[0, :] = 0                                        # Antarctica
    d = GridScaleDissipation(mask, 0.02)
    ocean = mask > 0
    # A uniform field is unchanged, and land comes out 0.
    out = d(torch.full((2, 3, H, W), 1.5))
    torch.testing.assert_close(out[..., ocean], torch.full_like(out[..., ocean], 1.5))
    assert (out[..., ~ocean] == 0).all()
    # No flux through coastlines or the edges: the ocean sum of every channel is unchanged.
    z = torch.randn(2, 3, H, W) * mask
    torch.testing.assert_close(d(z).sum(dim=(-2, -1)), z.sum(dim=(-2, -1)), rtol=1e-5, atol=1e-4)
    # Longitude is periodic: a field shifted by a few columns on an all-ocean grid gives the shifted result.
    full = GridScaleDissipation(torch.ones(H, W), 0.02)
    torch.testing.assert_close(full(torch.roll(z, 3, -1)), torch.roll(full(z), 3, -1))
    # Scale-selective: away from the edges a checkerboard is damped by 1 - 8 * 0.02, a smooth wave hardly at all.
    j, i = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    checker = ((-1.0) ** (j + i))[None, None]
    torch.testing.assert_close(full(checker)[..., 2:-2, :], (1 - 8 * 0.02) * checker[..., 2:-2, :])
    wave = torch.cos(2 * torch.pi * i / W)[None, None].float()
    assert (full(wave) - wave).abs().max() < 0.02 * 0.2
    # Unstable strengths are refused.
    with pytest.raises(AssertionError):
        GridScaleDissipation(mask, 0.2)


def test_member_group():
    # 8 GPUs, 8 samples x 4 members: whole samples, as on one node.
    assert member_group(8, 5, 8, 4) == (1, 4, 8, 5)
    # 16 GPUs: pairs of consecutive GPUs share a sample, 2 members each.
    assert member_group(16, 0, 8, 4) == (2, 2, 8, 0)
    assert member_group(16, 7, 8, 4) == (2, 2, 8, 3)
    # Deterministic: 16 samples over 16 GPUs.
    assert member_group(16, 3, 16, 1) == (1, 1, 16, 3)
    # Uneven splits are refused.
    with pytest.raises(ValueError):
        member_group(32, 0, 16, 1)    # 2 GPUs per sample, but 1 member cannot be shared
    with pytest.raises(ValueError):
        member_group(12, 0, 8, 4)


def _gather_members_worker(rank, size, port, x_all, out):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size)
    try:
        # x_all: (B, M, D) the members of B samples; this process holds members [rank * m, (rank + 1) * m).
        b, M, _ = x_all.shape
        m = M // size
        x = x_all[:, rank * m:(rank + 1) * m].reshape(b * m, -1).clone().requires_grad_(True)
        gathered = gather_members(x, m, dist.group.WORLD)
        loss = (gathered.reshape(b, M, -1) * torch.arange(1.0, M + 1)[None, :, None]).pow(2).sum()
        loss.backward()
        out[rank] = (gathered.detach(), x.grad.detach(), loss.detach())
    finally:
        dist.destroy_process_group()


def test_gather_members_matches_one_gpu():
    import socket

    import torch.multiprocessing as mp

    torch.manual_seed(0)
    B, M, D, G = 2, 4, 3, 2
    x_all = torch.randn(B, M, D)
    # One GPU with every member: the reference loss and gradient.
    x_ref = x_all.reshape(B * M, D).clone().requires_grad_(True)
    loss_ref = (x_ref.reshape(B, M, D) * torch.arange(1.0, M + 1)[None, :, None]).pow(2).sum()
    loss_ref.backward()
    # G processes, M / G members each.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = mp.Manager().dict()
    mp.spawn(_gather_members_worker, args=(G, port, x_all, out), nprocs=G)
    m = M // G
    for rank in range(G):
        gathered, grad, loss = out[rank]
        # Every process sees every member, in the same order as one GPU, and the same loss.
        torch.testing.assert_close(gathered, x_all.reshape(B * M, D))
        torch.testing.assert_close(loss, loss_ref.detach())
        # Its members' gradient is the group's sum: G times one GPU's, which data-parallel averaging over G times
        # as many GPUs brings back to one GPU's.
        ref = x_ref.grad.reshape(B, M, D)[:, rank * m:(rank + 1) * m].reshape(B * m, D)
        torch.testing.assert_close(grad, G * ref)
    # No group: unchanged.
    x = torch.randn(4, 3)
    assert gather_members(x, 4, None) is x



# =============================================================================
# The daily data and the flux-form daily step (Experiment.daily)
# =============================================================================

def test_daily_u_to_t_matches_om2_grid():
    from Experiment.daily import u_to_t
    from om2_grid import regrid_u_to_t
    rng = np.random.default_rng(0)
    u = rng.normal(size=(2, 5, 7)).astype(np.float32)
    u[:, 1:3, 2:4] = np.nan                                     # land corners
    da = xr.DataArray(u, dims=("time", "yu_ocean", "xu_ocean"), coords={"yu_ocean": np.arange(5.0), "xu_ocean": np.arange(7.0)})
    target = xr.Dataset(coords={"yt_ocean": np.arange(5.0) - 0.5, "xt_ocean": np.arange(7.0) - 0.5})
    np.testing.assert_allclose(u_to_t(u), regrid_u_to_t(da, target).values, rtol=1e-6, equal_nan=True)


def test_daily_day_of_year_shares_entries_across_leap_years():
    from Experiment.daily import day_of_year
    entries = day_of_year(pd.to_datetime(["2001-01-01", "2001-02-28", "2001-03-01", "2004-02-29", "2004-03-01",
                                          "2001-12-31", "2004-12-31"]))
    assert entries.tolist() == [0, 58, 60, 59, 60, 365, 365]


def test_daily_seasonal_climatology_recovers_a_seasonal_cycle():
    from Experiment.daily import day_of_year, seasonal_climatology
    dates = pd.date_range("1970-01-01", "1999-12-31", freq="D")
    entries = day_of_year(dates)
    phase = (entries + 0.5) / 366
    rng = np.random.default_rng(1)
    amplitude = 1.0 + 0.5 * np.cos(2 * np.pi * phase)          # the noise's std follows the seasons too
    x = (10 + 3 * np.sin(2 * np.pi * phase) + amplitude * rng.normal(size=len(dates)))[:, None]
    mean, std = seasonal_climatology(x, entries)
    table = (np.arange(366) + 0.5) / 366
    # 30 years of noise of std ~1: the 7 fitted coefficients are each uncertain by ~0.015, so allow 0.1.
    np.testing.assert_allclose(mean[:, 0], 10 + 3 * np.sin(2 * np.pi * table), atol=0.1)
    np.testing.assert_allclose(std[:, 0], 1.0 + 0.5 * np.cos(2 * np.pi * table), atol=0.1)


def test_daily_monthly_to_daily_is_linear_between_mid_months():
    from Experiment.daily import monthly_to_daily
    starts = pd.date_range("2001-01-01", periods=3, freq="MS")
    monthly = np.array([[0.0], [31.0], [62.0]], dtype=np.float32)
    dates = pd.date_range("2001-01-01", "2001-03-31", freq="D")
    daily = monthly_to_daily(monthly, starts, dates)[:, 0]
    assert daily[0] == 0.0 and daily[-1] == 62.0                 # flat outside the first and last middles
    assert np.all(np.diff(daily) >= 0)
    middle_jan = dates.get_loc(pd.Timestamp("2001-01-16"))       # noon of 16 Jan = the middle of January
    assert abs(daily[middle_jan] - 0.0) < 1e-5


def _tiny_daily_fields(n_days=10, H=4, W=5):
    mask = torch.ones(H, W)
    mask[0, 0] = 0
    ocean = torch.nonzero(mask.flatten() > 0).squeeze(1)
    cells = len(ocean)
    rng = torch.Generator().manual_seed(0)
    return {
        "ocean_index": ocean,
        "area": (torch.rand(H, W, generator=rng, dtype=torch.float64) + 0.5) * mask,
        "mask": mask,
        "day_of_year": torch.arange(n_days) % 366,
        "state_mean": torch.randn(366, 6, cells, generator=rng) * 10,
        "state_std": torch.rand(366, 6, cells, generator=rng) + 0.5,
    }


def test_daily_flux_form_step_closes_the_global_budget_exactly():
    import torch.nn as nn
    from Experiment.daily import DAY_SECONDS, FluxFormStep

    class RandomChange(nn.Module):
        n_prognostic = 6
        def forward(self, prior, forcing, mask):
            return prior[:, -6:] + torch.randn_like(prior[:, -6:])

    fields = _tiny_daily_fields()
    step = FluxFormStep(RandomChange(), fields, torch.randn(366, 2, len(fields["ocean_index"])) * 50).double()
    B, cells = 3, len(fields["ocean_index"])
    prior = torch.randn(B, 12, 4, 5, dtype=torch.float64)
    days = torch.tensor([3, 5, 7])
    flux_previous, flux_next = torch.randn(B, 2, cells) * 100, torch.randn(B, 2, cells) * 100
    out = step(prior, torch.zeros(B, 4, 4, 5, dtype=torch.float64), fields["mask"], days, flux_previous, flux_next)
    area = fields["area"].flatten()[fields["ocean_index"]]
    before = (step.column_physical(step.at_ocean(prior[:, -6:][:, :2]), days - 1) * area).sum(-1)
    after = (step.column_physical(step.at_ocean(out[:, :2]), days) * area).sum(-1)
    flux = (DAY_SECONDS * 0.5 * (flux_previous + flux_next).double() * area).sum(-1)
    np.testing.assert_allclose((after - before).numpy(), flux.numpy(), rtol=1e-5)
    # The surface channels are the network's own.
    assert out[:, 2:].abs().sum() > 0


def test_daily_training_rollout_scores_only_whole_months():
    import torch.nn as nn
    from Experiment.daily import FluxFormStep, daily_training_rollout

    class RandomChange(nn.Module):
        n_prognostic = 6
        def forward(self, prior, forcing, mask):
            return prior[:, -6:] + 0.1 * torch.randn_like(prior[:, -6:])

    class FakeCoupler:
        # Months of 31, 28 and 11 days; zero fluxes.
        day_month = torch.cat([torch.full((31,), 0), torch.full((28,), 1), torch.full((11,), 2)])
        mask = torch.ones(4, 5)
        def __call__(self, state, days):
            cells = 19
            return torch.zeros(len(days), 4, 4, 5, dtype=state.dtype), torch.zeros(len(days), 4, cells, dtype=state.dtype)
        def to_grid(self, x):
            full = x.new_zeros(x.shape[0], x.shape[1], 20)
            return full.index_copy(-1, self.ocean_index, x).view(x.shape[0], x.shape[1], 4, 5)

    fields = _tiny_daily_fields(n_days=70)
    step = FluxFormStep(RandomChange(), fields, torch.randn(366, 2, len(fields["ocean_index"])) * 50).double()
    coupler = FakeCoupler()
    coupler.mask = fields["mask"].double()
    coupler.ocean_index = fields["ocean_index"]
    prior = torch.randn(2, 12, 4, 5, dtype=torch.float64)
    history = torch.randn(2, 60, 6, 19, dtype=torch.float64)
    # Row 0 scores days 31..58: all of month 1. Row 1 scores days 33..60: part of month 1, 2 days of month 2.
    preds, monthly, months, whole = daily_training_rollout(step, coupler, prior, history, torch.tensor([31, 33]), 0, 28)
    assert preds.shape == (2, 28, 6, 4, 5)
    assert months.tolist() == [[1, 2], [1, 2]]
    assert whole.tolist() == [[True, False], [False, False]]
    days = torch.arange(31, 59)
    columns = torch.stack([step.column_physical(step.at_ocean(preds[0, k, :2][None]), days[k:k + 1])[0] for k in range(28)])
    torch.testing.assert_close(monthly[0, 0], columns.mean(0))
    # Gradients reach the prior through the recomputed scored steps (no free steps: those run without gradients).
    prior.requires_grad_(True)
    preds, monthly, _, _ = daily_training_rollout(step, coupler, prior, history, torch.tensor([31, 33]), 0, 3)
    monthly.sum().backward()
    assert torch.isfinite(prior.grad).all() and prior.grad.abs().sum() > 0


def test_daily_memory_is_two_30_day_means_then_the_latest_two_days():
    from Experiment.daily import MEMORY_DAYS, advance_history, network_prior
    fields = _tiny_daily_fields()
    ocean = fields["ocean_index"]

    def to_grid(x):
        full = x.new_zeros(x.shape[0], x.shape[1], 20)
        return full.index_copy(-1, ocean, x).view(x.shape[0], x.shape[1], 4, 5)

    at_ocean = lambda x: x.flatten(2).index_select(-1, ocean)
    # Day k of the history holds the value k everywhere; the latest two days hold 100 and 101.
    history = torch.arange(MEMORY_DAYS, dtype=torch.float64)[None, :, None, None].expand(1, MEMORY_DAYS, 6, 19).clone()
    state = torch.cat([to_grid(torch.full((1, 6, 19), 100.0, dtype=torch.float64)),
                       to_grid(torch.full((1, 6, 19), 101.0, dtype=torch.float64))], dim=1)
    x = at_ocean(network_prior(state, history, to_grid))[0]                       # (24, cells)
    np.testing.assert_allclose(x[:6].numpy(), 14.5)                               # mean of days 0..29
    np.testing.assert_allclose(x[6:12].numpy(), 44.5)                             # mean of days 30..59
    np.testing.assert_allclose(x[12:18].numpy(), 100.0)
    np.testing.assert_allclose(x[18:].numpy(), 101.0)
    # One day on: the oldest day drops out, the older of the latest two joins.
    later = advance_history(history, state, at_ocean, 6)
    assert later.shape == history.shape
    np.testing.assert_allclose(later[0, 0].numpy(), 1.0)
    np.testing.assert_allclose(later[0, -1].numpy(), 100.0)


def test_daily_ice_ocean_stress_is_cices_drag_on_access_om2s_own_velocities():
    from Experiment.daily import ice_ocean_stress, t_to_u
    aice = np.array([1.0, 0.0, 0.5], dtype=np.float32)
    zero = np.zeros(3, dtype=np.float32)
    tau_x, tau_y = ice_ocean_stress(aice, zero, zero, np.full(3, 0.1, dtype=np.float32), zero)
    assert tau_x[0] < 0 and tau_x[1] == 0 and np.abs(tau_y).max() == 0       # ocean faster than the ice: slowed
    np.testing.assert_allclose(tau_x[0], -1026 * 0.00536 * 0.1 * 0.1, rtol=1e-5)
    np.testing.assert_allclose(tau_x[2], 0.5 * tau_x[0], rtol=1e-6)
    # t_to_u: the mean of the four t-cells around each u-cell (its north-east corner), longitude periodic.
    field = np.arange(12, dtype=np.float32).reshape(3, 4)
    u = t_to_u(field)
    np.testing.assert_allclose(u[0, 0], (0 + 1 + 4 + 5) / 4)
    np.testing.assert_allclose(u[0, 3], (3 + 0 + 7 + 4) / 4)                     # wraps round in longitude
    np.testing.assert_allclose(u[2, 1], (9 + 10) / 2)                            # top row: its two t-cells


# ---------------------------------------------------------------------------------------------------------------
# The native (1.5-h) emulator
# ---------------------------------------------------------------------------------------------------------------

def test_native_jra_record_is_held_over_both_steps_it_covers():
    # libaccessom2 updates the forcing every 3 h and holds it: step k of a day takes the day's record k // 2.
    from Experiment.native import STEPS_PER_DAY, jra_record
    month_starts = torch.tensor([0, 31 * STEPS_PER_DAY])                     # January, February 1970
    month, record = jra_record(torch.tensor([0, 1, 2, 3, 31 * STEPS_PER_DAY - 1, 31 * STEPS_PER_DAY, 31 * STEPS_PER_DAY + 3]), month_starts)
    assert month.tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert record.tolist() == [0, 0, 1, 1, 31 * 8 - 1, 0, 1]


def test_native_normalisation_basis_fits_a_seasonal_and_diurnal_cycle_exactly():
    from Experiment.native import N_BASIS, STEPS_PER_DAY, basis
    steps = torch.arange(0, 365 * STEPS_PER_DAY * 2, 7)
    b = basis(steps)
    assert b.shape == (len(steps), N_BASIS)
    t = (steps.double() + 0.5) / STEPS_PER_DAY
    year, day = 2 * np.pi * t / 365.2425, 2 * np.pi * t
    y = 3 + torch.cos(year) + (1 + 0.5 * torch.sin(year)) * torch.sin(day)   # a summer-stronger diurnal cycle
    coefficients = torch.linalg.lstsq(b, y[:, None]).solution
    assert float((b @ coefficients - y[:, None]).abs().max()) < 1e-8


def test_native_restoring_target_is_the_month_at_mid_month_and_linear_between():
    from Experiment.native import STEP_SECONDS, STEPS_PER_DAY, Grid
    grid = Grid.__new__(Grid)
    grid.restore_target = np.arange(12, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.float32)
    # 16 January 1970 12:00 is the middle of January: the step whose centre is there.
    middle_january = int(15.5 * 86400 / STEP_SECONDS - 0.5)
    np.testing.assert_allclose(grid.restoring_target([middle_january])[0], 0.0, atol=0.02)   # 45 min off the middle
    # half way between the middles of January and February
    between = int((15.5 + 14.75) * STEPS_PER_DAY)
    np.testing.assert_allclose(grid.restoring_target([between])[0], 0.5, atol=0.01)


def test_partial_conv_fold_sign_flips_vector_inputs_across_the_fold_only():
    """fold_sign -1 changes only the outputs whose window reaches over the fold, and turns a vector component that
    reverses across the fold (x(top, i) = -x(top, n-1-i), the same physical flow) into a continuous one."""
    from Emulator import PartialConv2d

    torch.manual_seed(0)
    plain = PartialConv2d(2, 3, kernel_size=3, padding=1)
    flipped = PartialConv2d(2, 3, kernel_size=3, padding=1, fold_sign=[1.0, -1.0])
    flipped.load_state_dict(plain.state_dict())
    x, mask = torch.randn(1, 2, H, W), torch.ones(1, 1, H, W)
    a, b = plain(x, mask)[0], flipped(x, mask)[0]
    torch.testing.assert_close(a[..., :-1, :], b[..., :-1, :])        # every row but the top is unchanged
    assert not torch.allclose(a[..., -1, :], b[..., -1, :])
    scalar_only = x.clone()
    scalar_only[:, 1] = 0                                              # nothing in the flipped channel: no change
    torch.testing.assert_close(plain(scalar_only, mask)[0], flipped(scalar_only, mask)[0])


def test_native_dissipation_exchanges_across_the_fold_and_keeps_scalar_sums():
    from Experiment.native import NativeDissipation

    d = NativeDissipation(torch.ones(4, 8), 0.05)
    z = torch.zeros(1, 6, 4, 8)
    z[0, 2, -1, 1] = 1.0                       # SST at top-row cell 1: its fold neighbour is cell 8 - 1 - 1 = 6
    z[0, 4, -1, 1] = 1.0                       # u there: changes sign across the fold
    z[0, 0] = torch.randn(4, 8)                # a column: never diffused
    out = d(z)
    assert out[0, 2, -1, 6] == pytest.approx(0.05)
    assert out[0, 4, -1, 6] == pytest.approx(-0.05)
    assert out[0, 2, -1, 1] == pytest.approx(1 - 4 * 0.05)     # east, west, south and fold neighbours
    assert float(out[0, 2].sum()) == pytest.approx(1.0)        # symmetric exchange: the sum is kept
    torch.testing.assert_close(out[:, :2], z[:, :2])
