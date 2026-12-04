"""
Every figure of the paper, and the numbers its text quotes, from one free-run ensemble (Experiment.native_freerun):
the same command makes the pilot's figures and, at the end, the fully trained network's.

    python paper/figures.py RUN_DIR OUT_DIR                     (RUN_DIR: member_*.pt and accessom2.pt)
    python paper/figures.py --convergence OUT_DIR RUN_DIR...    (the headline numbers against training steps)

OUT_DIR gets fig_*.png (300 dpi) and numbers.csv (name, value, units: the text's numbers, never typed by hand).
"""

import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from Experiment import native as nat                     # noqa: E402
from Experiment import native_pool as pool               # noqa: E402

DPI = 300
OLD_LEAK_W_M2 = -0.9            # the monthly-step emulator's global net heat flux bias (the coupler leakage)
SECONDS_PER_YEAR = 365.25 * 86400
EMULATOR, OM2, MEMBERS = "#c4462f", "#1f1f1f", "#e8a597"
DIVERGING, SEQUENTIAL = "RdBu_r", "viridis"
INDICES = {      # name: (lat_min, lat_max, lon_min, lon_max), degrees east 0-360
    "Nino3.4": (-5, 5, 190, 240),
    "North Atlantic (0-60N)": (0, 60, 280, 360),
    "Southern Ocean (50-65S)": (-65, -50, 0, 360),
}
FIELDS = {2: ("SST", "degC"), 3: ("SSS", "psu"), 0: ("Heat content", "GJ/m2")}


# =========================================================================================================
# Loading
# =========================================================================================================

class Run:
    """An ensemble and ACCESS-OM2 over the same days and months."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        files = sorted(self.dir.glob("member_*.pt"))
        members = [torch.load(f, weights_only=False) for f in files]
        truth = torch.load(self.dir / "accessom2.pt", weights_only=False)
        self.network = members[0].get("network", "")
        self.astray = np.array([m["astray_day"] for m in members])
        keep = self.astray < 0
        self.n_members, self.n_astray = len(members), int((~keep).sum())
        self.daily = np.stack([m["daily"].numpy() for m, k in zip(members, keep) if k])          # (M, days, 8)
        self.monthly = np.stack([m["monthly"].numpy() for m, k in zip(members, keep) if k])      # (M, months, 8, N)
        self.truth_daily, self.truth_monthly = truth["daily"].numpy(), truth["monthly"].numpy()
        self.months = members[0]["months"]
        self.first_day = members[0]["first_day"]
        self.years = 1970 + (self.first_day + np.arange(self.daily.shape[1])) / 365.2425
        self.month_years = self.months.astype(int) / 12 + 1970 + 1 / 24
        grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
        self.mask, self.cells, self.area = grid.mask, grid.ocean_cells, grid.area
        with xr.open_dataset(pool.GRID_PATH) as g:
            self.lat = g["geolat_t"].values.ravel()[self.cells]
            self.lon = g["geolon_t"].values.ravel()[self.cells] % 360
            self.lat2d, self.lon2d = g["geolat_t"].values, g["geolon_t"].values

    def to_map(self, x):
        out = np.full(self.mask.size, np.nan)
        out[self.cells] = x
        return out.reshape(self.mask.shape)

    def region(self, box):
        la0, la1, lo0, lo1 = box
        return (self.lat >= la0) & (self.lat <= la1) & (self.lon >= lo0) & (self.lon <= lo1)

    def index(self, monthly, box, field=2):
        """Area-mean of a field over a box: (..., months)."""
        r = self.region(box)
        w = self.area[r] / self.area[r].sum()
        return (monthly[..., field, :][..., r] * w).sum(-1)


def anomalies(x, axis=-1):
    """Monthly series minus their calendar-month climatology and linear trend (along axis, months)."""
    x = np.moveaxis(x, axis, -1)
    n = x.shape[-1] - x.shape[-1] % 12
    x = x[..., :n]
    clim = x.reshape(*x.shape[:-1], n // 12, 12).mean(-2)
    a = x - np.tile(clim, n // 12)
    t = np.arange(n) - (n - 1) / 2
    a = a - (a * t).sum(-1, keepdims=True) / (t * t).sum() * t
    return np.moveaxis(a, -1, axis)


def trend_per_decade(years, y):
    return np.polyfit(years, y, 1)[0] * 10


# =========================================================================================================
# Figures
# =========================================================================================================

def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig_global(run, out, numbers):
    """Global heat and salt content, SST and SSS: every member, the ensemble mean and ACCESS-OM2."""
    panels = [(0, "Heat content anomaly", 1e-22, "10^22 J"), (1, "Salt content anomaly", 1e-15, "10^15 psu kg"),
              (2, "Global mean SST", 1, "degC"), (3, "Global mean SSS", 1, "psu")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 9), sharex=True)
    for ax, (k, title, scale, units) in zip(axes, panels):
        ref = run.truth_daily[0, k] if k < 2 else 0
        for m in run.daily:
            ax.plot(run.years, (m[:, k] - ref) * scale, color=MEMBERS, lw=0.4, alpha=0.5)
        ax.plot(run.years, (run.daily[:, :, k].mean(0) - ref) * scale, color=EMULATOR, lw=1.5, label="Emulator (ensemble mean)")
        ax.plot(run.years, (run.truth_daily[:, k] - ref) * scale, color=OM2, lw=1.2, label="ACCESS-OM2")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel(units)
        name = ["heat_content", "salt_content", "sst", "sss"][k]
        t_em = trend_per_decade(run.years, run.daily[:, :, k].mean(0) * scale)
        t_om = trend_per_decade(run.years, run.truth_daily[:, k] * scale)
        numbers += [(f"trend_{name}_emulator", t_em, f"{units}/decade"), (f"trend_{name}_accessom2", t_om, f"{units}/decade")]
    axes[0].legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("Year")
    save(fig, out, "fig_global")


def fig_flux_bias(run, out, numbers):
    """The coupler leakage test: annual-mean global net heat and freshwater flux, emulator minus ACCESS-OM2."""
    n = run.daily.shape[1] // 365 * 365
    years = run.years[:n].reshape(-1, 365).mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, k, scale, units, title in ((axes[0], 6, 1, "W/m2", "Net heat flux"),
                                       (axes[1], 7, SECONDS_PER_YEAR, "kg/m2/yr", "Freshwater flux")):
        diff = (run.daily[:, :n, k] - run.truth_daily[None, :n, k]).reshape(len(run.daily), -1, 365).mean(-1) * scale
        for d in diff:
            ax.plot(years, d, color=MEMBERS, lw=0.5)
        ax.plot(years, diff.mean(0), color=EMULATOR, lw=1.5, label="Native-step emulator")
        if k == 6:
            ax.axhline(OLD_LEAK_W_M2, color="0.5", ls="--", lw=1, label="Monthly-step emulator (leakage)")
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set_title(f"{title}: emulator minus ACCESS-OM2", loc="left", fontsize=10)
        ax.set_ylabel(units)
        ax.set_xlabel("Year")
        numbers.append((f"flux_bias_{'heat' if k == 6 else 'freshwater'}", float(diff.mean()), units))
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, out, "fig_flux_bias")


def map_panel(fig, ax, run, values, title, cmap, vmax=None, vmin=None):
    m = run.to_map(values)
    if vmax is None:
        vmax = np.nanpercentile(np.abs(m), 98)
        vmin = -vmax
    im = ax.pcolormesh(run.lon2d, run.lat2d, m, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8)


def fig_mean_bias(run, out, numbers):
    """Time-mean bias of the ensemble mean: SST, SSS, heat content."""
    fig, axes = plt.subplots(3, 1, figsize=(7, 10))
    for ax, (k, (name, units)) in zip(axes, FIELDS.items()):
        scale = 1e-9 if k == 0 else 1
        bias = (run.monthly[:, :, k].mean((0, 1)) - run.truth_monthly[:, k].mean(0)) * scale
        map_panel(fig, ax, run, bias, f"{name} bias, emulator minus ACCESS-OM2 ({units})", DIVERGING)
        w = run.area / run.area.sum()
        numbers.append((f"rms_bias_{name.replace(' ', '_').lower()}", float(np.sqrt((bias ** 2 * w).sum())), units))
    save(fig, out, "fig_mean_bias")


def fig_seasonal(run, out, numbers):
    """The seasonal cycle of SST: its amplitude (half the range of the monthly climatology) in ACCESS-OM2 and the ratio."""
    n = run.monthly.shape[1] // 12 * 12
    clim_em = run.monthly[:, :n, 2].reshape(len(run.monthly), -1, 12, run.monthly.shape[-1]).mean((0, 1))
    clim_om = run.truth_monthly[:n, 2].reshape(-1, 12, run.truth_monthly.shape[-1]).mean(0)
    amp_em, amp_om = (np.ptp(c, 0) / 2 for c in (clim_em, clim_om))
    fig, axes = plt.subplots(2, 1, figsize=(7, 7))
    map_panel(fig, axes[0], run, amp_om, "SST seasonal amplitude, ACCESS-OM2 (degC)", SEQUENTIAL, vmin=0, vmax=np.percentile(amp_om, 98))
    map_panel(fig, axes[1], run, np.log2(amp_em / np.maximum(amp_om, 1e-3)), "log2 amplitude ratio, emulator / ACCESS-OM2",
              DIVERGING, vmin=-1, vmax=1)
    numbers.append(("seasonal_amplitude_ratio_sst", float(np.median(amp_em / np.maximum(amp_om, 1e-3))), "median ratio"))
    save(fig, out, "fig_seasonal")


def fig_variability(run, out, numbers):
    """Interannual variability: the std of monthly SST anomalies (seasonal cycle and trend removed), and intrinsic
    variability: the members' spread about the ensemble mean as a fraction of the total."""
    a_em = anomalies(run.monthly[:, :, 2], axis=1)                      # (M, months, N)
    a_om = anomalies(run.truth_monthly[:, 2], axis=0)
    std_om, std_em = a_om.std(0), a_em.std(1).mean(0)
    spread = (a_em - a_em.mean(0)).std((0, 1)) * np.sqrt(len(a_em) / max(len(a_em) - 1, 1))
    fig, axes = plt.subplots(3, 1, figsize=(7, 10))
    vmax = np.percentile(std_om, 98)
    map_panel(fig, axes[0], run, std_om, "Interannual SST std, ACCESS-OM2 (degC)", SEQUENTIAL, vmin=0, vmax=vmax)
    map_panel(fig, axes[1], run, np.log2(std_em / np.maximum(std_om, 1e-3)), "log2 std ratio, emulator / ACCESS-OM2", DIVERGING, vmin=-1, vmax=1)
    map_panel(fig, axes[2], run, (spread / np.maximum(std_em, 1e-3)) ** 2, "Intrinsic fraction of variance (ensemble spread)",
              SEQUENTIAL, vmin=0, vmax=1)
    w = run.area / run.area.sum()
    numbers += [("interannual_std_ratio_sst", float(np.median(std_em / np.maximum(std_om, 1e-3))), "median ratio"),
                ("intrinsic_fraction_sst", float(((spread / np.maximum(std_em, 1e-3)) ** 2 * w).sum()), "area mean")]
    save(fig, out, "fig_variability")


def fig_indices(run, out, numbers):
    """Regional SST indices (anomalies): members, ensemble mean, ACCESS-OM2; and their power spectra."""
    fig, axes = plt.subplots(len(INDICES), 2, figsize=(11, 2.8 * len(INDICES)), gridspec_kw={"width_ratios": [3, 1]})
    for row, (name, box) in zip(axes, INDICES.items()):
        em = anomalies(run.index(run.monthly, box), axis=1)
        om = anomalies(run.index(run.truth_monthly, box), axis=0)
        t = run.month_years[:em.shape[1]]
        for m in em:
            row[0].plot(t, m, color=MEMBERS, lw=0.4, alpha=0.6)
        row[0].plot(t, em.mean(0), color=EMULATOR, lw=1.4, label="Emulator (ensemble mean)")
        row[0].plot(t, om, color=OM2, lw=1.1, label="ACCESS-OM2")
        r = np.corrcoef(em.mean(0), om)[0, 1]
        row[0].set_title(f"{name} SST anomaly (degC); correlation {r:.2f}", loc="left", fontsize=9)
        f = np.fft.rfftfreq(em.shape[1], 1 / 12)[1:]
        p_em = (np.abs(np.fft.rfft(em, axis=1)) ** 2).mean(0)[1:]
        p_om = (np.abs(np.fft.rfft(om)) ** 2)[1:]
        row[1].loglog(f, p_em, color=EMULATOR, lw=1)
        row[1].loglog(f, p_om, color=OM2, lw=1)
        row[1].set_xlabel("cycles/year", fontsize=8)
        key = re.sub(r"\W+", "_", name).strip("_").lower()
        numbers += [(f"index_correlation_{key}", float(r), ""), (f"index_std_ratio_{key}", float(em.std(1).mean() / om.std()), "")]
    axes[0, 0].legend(frameon=False, fontsize=8)
    save(fig, out, "fig_indices")


def fig_skill(run, out, numbers):
    """Error against lead time (months): the members and their mean, against anomaly persistence (ACCESS-OM2's
    first-month anomaly on its climatology) and climatology (ACCESS-OM2's calendar-month means over the run)."""
    w = run.area / run.area.sum()
    n = run.truth_monthly.shape[0]
    clim = run.truth_monthly[:n // 12 * 12].reshape(-1, 12, *run.truth_monthly.shape[1:]).mean(0)
    lead = np.arange(n) + 1
    fig, axes = plt.subplots(1, len(FIELDS), figsize=(13, 3.5))
    for ax, (k, (name, units)) in zip(axes, FIELDS.items()):
        scale = 1e-9 if k == 0 else 1
        truth = run.truth_monthly[:, k]
        def rmse(x):
            return np.sqrt((((x - truth) * scale) ** 2 * w).sum(-1))
        members = np.stack([rmse(m[:, k]) for m in run.monthly])
        ax.plot(lead, members.mean(0), color=MEMBERS, lw=1, label="Emulator members (mean RMSE)")
        ax.plot(lead, rmse(run.monthly[:, :, k].mean(0)), color=EMULATOR, lw=1.5, label="Emulator ensemble mean")
        ax.plot(lead, rmse(clim[np.arange(n) % 12, k] + truth[:1] - clim[:1, k]), color="0.5", ls="--", lw=1,
                label="Anomaly persistence")
        ax.plot(lead, rmse(clim[np.arange(n) % 12, k]), color="0.5", ls=":", lw=1.2, label="Climatology")
        ax.set_xscale("log")
        ax.set_title(f"{name} RMSE ({units})", loc="left", fontsize=10)
        ax.set_xlabel("Lead (months)")
        numbers.append((f"rmse_{name.replace(' ', '_').lower()}_final_year", float(members[:, -12:].mean()), units))
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, out, "fig_skill")


def write_numbers(run, out, numbers):
    numbers = [("members", run.n_members, ""), ("members_astray", run.n_astray, ""),
               ("years", float(run.years[-1] - run.years[0] + 1 / 365), "")] + numbers
    with open(out / "numbers.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "value", "units"])
        writer.writerows(numbers)


def make_all(run_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    run = Run(run_dir)
    numbers = []
    for fig in (fig_global, fig_flux_bias, fig_mean_bias, fig_seasonal, fig_variability, fig_indices, fig_skill):
        fig(run, out, numbers)
        print(f"{fig.__name__} done", flush=True)
    write_numbers(run, out, numbers)
    return numbers


def convergence(out, run_dirs):
    """The headline numbers of each run directory (named ..._updatesNNNNN) against training steps."""
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for d in run_dirs:
        steps = int(re.search(r"updates(\d+)", str(d)).group(1))
        with open(Path(d) / "figures" / "numbers.csv") as f:
            for row in csv.DictReader(f):
                table.setdefault(row["name"], {})[steps] = float(row["value"])
    names = [n for n in table if n.startswith(("trend_", "flux_bias", "rms_bias", "interannual", "intrinsic", "index_corr", "rmse_"))]
    cols = 4
    fig, axes = plt.subplots((len(names) + cols - 1) // cols, cols, figsize=(14, 2.4 * ((len(names) + cols - 1) // cols)))
    for ax, name in zip(axes.flat, names):
        steps = sorted(table[name])
        ax.plot(steps, [table[name][s] for s in steps], "o-", color=EMULATOR, ms=4)
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.supxlabel("Gradient steps")
    save(fig, out, "fig_convergence")


if __name__ == "__main__":
    if sys.argv[1] == "--convergence":
        convergence(Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
    else:
        make_all(Path(sys.argv[1]), Path(sys.argv[2]))
