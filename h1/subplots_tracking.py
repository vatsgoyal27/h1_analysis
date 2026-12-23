import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lsr import lsr_correction as lcor
from gauss import func, auto_fit

# load csvs
d_gnd = pd.read_csv("CALGND.csv", header=None)
d_sky = pd.read_csv("CALSKY.csv", header=None)
calgnd = d_gnd.iloc[0, 6:].to_numpy(dtype=float)
calsky = d_sky.iloc[0, 6:].to_numpy(dtype=float)

lons = [30, 40, 50, 60, 70, 80, 85]
raw_db = []
dts = []

for l in lons:
    df = pd.read_csv("LON" + str(l) + ".csv", header=None)
    row = df.iloc[0]
    raw_db.append(row.iloc[6:].to_numpy(dtype=float))
    t = pd.to_datetime(str(row[0]) + " " + str(row[1])) - pd.Timedelta("5h30min")
    dts.append(t.to_pydatetime())

# freq and velocity
f = 1419.5 + 0.00390625 * np.arange(512)
fo = 1420.406
c = 3e8
vel_kmps = c * (1 - f / fo) / 1e3
flat = (f < 1420.1) | (f > 1420.9)
vo = 220  # kmps

Ts = 5
Tg = 300

Pg = 10 ** (calgnd[:512] / 10)
Ps = 10 ** (calsky[:512] / 10)
Tr = (Ps * Tg - Ts * Pg) / (Pg - Ps)

# fit line across HI region
hi = (f > 1420.2) & (f < 1420.7)
poly = np.polyfit(f[~hi], Tr[~hi], 1)
Tfit = Tr.copy()
Tfit[hi] = poly[0] * f[hi] + poly[1]

# calibrate each scan
Ts_list = []
for i in range(len(lons)):
    Psrc = 10 ** (raw_db[i][:512] / 10)
    t_src = (Tg + Tfit) * Psrc / Pg - Tfit
    t_sub = t_src - np.median(t_src[flat])
    Ts_list.append(t_sub)

# unpack so other scripts can do tr.T30, tr.v30, etc.
t30, T30 = None, Ts_list[0]
t40, T40 = None, Ts_list[1]
t50, T50 = None, Ts_list[2]
t60, T60 = None, Ts_list[3]
t70, T70 = None, Ts_list[4]
t80, T80 = None, Ts_list[5]
t85, T85 = None, Ts_list[6]
dt30, dt40, dt50, dt60, dt70, dt80, dt85 = dts


def plot_subplots_grid(
    n_items,
    draw_fn,
    suptitle,
    filename,
    xlabel,
    ylabel,
    ncols=2,
    sharex=True,
    sharey=False,
):
    nrows = int(np.ceil(n_items / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.2 * ncols, 3.0 * nrows), sharex=sharex, sharey=sharey
    )
    axes_arr = np.atleast_1d(axes).ravel()

    for i in range(n_items):
        draw_fn(axes_arr[i], i)
        axes_arr[i].set_ylabel(ylabel)
        axes_arr[i].grid(True, alpha=0.3)

    for j in range(n_items, len(axes_arr)):
        axes_arr[j].set_visible(False)

    for i in range(n_items):
        row_idx = i // ncols
        if row_idx == nrows - 1 or (i + ncols >= n_items):
            axes_arr[i].set_xlabel(xlabel)

    fig.suptitle(suptitle, y=0.995)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


# 1. Receiver temperature + separate frequency subplots for each scan
fig_tr, ax_tr = plt.subplots(figsize=(8, 4))
ax_tr.plot(f, Tr, label="Tr")
ax_tr.plot(f, Tfit, "--", label="Tfit")
ax_tr.set_xlabel("Frequency (MHz)")
ax_tr.set_ylabel("Temperature (K)")
ax_tr.set_title("Receiver Temperature & Fit")
ax_tr.legend()
ax_tr.grid(True, alpha=0.3)
fig_tr.tight_layout()
fig_tr.savefig("receiver_temperature.png", dpi=150)
plt.close(fig_tr)


def draw_temp_freq(ax, i):
    ax.plot(f, Ts_list[i], color="C0")
    ax.axvspan(1420.2, 1420.7, color="gray", alpha=0.12)
    ax.set_title(f"LON {lons[i]}°")


plot_subplots_grid(
    len(lons),
    draw_temp_freq,
    suptitle="Calibrated Temperatures by Frequency",
    filename="temperaturess.png",
    xlabel="Frequency (MHz)",
    ylabel="T_s (K)",
)

# velocities and gaussian fits
guesses = [
    [-45, -5, 10, 45, 85],
    [-40, 8, 35, 65],
    [-68, -20, 0, 45],
    [-50, -5, 15, 35],
    [-50, 0, 15],
    [-70, -35, 0],
    [-75, -40, 0],
]

vs, ps, covs, fits = [], [], [], []
for i in range(len(lons)):
    v = vel_kmps - lcor(lons[i], dts[i])
    p, cov = auto_fit(v, Ts_list[i], lons[i])
    fit = func(v, *p)
    vs.append(v)
    ps.append(p)
    covs.append(cov)
    fits.append(fit)

v30, v40, v50, v60, v70, v80, v85 = vs
p30, p40, p50, p60, p70, p80, p85 = ps
cov30, cov40, cov50, cov60, cov70, cov80, cov85 = covs
fit30, fit40, fit50, fit60, fit70, fit80, fit85 = fits


def findvmax(vR, TR, k=3):
    thresh = k * np.std(TR[flat])
    order = np.argsort(vR)
    vR = vR[order]
    TR = TR[order]
    drop = np.flatnonzero((vR > 0) & (TR < thresh))
    return [vR[drop[0]], TR[drop[0]]] if drop.size else [np.nan, np.nan]


vmax, Tmax = [], []
for i in range(len(lons)):
    vm, tm = findvmax(vs[i], Ts_list[i], 0.2)
    vmax.append(vm)
    Tmax.append(tm)

vR = [vmax[i] + vo * np.sin(np.radians(lons[i])) for i in range(len(lons))]
print(vmax)


def draw_fit(ax, i):
    ax.plot(vs[i], Ts_list[i], label="Data")
    ax.plot(vs[i], fits[i], "--", label="Fit")
    if not np.isnan(vmax[i]):
        ax.plot(vmax[i], Tmax[i], "kx", label="Vmax")
    ax.set_title(f"LON {lons[i]}°")
    if i == 0:
        ax.legend(loc="best")


plot_subplots_grid(
    len(lons),
    draw_fit,
    suptitle="Data and Fits",
    filename="data_and_fitss.png",
    xlabel="Velocity (km/s)",
    ylabel="T_s (K)",
)


def draw_resid(ax, i):
    ax.plot(vs[i], Ts_list[i] - fits[i], color="C2")
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.set_title(f"LON {lons[i]}°")


plot_subplots_grid(
    len(lons),
    draw_resid,
    suptitle="Residuals",
    filename="residualss.png",
    xlabel="Velocity (km/s)",
    ylabel="Residual (K)",
)
