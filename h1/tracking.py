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
vo = 220 #kmps
#print(r)
#print(vrot)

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

plt.plot(f, Tr)
plt.plot(f, Tfit)
for T in Ts_list:
    plt.plot(f, T)
plt.title("Temperatures")
plt.savefig("temperatures.png")
plt.clf()

# velocities and gaussian fits
guesses = [
    [-45, -5, 10, 45, 85],     # 30
    [-40, 8, 35, 65],          # 40
    [-68, -20, 0, 45],         # 50
    [-50, -5, 15, 35],         # 60
    [-50, 0, 15],              # 70
    [-70, -35, 0],             # 80
    [-75, -40, 0],             # 85
]

vs = []
ps = []
covs = []
fits = []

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

# v(R) = Vmax + Vo sind(lon)

def findvmax(vR, TR, k=3):
    thresh = k * np.std(TR[flat])
    order = np.argsort(vR) # v is descending, so sort ascending
    vR= vR[order]
    TR = TR[order]
    drop = np.flatnonzero((vR > 0) & (TR < thresh))
    return [vR[drop[0]], TR[drop[0]]] if drop.size else [np.nan, np.nan]
vmax = []
Tmax = []
for i in range(len(lons)):
    vm, tm = findvmax(vs[i], Ts_list[i], 0.2)
    vmax.append(vm)
    Tmax.append(tm)
vR=[]
print(vmax)
for i in range(len(lons)):
    v_r = vmax[i] + vo * np.sin(np.radians(lons[i]))
    vR.append(v_r)

for i in range(len(lons)):
    plt.plot(vs[i], Ts_list[i])
    plt.plot(vs[i], fits[i])
    plt.plot(vmax[i], Tmax[i], "kx")
plt.title("data and fits")
plt.legend([3, "3fit", "3max", 4, "4fit", "4max", 5, "5fit", "5max", 6, "6fit", "6max", 7, "7fit", "7max", 8, "8fit", "8max", 8.5, "8.5fit", "8.5max"])
plt.savefig("data_and_fits.png")
plt.clf()

for i in range(len(lons)):
    plt.plot(vs[i], Ts_list[i] - fits[i])
plt.title("residuals")
plt.legend([3, 4, 5, 6, 7, 8, 8.5])
plt.savefig("residuals.png")
plt.clf()