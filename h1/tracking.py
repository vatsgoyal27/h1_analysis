import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lsr import lsr_correction as lcor
from gauss import *

def load(name):
    return pd.read_csv(name, header=None).iloc[0, 6:].to_numpy(dtype=float)

def linear(db):
    return 10 ** (db[:512] / 10)

def metadata(name):
    row = pd.read_csv(name, header=None).iloc[0]
    utc = pd.to_datetime(f"{row[0]} {row[1]}") - pd.Timedelta("5h30min")
    db = row.iloc[6:].to_numpy(dtype=float)
    return utc.to_pydatetime(), db

f = 1419.5 + 0.00390625 * np.arange(512)
fo = 1420.406
c = 3 * pow(10, 8)
vel_kmps = c*(1-(f/fo))/pow(10,3)
flat = (f < 1420.1) | (f > 1420.9)
Ts = 5
Tg = 300

calgnd = load("CALGND.csv")
calsky = load("CALSKY.csv")
l30 = load("LON30.csv")
l40 = load("LON40.csv")
l50 = load("LON50.csv")
l60 = load("LON60.csv")
l70 = load("LON70.csv")
l80 = load("LON80.csv")
l85 = load("LON85.csv")

Pg = linear(calgnd)
Ps = linear(calsky)

Tr = (Ps*Tg - Ts*Pg)/(Pg - Ps)

hi = (f > 1420.2) & (f < 1420.7)
m, c = np.polyfit(f[~hi], Tr[~hi], 1)
Tfit = Tr.copy()
Tfit[hi] = m*f[hi] + c

def Tsource(Psourcedb):
    return ((Tg + Tfit) * (linear(Psourcedb))/(Pg)) - Tfit

t30 = Tsource(l30)
T30 = t30 - np.median(t30[flat])
t40 = Tsource(l40)
T40 = t40 - np.median(t40[flat])
t50 = Tsource(l50)
T50 = t50 - np.median(t50[flat])
t60 = Tsource(l60)
T60 = t60 - np.median(t60[flat])
t70 = Tsource(l70)
T70 = t70 - np.median(t70[flat])
t80 = Tsource(l80)
T80 = t80 - np.median(t80[flat])
t85 = Tsource(l85)
T85 = t85 - np.median(t85[flat])

plt.plot(f, Tr)
plt.plot(f, Tfit)
#plt.plot(f, t30)
plt.plot(f, T30)
#plt.plot(f, t40)
plt.plot(f, T40)
#plt.plot(f, t50)
plt.plot(f, T50)
#plt.plot(f, t60)
plt.plot(f, T60)
#plt.plot(f, t70)
plt.plot(f, T70)
#plt.plot(f, t80)
plt.plot(f, T80)
#plt.plot(f, t85)
plt.plot(f, T85)
plt.legend(["Tr", "Tfit", 3, 4, 5, 6, 7, 8, 8.5])
plt.title("Temperatures")
plt.show()

dt30, l30 = metadata("LON30.csv")
dt40, l40 = metadata("LON40.csv")
dt50, l50 = metadata("LON50.csv")
dt60, l60 = metadata("LON60.csv")
dt70, l70 = metadata("LON70.csv")
dt80, l80 = metadata("LON80.csv")
dt85, l85 = metadata("LON85.csv")

v30 = vel_kmps - lcor(30, dt30)
v40 = vel_kmps - lcor(40, dt40)
v50 = vel_kmps - lcor(50, dt50)
v60 = vel_kmps - lcor(60, dt60)
v70 = vel_kmps - lcor(70, dt70)
v80 = vel_kmps - lcor(80, dt80)
v85 = vel_kmps - lcor(85, dt85)

p30 = fit_gauss(v30, T30, 30, [-45, 8, 45, 85])
p40 = fit_gauss(v40, T40, 40, [-40, 8, 35, 65])
p50 = fit_gauss(v50, T50, 50, [-45, 5, 45])
p60 = fit_gauss(v60, T60, 60, [-50, 0, 30])
p70 = fit_gauss(v70, T70, 70, [-60, 0, 15])
p80 = fit_gauss(v80, T80, 80, [-70, -35, 0])
p85 = fit_gauss(v85, T85, 85, [-75, -40, 0])

fit30 = func(v30, *p30)
fit40 = func(v40, *p40)
fit50 = func(v50, *p50)
fit60 = func(v60, *p60)
fit70 = func(v70, *p70)
fit80 = func(v80, *p80)
fit85 = func(v85, *p85)

plt.plot(v30, T30)
plt.plot(v30, fit30)
plt.plot(v40, T40)
plt.plot(v40, fit40)
plt.plot(v50, T50)
plt.plot(v50, fit50)
plt.plot(v60, T60)
plt.plot(v60, fit60)
plt.plot(v70, T70)
plt.plot(v70, fit70)
plt.plot(v80, T80)
plt.plot(v80, fit80)
plt.plot(v85, T85)
plt.plot(v85, fit85)
plt.title("data and fits")
plt.show()

plt.plot(v30, T30 - fit30)
plt.plot(v40, T40 - fit40)
plt.plot(v50, T50 - fit50)
plt.plot(v60, T60 - fit60)
plt.plot(v70, T70 - fit70)
plt.plot(v80, T80 - fit80)
plt.plot(v85, T85 - fit85)
plt.title("residuals")
plt.show()