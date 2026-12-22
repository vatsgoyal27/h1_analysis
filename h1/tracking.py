import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load(name):
    return pd.read_csv(name, header=None).iloc[0, 6:].to_numpy(dtype=float)

def linear(db):
    return 10 ** (db[:512] / 10)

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


plt.plot(vel_kmps, Tr)
plt.plot(vel_kmps, Tfit)
plt.show()