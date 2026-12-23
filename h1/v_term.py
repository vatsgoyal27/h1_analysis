import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tracking as tr

R0 = 8.5
V0 = tr.vo
G = 4.30091e-6 

data = []

for i, l in enumerate(tr.lons):
    v = tr.vs[i]
    T = tr.Ts_list[i]
    p = tr.ps[i].reshape(-1, 3)
    err = np.sqrt(np.diag(tr.covs[i])).reshape(-1, 3)

    vfine = np.linspace(0, 200, 2001)                    # 0.1 km/s steps
    model = tr.func(vfine, *tr.ps[i])                    # sum of all components
    edges = []
    for k in (2, 3, 4):
        below = np.flatnonzero(model < k * np.std(T[tr.flat]))
        edges.append(vfine[below[0]] if below.size else np.nan)
    vg = edges[1] - 10                        # 3 sigma edge, corrected
    vg_err = (edges[0] - edges[2]) / 2        # sensitivity to threshold                                          # assumed, km/s

    sinl = np.sin(np.radians(l))
    R = R0 * sinl
    V = vg + V0 * sinl
    M = R * V**2 / G / 1e10
    M_err = M * 2 * vg_err / V

    sig = np.std(T[tr.flat])
    rms = np.sqrt(np.mean((T - tr.fits[i]) ** 2))

    data.append([l, tr.dts[i], vg, vg_err, tr.vmax[i], sig, R, V, vg_err, M, M_err, rms])

cols = ["l_deg", "utc_dt", "v_term_gauss", "v_gauss_err", "v_term_edge", "sigma_K", "R_kpc", "V_rot_kms", "V_rot_err", "M_dyn_1e10_Msun", "M_dyn_err_1e10", "rms_res_K"]
df = pd.DataFrame(data, columns=cols)

ref_R = [4, 5, 6, 7, 8]
ref_Mb = [2.6, 3.2, 3.7, 4.1, 4.4]
df["M_bary_ref_1e10"] = np.interp(df["R_kpc"], ref_R, ref_Mb)

print(df)
df.to_csv("hi_rotation_summary.csv", index=False)

# rotation curves
plt.figure()
plt.errorbar(df["R_kpc"], df["V_rot_kms"], yerr=df["V_rot_err"], fmt="o-", label="Gaussian fit")
plt.plot(df["R_kpc"], tr.vR, "s--", label="threshold edge")
plt.xlabel("R (kpc)")
plt.ylabel("V_rot (km/s)")
plt.legend()
plt.savefig("rotation_curve.png")
plt.close()

# mass comparison
plt.figure()
plt.errorbar(df["R_kpc"], df["M_dyn_1e10_Msun"], yerr=df["M_dyn_err_1e10"], fmt="o-", label="dynamical")
plt.plot(ref_R, ref_Mb, "s--", label="baryonic reference")
plt.xlabel("R (kpc)")
plt.ylabel("M (1e10 Msun)")
plt.legend()
plt.savefig("mass_comparison.png")
plt.close()