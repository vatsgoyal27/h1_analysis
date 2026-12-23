from scipy.optimize import curve_fit
import numpy as np

def func(x, *params):
    y = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        ctr, amp, wid = params[i:i+3]
        y += amp * np.exp(-((x - ctr) / wid) ** 2)
    return y

def fit_gauss(x, y, l, centres):
    guess, low, high = [], [], []
    for ctr in centres:
        amp = y[np.argmin(np.abs(x - ctr))]
        guess += [ctr, np.clip(0.7 * amp, 0.1, 199), 15]
        low += [ctr - 15, 0, 3]
        high += [ctr + 15, 200, 50]

    popt, pcov = curve_fit(func, x, y, p0=guess, bounds=(low, high))
    perr = np.sqrt(np.diag(pcov))
    print(f"l = {l}:")
    print(popt.reshape(-1, 3))       # centre, amplitude, width
    print("1-sigma errors:")
    print(perr.reshape(-1, 3))
    return popt, pcov
