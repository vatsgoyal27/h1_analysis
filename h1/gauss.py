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
        low += [ctr - 30, 0, 3]
        high += [ctr + 30, 200, 50]

    popt, pcov = curve_fit(func, x, y, p0=guess, bounds=(low, high))
    perr = np.sqrt(np.diag(pcov))
    print(f"l = {l}:")
    print(popt.reshape(-1, 3))       # centre, amplitude, width
    print("1-sigma errors:")
    print(perr.reshape(-1, 3))
    return popt, pcov

def auto_fit(x, y, l, centres=None, nmax=7):
    noise = np.std(y[np.abs(x) > 150])
    use = np.abs(x) < 150
    xs, ys = x[use], y[use]
    n = len(xs)
    popt, pcov, best = [], None, np.inf

    for k in range(1, nmax + 1):
        res = ys - func(xs, *popt)
        smooth = np.convolve(res, np.ones(5) / 5, mode="same")
        j = np.argmax(smooth)
        p0 = list(popt) + [xs[j], np.clip(smooth[j], 3 * noise, 199), 10]
        low = [-150, 3 * noise, 3] * k
        high = [150, 200, 50] * k
        try:
            p, cov = curve_fit(func, xs, ys, p0=np.clip(p0, low, high),
                               bounds=(low, high), max_nfev=20000)
        except RuntimeError:
            break
        bic = n * np.log(np.mean((ys - func(xs, *p)) ** 2)) + 3 * k * np.log(n)
        if bic > best - 10:      # extra component not worth it
            break
        popt, pcov, best = p, cov, bic

    print(f"l = {l}:")
    print(np.reshape(popt, (-1, 3)))    # centre, amplitude, width
    return popt, pcov