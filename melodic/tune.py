from metric import *
import json, time, sys
from scipy.optimize import minimize

sr = 11025
length = round(PERIOD * sr)
target = signal.resample_poly(x, 1, R // sr)[:length]
scale = [
    0.012,
    0.009,
    0.35,
    30,
    30,
    0.05,
    3.14,
    0.014,
    0.03,
    0.024,
    0.07,
    0.15,
    0.18,
    0.09,
    3.14,
    0.13,
    0.13,
    3.14,
    0.35,
    0.18,
    1450.0,
    1.25,
    0.5,
    0.08,
    3.14,
    0.12,
    0.055,
    0.30,
    0.1,
]
limits = [
    (0.007, 0.042),
    (-0.017, 0.017),
    (0.70, 1.4),
    (-35, 35),
    (0, 43),
    (0.32, 3),
    (-9.42, 9.42),
    (0.001, 0.032),
    (0.003, 0.07),
    (0.081, 0.142),
    (0.009, 0.17),
    (0.27, 0.68),
    (0, 0.35),
    (0.29, 2.6),
    (-9.42, 9.42),
    (0, 0.22),
    (0.26, 2.5),
    (-9.42, 9.42),
    (0, 0.68),
    (0, 0.40),
    (400, 6600),
    (0.6, 3.7),
    (0, 0.95),
    (0.29, 2.8),
    (-9.42, 9.42),
    (0, 0.39),
    (0.025, 0.225),
    (0, 0.60),
    (0, 0.15),
]


def spectrogram(v, n):
    frame = np.lib.stride_tricks.sliding_window_view(np.pad(v, (n // 2, n // 2)), n)[:: n // 4]
    return abs(np.fft.rfft(frame * np.hanning(n))).T


sizes = (256, 768, 1536)
A = [spectrogram(target, n) for n in sizes]
w = [(1 + np.linspace(0, 6, a.shape[0])[:, None]) ** 0.32 for a in A]
A = [a**0.7 * weights for a, weights in zip(A, w)]
a_norm = [np.linalg.norm(a) for a in A]


def loss(p):
    test = render(sr, p)[:length]
    B = [spectrogram(test, n) ** 0.7 * weights for n, weights in zip(sizes, w)]
    return 1 - np.mean([(a * b).sum() / an / np.linalg.norm(b) for a, b, an in zip(A, B, a_norm)])


p = np.array(PARAMS)
if len(sys.argv) > 1:
    p = np.array(json.load(open(sys.argv[1])))
print("start", loss(p), flush=True)
scale = np.array(scale)

blocks = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15, 16, 17, 18, 19],
    [18, 19, 20, 21, 22, 23, 24, 28],
    [25, 26, 27],
    list(range(len(p))),
]
for j in range(2):
    for indices in blocks:
        inds = np.array(indices)
        saved = p.copy()
        s = scale[inds]

        def sub(v):
            p = saved.copy()
            p[inds] += v * s
            return loss(p)

        bounds = np.array(limits)[inds]
        fit = minimize(
            sub,
            np.zeros(len(inds)),
            method="Powell",
            bounds=(bounds - saved[inds, None]) / s[:, None],
            options=dict(
                maxiter=2 if j == 0 else 1, maxfev=175 if len(inds) > 15 else 140, xtol=0.02
            ),
        )
        if fit.fun < loss(p):
            p[inds] += fit.x * s
        print(j, indices[:2], round(loss(p), 5), p[inds].round(4), flush=True)
        json.dump(p.tolist(), open("fit.json", "w"))
