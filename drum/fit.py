from detail import *
from scipy.optimize import least_squares
import json

events = [
    (0, 215, "K"),
    (218, 435, "K"),
    (440, 663, "S"),
    (770, 881, "g"),
    (985, 1094, "g"),
    (1095, 1224, "K"),
    (1224, 1317, "K"),
    (1317, 1536, "S"),
    (1652, 1753, "g"),
]


def voice(t, p):
    f, ms, att, co, si, bend = p.reshape(6, -1, 1)
    w = 2 * np.pi * (f * t + 0.018 * bend * (1 - np.exp(-t / 0.018)))
    return np.sum(
        (1 - np.exp(-t * 1000 / att)) * np.exp(-t * 1000 / ms) * (co * np.cos(w) + si * np.sin(w)),
        0,
    )


out = []
for start, end, kind in events:
    f = np.array(
        {
            "K": [66, 112, 131, 155, 190, 212, 246],
            "S": [130, 257, 273, 340, 365, 592, 945],
            "g": [128, 258, 275, 342, 590],
        }[kind]
    )
    low = ss.sosfiltfilt(ss.butter(5, 400 if kind == "K" else 1050, fs=s, output="sos"), x)
    y = low[round(start * 44.1) : round(end * 44.1) : 12]
    t = np.arange(len(y)) * 12 / s
    z = np.ones(len(f))
    w = 2 * np.pi * f[:, None] * t
    basis = np.vstack([np.cos(w), np.sin(w)]) * (1 - np.exp(-t * 250)) * np.exp(-t * 17)
    amps = np.linalg.lstsq(basis.T, y, rcond=None)[0]
    p = np.r_[f, z * 59, z * 4, np.clip(amps, -1, 1), z * 0]
    bounds = (
        np.r_[f - 14, z * 6, z * 0.15, -z * 1.3, -z * 1.3, -z * 65],
        np.r_[f + 14, z * 175, z * 45, z * 1.3, z * 1.3, z * 85],
    )
    q = least_squares(lambda p: voice(t, p) - y, p, bounds=bounds, max_nfev=150).x
    print(
        start,
        round(1 - np.sum((voice(t, q) - y) ** 2) / np.sum(y * y), 3),
        q[: len(f)].round(1),
        flush=True,
    )
    out.append((start, kind, q.reshape(6, -1).T.round(4).tolist()))
json.dump(out, open("modes.json", "w"))
