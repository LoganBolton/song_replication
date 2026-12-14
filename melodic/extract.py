import numpy as np
from scipy.io import wavfile
from scipy import signal as ss

R, x = wavfile.read("reference.wav")
scale = 2 ** (x.dtype.itemsize * 8 - 1) if x.dtype.kind == "i" else 1
x = x.astype(float) / scale
if x.ndim == 2:
    x = x.mean(1)
step = 60 / 112 / 4


def hz(p):
    return 440 * 2 ** ((p - 69) / 12)


chords = [[57, 60, 64, 69], [53, 57, 60, 65], [60, 64, 67, 72], [55, 59, 62, 67]]
notes = np.array([c[p] for c in chords * 2 for p in ([0, 1, 2, 3, 2, 1] * 3)[:16]])


def save_analysis():
    data = []
    t = np.arange(-0.030, step + 0.035, 0.001)
    n = np.arange(-680, 681)
    for j, m in enumerate(notes):
        k = np.arange(1, 13)
        indices = np.round((j * step + t[:, None]) * R).astype(int) + n
        valid = (indices >= 0) & (indices < len(x))
        y = x[indices.clip(0, len(x) - 1)] * valid
        z = (
            (y * np.hanning(len(n)))
            @ np.exp(-2j * np.pi * n[:, None] / R * (hz(m) * k)[None, :])
            * 4
            / len(n)
        )
        data.append(z)
    return t, np.array(data)


if __name__ == "__main__":
    t, z = save_analysis()
    d = np.diff(np.unwrap(np.angle(z[:, :, 0]), axis=1), axis=1) / (2 * np.pi * 0.001)
    cents = 1200 * np.log2(np.clip(d / hz(notes)[:, None], 0.6, 1.8))
    for i in [0, 1, 2, 4, 6, 11, 15, 16, 17, 48, 64, 65, 66, 70, 110]:
        print(i, np.round(cents[i, 30:165:10]), np.round(abs(z[i, 30:165:10, 0]), 2))
    t1 = (np.arange(len(notes))[:, None] * step + t[:-1]).ravel()
    f1 = cents.ravel()
    valid = (
        (np.tile(t[:-1], len(notes)) > 0.022)
        & (np.tile(t[:-1], len(notes)) < 0.103)
        & (abs(f1) < 125)
    )
    from scipy.signal import lombscargle

    freqs = np.linspace(0.05, 25, 2500)
    a = lombscargle(t1[valid], f1[valid] - np.mean(f1[valid]), freqs * 2 * np.pi)
    print(
        "LFO cents",
        list(
            zip(
                freqs[
                    ss.find_peaks(a, distance=9)[0][
                        np.argsort(a[ss.find_peaks(a, distance=9)[0]])[-12:][::-1]
                    ]
                ],
                sorted(a[ss.find_peaks(a, distance=9)[0]], reverse=True)[:12],
            )
        ),
    )
    for k in range(5):
        pow = abs(z[:, 59:131, k])
        print(k, np.percentile(pow, [5, 25, 50, 75, 95]), np.round(pow.mean(0)[::6], 3))
    np.savez("analysis.npz", t=t, z=z)
