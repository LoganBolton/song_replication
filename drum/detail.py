import numpy as np
from scipy.io import wavfile
from scipy import signal as ss

s, x = wavfile.read("loop_amen.wav")
x = x.astype(float) / 32768


def bands(x, edges=[20, 180, 350, 800, 1800, 3500, 6000, 9000, 14000, 20000]):
    return np.array(
        [
            ss.sosfiltfilt(ss.butter(4, [a, b], fs=s, btype="bandpass", output="sos"), x)
            for a, b in zip(edges, edges[1:])
        ]
    )


def energy(x, n=441):
    return np.sqrt(np.mean(x[..., : x.shape[-1] // n * n].reshape(*x.shape[:-1], -1, n) ** 2, -1))


if __name__ == "__main__":
    b = bands(x)
    for i, v in enumerate((energy(b).T * 1000).astype(int)):
        if i % 2 and not i in [1, 3, 21, 43, 45, 67, 109, 131]:
            continue
        print("%4d" % (i * 10), *v)
