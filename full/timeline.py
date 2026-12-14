from scan import *
import sys
from pathlib import Path


def show(file):
    x = read(file).mean(1)
    x = signal.sosfiltfilt(signal.butter(3, 22, fs=R, btype="highpass", output="sos"), x)
    print(file, len(x) / R)
    for j in range(0, len(x) - R, 84000):
        y = x[j : j + 84000]
        z = abs(np.fft.rfft(y)) / len(y)
        p = signal.find_peaks(z, distance=25)[0]
        picks = sorted(p[p > 240], key=lambda k: -z[k])[:5]
        print(
            round(j / R, 1),
            *[
                round(100 * np.linalg.norm(z[round(a * len(y) / R) : round(b * len(y) / R)]))
                for a, b in [(20, 120), (120, 500), (500, 2000), (2000, 10000)]
            ],
            ":",
            *[round(k * R / len(y)) for k in picks]
        )


for f in sys.argv[1:]:
    show(f)
