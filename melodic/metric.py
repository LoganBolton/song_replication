from extract import x, R
from patch import *


def compare(a, b, sr):
    for n in [512, 2048, 8192]:
        a1, b1 = [abs(signal.stft(v, sr, nperseg=n, noverlap=3 * n // 4)[2]) for v in (a, b)]
        for lo, hi in [(0, 100000), (700, 100000), (2000, 100000)]:
            f = np.fft.rfftfreq(n, 1 / sr)
            aa = a1[(f >= lo) & (f < hi)]
            bb = b1[(f >= lo) & (f < hi)]
            print(
                round(float((aa * bb).sum() / np.linalg.norm(aa) / np.linalg.norm(bb)), 4), end=" "
            )
        print()


if __name__ == "__main__":
    y = render()
    n = min(len(x), len(y))
    compare(x[:n], y[:n], R)
