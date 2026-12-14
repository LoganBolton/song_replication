from scan import *

x = read("p3.wav").mean(1)
step = 60 / 126 / 4


def name(m):
    return "C C# D D# E F F# G G# A A# B".split()[m % 12] + str(m // 12 - 1)


def peaks(x, t, n=8, dur=0.10):
    y = x[round(R * t) : round(R * (t + dur))]
    a = abs(np.fft.rfft(y * np.hanning(len(y)), R)) * 4 / len(y)
    p = signal.find_peaks(a, distance=18)[0]
    p = sorted(p[p > 38], key=lambda j: -a[j])[:n]
    return " ".join(
        "%s/%d" % (name(round(69 + 12 * np.log2(j / 440))), round(a[j] * 1000)) for j in p
    )


if __name__ == "__main__":
    for i in range(70):
        t = 0.18 + i * step
        print(i, round(t, 3), peaks(x, t, 6))
