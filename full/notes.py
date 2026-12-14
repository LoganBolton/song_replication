from scan import *

v = read("1440787349.wav").mean(1)


def top(y, lo, hi, cnt):
    a = abs(np.fft.rfft(y * np.hanning(len(y)), 44100))
    p = signal.find_peaks(a, distance=13)[0]
    p = p[(p >= lo) & (p <= hi)]
    return " ".join(str(j) for j in sorted(p, key=lambda j: -a[j])[:cnt])


for i in range(64):
    a = round(i * 10500)
    print(i, top(v[a : a + 8250], 120, 520, 3), ":", top(v[a : a + 8250], 530, 2250, 4))
