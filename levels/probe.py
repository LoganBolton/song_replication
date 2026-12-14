from tones import *

for i in range(32):
    a = round((start + i * unit) * R)
    y = x[a : a + 10500]
    print(i, np.round(np.std(y.reshape(10, -1), 1) * 100).astype(int), end=" ")
    for t in [0, 0.117]:
        v = y[round(R * t) : round(R * t) + 4900]
        z = abs(np.fft.rfft(v * np.hanning(len(v)), R)) * 4 / len(v)
        p = signal.find_peaks(z, distance=30)[0]
        p = sorted(p[(p > 420) & (p < 5000)], key=lambda j: -z[j])[:5]
        print(
            " ".join("%s:%d" % (name(round(69 + 12 * np.log2(j / 440))), z[j] * 1000) for j in p),
            end=" | ",
        )
    print()
