from grid import *

start = 0.7345
unit = 60 / 126 / 2


def hz(p):
    return 440 * 2 ** ((p - 69) / 12)


mids = [
    37,
    40,
    42,
    44,
    45,
    47,
    49,
    51,
    52,
    54,
    56,
    57,
    59,
    61,
    63,
    64,
    66,
    68,
    69,
    71,
    73,
    75,
    76,
    78,
    80,
    81,
    83,
    85,
    87,
    88,
    90,
    92,
    95,
    97,
    100,
]
if __name__ == "__main__":
    print(" ".join(f"{name(m):>4}" for m in mids))
    for i in range(32):
        a = round((start + i * unit + 0.021) * R)
        y = x[a : a + int(0.175 * R)]
        z = abs(np.fft.rfft(y * np.hanning(len(y)), R)) * 4 / len(y)
        print(
            " ".join(
                "%4s" % (int(v) if v > 14 else ".")
                for v in [
                    max(z[round(hz(p) * 0.982) : round(hz(p) * 1.018) + 1]) * 1000 for p in mids
                ]
            ),
            i,
        )
