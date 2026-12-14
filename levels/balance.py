from evaluate import *


def describe(audio):
    for mode in [audio.mean(1), np.diff(audio, axis=1).ravel() / 2]:
        f, z = signal.welch(mode, RATE, nperseg=8192)
        bands = [
            40,
            120,
            170,
            250,
            350,
            450,
            580,
            730,
            900,
            1150,
            1500,
            1900,
            2400,
            3100,
            4100,
            5700,
            7500,
            9800,
            13000,
            17000,
            20000,
        ]
        print(
            " ".join(
                str(round(10 * np.log10(z[(f >= j) & (f < k)].sum() * RATE / 8192)))
                for j, k in zip(bands, bands[1:])
            )
        )


for file in ["Levels-Reference.wav", "Levels-Hook.wav"]:
    a = normalize(read(file))
    print(file, abs(a).max())
    describe(a)
