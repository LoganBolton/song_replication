import numpy as np, glob
from scipy import signal
from scipy.io import wavfile

R = 44100


def read(f):
    return wavfile.read(f)[1].astype(float) / 32768


def freqs(y, n=12):
    a = abs(np.fft.rfft(y * np.hanning(len(y)), R))
    p = signal.find_peaks(a, distance=10)[0]
    return sorted(p, key=lambda k: -a[k])[:n]


if __name__ == "__main__":
    for f in glob.glob("p*.wav"):
        x = read(f).mean(1)
        print(f, len(x) / R)
        low = signal.sosfilt(signal.butter(4, 105, fs=R, output="sos"), x)
        env = np.std(low[: len(low) // 441 * 441].reshape(-1, 441), axis=1)
        p = signal.find_peaks(env, distance=38, height=env.max() * 0.55)[0]
        print("kicks", p[:22])
        for i in range(0, int(len(x) / R), 2):
            print(i, round(x[i * R : i * R + 2 * R].std(), 2), *freqs(x[i * R : i * R + 2 * R], 7))
