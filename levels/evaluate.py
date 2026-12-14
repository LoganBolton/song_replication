from Levels import *
import json


def read(file):
    sr, y = wavfile.read(file)
    assert sr == RATE
    return y.astype(float) / 32768


def normalize(y):
    y = signal.sosfiltfilt(signal.butter(4, 20, fs=RATE, btype="highpass", output="sos"), y, axis=0)
    return y / np.sqrt(np.mean(y * y))


def measure(a, b):
    out = {}
    for n in (512, 2048, 8192):

        def stft(y):
            return abs(signal.stft(y, RATE, nperseg=n, noverlap=n * 3 // 4, axis=0)[2])

        x, y = stft(a), stft(b)
        f = np.fft.rfftfreq(n, 1 / RATE)
        for label, lo, hi in [
            ("Stereo", 0, 22051),
            ("Body", 0, 700),
            ("Upper", 700, 2000),
            ("Brilliance", 2000, 22051),
        ]:
            mask = (f >= lo) & (f < hi)
            u, v = x[mask], y[mask]
            out.setdefault(label, []).append(
                float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()))
            )
        u, v = stft(a.mean(1)), stft(b.mean(1))
        out.setdefault("Mono", []).append(
            float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()))
        )
    return out


if __name__ == "__main__":
    a = normalize(read("Levels-Reference.wav"))
    b = normalize(read("Levels-Hook.wav"))
    assert len(a) == len(b) == LENGTH
    scores = measure(a, b)
    print({k: round(float(np.mean(v)), 4) for k, v in scores.items()})
    print("corr", np.corrcoef(a.T)[0, 1], np.corrcoef(b.T)[0, 1])
    Path("scores.json").write_text(json.dumps(scores, indent=2))
    gain = 0.95 / max(abs(a).max(), abs(b).max())
    save("Levels-AB.wav", np.concatenate((a, b)) * gain)
