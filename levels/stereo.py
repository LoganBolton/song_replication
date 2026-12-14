from tones import *

ref = read("p3.wav")[round(start * R) : round(start * R) + 336000]
ref = signal.sosfiltfilt(signal.butter(4, 20, fs=R, btype="highpass", output="sos"), ref, axis=0)
if __name__ == "__main__":
    for i in range(32):
        y = ref[i * 10500 : (i + 1) * 10500]
        z = (
            np.linalg.norm(np.fft.rfft(y * np.hanning(len(y))[:, None], R, axis=0), axis=1)
            * 2.828
            / len(y)
        )
        print(
            i,
            " ".join(
                "%s:%d" % (name(p), v)
                for p, v in [
                    (p, max(z[round(hz(p) * 0.979) : round(hz(p) * 1.021) + 1]) * 1000)
                    for p in mids
                    if p <= 85
                ]
                if v > 27
            ),
        )
