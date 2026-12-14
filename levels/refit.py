from Levels import *
from evaluate import read

ref = read("Levels-Reference.wav")
import scipy.optimize as so
import sys

S = 3
hop = STEP // S
N = LENGTH // S


def dec(y):
    return signal.resample_poly(y, 1, S, axis=0)


goal = dec(ref)
voices = []
groups = []
for i in range(32):
    v = []
    for j, role, note in score():
        if j != i:
            continue
        parts = list(components(i, role, note))
        v.extend(dec(y) for y in parts)
        groups.append(len(parts))
    voices.append(np.stack(v).reshape(len(v), -1))
sizes = list(map(len, voices))
cuts = np.cumsum([0] + sizes)


def synth(params):
    y = np.zeros((N, 2))
    for i, mat in enumerate(voices):
        v = (params[cuts[i] : cuts[i + 1]] @ mat).reshape(-1, 2)
        y[i * hop : (i + 1) * hop] += v[:hop]
        j = (i + 1) % 32
        y[j * hop : (j + 1) * hop] += v[hop:]
    return y


def deriv(delta):
    return np.concatenate(
        [
            mat
            @ np.concatenate(
                [
                    delta[i * hop : (i + 1) * hop],
                    delta[((i + 1) % 32) * hop : ((i + 1) % 32 + 1) * hop],
                ]
            ).ravel()
            for i, mat in enumerate(voices)
        ]
    )


def transform(y, n):
    win = np.hanning(n)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, ((n // 2, n // 2), (0, 0))), n, axis=0
    )[:: n // 4]
    return np.fft.rfft(frames * win, axis=-1)


def back(g, n):
    g[:, :, 0] *= 2
    g[:, :, -1] *= 2
    d = np.fft.irfft(g, axis=-1) * (n / 2) * np.hanning(n)
    y = np.zeros((N + n * 2, 3))
    for k in range(4):
        v = d[k::4].transpose(0, 2, 1).reshape(-1, 3)
        y[k * n // 4 : k * n // 4 + len(v)] += v
    return y[n // 2 : n // 2 + N]


def channels(v):
    return np.column_stack((v, v.mean(1)))


targets = []
for n in (172, 684, 2732):
    z = abs(transform(channels(goal), n))
    weight = (1 + np.linspace(0, 1.5, z.shape[-1])) ** 0.62
    targets.append((n, z, weight / (z * z * weight).sum()))


def loss(p):
    y = synth(p)
    grad = np.zeros_like(y)
    total = 0
    for n, z, w in targets:
        v = transform(channels(y), n)
        a = abs(v) + 1e-8
        delta = (a - z) * w
        total += np.sum(delta * (a - z))
        tmp = back(2 * delta * v / a, n)
        grad += tmp[:, :2] + 0.5 * tmp[:, 2:]
    return total + 0.008 * (p @ p), deriv(grad) + 0.016 * p


def init():
    return np.full(sum(groups), 0.022)


p = init()
print("start", len(p), loss(p)[0], flush=True)
history = [p.copy()]
cnt = 0


def log(p):
    global cnt
    history.append(p.copy())
    cnt += 1
    if cnt % 15 == 0:
        print(cnt, loss(p)[0], flush=True)


result = so.minimize(
    loss,
    p,
    jac=True,
    method="L-BFGS-B",
    bounds=[(0, 0.4)] * len(p),
    callback=log,
    options={"maxiter": 80, "maxcor": 18},
)


def write_settings(p):
    with open("settings.py", "w") as f:
        print("# Per-note oscillator gains, in score() order.\nGAINS = [", file=f)
        for event, g in zip(score(), np.split(p, np.cumsum(groups)[:-1])):
            print("    " + str(g.round(6).tolist()) + ",  # " + " ".join(map(str, event)), file=f)
        print("]", file=f)


write_settings(result.x)
print(result.fun, result.message, flush=True)

# Also render the refit without replacing the published parameters.
weights = np.split(result.x, np.cumsum(groups)[:-1])
audio = mixdown(render(weights))
save("Levels-Refit.wav", 0.96 * audio / np.max(abs(audio)))
if "--trace" in sys.argv:
    idx = np.unique([0] + [round((len(history) - 1) ** v) for v in np.linspace(0, 1, 12)])
    np.savez_compressed(
        "refit.npz",
        iterations=idx,
        gains=np.array(history)[idx].astype("f"),
        loss=[loss(history[i])[0] for i in idx],
    )
