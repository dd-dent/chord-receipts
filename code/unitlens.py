"""unitlens: a calibrated per-unit lens for one-hidden-layer nets on two-number tasks.

Net: h = relu(E_a[a] + E_b[b] + b1); logits = h @ W2 + b2, one-hot inputs (W1 rows [0:N] are E_a, [N:2N] are E_b).
Faithfulness = agreement with the NET (errors included) after each unit's a- and b-embedding column is replaced by its single best
sinusoid at a free frequency (+ ramp), hidden layer and readout kept. Never pool across units. Always run `selftest()` first:
it plants a known sinusoid circuit and a dead (random) control and checks that the lens finds the one and not the other, and that the
old pooled-spectrum instrument is blind to the planted one.
"""
import numpy as np

class Task:
    def __init__(self, lo=0, n=59, mod=True):
        self.lo, self.n, self.mod = lo, n, mod
        P = [(a, b) for a in range(lo, lo + n) for b in range(lo, lo + n)]
        self.A = np.array([a for a, b in P]) - lo; self.B = np.array([b for a, b in P]) - lo
        s = self.A + self.B + 2 * lo; self.T = s % n if mod else s
        self.cls = np.arange(n) if mod else np.array(sorted(set(s.tolist())))
        self.y = np.searchsorted(self.cls, self.T)

def snapshot(npz, step):
    z = np.load(npz); return {k: z[f"{step}_{k}"].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}

def hidden(P, task, Ea=None, Eb=None):
    assert P["W1"].shape[0] == 2 * task.n and P["W2"].shape[1] == len(task.cls), "W1 is (2n,H), W2 is (H,len(cls)); torch Linear weights are transposed"
    n = task.n; Ea = P["W1"][:n] if Ea is None else Ea; Eb = P["W1"][n:] if Eb is None else Eb
    return np.maximum(Ea[task.A] + Eb[task.B] + P["b1"], 0)

def predict(P, task, h=None, W2=None):
    h = hidden(P, task) if h is None else h; W2 = P["W2"] if W2 is None else W2
    return (h @ W2 + P["b2"]).argmax(1)

def fit_sinusoids(E, over=8, ramp=True, fmin_bins=0.0):
    """Per column: best single sinusoid (free frequency, grid of n*over/2 steps) + mean + ramp. Vectorised over units."""
    n = E.shape[0]; x = np.arange(n); grid = np.arange(1, n * over // 2) / (n * over); grid = grid[grid * n >= fmin_bins]
    best = np.full(E.shape[1], np.inf); out = np.zeros_like(E); freq = np.zeros(E.shape[1])
    for f in grid:
        cols = [np.ones(n), np.cos(2 * np.pi * f * x), np.sin(2 * np.pi * f * x)] + ([x - x.mean()] if ramp else [])
        D = np.stack(cols, 1); coef = np.linalg.pinv(D) @ E; fit = D @ coef; r = ((fit - E) ** 2).sum(0); m = r < best
        best[m] = r[m]; out[:, m] = fit[:, m]; freq[m] = f
    return out, freq

def faithfulness(P, task, over=8, fmin_bins=0.0):
    n = task.n; base = predict(P, task); sa, fa = fit_sinusoids(P["W1"][:n], over, True, fmin_bins); sb, fb = fit_sinusoids(P["W1"][n:], over, True, fmin_bins)
    return float((predict(P, task, hidden(P, task, sa, sb)) == base).mean()), fa, fb

def importance(P, task):
    return hidden(P, task).mean(0) * np.abs(P["W2"]).sum(1)

def clock_stats(P, task, fa, fb=None, thresh=0.05):
    imp = importance(P, task); act = (imp >= thresh * imp.max()) if imp.max() > 0 else np.zeros(len(imp), bool)
    bins = np.round(fa[act] * task.n).astype(int); keep = bins > 0   # k=0 is a trend unit, not a clock
    shared = float((bins[keep] == np.round(fb[act] * task.n).astype(int)[keep]).mean()) if fb is not None and keep.any() else None
    bins = bins[keep]; vals, cnt = np.unique(bins, return_counts=True)
    if len(vals) == 0: return {"active": int(act.sum()), "K": 0, "K_eff": 0.0, "R": 0.0, "shared_ab": shared}
    p = cnt / cnt.sum(); K = len(vals)
    return {"active": int(act.sum()), "K": int(K), "K_eff": float(np.exp(-(p * np.log(p)).sum())), "R": float(act.sum() / K), "shared_ab": shared}

def interference(P, task, ms=(4, 8, 16, 32, 64)):
    h = hidden(P, task); imp = importance(P, task); act = np.where(imp >= 0.05 * imp.max())[0]; order = np.argsort(imp)[::-1]; W2 = P["W2"]
    single = [float(((h[:, j:j + 1] @ W2[j:j + 1] + P["b2"]).argmax(1) == task.y).mean()) for j in act]
    topm = {m: float((((h[:, order[:m]] @ W2[order[:m]]) + P["b2"]).argmax(1) == task.y).mean()) for m in ms if m <= len(order)}
    base = predict(P, task); acc0 = float((base == task.y).mean()); loo = []
    top = act[np.argsort(-imp[act])][:48]
    for j in top:
        keep = np.ones(h.shape[1], bool); keep[j] = False; loo.append(acc0 - float((((h[:, keep] @ W2[keep]) + P["b2"]).argmax(1) == task.y).mean()))
    return {"single_median": float(np.median(single)), "single_max": float(np.max(single)), "topm": topm, "loo_max": float(np.max(loo)), "loo_mean": float(np.mean(loo)), "loo_units": int(len(top))}

def pooled_top6(P, task):
    """the OLD blind instrument, kept only so selftest can show it is blind: power summed over units, integer grid."""
    E = P["W1"][:task.n]; X = E - E.mean(0, keepdims=True); p = (np.abs(np.fft.rfft(X, axis=0)) ** 2).sum(1)[1:]; return float(np.sort(p)[::-1][:6].sum() / p.sum())

def progress(npz, steps, task, over=8):
    rows = []
    for s in steps:
        P = snapshot(npz, s); f, fa, fb = faithfulness(P, task, over); rows.append({"step": int(s), "acc": float((predict(P, task) == task.y).mean()), "faith": f, **clock_stats(P, task, fa, fb)})
    return rows

def plant(task, kind, H=116, seed=0, ridge=1e-2):
    """kind='clock': sinusoidal embeddings at every frequency (4 phases each), readout fitted by ridge on the TRAIN half; kind='dead': random embeddings, same readout fit."""
    rng = np.random.default_rng(seed); n = task.n; x = np.arange(n); E = np.zeros((2 * n, H), np.float32); b1 = np.zeros(H, np.float32)
    for j in range(H):
        if kind == "clock":
            m = (n - 1) // 2; k = j % m + 1; ph = (j // m) * np.pi / 2 + rng.uniform(0, .3); E[:n, j] = np.cos(2 * np.pi * k * x / n + ph); E[n:, j] = np.cos(2 * np.pi * k * x / n + ph)
        else:
            E[:, j] = rng.normal(0, .7, 2 * n)
    P = {"W1": E, "b1": b1, "W2": np.zeros((H, len(task.cls)), np.float32), "b2": np.zeros(len(task.cls), np.float32)}
    h = hidden(P, task); perm = rng.permutation(len(h)); tr = perm[:len(h) // 2]; Y = np.eye(len(task.cls))[task.y]
    P["W2"] = np.linalg.solve(h[tr].T @ h[tr] + ridge * np.eye(H), h[tr].T @ Y[tr]).astype(np.float32); return P, perm[len(h) // 2:]

def ramp_foil(task, H=116, seed=0, ridge=1e-2):
    """smooth foil: random ramps + curvature as embeddings, readout ridge-fit. No clock in it; the full lens scores it ~.999 unless fmin_bins is set."""
    rng = np.random.default_rng(seed); n = task.n; x = (np.arange(n) - n // 2) / (n // 2); E = np.zeros((2 * n, H), np.float32)
    for j in range(H):
        c = rng.normal(0, 1, 3); f = c[0] + c[1] * x + .1 * c[2] * x ** 2; E[:n, j] = f; E[n:, j] = f
    P = {"W1": E, "b1": np.zeros(H, np.float32), "W2": np.zeros((H, len(task.cls)), np.float32), "b2": np.zeros(len(task.cls), np.float32)}
    h = hidden(P, task); perm = rng.permutation(len(h)); tr = perm[:len(h) // 2]; Y = np.eye(len(task.cls))[task.y]
    P["W2"] = np.linalg.solve(h[tr].T @ h[tr] + ridge * np.eye(H), h[tr].T @ Y[tr]).astype(np.float32); return P

def ramp_only_faith(P, task):
    n = task.n; x = np.arange(n); D = np.stack([np.ones(n), x - x.mean()], 1); rf = lambda E: D @ (np.linalg.pinv(D) @ E)
    return float((predict(P, task, hidden(P, task, rf(P["W1"][:n]), rf(P["W1"][n:]))) == predict(P, task)).mean())

def gate(P, task, fmin_bins=None, faith_min=.9, gap_min=.5):
    """a net is clock-like only if the sinusoid lens (with a frequency floor) is faithful AND beats the ramp-only fit by gap_min. Returns (passed, faith, ramp_only)."""
    if fmin_bins is None: fmin_bins = 2.5 if task.n >= 30 else 0.5   # at small n bins 1-2 are real clocks (reader finding, 12-22)
    f, _, _ = faithfulness(P, task, fmin_bins=fmin_bins); r = ramp_only_faith(P, task); return (f >= faith_min and f - r >= gap_min), f, r

def selftest(verbose=True):
    task = Task(0, 59, True); clock, te = plant(task, "clock"); dead, te2 = plant(task, "dead")
    fc, _, _ = faithfulness(clock, task); fd, _, _ = faithfulness(dead, task)
    ac = float((predict(clock, task)[te] == task.y[te]).mean()); ad = float((predict(dead, task)[te2] == task.y[te2]).mean())
    pc, pd = pooled_top6(clock, task), pooled_top6(dead, task)
    if verbose: print(f"planted clock: test acc {ac:.2f}, per-unit faithfulness {fc:.3f}, pooled top-6 {pc:.2f} | dead control: test acc {ad:.2f}, faithfulness {fd:.3f}, pooled top-6 {pd:.2f}")
    assert fc > .95, "lens failed to find the planted circuit"
    assert fd < .5, "lens 'finds' a circuit in a random net"
    gc, dc_ = gate(clock, task), gate(dead, task); foil = ramp_foil(task); gf = gate(foil, task)
    if verbose: print(f"gate: clock {gc} | dead {dc_} | ramp foil {gf}")
    assert gc[0], "gate rejects the planted clock"
    assert not dc_[0] and dc_[1] < .9, "dead net must fail the gate on the first leg (faithfulness)"
    assert not gf[0], "ramp foil must fail the gate"
    g0 = gate(foil, task, fmin_bins=0.0)   # no frequency floor: the foil clears leg 1 (~.999), so ONLY the ramp-only gap can reject it
    assert g0[1] >= .9 and not g0[0] and g0[1] - g0[2] < .5, "with fmin=0 the ramp foil must clear leg 1 and fail on leg 2 (gap to ramp-only); else the gap leg is untested"
    t11 = Task(0, 11, True); c11, _ = plant(t11, "clock", H=64); d11, _ = plant(t11, "dead", H=64)
    assert gate(c11, t11)[0] and not gate(d11, t11)[0], "gate at p=11 must pass a planted clock and fail a dead net"
    assert pc < .45, "old pooled instrument was NOT blind to the planted circuit (calibration changed)"
    return {"clock_faith": fc, "dead_faith": fd, "clock_pooled": pc, "dead_pooled": pd, "clock_test_acc": ac, "dead_test_acc": ad}

if __name__ == "__main__":
    print(selftest())
