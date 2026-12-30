"""Independent finite-family conditional reserve-risk calibration. See docs/confirm_design.md."""

import numpy as np
import pandas as pd
from experiment import EVENTS, ROOT, SPECS, draw, features, ranks, record
from learn import design
from scipy.stats import beta

HYBRID = pd.read_csv(
    ROOT / "coefficients.csv", index_col=0, float_precision="round_trip"
).Hybrid.to_numpy()
Q = pd.read_csv(
    ROOT / "forecast_metrics.csv", index_col=0, float_precision="round_trip"
).loc["Hybrid", "q90"]
GRID = [
    (name, mode, m / 100)
    for name in ["Physics", "Hybrid"]
    for mode in ["Static", "Adaptive"]
    for m in range(0, 65, 4)
]
RULES = GRID + [("Hybrid", "Adaptive", Q)]
WORLDS = ["nominal", "shift"]
N = 4000


def simulate(seed, indices, tag):
    rng = np.random.default_rng(seed)
    rec = []
    state = []
    for i in range(N):
        s = draw(rng, i)
        noise = rng.normal(0, 0.08)
        state.append(dict(**s, noise=noise))
        pred = design(s) @ HYBRID
        for world in WORLDS:
            t = {**s, "shock": s["shock"] + 0.2 * (world == "shift")}
            X = features(t)
            X[1][:, 0] *= max(0.1, t["shock"] + noise) / t["shock"]
            limit = 0.8 * X[7]
            R = X[1][:, 0]
            true = X[2]
            energy = true.sum(axis=1)
            available = limit - true[0, 0]
            order = ranks(X[1][:64], X[6])
            ok = order[R[order] <= available]
            repl = ok[0] if len(ok) else 64 + np.argmin(R[64:])
            for model in ["Physics", "Hybrid"]:
                M = X[0].copy()
                if model == "Hybrid":
                    M[:64, 0] = pred
                pref = ranks(M[:64], X[6])
                for idx in indices:
                    a, mode, q = RULES[idx]
                    if a != model:
                        continue
                    cand = pref[M[pref, 0] * (1 + q) <= limit]
                    if len(cand):
                        j = cand[0]
                        k = j if mode == "Static" or R[j] <= available else repl
                        v = int(energy[k] > limit)
                        h = int(energy[k] <= X[7])
                        c = int(h and k < 64)
                        rec.append((i, world, idx, j, k, 1, h, c, v, c * (1 - v)))
                    else:
                        rec.append((i, world, idx, -1, -1, 0, 0, 0, 0, 0))
                    if i < 25:
                        ref = record(
                            t,
                            (M, *X[1:]),
                            SPECS[4 if mode == "Adaptive" else 3],
                            {0: q},
                        )
                        assert (
                            tuple(ref[key] for key in ["j", "k"] + EVENTS)
                            == rec[-1][3:]
                        )
    pd.DataFrame(state).to_csv(ROOT / (tag + "_inputs.csv"), index=False)
    df = pd.DataFrame(rec, columns=["id", "world", "rule", "j", "k"] + EVENTS)
    df.to_csv(
        ROOT / (tag + "_rows.csv.gz"),
        index=False,
        compression={"method": "gzip", "compresslevel": 2, "mtime": 0},
    )
    return df


def table(df):
    a = df.groupby(["rule", "world"])[EVENTS].sum().reset_index()
    a[["model", "mode", "margin"]] = pd.DataFrame([RULES[i] for i in a.rule])
    a["risk"] = a.violation / a.launch
    return a


def select():
    a = table(simulate(925101, range(len(GRID)), "grid"))
    a["upper"] = [
        1 if x == n else beta.ppf(1 - 0.05 / 136, x + 1, n - x)
        for x, n in zip(a.violation, a.launch)
    ]
    a.to_csv(ROOT / "bounds.csv", index=False)
    win = {}
    for world in WORLDS:
        b = a[a.world == "nominal"] if world == "nominal" else a
        usable = b.groupby("rule").upper.max() <= 0.1
        counts = b.groupby("rule").rc.min()
        win[world] = int(counts[usable].idxmax()) if usable.any() else -1
    return win


def evaluate(win):
    win.update(point=RULES.index(("Hybrid", "Adaptive", 0)), quantile=68)
    print(win)
    inds = sorted(set(win.values()) - {-1})
    a = simulate(925102, inds, "confirm")
    b = table(a)
    b.to_csv(ROOT / "confirm_results.csv", index=False)
    print(b.to_string(index=False))
    rng = np.random.default_rng(925103)
    contrasts = []
    for world in WORLDS:
        pivot = a[a.world == world].pivot(index="id", columns="rule", values="rc")
        for i, j in [
            ("nominal", "quantile"),
            ("shift", "quantile"),
            ("shift", "nominal"),
        ]:
            if min(win[i], win[j]) < 0:
                continue
            d = (pivot[win[i]] - pivot[win[j]]).to_numpy()
            lo, hi = np.quantile(rng.choice(d, (5000, N)).mean(1), [0.025, 0.975])
            contrasts.append(dict(world=world, a=i, b=j, diff=d.mean(), lo=lo, hi=hi))
    pd.DataFrame(contrasts).to_csv(ROOT / "confirm_contrasts.csv", index=False)


if __name__ == "__main__":
    evaluate(select())
