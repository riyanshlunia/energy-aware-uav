"""Paired results, reliability checks and conditional descriptive statistics."""

import numpy as np
import pandas as pd
from paths import ROOT
from scipy.stats import binomtest

p = ROOT


def read(f):
    return pd.read_csv(p / (f + ".csv"))


rows = read("model_runs")
out = []
rng = np.random.default_rng(719161)


def interval(d):
    return np.quantile(
        rng.choice(np.array(d, float), (5000, len(d))).mean(1), [0.025, 0.975]
    )


def entry(d, a, b, col, sub, mo):
    lo, hi = interval(d)
    up, down = sum(d > 0), sum(d < 0)
    out.append(
        dict(
            model=mo,
            A=a,
            B=b,
            metric=col,
            subset=sub,
            n=len(d),
            effect=np.mean(d),
            lo=lo,
            hi=hi,
            gains=up,
            losses=down,
            exact=binomtest(up, up + down).pvalue if up + down else 1,
        )
    )


for mo in ["Physics", "Hybrid"]:
    v = rows[rows.model == mo].pivot(index="id", columns="policy")
    for x, y in [("Adaptive", "Static"), ("Adaptive90", "Static90")]:
        assert (v.j[x] == v.j[y]).all()
        for col in ["mission", "violation", "rc"]:
            entry(v[col][x] - v[col][y], x, y, col, "offered", mo)
tests = sorted(out, key=lambda m: m["exact"])
adj = 0
for j, t in enumerate(tests):
    adj = max(adj, min(1, (len(tests) - j) * t["exact"]))
    t["holm12"] = adj
for mo in ["Physics", "Hybrid"]:
    v = rows[rows.model == mo].pivot(index="id", columns="policy")
    for x, y in [("Adaptive90", "Adaptive"), ("Adaptive", "Static")]:
        subset = v.launch[x] * v.launch[y] == 1
        for col in ["violation", "rc", "home", "mission"]:
            entry((v[col][x] - v[col][y])[subset], x, y, col, "both launched", mo)
        sub = v.mission[x] * v.mission[y] == 1
        for col in ["distance", "energy", "seconds", "exposure"]:
            entry((v[col][x] - v[col][y])[sub], x, y, col, "both completed", mo)
            out[-1].pop("exact")
f = read("predictions")
g = read("choices").pivot(index="id", columns="model")
for a, b in [("Hybrid", "Linear"), ("Hybrid", "Physics"), ("Pooled", "Physics")]:
    for col, d in [
        ("MAE", abs(f[a] - f.energy) - abs(f[b] - f.energy)),
        ("regret", g.regret[a] - g.regret[b]),
    ]:
        entry(d, a, b, col, "1000", "Forecast")
        out[-1].pop("exact")
pd.DataFrame(out).to_csv(p / "inference.csv", index=False)
print(
    pd.DataFrame(out)
    .round(6)
    .iloc[list(range(12)) + list(range(len(out) - 6, len(out)))]
    .to_string(index=False)
)
