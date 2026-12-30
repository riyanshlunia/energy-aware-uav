"""Repeated single-offer wall time, including scenario arrays, forecast and fork logic."""

from time import perf_counter_ns

import numpy as np
import pandas as pd
from experiment import EVAL_SEED, ROOT, SPECS, draw, features, plan
from learn import design

BETA = pd.read_csv(ROOT / "coefficients.csv", index_col=0).Hybrid.to_numpy()


def test():
    rng = np.random.default_rng(EVAL_SEED)
    offers = [draw(rng, j) for j in range(1000)]

    def step(s):
        X = features(s)
        X[0][:64, 0] = design(s) @ BETA
        return plan(X, SPECS[4], {0: 0})

    for s in offers[:100]:
        step(s)
    out = []
    for j in range(3):
        for s in offers:
            start = perf_counter_ns()
            a, b, k = step(s)
            dt = (perf_counter_ns() - start) / 1000
            out.append((j, s["id"], a, b, k, dt))
    df = pd.DataFrame(out, columns=["repeat", "id", "j", "k", "action", "us"])
    expected = pd.read_csv(ROOT / "model_runs.csv").query(
        'model=="Hybrid" and policy=="Adaptive"'
    )
    assert np.all(df[["j", "k"]].values == np.tile(expected[["j", "k"]].values, (3, 1)))
    df.to_csv(ROOT / "timing.csv", index=False)
    print(df.us.quantile([0.5, 0.95]))
    print(df.groupby("action").us.quantile([0.5, 0.95]))


if __name__ == "__main__":
    test()
