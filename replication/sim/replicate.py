"""Additional synthetic repetitions. Vary the fit and evaluation draws together.
No selection or tuning. Do not pool correlated candidate plans as independent draws."""

import numpy as np
import pandas as pd
from experiment import ROOT
from learn import PENALTY, PRIOR, N, cohort, summary_err


def run():
    rows = []
    for i in range(20):
        seed = 810000 + 3 * i
        a = np.arange(N)
        _, X, Y, _ = cohort(seed)
        _, V, Z, _ = cohort(seed + 1)
        rng = np.random.default_rng(seed + 2)
        j = rng.integers(64, size=N)
        k = rng.integers(64, size=N)
        x = X[a, j]
        y = Y[a, j]
        base = np.full(5, np.linalg.lstsq(x.sum(1)[:, None], y, rcond=None)[0][0])
        ols = np.linalg.lstsq(x, y, rcond=None)[0]
        hybrid = PRIOR + np.linalg.solve(
            x.T @ x + PENALTY * np.eye(5), x.T @ (y - x @ PRIOR)
        )
        for name, b in [
            ("Physics", PRIOR),
            ("Pooled", base),
            ("Linear", ols),
            ("Hybrid", hybrid),
        ]:
            preds = V @ b
            rows.append(
                dict(
                    seed=seed,
                    model=name,
                    **summary_err(Z[a, k], preds[a, k]),
                    regret=(Z[a, preds.argmin(1)] - Z.min(1)).mean(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "replications.csv", index=False)
    print(df.groupby("model")[["mae", "regret"]].agg(["min", "mean", "max"]))
    t = df.pivot(index="seed", columns="model")
    print((t.mae.Hybrid < t.mae.Linear).sum())


if __name__ == "__main__":
    run()
