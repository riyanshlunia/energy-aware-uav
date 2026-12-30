"""Synthetic candidate-forecast extension. No flight records used or reconstructed."""

import json
import pickle
from time import perf_counter as clock

import numpy as np
import pandas as pd
import sklearn
from experiment import (
    CAL_SEED,
    EVAL_SEED,
    EVENTS,
    LIBS,
    ROOT,
    SPECS,
    SPEEDS,
    draw,
    features,
    power,
    ranks,
    record,
)
from sklearn.ensemble import RandomForestRegressor

FIT = 716065
SAMPLE = 716066
BOOT = 716067
N = 1000
NAMES = ["stem", "v24", "v32", "v40", "v48"]
PRIOR = power(np.array([40] + SPEEDS, float))
PENALTY = 0.01  # hours^2


def design(s):
    # prelaunch state only
    L, x, y, lane, v, *_ = LIBS[s["blocked"]]
    e = (
        s["east"]
        + np.array([s["offset_m"], s["offset_0"], s["offset_p"], 0.0])[lane + 1]
    )
    n = s["north"]
    h = L * s["D"] / 3600 / (np.sqrt(v**2 - (e * y - n * x) ** 2) + e * x + n * y)
    return np.column_stack(
        [h[:, 0]] + [(h[:, 1:] * (v[:, 1:] == u)).sum(axis=1) for u in SPEEDS]
    )[:64]


def cohort(seed):
    rng = np.random.default_rng(seed)
    rows = [draw(rng, j) for j in range(N)]
    X = np.array([design(s) for s in rows])
    F = [features(s) for s in rows]
    Y = np.array([a[2][:64].sum(axis=1) for a in F])
    assert np.allclose(X @ PRIOR, [a[0][:64, 0] for a in F])
    return rows, X, Y, F


def summary_err(y, yhat):
    d = yhat - y
    return dict(
        mae=np.abs(d).mean(),
        rmse=np.sqrt(np.mean(d * d)),
        bias=d.mean(),
        r2=1 - (d**2).sum() / ((y - y.mean()) ** 2).sum(),
    )


def run():
    r = np.arange(N)
    train, X0, Y0, _ = cohort(FIT)
    rng = np.random.default_rng(SAMPLE)
    random_train = rng.integers(64, size=N)
    x = X0[r, random_train]
    y = Y0[r, random_train]
    frame = pd.DataFrame(train)
    frame["plan"] = random_train
    frame[NAMES] = x
    frame["energy"] = y
    frame.to_csv(ROOT / "fit.csv", index=False)
    ids = rng.integers(64, size=N)
    _, C, Z, CF = cohort(CAL_SEED)
    S, X, Y, F = cohort(EVAL_SEED)
    t = clock()
    coef = {
        "Pooled": np.full(5, np.linalg.lstsq(x.sum(1)[:, None], y, rcond=None)[0][0]),
        "Physics": PRIOR,
        "Linear": np.linalg.lstsq(x, y, rcond=None)[0],
    }
    fit1 = clock()
    coef["Hybrid"] = PRIOR + np.linalg.solve(
        x.T @ x + PENALTY * np.eye(5), x.T @ (y - x @ PRIOR)
    )
    fit2 = clock()
    rf = RandomForestRegressor(
        n_estimators=160,
        min_samples_leaf=8,
        max_features=0.8,
        random_state=FIT,
        n_jobs=1,
    ).fit(x, y)
    fit3 = clock()
    timing = dict(
        hybrid_fit_ms=(fit2 - fit1) * 1000,
        rf_fit_ms=(fit3 - fit2) * 1000,
        sklearn=sklearn.__version__,
        rf_pickle_bytes=len(pickle.dumps(rf)),
        hybrid_bytes=coef["Hybrid"].nbytes,
    )
    pd.DataFrame(coef, index=NAMES).to_csv(ROOT / "coefficients.csv")
    test = X[r, ids]
    tr = Y[r, ids]
    preds = pd.DataFrame(dict(id=r, plan=ids, energy=tr))
    preds[NAMES] = test
    totals = []
    subsets = []
    rows = []
    choices = []
    boot = np.random.default_rng(BOOT).integers(N, size=(5000, N))
    for label in [*coef, "Forest"]:

        def estimate(A):
            return (
                A @ coef[label]
                if label in coef
                else rf.predict(A.reshape(-1, 5)).reshape(A.shape[:2])
            )

        ycal = estimate(C)
        start = clock()
        p = estimate(X)
        timing[label + "_batch_us_per64"] = (clock() - start) * 1000
        assert np.min(p) > 0

        def modify(f, a):
            M = f[0].copy()
            M[:64, 0] = a
            return (M, *f[1:])

        def select(fs, A):
            return np.array(
                [ranks(modify(f, b)[0][:64], f[6])[0] for f, b in zip(fs, A)]
            )

        ix = select(CF, ycal)
        q = np.sort(Z[r, ix] / ycal[r, ix] - 1)[900]
        j = select(F, p)
        bound = p[r, j] * (1 + q)
        chosen = np.argmin(p, axis=1)
        regret = Y[r, chosen] - Y.min(1)
        choices.append(
            pd.DataFrame(
                dict(
                    id=r,
                    model=label,
                    mix=j,
                    actual=Y[r, j],
                    upper=bound,
                    minimum=chosen,
                    regret=regret,
                )
            )
        )
        preds[label] = p[r, ids]
        diff = np.abs(p[r, ids] - tr) - np.abs(test @ PRIOR - tr)
        lo, hi = np.quantile(diff[boot].mean(1), [0.025, 0.975])
        totals.append(
            dict(
                model=label,
                **summary_err(tr, p[r, ids]),
                delta=diff.mean(),
                lo=lo,
                hi=hi,
                regret=regret.mean(),
                q90=q,
                coverage=np.mean(Y[r, j] <= bound),
                optimal=np.mean(chosen == np.argmin(Y, axis=1)),
            )
        )
        for i, (s, f, a) in enumerate(zip(S, F, p)):
            for spec in [SPECS[3], SPECS[4], SPECS[5], SPECS[6]]:
                row = record(s, modify(f, a), spec, {0: 0, 0.9: q})
                row["model"] = label
                rows.append(row)
    (ROOT / "learn_timing.json").write_text(json.dumps(timing, indent=2))
    preds.to_csv(ROOT / "predictions.csv", index=False)
    pd.concat(choices).to_csv(ROOT / "choices.csv", index=False)
    pd.DataFrame(totals).to_csv(ROOT / "forecast_metrics.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "model_runs.csv", index=False)
    df.groupby(["model", "policy"])[EVENTS].sum().to_csv(ROOT / "model_counts.csv")
    # Attribution using the empirical marginal/interventional game for the linear hybrid.
    b = coef["Hybrid"]
    attrs = (test - x.mean(0)) * b
    base = x.mean(0) @ b
    assert np.allclose(base + attrs.sum(1), preds.Hybrid)
    contrib = pd.DataFrame(attrs, columns=NAMES)
    contrib["base"] = base
    contrib.to_csv(ROOT / "shapley.csv", index=False)
    for k, label in enumerate(NAMES):
        score = []
        for ii in range(12):
            shuffled = test.copy()
            shuffled[:, k] = rng.permutation(test[:, k])
            score.append(np.mean(abs(shuffled @ b - tr)) - np.mean(abs(test @ b - tr)))
        subsets.append(
            dict(
                feature=label,
                abs_shap=np.mean(abs(attrs[:, k])),
                permutation=np.mean(score),
                sd=np.std(score, ddof=1),
            )
        )
    pd.DataFrame(subsets).to_csv(ROOT / "diagnostic.csv", index=False)
    # Check that the unmodified model recovers the main experiment.
    raw = pd.read_csv(ROOT / "runs.csv")
    for name, set1 in df[df.model == "Physics"].groupby("policy"):
        assert np.array_equal(
            set1[EVENTS + ["j", "k"]].values,
            raw[raw.policy == name][EVENTS + ["j", "k"]].values,
        )
    print(pd.DataFrame(totals).round(5).to_string(index=False))
    print(df.groupby(["model", "policy"])[EVENTS].sum())


if __name__ == "__main__":
    run()
