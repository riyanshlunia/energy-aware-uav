"""Pair the same three one-factor perturbations also with the hybrid launch model."""

import numpy as np
import pandas as pd
from experiment import (
    BOOT_SEED,
    EVAL_SEED,
    EVENTS,
    LIBS,
    ROOT,
    SPECS,
    draw,
    features,
    paired,
    ranks,
    record,
)
from learn import design


def stress():
    original = pd.read_csv(ROOT / "model_runs.csv", float_precision="round_trip")
    baseline = original[original.model == "Hybrid"].set_index(["id", "policy"])
    beta = pd.read_csv(
        ROOT / "coefficients.csv", index_col=0, float_precision="round_trip"
    ).Hybrid.to_numpy()
    q90 = pd.read_csv(
        ROOT / "forecast_metrics.csv", index_col=0, float_precision="round_trip"
    ).loc["Hybrid", "q90"]
    q = {0: 0, 0.9: q90}
    rng = np.random.default_rng(EVAL_SEED)
    rows = []
    scores = []
    policies = SPECS[3:7]
    conditions = ["original", "wind_only", "same_curve", "larger_shock"]
    for j in range(1000):
        s = draw(rng, j)
        yhat = design(s) @ beta
        for cond in conditions:
            t = s.copy()
            if cond == "larger_shock":
                t["shock"] += 0.2
            X = features(t)
            X[0][:64, 0] = yhat
            if cond == "wind_only":
                X[1][:, 0] /= s["shock"]
            if cond == "same_curve":
                truth = LIBS[s["blocked"]][5] * X[3] / 3600 * s["base"]
                truth[:, 1:] *= s["shock"]
                X[2][:, :] = truth
            plan = ranks(X[0][:64], X[6])[0]
            scores.append(
                dict(condition=cond, id=j, score=X[2][plan].sum() / yhat[plan] - 1)
            )
            for spec in policies:
                row = record(t, X, spec, q)
                orig = baseline.loc[(j, spec[0])]
                del row["decision_us"]
                assert row["j"] == orig.j
                if cond == "original" or (
                    cond == "wind_only" and spec[0].startswith("Static")
                ):
                    assert all(row[k] == orig[k] for k in EVENTS + ["k", "action"])
                rows.append(dict(condition=cond, **row))
    df = pd.DataFrame(rows)
    scores = pd.DataFrame(scores)
    df.to_csv(ROOT / "stress_hybrid_runs.csv", index=False)
    scores.to_csv(ROOT / "stress_hybrid_scores.csv", index=False)
    totals = []
    contrasts = []
    rng = np.random.default_rng(BOOT_SEED + 2)
    groups = {}
    for cond in conditions:
        ss = scores[scores.condition == cond]
        for name, *_ in policies:
            a = df[(df.condition == cond) & (df.policy == name)].set_index("id")
            groups[cond, name] = a
            totals.append(
                dict(
                    condition=cond,
                    policy=name,
                    coverage90=(ss.score <= q90).mean(),
                    coverage0=(ss.score <= 0).mean(),
                    **a[EVENTS].sum().to_dict(),
                    **a.action.value_counts().to_dict(),
                )
            )
        for x, y in [("Adaptive", "Static"), ("Adaptive90", "Static90")]:
            a, b = groups[cond, x], groups[cond, y]
            assert (a.j == b.j).all()
            for r in paired(a, b, ["mission", "home", "violation", "rc"], rng):
                contrasts.append(dict(condition=cond, a=x, b=y, **r))
        if cond != "original":
            for name, *_ in policies:
                a, b = groups[cond, name], groups["original", name]
                for r in paired(a, b, ["mission", "home", "violation", "rc"], rng):
                    contrasts.append(
                        dict(condition=cond, a=name, b="original_" + name, **r)
                    )
    tab = pd.DataFrame(totals).fillna(0)
    tab.to_csv(ROOT / "stress_hybrid_summary.csv", index=False)
    pd.DataFrame(contrasts).drop(columns="p_binom").to_csv(
        ROOT / "stress_hybrid_pairs.csv", index=False
    )
    print(tab.to_string(index=False))


if __name__ == "__main__":
    stress()
