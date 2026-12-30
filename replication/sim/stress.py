"""Paired one-factor stress checks. Uses pre-existing original outputs unchanged."""

import numpy as np
import pandas as pd
from experiment import (
    BOOT_SEED,
    COSTS,
    EVAL_SEED,
    EVENTS,
    LIBS,
    ROOT,
    SPECS,
    draw,
    features,
    paired,
    record,
    reference,
)


def stress():
    original = pd.read_csv(ROOT / "runs.csv", float_precision="round_trip").set_index(
        ["id", "policy"]
    )
    scenarios = pd.read_csv(ROOT / "scenarios.csv", float_precision="round_trip")
    levels = pd.read_csv(ROOT / "coverage.csv", float_precision="round_trip")
    q = dict(zip(levels.level, levels.q))
    rng = np.random.default_rng(EVAL_SEED)
    rows = []
    stats = []
    policies = [
        spec
        for spec in SPECS
        if spec[0] in ("Static", "Adaptive", "Static90", "Adaptive90")
    ]
    conditions = ["original", "wind_only", "same_curve", "larger_shock"]
    for j in range(1000):
        s = draw(rng, j)
        for key, val in s.items():
            assert scenarios.iloc[j][key] == val
        for cond in conditions:
            t = s.copy()
            if cond == "larger_shock":
                t["shock"] += 0.2
            X = features(t)
            if cond == "wind_only":
                # Keep the true post-fork shock. Remove it only from the suffix predictor.
                X[1][:, 0] /= s["shock"]
            if cond == "same_curve":
                # Independent implementation via nominal power times realized flight time.
                truth = LIBS[s["blocked"]][5] * X[3] / 3600 * s["base"]
                truth[:, 1:] *= s["shock"]
                X[2][:, :] = truth
            ref = reference(t, X)
            stats.append(
                dict(
                    condition=cond,
                    id=j,
                    score=ref["score"],
                    forecast=ref["mix_forecast"],
                    actual=ref["mix_actual"],
                )
            )
            for spec in policies:
                row = record(t, X, spec, q)
                orig = original.loc[(j, spec[0])]
                del row["decision_us"]
                for k in ["B0", "j", "launch", "forecast"]:
                    assert np.isclose(
                        row[k] if row[k] != None else np.nan, orig[k], equal_nan=True
                    )
                if cond == "original" or (
                    cond == "wind_only" and spec[0].startswith("Static")
                ):
                    for k, v in row.items():
                        if k in ("id", "policy", "updated"):
                            continue
                        if k == "action":
                            assert orig[k] == v
                        else:
                            assert np.isclose(
                                orig[k], v if v != None else np.nan, equal_nan=True
                            )
                if cond in ("wind_only", "original"):
                    assert ref["score"] == scenarios.iloc[j].score
                rows.append(dict(condition=cond, **row))
    df = pd.DataFrame(rows)
    scores = pd.DataFrame(stats)
    df.to_csv(ROOT / "stress_runs.csv", index=False)
    scores.to_csv(ROOT / "stress_scores.csv", index=False)
    totals = []
    contrasts = []
    rng = np.random.default_rng(BOOT_SEED + 1)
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
                    coverage90=(ss.score <= q[0.9]).mean(),
                    coverage0=(ss.score <= 0).mean(),
                    **a[EVENTS].sum().to_dict(),
                    **a[COSTS].mean().to_dict(),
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
    tab.to_csv(ROOT / "stress_summary.csv", index=False)
    pd.DataFrame(contrasts).drop(columns="p_binom").to_csv(
        ROOT / "stress_pairs.csv", index=False
    )
    print(tab.drop(columns=COSTS).to_string(index=False))


if __name__ == "__main__":
    stress()
