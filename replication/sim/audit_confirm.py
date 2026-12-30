"""Cross-check the complete follow-up study without importing its simulator.

Independently reconstruct scalar travel times and vectorize the policy checks.
Invert binomial tails numerically instead of taking beta quantiles.
"""

import numpy as np
import pandas as pd
from audit import ROOT, check
from audit_models import build, data, same, score
from scipy.optimize import brentq
from scipy.stats import binom

N = 4000
R = np.arange(N)
EVENTS = ["launch", "home", "mission", "violation", "rc"]
WORLDS = ("nominal", "shift")


def policies(i, q):
    if i == 68:
        return "Hybrid", "Adaptive", q
    return (
        ("Physics", "Hybrid")[i // 34],
        ("Static", "Adaptive")[i // 17 % 2],
        (i % 17) * 0.04,
    )


def bound(x, n):
    if n == 0 or x == n:
        return 1.0
    return brentq(lambda p: binom.cdf(x, n, p) - 0.05 / 136, 0.0, 1.0, xtol=1e-14)


def validate(tag, seed, selected):
    s = data(tag + "_inputs")
    rng = np.random.default_rng(seed)
    # Regenerate the design separately and check all logged values.
    draws = []
    for j in R:
        block = rng.uniform
        draws.append(
            [
                j,
                block(2000, 5000),
                rng.choice([-1, 0, 1]),
                block(-9, 9),
                block(-7, 7),
                block(-4, 4),
                block(-4, 4),
                block(-4, 4),
                block(-6, 6),
                block(-3, 3),
                block(0.94, 1.06),
                block(0.90, 1.36),
                block(0.90, 1.66),
                rng.normal(0, 0.08),
            ]
        )
    same(np.array(draws), s.to_numpy())
    raw = pd.read_csv(ROOT / (tag + "_rows.csv.gz")).sort_values(
        ["world", "rule", "id"]
    )
    assert len(raw) == N * 2 * len(selected)
    raw = raw.set_index(["world", "rule"]).sort_index()
    results = (
        data("bounds" if tag == "grid" else "confirm_results")
        .set_index(["world", "rule"])
        .sort_index()
    )
    assert len(results) == 2 * len(selected)
    beta = data("coefficients").Hybrid.values
    q = data("forecast_metrics").set_index("model").loc["Hybrid"].q90
    X, Y, M, U, L, _ = build(s)
    hybrid = X @ beta
    B = L[:, 0] * s.budget.values / 0.8
    limit = 0.8 * B
    remaining = limit - Y[:, 0, 0]
    G = s.shock.values
    count = 0
    for world in WORLDS:
        shock = G + 0.2 * (world == "shift")
        truth = Y[:, :, 0] + (shock / G)[:, None] * Y[:, :, 1:].sum(axis=2)
        updated = U.copy()
        updated[:, :, 0] *= (np.maximum(0.1, shock + s.noise.values) / G)[:, None]
        feasible = updated[:, :64, 0] <= remaining[:, None]
        best = np.where(feasible, score(updated[:, :64], L), np.inf).argmin(1)
        abort = 64 + np.argmin(updated[:, 64:, 0], axis=1)
        replacement = np.where(feasible.any(1), best, abort)
        for i in selected:
            name, mode, margin = policies(i, q)
            a = M[:, :64].copy()
            if name == "Hybrid":
                a[:, :, 0] = hybrid
            feasible = a[:, :, 0] * (1 + margin) <= limit[:, None]
            launch = feasible.any(1)
            init = np.where(feasible, score(a, L), np.inf).argmin(1)
            trigger = (mode == "Adaptive") & (updated[R, init, 0] > remaining)
            final = np.where(trigger, replacement, init)
            consumption = truth[R, final]
            home = launch & (consumption <= B)
            mission = home & (final < 64)
            violation = launch & (consumption > limit)
            events = np.column_stack(
                [launch, home, mission, violation, mission & ~violation]
            ).astype(int)
            logged = raw.loc[(world, i)]
            same(logged.id, R)
            same(logged.j, np.where(launch, init, -1))
            same(logged.k, np.where(launch, final, -1))
            same(logged[EVENTS], events)
            agg = results.loc[(world, i)]
            assert (agg.model, agg["mode"]) == (name, mode)
            check(agg.margin, margin)
            same(agg[EVENTS].values.astype(int), events.sum(0))
            if launch.any():
                check(agg.risk, violation.sum() / launch.sum())
            else:
                assert np.isnan(agg.risk)
            if tag == "grid":
                independent = bound(int(violation.sum()), int(launch.sum()))
                check(agg.upper, independent)
                assert abs(agg.upper - independent) < 1e-11
            count += N
    print(tag, "verified records", count)
    return raw, results


def main():
    _, table = validate("grid", 925101, range(68))
    nominal = table.loc["nominal"]
    shifted = table.loc["shift"]
    eligible = [i for i in range(68) if nominal.loc[i].upper <= 0.1]
    robust = [i for i in eligible if shifted.loc[i].upper <= 0.1]
    assert eligible and robust
    winner = max(eligible, key=lambda i: nominal.loc[i].rc)
    safe = max(robust, key=lambda i: min(nominal.loc[i].rc, shifted.loc[i].rc))
    print(
        "Checked 136 simultaneous upper bounds. Zero-launch cells",
        sum(table.launch == 0),
    )
    print(
        "Eligible under nominal, shifted, and both",
        len(eligible),
        sum(shifted.upper <= 0.1),
        len(robust),
    )
    print("Selected nominal and two-world policies", winner, safe)
    choices = {"nominal": winner, "shift": safe, "quantile": 68, "point": 51}
    logs, _ = validate("confirm", 925102, sorted(set(choices.values())))
    outputs = data("confirm_contrasts")
    rng = np.random.default_rng(925103)
    assert len(outputs) == 6
    for row in outputs.itertuples():
        d = (
            logs.loc[(row.world, choices[row.a])].rc.values
            - logs.loc[(row.world, choices[row.b])].rc.values
        )
        check(d.mean(), row.diff)
        means = np.concatenate(
            [d[rng.integers(N, size=(100, N))].mean(1) for _ in range(50)]
        )
        same(np.quantile(means, [0.025, 0.975]), np.array([row.lo, row.hi]))
    print("All six paired contrasts and percentile intervals verified.")


if __name__ == "__main__":
    main()
