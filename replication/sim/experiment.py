"""Synthetic, level-flight, waypoint-and-return benchmark. No telemetry used here.
All quantities SI, except energy in Wh and exposure in index-km. See docs/methods.md.
"""

import itertools
import math
import platform
import time

import numpy as np
import pandas as pd
from paths import ROOT
from scipy.stats import binomtest

CAL_SEED, EVAL_SEED, BOOT_SEED = 716062, 716063, 716064
SPEEDS = [24, 32, 40, 48]
WIND_BINS = [-1, 0, 1]
WEIGHTS = np.array([0.45, 0.15, 0.15, 0.25])
SPECS = [
    # name, objective, adaptive at fork?, calibration quantile at launch, reserve, weights
    ("Distance", "D", False, 0, 0.20, WEIGHTS),
    ("Time", "T", False, 0, 0.20, WEIGHTS),
    ("Energy", "E", False, 0, 0.20, WEIGHTS),
    ("Static", "W", False, 0, 0.20, WEIGHTS),
    ("Adaptive", "W", True, 0, 0.20, WEIGHTS),
    ("Static90", "W", False, 0.90, 0.20, WEIGHTS),
    ("Adaptive90", "W", True, 0.90, 0.20, WEIGHTS),
    ("Adaptive80", "W", True, 0.80, 0.20, WEIGHTS),
    ("Adaptive95", "W", True, 0.95, 0.20, WEIGHTS),
    ("Reserve10", "W", True, 0.90, 0.10, WEIGHTS),
    ("Reserve30", "W", True, 0.90, 0.30, WEIGHTS),
    ("EnergyHigh", "W", True, 0.90, 0.20, np.array([0.7, 0.1, 0.1, 0.1])),
    ("ExposureHigh", "W", True, 0.90, 0.20, np.array([0.2, 0.1, 0.1, 0.6])),
]
LOOKUP = {
    24: 110.0,
    32: 99.0,
    40: 119.0,
    48: 155.0,
}  # stipulated stress values, not aircraft data


def power(v):
    # Zeng & Zhang, arXiv:1608.01828v1, eq. 7 + numerical example, no auxiliary load
    return 0.000926 * v**3 + 2250 / v


def draw(rng, j):
    u = rng.uniform
    return dict(
        id=j,
        D=u(2000, 5000),
        blocked=int(rng.choice(WIND_BINS)),
        east=u(-9, 9),
        north=u(-7, 7),
        offset_m=u(-4, 4),
        offset_0=u(-4, 4),
        offset_p=u(-4, 4),
        delta_e=u(-6, 6),
        delta_n=u(-3, 3),
        base=u(0.94, 1.06),
        shock=u(0.90, 1.36),
        budget=u(0.90, 1.66),
    )


# Each tuple is (horizontal displacement/D, vertical map displacement/D,
# lane code, speed); code 2 means stem at y=0, with no lane wind offset.
def library(blocked):
    lanes = [l for l in WIND_BINS if l != blocked]
    paths = []
    labels = []
    for i, k, u, v in itertools.product(lanes, lanes, SPEEDS, SPEEDS):
        paths.append(
            [
                (0.25, 0, 2, 40),
                (0.25, 0.15 * i, i, u),
                (0.5, -0.15 * i, i, u),
                (-0.5, 0.15 * k, k, v),
                (-0.5, -0.15 * k, k, v),
            ]
        )
        labels.append((i, k, u, v))
    for v in SPEEDS:
        # zero-length padding after direct fork-to-home diversion
        paths.append([(0.25, 0, 2, 40), (-0.25, 0, 2, v)] + [(0, 0, 2, v)] * 3)
        labels.append((2, 2, v, v))
    dx, dy, lane, v = np.moveaxis(np.asarray(paths), -1, 0)
    length = np.hypot(dx, dy)
    ux = dx / np.where(length > 0, length, 1)
    uy = dy / np.where(length > 0, length, 1)
    lane = lane.astype(int)
    nominal = power(v)
    realized = np.vectorize(LOOKUP.get)(v)
    exposure = np.array([0.10, 0.40, 0.75, 0.40])[lane + 1]
    return (length, ux, uy, lane, v, nominal, realized, exposure, labels)


LIBS = {b: library(b) for b in WIND_BINS}


def features(s):
    L, x, y, lane, v, pred, obs, intensity, labels = LIBS[s["blocked"]]
    d = s["D"] * L
    exposure = d * intensity / 1000
    e = (
        s["east"]
        + np.array([s["offset_m"], s["offset_0"], s["offset_p"], 0.0])[lane + 1]
    )
    n = s["north"]

    def duration(ex, ny):
        g = np.sqrt(v**2 - (ex * y - ny * x) ** 2) + ex * x + ny * y
        assert np.min(g) > 0
        return d / g

    t0 = duration(e, n)
    t1 = duration(e + s["delta_e"], n + s["delta_n"])
    t1[:, 0] = t0[:, 0]
    p1 = pred * s["shock"]
    p1[:, 0] = pred[:, 0]
    p_actual = obs * (s["base"] * s["shock"])
    p_actual[:, 0] = obs[:, 0] * s["base"]

    # first 64 mission plans, last 4 are contingent diversion options only
    def totals(E, t, start):
        return np.column_stack([a[:, start:].sum(axis=1) for a in (E, d, t, exposure)])

    truth = p_actual * t1 / 3600
    init = totals(pred * t0 / 3600, t0, 0)
    revised = totals(p1 * t1 / 3600, t1, 1)
    scales = 2 * s["D"] * np.array([power(40) / 40 / 3600, 1.0, 1 / 40, 0.001])
    B = s["budget"] * scales[0] / 0.8
    return init, revised, truth, t1, d, exposure, scales, B, labels


def ranks(M, scales, obj="W", w=WEIGHTS):
    if obj == "W":
        criterion = (M / scales) @ w
    else:
        criterion = M[:, {"D": 1, "T": 2, "E": 0}[obj]]
    return np.lexsort((M[:, 1], M[:, 0], criterion))


def reference(s, X):
    M, _, truth, _, _, _, scales, _, _ = X
    outcomes = {}
    for label, obj in [("mix", "W"), ("energy", "E"), ("fast", "T"), ("short", "D")]:
        j = ranks(M[:64], scales, obj)[0]
        outcomes.update(
            {
                label + "_j": j,
                label + "_forecast": M[j, 0],
                label + "_actual": truth[j].sum(),
                label + "_seconds": M[j, 2],
            }
        )
    return {
        **s,
        **outcomes,
        "score": outcomes["mix_actual"] / outcomes["mix_forecast"] - 1,
    }


def calibrate(n):
    rng = np.random.default_rng(CAL_SEED)
    S = []
    for j in range(n):
        s = draw(rng, j)
        S.append(reference(s, features(s)))
    table = pd.DataFrame(S)
    table.to_csv(ROOT / "calibration.csv", index=False)
    scores = np.sort(table.score)
    return {
        0: 0,
        **{p: float(scores[math.ceil(p * (n + 1)) - 1]) for p in (0.8, 0.9, 0.95)},
    }


def plan(X, spec, q):
    name, obj, adaptive, level, reserve, w = spec
    M, R, truth, t, d, expo, scales, B, labels = X
    limit = (1 - reserve) * B
    order = ranks(M[:64], scales, obj, w)
    admitted = order[M[order, 0] * (1 + q[level]) <= limit]
    if not len(admitted):
        return -1, -1, "reject"
    j = admitted[0]
    if not adaptive:
        return j, j, "static"
    # only first-leg consumption is known at fork; neither the common hidden
    # factor nor the realized power lookup is supplied to the planner.
    avail = limit - truth[j, 0]
    if R[j, 0] <= avail:
        return j, j, "retain"
    options = ranks(R[:64], scales, obj, w)
    feasible = options[R[options, 0] <= avail]
    if len(feasible):
        return j, feasible[0], "switch"
    home = 64 + np.argmin(R[64:, 0])
    return j, home, "abort" if R[home, 0] <= avail else "emergency"


def record(s, X, spec, q):
    name, obj, adaptive, level, reserve, w = spec
    M, R, truth, t, d, expo, scales, B, labels = X
    start = time.perf_counter_ns()
    j, k, action = plan(X, spec, q)
    latency = (time.perf_counter_ns() - start) / 1000
    launch = int(j >= 0)
    tr = np.zeros(5)
    if launch:
        # partial traversal at constant power if the battery empties within an edge
        before = np.r_[0.0, truth[k, :-1].cumsum()]
        tr = np.clip((B - before) / np.where(truth[k] > 0, truth[k], 1), 0, 1)
        tr[truth[k] == 0] = 0
    a = truth[k] * tr
    energy = a.sum()
    home = int(launch and truth[k].sum() <= B)
    mission = int(home and k < 64)
    violation = int(energy > B * (1 - reserve))
    initial = M[j, 0] if launch else None
    return dict(
        id=s["id"],
        policy=name,
        reserve=reserve,
        allowance=q[level],
        B0=B,
        j=j,
        k=k,
        action=action,
        forecast=initial,
        updated=R[j, 0] if launch else None,
        launch=launch,
        home=home,
        mission=mission,
        violation=violation,
        rc=mission * (1 - violation),
        energy=energy,
        distance=d[k] @ tr,
        seconds=t[k] @ tr,
        exposure=expo[k] @ tr,
        decision_us=latency,
        **dict(
            zip(
                ["out", "back", "out_speed", "back_speed"],
                labels[k] if launch else [-9] * 4,
            )
        ),
        **{f"B{i + 1}": b for i, b in enumerate(np.maximum(0, B - np.cumsum(a)))},
    )


def evaluate(n, q):
    rng = np.random.default_rng(EVAL_SEED)
    rows = []
    scenarios = []
    for j in range(n):
        s = draw(rng, j)
        start = time.perf_counter_ns()
        X = features(s)
        elapsed = (time.perf_counter_ns() - start) / 1000
        scenarios.append({**reference(s, X), "setup_us": elapsed})
        for spec in SPECS:
            rows.append(record(s, X, spec, q))
    df = pd.DataFrame(rows)
    scenarios = pd.DataFrame(scenarios)
    df.to_csv(ROOT / "runs.csv", index=False)
    scenarios.to_csv(ROOT / "scenarios.csv", index=False)
    return df, scenarios


EVENTS = ["launch", "home", "mission", "violation", "rc"]
COSTS = ["energy", "distance", "seconds", "exposure"]


def paired(A, B, measures, rng):
    n = len(A)
    assert A.index.equals(B.index)
    out = []
    for m in measures:
        x = A[m] - B[m]
        boots = rng.choice(x.to_numpy(), size=(5000, n)).mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        i, j = sum(x > 0), sum(x < 0)
        out.append(
            dict(
                n=n,
                measure=m,
                difference=x.mean(),
                lo=lo,
                hi=hi,
                positive=i,
                negative=j,
                p_binom=binomtest(i, i + j).pvalue if m in EVENTS and i + j else np.nan,
            )
        )
    return out


def summary(df, S, q):
    totals = []
    rows = []
    grouped = {}
    for name, *_ in SPECS:
        a = df[df.policy == name].set_index("id")
        grouped[name] = a
        totals.append(
            dict(
                policy=name,
                **a[EVENTS].sum().to_dict(),
                **a[COSTS].mean().to_dict(),
                **{e + "_launched": a[e].sum() / a.launch.sum() for e in EVENTS[1:]},
                **a.action.value_counts().to_dict(),
                median_us=a.decision_us.median(),
                p95_us=a.decision_us.quantile(0.95),
            )
        )
    pd.DataFrame(totals).fillna(0).to_csv(ROOT / "summary.csv", index=False)
    rng = np.random.default_rng(BOOT_SEED)
    pairs = [
        ("Adaptive90", "Static90"),
        ("Adaptive", "Static"),
        ("Adaptive90", "Adaptive"),
        ("Energy", "Time"),
        ("Energy", "Distance"),
    ]
    for x, y in pairs:
        A = grouped[x]
        B = grouped[y]
        for tag, include, measures in [
            ("offered", A.launch >= 0, EVENTS),
            ("launched", (A.launch * B.launch) == 1, EVENTS[1:]),
            ("completed", (A.mission * B.mission) == 1, COSTS),
        ]:
            a = A[include]
            b = B[include]
            for r in paired(a, b, measures, rng):
                rows.append(
                    dict(
                        a=x,
                        b=y,
                        subset=tag,
                        mean_a=a[r["measure"]].mean(),
                        mean_b=b[r["measure"]].mean(),
                        **r,
                    )
                )
    # Family: exactly 2 adaptive-static contrasts x 3 endpoints over all offered missions.
    tests = [
        r
        for r in rows
        if r["subset"] == "offered"
        and r["measure"] in ["violation", "mission", "rc"]
        and r["b"].startswith("Static")
    ]
    for r in tests:
        if np.isnan(r["p_binom"]):
            r["p_binom"] = 1.0
    adj = 0
    for i, r in enumerate(sorted(tests, key=lambda r: r["p_binom"])):
        adj = max(adj, min(1, r["p_binom"] * (len(tests) - i)))
        r["p_holm"] = adj
    pd.DataFrame(rows).to_csv(ROOT / "paired.csv", index=False)
    results = []
    for level, offset in q.items():
        bound = S.mix_forecast * (1 + offset)
        err = S.mix_actual - bound
        results.append(
            dict(
                level=level,
                q=offset,
                coverage=(err <= 0).mean(),
                margin_wh=(bound - S.mix_forecast).mean(),
                pinball=np.maximum(level * err, (level - 1) * err).mean()
                if level
                else None,
            )
        )
    pd.DataFrame(results).to_csv(ROOT / "coverage.csv", index=False)
    for a, b in [("Adaptive90", "Static90"), ("Adaptive", "Static")]:
        assert (grouped[a].j == grouped[b].j).all()
    for a in grouped.values():
        assert (
            (a.rc <= a.mission).all()
            and (a.mission <= a.home).all()
            and (a.home <= a.launch).all()
        )
        assert np.allclose(a.B0 - a.energy, a.B5)
        assert (
            a.forecast * (1 + a.allowance) <= (1 - a.reserve) * a.B0
        ).sum() == a.launch.sum()
        assert ((a.B5 < a.reserve * a.B0) == a.violation).all()
    assert (S.fast_seconds <= S.energy_seconds + 1e-10).all() and (
        S.energy_forecast <= S.fast_forecast + 1e-10
    ).all()


if __name__ == "__main__":
    q = calibrate(1000)
    df, S = evaluate(1000, q)
    summary(df, S, q)
    print(q)
    print("Median and p95 setup time (us)", S.setup_us.quantile([0.5, 0.95]))
    print("Distinct time and energy plans", sum(S.fast_j != S.energy_j))
    print(
        "Python",
        platform.python_version(),
        "NumPy",
        np.__version__,
        "Pandas",
        pd.__version__,
    )
