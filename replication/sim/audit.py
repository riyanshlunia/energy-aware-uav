"""Independent scalar cross-check of all synthetic planner records.

No planner imports. Rebuild graph, forecast, ground speed (via quadratic
root), launch choices, action and partial-flight resources from CSV.
"""

import csv
import math
from collections import Counter
from itertools import product

from paths import ROOT


def read(name):
    with open(ROOT / (name + ".csv")) as f:
        yield from csv.DictReader(f)


def check(a, b):
    assert abs(float(a) - float(b)) < 1e-8, (a, b)


speeds = (24, 32, 40, 48)


def p(v):
    return 2250 / v + 9.26e-4 * v**3


def legs(s):
    R = s["D"]
    lanes = [z for z in [-1, 0, 1] if z != s["blocked"]]
    H = (0, 0)
    F = (0.25, 0)
    W = (1, 0)

    def path(i, k, u, v):
        if i == 2:
            coords = (H, F, H)
            codes = (2, 2)
            speeds = (40, u)
        else:
            coords = (H, F, (0.5, 0.15 * i), W, (0.5, 0.15 * k), H)
            codes = (2, i, i, k, k)
            speeds = (40, u, u, v, v)
        path = []
        for a, (z, V) in enumerate(zip(codes, speeds)):
            dx = coords[a + 1][0] - coords[a][0]
            dy = coords[a + 1][1] - coords[a][1]
            d = math.hypot(dx, dy)
            intensity = {2: 0.4, -1: 0.1, 0: 0.4, 1: 0.75}[z]
            east = (
                s["east"]
                + {-1: s["offset_m"], 0: s["offset_0"], 1: s["offset_p"], 2: 0}[z]
            )
            north = s["north"]

            def duration(e, n):
                # (V^2-||w||^2)t^2 + 2 (w dot d) t - ||d||^2 = 0
                dot = e * dx + n * dy
                h = V**2 - e**2 - n**2
                return R * (math.sqrt(dot**2 + h * d * d) - dot) / h

            t0 = duration(east, north)
            t = duration(east + s["delta_e"], north + s["delta_n"]) if a else t0
            g = s["shock"] if a else 1
            P = {24: 110, 32: 99, 40: 119, 48: 155}[V]
            path.append(
                (
                    p(V) * t0 / 3600,
                    g * p(V) * t / 3600,
                    g * s["base"] * P * t / 3600,
                    d * R,
                    t0,
                    t,
                    intensity * d * R / 1000,
                )
            )
        return path

    parameters = [
        *product(lanes, lanes, speeds, speeds),
        *((2, 2, u, u) for u in speeds),
    ]
    paths = [path(*z) for z in parameters]
    at0 = [
        tuple(sum(edge[c] for edge in route) for c in (0, 3, 4, 6)) for route in paths
    ]
    at1 = [
        tuple(sum(edge[c] for edge in route[1:]) for c in (1, 3, 5, 6))
        for route in paths
    ]
    return parameters, paths, at0, at1


def assess():
    c = list(read("calibration"))
    vals = sorted(float(t["mix_actual"]) / float(t["mix_forecast"]) - 1 for t in c)
    q = {level: vals[math.ceil(level * 1001) - 1] for level in (0.8, 0.9, 0.95)}
    q[0] = 0
    assert len(c) == 1000
    for item in read("coverage"):
        check(q[float(item["level"])], item["q"])
    sim = iter(read("runs"))
    tests = Counter()
    for name in ["calibration", "scenarios"]:
        for row in read(name):
            s = {k: float(v) for k, v in row.items() if k != "setup_us"}
            codes, paths, orig, rev = legs(s)
            D = s["D"]
            scales = (2 * D * p(40) / (40 * 3600), 2 * D, 2 * D / 40, 2 * D / 1000)
            B = scales[0] * s["budget"] / 0.8

            def rank(policy, table, ix):
                if policy == "Distance":
                    w = (0, 1, 0, 0)
                elif policy == "Energy":
                    w = (1, 0, 0, 0)
                elif policy == "Time":
                    w = (0, 0, 1, 0)
                elif policy == "EnergyHigh":
                    w = (0.7, 0.1, 0.1, 0.1)
                elif policy == "ExposureHigh":
                    w = (0.2, 0.1, 0.1, 0.6)
                else:
                    w = (0.45, 0.15, 0.15, 0.25)
                vals = table[ix]
                return (
                    sum(v * x / sc for v, x, sc in zip(vals, w, scales)),
                    vals[0],
                    vals[1],
                    ix,
                )

            for y, z in [
                ("Weighted", "mix"),
                ("Energy", "energy"),
                ("Time", "fast"),
                ("Distance", "short"),
            ]:
                j = min(range(64), key=lambda i: rank(y, orig, i))
                check(j, s[z + "_j"])
                check(orig[j][0], s[z + "_forecast"])
                check(sum(edge[2] for edge in paths[j]), s[z + "_actual"])
                check(orig[j][2], s[z + "_seconds"])
            check(s["score"], s["mix_actual"] / s["mix_forecast"] - 1)
            tests[name] += 1
            if name == "calibration":
                continue
            for _ in range(13):
                r = next(sim)
                check(r["id"], s["id"])
                policy = r["policy"]
                level = {"Adaptive80": 0.8, "Adaptive95": 0.95}.get(
                    policy,
                    0
                    if policy in ("Distance", "Time", "Energy", "Static", "Adaptive")
                    else 0.90,
                )
                reserve = {"Reserve10": 0.1, "Reserve30": 0.3}.get(policy, 0.2)
                check(r["allowance"], q[level])
                check(r["reserve"], reserve)
                maxE = B * (1 - reserve)
                j = min(
                    (i for i in range(64) if orig[i][0] * (1 + q[level]) <= maxE),
                    default=-1,
                    key=lambda i: rank(policy, orig, i),
                )
                launch = j >= 0
                k = j
                action = "reject"
                if launch:
                    check(r["forecast"], orig[j][0])
                    check(r["updated"], rev[j][0])
                    action = "static"
                    if policy not in (
                        "Static",
                        "Static90",
                        "Distance",
                        "Time",
                        "Energy",
                    ):
                        action = "retain"
                        remaining = maxE - paths[j][0][2]
                        if rev[j][0] > remaining:
                            action = "switch"
                            k = min(
                                (i for i in range(64) if rev[i][0] <= remaining),
                                default=-1,
                                key=lambda i: rank(policy, rev, i),
                            )
                            if k == -1:
                                k = min(range(64, 68), key=lambda i: rev[i][0])
                                action = (
                                    "abort" if rev[k][0] <= remaining else "emergency"
                                )
                    for c, t in zip(
                        ("out", "back", "out_speed", "back_speed"), codes[k]
                    ):
                        check(r[c], t)
                check(r["j"], j)
                check(r["k"], k)
                check(r["launch"], launch)
                assert r["action"] == action
                left = B
                d = t = x = 0
                check(r["B0"], B)
                for i in range(5):
                    if launch and i < len(paths[k]):
                        edge = paths[k][i]
                        f = min(left / edge[2], 1)
                        d += edge[3] * f
                        t += edge[5] * f
                        x += edge[6] * f
                        left = max(0, left - edge[2])
                    check(r["B" + str(i + 1)], left)
                for c, v in zip(
                    ("energy", "distance", "seconds", "exposure"), (B - left, d, t, x)
                ):
                    check(r[c], v)
                home = launch and sum(e[2] for e in paths[k]) <= B
                completed = home and k < 64
                violation = left < B * reserve
                for c, v in zip(
                    ("home", "mission", "violation", "rc"),
                    (home, completed, violation, completed and not violation),
                ):
                    check(r[c], v)
                tests["records"] += 1
    assert next(sim, None) is None
    assert tests == {"calibration": 1000, "scenarios": 1000, "records": 13000}
    print("Independent scalar route and energy audit passed.", dict(tests))


if __name__ == "__main__":
    assess()
