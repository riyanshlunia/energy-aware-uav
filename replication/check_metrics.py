"""Recompute matched completion and risk diagnostics from the supplied CSVs."""

import math

import numpy as np
import pandas as pd
from sim.paths import ROOT as root


def read(f):
    return pd.read_csv(root / (f + ".csv"))


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)


q = read("forecast_metrics").set_index("model").loc["Hybrid", "q90"]
z = read("choices").query('model=="Hybrid"')
e = z.actual - z.upper
check(
    np.round(
        [
            (z.upper * q / (1 + q)).mean(),
            np.mean(e * (0.9 - (e < 0).astype(int))),
            (e <= 0).mean(),
        ],
        3,
    ),
    [1.187, 0.136, 0.917],
)
physical = read("runs")
hybrid = read("model_runs").query('model=="Hybrid"')
for a, b, df, target in [
    (
        "Energy",
        "Time",
        physical,
        [[783, 6.627, 7.221, 181.69, 2.954], [783, 7.068, 7.214, 156.04, 2.959]],
    ),
    (
        "Energy",
        "Distance",
        physical,
        [[808, 6.651, 7.210, 181.45, 2.951], [808, 6.701, 7.159, 182.76, 2.912]],
    ),
    (
        "Adaptive",
        "Static",
        hybrid,
        [[558, 6.810, 7.243, 173.69, 2.003], [558, 6.824, 7.242, 173.48, 1.969]],
    ),
]:
    v = df.pivot(index="id", columns="policy")
    u = v.mission[a] * v.mission[b] == 1
    check(
        [
            [
                int(u.sum()),
                round(v.energy[m][u].mean(), 3),
                round(v.distance[m][u].mean() / 1000, 3),
                round(v.seconds[m][u].mean(), 2),
                round(v.exposure[m][u].mean(), 3),
            ]
            for m in (a, b)
        ],
        target,
    )
for df, policies, target in [
    (
        physical,
        ["Energy", "Time", "Distance", "Static", "Adaptive", "Adaptive90"],
        [
            [5.587, 6.021, 151.58, 97.37],
            [5.94, 6.007, 130.29, 93.55],
            [5.629, 5.975, 152.66, 96.54],
            [5.772, 6.038, 145.94, 95.10],
            [4.663, 5.016, 121.94, 77.66],
            [2.48, 2.609, 63.30, 100],
        ],
    ),
    (
        hybrid,
        ["Static", "Adaptive", "Adaptive90"],
        [
            [4.2, 4.399, 105.60, 99.67],
            [3.888, 4.129, 99.19, 91.78],
            [2.435, 2.554, 61.29, 100],
        ],
    ),
]:
    d = df.groupby("policy").mean(numeric_only=True).loc[policies]
    check(
        np.stack(
            [
                d.energy.round(3),
                (d.distance / 1000).round(3),
                d.seconds.round(2),
                (100 * d.mission / d.launch).round(2),
            ],
            axis=-1,
        ),
        target,
    )
d = physical.groupby("policy").exposure.mean()
check(
    d.loc[
        [
            "Adaptive90",
            "Adaptive80",
            "Adaptive95",
            "Reserve10",
            "Reserve30",
            "EnergyHigh",
            "ExposureHigh",
        ]
    ].round(3),
    [0.719, 0.849, 0.648, 1.051, 0.245, 0.869, 0.672],
)
assert math.ceil(math.log(0.05 / 136) / math.log(0.9)) == 76
check(
    np.round([100 * (1 - (0.05 / 136) ** (1 / n)) for n in (75, 76)], 3),
    [10.008, 9.883],
)
print("Resource, risk and policy comparisons verified.")
