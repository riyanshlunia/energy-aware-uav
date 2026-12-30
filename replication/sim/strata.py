"""Descriptive post hoc stratification. Same rows appear in multiple factor groups."""

import numpy as np
import pandas as pd
from paths import ROOT


def run():
    a = pd.read_csv(ROOT / "model_runs.csv")
    s = pd.read_csv(ROOT / "scenarios.csv")
    s["wind_type"] = np.where(
        s.east.abs() <= s.north.abs(),
        "cross-dominant",
        np.where(s.east > 0, "eastward", "westward"),
    )
    s["length_bin"] = np.where(s.D >= 3500, ">=3500 m", "<3500 m")
    s["shock_bin"] = np.where(s.shock >= 1.13, ">=1.13", "<1.13")
    s["budget_bin"] = np.where(s.budget >= 1.28, ">=1.28", "<1.28")
    table = a.merge(s, on="id")
    table["offered"] = 1
    out = []
    for factor in ["wind_type", "length_bin", "blocked", "shock_bin", "budget_bin"]:
        part = (
            table.groupby(["model", "policy", factor])[
                ["offered", "launch", "mission", "home", "rc", "violation"]
            ]
            .sum()
            .reset_index()
        )
        part["factor"] = factor
        out.append(part.rename(columns={factor: "group"}))
    pd.concat(out).to_csv(ROOT / "strata.csv", index=False)


if __name__ == "__main__":
    run()
