"""Post hoc sensitivity to the power map. Hold forecasts, plans and weather fixed."""

import numpy as np
import pandas as pd
from audit import legs
from experiment import ROOT, features


def run():
    S = pd.read_csv(ROOT / "scenarios.csv", float_precision="round_trip")
    P = pd.read_csv(ROOT / "predictions.csv")
    chosen = pd.read_csv(ROOT / "choices.csv").pivot(
        index="id", columns="model", values="minimum"
    )
    q = np.arange(len(S))
    flat = []
    curved = []
    for s in S.to_dict("records"):
        X = features(s)
        t = X[3][:64]
        a = 119 * s["base"] * (t[:, 0] + s["shock"] * t[:, 1:].sum(axis=1)) / 3600
        b = X[2][:64].sum(1)
        # Scalar calculation checks both endpoint profiles.
        codes, paths, _, _ = legs(s)
        assert np.allclose(
            a,
            [
                sum(
                    119 * s["base"] * leg[5] * (1 if i == 0 else s["shock"]) / 3600
                    for i, leg in enumerate(path)
                )
                for path in paths[:64]
            ],
        )
        assert np.allclose(b, [sum(leg[2] for leg in path) for path in paths[:64]])
        flat.append(a)
        curved.append(b)
    # The difference in regrets cancels the per-offer optimum and is affine.
    h = np.array([flat, curved])
    d = h[:, q, chosen.Pooled.values] - h[:, q, chosen.Physics.values]
    x, y = d.mean(1)
    theta = -x / (y - x)
    boot = np.random.default_rng(97811).integers(len(q), size=(5000, len(q)))
    a, b = d[:, boot].mean(axis=2)
    assert (b > a).all()
    lo, hi = np.quantile(-a / (b - a), [0.025, 0.975])
    print("Crossover", theta, lo, hi, x, y)
    pd.DataFrame(dict(offer=q, flat=d[0], curved=d[1])).to_csv(
        ROOT / "crossover.csv", index=False
    )
    pd.DataFrame([dict(theta=theta, lo=lo, hi=hi, flat=x, curved=y)]).to_csv(
        ROOT / "crossover_summary.csv", index=False
    )
    out = []
    for theta in np.linspace(0, 1, 21):
        truth = (1 - theta) * np.array(flat) + theta * np.array(curved)
        for label in ["Physics", "Pooled", "Hybrid"]:
            pred = P[label].values
            g = truth[q, chosen[label].values] - truth.min(1)
            out.append(
                dict(
                    theta=theta,
                    model=label,
                    mae=np.mean(abs(pred - truth[q, P.plan.values])),
                    regret=g.mean(),
                    optimal=np.mean(g == 0),
                )
            )
    df = pd.DataFrame(out)
    M = pd.read_csv(ROOT / "forecast_metrics.csv").set_index("model")
    for r in df[df.theta == 1].itertuples():
        assert np.allclose([r.regret, r.mae], M.loc[r.model, ["regret", "mae"]])
    df.to_csv(ROOT / "shape.csv", index=False)
    print(df.pivot(index="theta", columns="model", values=["mae", "regret"]).round(4))


if __name__ == "__main__":
    run()
