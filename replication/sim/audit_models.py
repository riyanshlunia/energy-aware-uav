"""Independent checks of candidate forecasts, calibration, choices and paired stress results."""

import numpy as np
import pandas as pd
from audit import ROOT, check, legs, p, speeds
from sklearn.ensemble import RandomForestRegressor


def data(name):
    return pd.read_csv(ROOT / (name + ".csv"), float_precision="round_trip")


def build(f):
    X = []
    Y = []
    M = []
    U = []
    L = []
    Yalt = []
    for s in f.to_dict("records"):
        codes, paths, orig, rev = legs(s)
        xx = []
        y = []
        z = []
        for (i, k, u, v), path in zip(codes, paths):
            x = [path[0][4] / 3600] + [0.0] * 4
            for a, e in enumerate(path[1:]):
                x[1 + speeds.index(u if a < 2 else v)] += e[4] / 3600
            xx.append(x)
            y.append([edge[2] for edge in path] + [0.0] * (5 - len(path)))
            z.append([edge[1] * s["base"] for edge in path] + [0.0] * (5 - len(path)))
        X.append(xx[:64])
        Y.append(y)
        Yalt.append(z)
        M.append(orig)
        U.append(rev)
        D = s["D"]
        L.append([2 * D * p(40) / (40 * 3600), 2 * D, 2 * D / 40, 2 * D / 1000])
    return [np.array(a) for a in (X, Y, M, U, L, Yalt)]


def score(M, scale):
    return ((M / scale[:, None, :]) * np.array([0.45, 0.15, 0.15, 0.25])).sum(axis=-1)


def same(x, y):
    np.testing.assert_allclose(x, y, atol=1e-8, rtol=1e-8)


def main():
    r = np.arange(1000)
    train = data("fit")
    names = ["stem", "v24", "v32", "v40", "v48"]
    fitX, fitY, *_ = build(train)
    x = train[names].values
    y = train.energy.values
    same(x, fitX[r, train.plan])
    same(y, fitY[r, train.plan].sum(axis=1))
    prior = np.array([p(v) for v in (40, *speeds)])
    coefs = {
        "Physics": prior,
        "Linear": np.linalg.pinv(x) @ y,
        "Hybrid": np.linalg.lstsq(
            np.vstack([x, 0.1 * np.eye(5)]), np.r_[y, 0.1 * prior], rcond=None
        )[0],
    }
    all_time = x.sum(axis=1)
    coefs["Pooled"] = np.repeat((all_time @ y) / (all_time @ all_time), 5)
    for name, w in coefs.items():
        same(w, data("coefficients")[name].values)
    rf = RandomForestRegressor(
        n_estimators=160,
        max_features=0.8,
        min_samples_leaf=8,
        random_state=716065,
        n_jobs=1,
    ).fit(x, y)
    cal = data("calibration")
    s = data("scenarios")
    C, Z, MC, _, LC, _ = build(cal)
    X, Y, M, U, L, Yalt = build(s)
    B = L[:, 0] * s.budget.values / 0.8
    G = s.shock.values
    forecasts = data("predictions")
    same(X[r, forecasts.plan], forecasts[names])
    same(Y[r, forecasts.plan].sum(1), forecasts.energy)
    shp = data("shapley")
    same((forecasts[names].values - x.mean(0)) * coefs["Hybrid"], shp[names])
    same(shp[names].sum(1) + shp.base, forecasts.Hybrid)
    counts = data("model_counts").set_index(["model", "policy"])
    summaries = data("forecast_metrics").set_index("model")
    choices = data("choices").set_index("model")
    events = ["launch", "home", "mission", "violation", "rc"]
    logs = data("model_runs").set_index(["model", "policy"]).sort_index()
    checks = 0
    for name, t in summaries.iterrows():

        def forecast(A):
            return (
                A @ coefs[name]
                if name in coefs
                else rf.predict(A.reshape(-1, 5)).reshape(1000, 64)
            )

        pred = forecast(X)
        MC[:, :64, 0] = forecast(C)
        M[:, :64, 0] = pred
        err = pred[r, forecasts.plan] - forecasts.energy.values
        same(pred[r, forecasts.plan], forecasts[name])
        same(
            [
                np.mean(abs(err)),
                np.std(err) ** 2 + err.mean() ** 2,
                err.mean(),
                1 - np.mean(err**2) / forecasts.energy.var(ddof=0),
            ],
            [t.mae, t.rmse**2, t.bias, t.r2],
        )
        c = np.argmin(score(MC[:, :64], LC), axis=1)
        q = sorted(Z[r, c].sum(axis=1) / MC[r, c, 0] - 1)[900]
        check(q, t.q90)
        mix = score(M[:, :64], L)
        j = mix.argmin(axis=1)
        same(j, choices.loc[name].mix)
        bound = pred[r, j] * (1 + q)
        same(bound, choices.loc[name].upper)
        check(np.mean(Y[r, j].sum(1) <= bound), t.coverage)
        actual = Y[:, :64].sum(2)
        k = pred.argmin(1)
        regret = actual[r, k] - actual.min(1)
        same(regret, choices.loc[name].regret)
        check(regret.mean(), t.regret)
        check(np.mean(k == actual.argmin(1)), t.optimal)
        conditions = ["original"]
        if name in ("Hybrid", "Physics"):
            conditions += ["wind_only", "larger_shock", "same_curve"]
            tag = "stress_hybrid" if name == "Hybrid" else "stress"
            tab = data(tag + "_summary").set_index(["condition", "policy"])
            stress = data(tag + "_runs").set_index(["condition", "policy"]).sort_index()
        for cond in conditions:
            truth = Yalt.copy() if cond == "same_curve" else Y.copy()
            revised = U.copy()
            if cond == "larger_shock":
                ratio = ((G + 0.2) / G)[:, None]
                revised[:, :, 0] *= ratio
                truth[:, :, 1:] *= ratio[:, :, None]
            if cond == "wind_only":
                revised[:, :, 0] /= G[:, None]
            postscore = score(revised[:, :64], L)
            for policy in ("Adaptive", "Static", "Adaptive90", "Static90"):
                margin = q if policy.endswith("90") else 0.0
                valid = pred * (1 + margin) <= 0.8 * B[:, None]
                launch = valid.any(1)
                init = np.where(valid, mix, np.inf).argmin(1)
                final = init.copy()
                if policy.startswith("Adaptive"):
                    limit = 0.8 * B - truth[:, 0, 0]
                    valid2 = revised[:, :64, 0] <= limit[:, None]
                    trigger = ~valid2[r, init]
                    best = np.where(valid2, postscore, np.inf).argmin(1)
                    alt = 64 + revised[:, 64:, 0].argmin(1)
                    final[trigger] = np.where(valid2.any(1), best, alt)[trigger]
                total = truth[r, final].sum(axis=1)
                home = launch & (total <= B)
                mission = home & (final < 64)
                violation = launch & (total > 0.8 * B)
                measures = np.stack(
                    [launch, home, mission, violation, mission & ~violation], axis=1
                )

                def verify(rec, agg):
                    nonlocal checks
                    same(rec.sort_values("id")[events].values, measures)
                    same(rec.sort_values("id").j, np.where(launch, init, -1))
                    same(rec.sort_values("id").k, np.where(launch, final, -1))
                    same(agg[events], measures.sum(axis=0))
                    checks += len(rec)

                if cond == "original":
                    verify(logs.loc[(name, policy)], counts.loc[(name, policy)])
                if name in ("Hybrid", "Physics"):
                    verify(stress.loc[(cond, policy)], tab.loc[(cond, policy)])
                    check(
                        np.mean(truth[r, j].sum(1) <= bound),
                        tab.loc[(cond, policy)].coverage90,
                    )
    assert checks == 52000
    print(
        "Forecast, model selection and paired stress audit passed for",
        checks,
        "records.",
    )


if __name__ == "__main__":
    main()
