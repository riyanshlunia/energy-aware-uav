# Energy-aware UAV mission planning

[Methods](docs/methods.md) · [Reproduce the experiments](docs/reproduction.md) · [Data dictionary](docs/data-dictionary.md) · [Results](results/) · [Citation](CITATION.cff)

**Does a better energy forecast lead to a better route?** This benchmark tests five predictors on the same simulated fixed-wing inspection missions. Each mission offers 64 round trips with different airspeeds and corridors. The planner can decline the mission, revise the plan in flight, or return home before reaching the inspection target.

![Forecast error and route selection regret for all five models. Constant power has lower error than the physical model but much higher excess energy.](docs/forecast-and-regret.png)

The left panel measures error on one randomly assigned plan per mission. The right panel measures the excess energy of the chosen plan over the best of all 64 under realized conditions. **Lower is better on both axes.** The constant-power model improved forecast error relative to the physical model but always ranked plans by duration. The direction of the error and route-cost differences persisted across [20 repeat experiments](results/replications.csv). [Chart data](results/forecast_metrics.csv) · [Plotting code](replication/plot.py)

## Quick start

Use Python 3.12. The archived data are included, so the checks require no external dataset or API key.

```bash
git clone https://github.com/riyanshlunia/energy-aware-uav.git
cd energy-aware-uav
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make verify
```

Run `make reproduce` to generate a fresh sample with the fixed seeds, rerun the numerical checks and compare all 37 scientific tables with the archive. It writes to a new directory under `runs/`. The [reproduction guide](docs/reproduction.md) includes commands without Make, Windows setup, tolerance details and instructions for an additional run.

## What changes when the aircraft can turn back?

With the hybrid point forecast, static and adaptive execution admitted the same 608 of 1,000 offered missions. Adaptive execution lowered reserve violations from 99 to 41. Of the 58 avoided violations, **50 came from returning before inspection** and eight came from changing the route or airspeed while completing the mission. Reserve-compliant completions rose from 509 to 517. [Matched decisions](results/model_runs.csv) · [Paired comparisons](results/inference.csv)

A separate experiment evaluated 68 policies on 4,000 calibration missions, then tested the selected policies on 4,000 independent offers. The comparison below uses the higher-demand condition and a 20% terminal reserve.

| Screening criterion | Launches / 4,000 offers | Violations / launches | Compliant completions / 4,000 offers |
| --- | ---: | ---: | ---: |
| Nominal demand only | 2,456 | 355 / 2,456 (14.45%) | 1,265 |
| Both demand regimes | 521 | 19 / 521 (3.65%) | 488 |

The second rule accepted fewer missions. Reporting completed inspections alongside risk makes that tradeoff visible. [Screening protocol](docs/confirm_design.md) · [Calibration bounds](results/bounds.csv) · [Independent evaluation](results/confirm_results.csv)

## Research scope

This is a **simulation benchmark**. The power lookup, wind distributions, exposure measure and battery budgets are experimental assumptions. The model omits turning dynamics, altitude, payload variation, voltage sag, landing and battery aging. Reaching the home node does not establish safe recovery. No field telemetry or real-flight safety claims are included.

The level-flight power curve uses the example coefficients in [Zeng and Zhang, 2017](https://doi.org/10.1109/TWC.2017.2688328). See the [methods](docs/methods.md) for equations, wind assumptions and limits on interpretation.

## Reusing these results

Use the release tag and commit hash when reporting a comparison. GitHub's **Cite this repository** option reads [CITATION.cff](CITATION.cff). The simulator and audits are under [replication/sim](replication/sim/), with [unit tests](tests/test_model.py) covering geometry, information available at planning time, energy accounting and reserve boundaries. The [result manifest](results/SHA256SUMS) records exact file checksums.
