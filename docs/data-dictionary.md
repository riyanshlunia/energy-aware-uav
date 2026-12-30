# Data dictionary

The [results directory](../results/) contains CSV tables, including two gzip-compressed CSVs. The [simulation code](../replication/sim/) defines the values. All mission inputs, forecasts and outcomes are synthetic. **No raw telemetry is included.** No flight observations or fitted flight models enter the simulation.

## Cohorts and joins

One independent observation is an **offered mission**, including a mission declined before launch. The zero-based `id` starts again in every cohort. Join only within a cohort. Comparisons across policies, plans or demand regimes on the same offer are paired.

| Cohort | Seed | Offers | Input file and related rows |
|---|---:|---:|---|
| Model fitting | 716065 | 1,000 | `fit.csv`, one randomly assigned plan per offer |
| Reference calibration | 716062 | 1,000 | `calibration.csv`, used to set launch margins |
| Development evaluation | 716063 | 1,000 | `scenarios.csv` links by `id` to predictions, choices, policy runs and stress tests |
| Policy screening | 925101 | 4,000 | `grid_inputs.csv` links to `grid_rows.csv.gz` by `id` |
| Independent evaluation | 925102 | 4,000 | `confirm_inputs.csv` links to `confirm_rows.csv.gz` by `id` |

### Scenario fields

| Columns | Definition and units |
|---|---|
| `D`, `blocked` | Home-to-waypoint eastward extent in meters and closed lane index (−1 south, 0 center, +1 north). |
| `east`, `north`, `offset_m`, `offset_0`, `offset_p` | Background wind components and eastward adjustments for lanes −1, 0, +1, all in m/s. |
| `delta_e`, `delta_n` | Changes in wind after the decision fork, m/s. |
| `base`, `shock`, `noise` | Hidden power multiplier for all legs, additional post-fork multiplier and additive observation error for the latter. Only the grid and independent evaluation inputs include `noise`. |
| `budget`, `B0` | Dimensionless budget draw and resulting initial energy in Wh. With power `P` in watts as defined in [experiment.py](../replication/sim/experiment.py), `B0 = budget × 2D × P(40) / (0.8 × 40 × 3600)`. |

In `calibration.csv` and `scenarios.csv`, prefixes `mix`, `energy`, `fast` and `short` identify unconstrained physics-based selections by weighted cost, energy, time and distance. Suffixes `_j`, `_forecast`, `_actual` and `_seconds` give the plan index, predicted and realized full-plan energy in Wh, and predicted duration in seconds. `score = mix_actual / mix_forecast − 1`. These calculations ignore the energy budget.

## Forecasts and plan choice

- `fit.csv` and `predictions.csv` record the randomly assigned `plan` and realized `energy` (Wh). `stem` is predicted time in hours on the first leg at 40 m/s. `v24`, `v32`, `v40` and `v48` are predicted hours on subsequent legs at the indicated airspeed in m/s. The five model columns in `predictions.csv` give forecasts in Wh.
- `coefficients.csv` stores watts per duration feature for Pooled, Physics, Linear and Hybrid. Read the unnamed first column as the feature index. Forest has no coefficient vector. See [learn.py](../replication/sim/learn.py).
- `choices.csv` has one row per `id, model`. The weighted plan `mix` has realized energy `actual` and upper forecast `upper`, both in Wh. Separately, `minimum` minimizes predicted energy. Its `regret` is realized energy minus the lowest realized energy among all 64 full plans, in Wh.
- `forecast_metrics.csv` summarizes errors on assigned plans. `mae`, `rmse`, `bias` (forecast minus realized), and `delta` (MAE minus Physics MAE) use Wh. `r2` is dimensionless. `regret` is mean excess energy, `optimal` the fraction matching the realized minimizer, `q90` the calibrated fractional margin and `coverage` the fraction of weighted plans within the upper forecast. `coverage.csv` reports Physics coverage by nominal `level`, margin `q`, average extra `margin_wh` and quantile loss `pinball` in Wh. Level zero is the point forecast.
- `shapley.csv` has no ID column. Match **original row order** to `predictions.csv`. Its five contributions plus `base` reconstruct the Hybrid prediction in Wh. `diagnostic.csv` gives mean absolute contribution, mean MAE increase after permutation and its sample standard deviation over 12 shuffles, all in Wh.
- `replications.csv` contains 20 fresh fit/evaluation pairs keyed by `seed, model`. `shape.csv` varies `theta` from 0 (flat 119 W) to 1 (original power lookup). `crossover.csv` uses `offer` for development `id` and gives Pooled minus Physics regret at both endpoints in Wh. `crossover_summary.csv` gives their means and the estimated crossing.

## Decisions and outcomes

`runs.csv` has 13 Physics policies per `id`. `model_runs.csv` has five launch models and four policies per `id`, keyed by `id, model, policy`. Shared Physics rows repeat deliberately. The fork forecast uses the physics model even after a learned launch forecast.

| Columns | Interpretation |
|---|---|
| `plan`, `j`, `k` | Assigned, initially selected and executed plan indices. Full plans 0–63 enumerate open outbound lane, return lane, outbound airspeed and return airspeed in ascending lexicographic order. Codes 64–67 return directly from the fork at 24, 32, 40 or 48 m/s. Rejections have `j = k = −1`. |
| `out`, `back`, `out_speed`, `back_speed` | Executed lanes and airspeeds (m/s). Direct returns use lane code 2 and repeat the speed. Rejections use −9 in all four fields. |
| `reserve`, `allowance`, `forecast`, `updated` | Required fraction of initial energy, fractional launch margin, full forecast for `j` and revised remaining forecast for the same plan at the fork (Wh). Both forecasts are blank for rejections. |
| `action` | `reject`, `static`, `retain`, `switch`, `abort` (direct return) or `emergency` (direct return also fails the predicted reserve test). |
| `launch`, `home`, `mission`, `violation`, `rc` | Binary flags for departure, arrival at home, waypoint visit plus arrival, final energy strictly below reserve, and completion without violation. Home arrival includes early returns. Landing is outside the model. |
| `B1`–`B5`, `energy`, `distance`, `seconds`, `exposure` | Balances after each leg (Wh), padded with the last balance. Expenditure is in Wh, m, s and index-weighted km. Exposure is a modeled cost. Depletion truncates the final leg. Rejected offers use zero resources. |

`summary.csv` gives counts, fractions per launch (`*_launched`) and resource means per offer. `model_counts.csv` groups event totals by model and policy. `strata.csv` repeats these offers across five factor breakdowns. Sum groups within a single factor.

`stress_*` and `stress_hybrid_*` contain Physics and Hybrid replays, respectively. Add `condition` to the run key. `original` repeats the baseline, `wind_only` hides the power change, `same_curve` replaces the simulated power lookup with the physics curve, and `larger_shock` adds 0.20 to the multiplier. The `scores`, `summary` and `pairs` tables report reference scores, grouped outcomes and paired differences.

## Policy screening and comparisons

Both compressed tables use `id, world, rule`. The grid has 544,000 rows (68 rules × two worlds × 4,000 offers). Evaluation has 32,000 rows (four rules × two worlds × 4,000 offers). The `shift` world adds 0.20 to the `nominal` shock. Both share the observation error. [confirm.py](../replication/sim/confirm.py) defines the rule grid.

- `bounds.csv` and `confirm_results.csv` decode each `rule` by model, execution mode and fractional margin. `risk = violation / launch` is a proportion. In `bounds.csv`, `upper` is a simultaneous one-sided binomial risk bound. Zero launches give blank risk and bound 1.
- In `confirm_contrasts.csv`, `world` is the evaluation regime. The policy labels in `a` and `b` are `nominal` (rule 21), `shift` (rule 30, screened in both worlds) and `quantile` (rule 68). `diff` is the difference in compliant completions **per offer**. Rule 51 is the Hybrid point baseline.
- Paired differences equal the first named policy or model minus the second. Subsets can require joint launch or joint completion. `lo` and `hi` are 95% percentile intervals from 5,000 bootstrap resamples. `paired.csv` uses a six-test Holm family for Physics. `inference.csv` uses 12 tests across Physics and Hybrid. Empty adjusted values fall outside the specified family.

`setup_us` and `decision_us` time scenario preparation and cached policy search separately. `timing.csv` records combined Hybrid execution in microseconds (`us`) over three passes per offer. `learn_timing.json` records fit times in ms, batch inference in µs per 64 plans, and object sizes in bytes.
