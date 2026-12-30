# Reproducing the benchmark

All commands run from the repository root. The reference run used CPython 3.12.14 on Linux x86-64. Numeric dependencies are pinned in [requirements.txt](../requirements.txt). The simulator is CPU-based. The full run includes fitting, 20 repeated trials, 5,000-resample comparisons, sensitivity experiments, a two-regime policy screen and independent audits.

## 1. Set up

On macOS or Linux with Python 3.12 installed, use the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell the corresponding setup is

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run Python with assertions enabled. Data generation and checks do not access the network after installation.

## 2. Check the saved run

```bash
python -m unittest discover -s tests -v
python replication/verify.py
```

These commands are equivalent to `make verify`. The 11 tests use small deterministic cases. The verifier checks the 38 files listed in [SHA256SUMS](../results/SHA256SUMS), counts the compressed policy rows, then performs the following checks.

- [Route audit](../replication/sim/audit.py) solves the wind triangle independently and reconstructs 13,000 physical-policy decisions.
- [Forecast audit](../replication/sim/audit_models.py) refits the predictors, recomputes contributions and decisions, and checks 20,000 model-policy rows and 32,000 stress-test rows.
- [Policy audit](../replication/sim/audit_confirm.py) checks 544,000 calibration and 32,000 evaluation decisions. It inverts binomial tails for 136 bounds and reconstructs the six paired contrasts and their percentile intervals.
- [Metric checks](../replication/check_metrics.py) recompute costs on shared assignments, costs across all offers, risk thresholds and sensitivity results.

Some policy rows deliberately repeat baseline decisions. The independent unit is the mission offer. The [data dictionary](data-dictionary.md) lists join keys and seeds by cohort.

## 3. Recompute from the generators

```bash
python replication/reproduce.py runs/replay
python replication/compare.py runs/replay
```

These two commands are equivalent to `make reproduce`. The runner refuses to overwrite an existing output directory. Use `make reproduce OUT=runs/second` or pass a new path to both Python commands for another run. The simulation stages generate their own inputs without reading saved outputs. The comparison reads the archive only after generation.

The [runner](../replication/reproduce.py) sets `UAV_RESULTS_DIR` separately for each process. Its stage order is important. Avoid pointing standalone stage scripts at the tracked results directory.

1. [experiment.py](../replication/sim/experiment.py) samples wind, closures, power multipliers and budgets. It evaluates the physical model and its baseline policies.
2. [learn.py](../replication/sim/learn.py) fits the four learned predictors, evaluates all five models and computes marginal Shapley values. [replicate.py](../replication/sim/replicate.py) draws 20 independent repetitions for the four coefficient-based models.
3. [stress.py](../replication/sim/stress.py) and [stress_hybrid.py](../replication/sim/stress_hybrid.py) perturb the power map, multiplier or observations. [strata.py](../replication/sim/strata.py) groups outcomes. [analysis.py](../replication/sim/analysis.py) computes paired intervals and the combined Holm adjustment.
4. [confirm.py](../replication/sim/confirm.py) selects policies using the calibration sample and evaluates four policies on the independent sample under the [recorded design](confirm_design.md).
5. [timing.py](../replication/sim/timing.py) measures host runtime. [shape.py](../replication/sim/shape.py) varies the dependence of power on speed with forecast decisions fixed.
6. The audit programs check the regenerated files.

The [comparison script](../replication/compare.py) reads all 37 CSV or compressed CSV tables in row order. It requires exact equality for discrete fields, then compares numeric fields with an absolute tolerance of 1e−9 and a relative tolerance of 1e−8. It ignores the microsecond columns `setup_us`, `decision_us`, `median_us`, `p95_us` and `us`, along with host measurements in `learn_timing.json`. File checksums apply to the archived run only. CPU load, library implementations and compression can change bytes even when numerical outputs agree.

## 4. Generate the chart

The plot uses a separate optional Matplotlib dependency. To plot a fresh run, use

```bash
python -m pip install -r requirements-plot.txt
python replication/plot.py --results runs/replay --output runs/replay/comparison.png
```

Running `python replication/plot.py` without arguments rebuilds the README chart from the archived results. The plot compares average prediction error on assigned plans with average excess demand after route selection. These two statistics answer different questions and have different scales.
