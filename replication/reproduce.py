"""Run every experiment and its independent numerical checks in a fresh directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = (
    "experiment",
    "learn",
    "replicate",
    "stress",
    "stress_hybrid",
    "strata",
    "analysis",
    "confirm",
    "timing",
    "shape",
)
AUDITS = ("audit", "audit_models", "audit_confirm")


def run(directory, stages):
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    env = dict(os.environ, UAV_RESULTS_DIR=str(directory.resolve()))
    scripts = [HERE / "sim" / (name + ".py") for name in stages]
    scripts.append(HERE / "check_metrics.py")
    for script in scripts:
        print(f"\nRunning {script.name}", flush=True)
        subprocess.run([sys.executable, "-B", str(script)], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the rerun")
    output = parser.parse_args().output.resolve()
    if output.exists():
        parser.error(f"Choose a new directory. {output} already exists.")
    output.mkdir(parents=True)
    run(output, STAGES + AUDITS)
    print(f"Regenerated results in {output}")


if __name__ == "__main__":
    main()
