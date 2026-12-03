"""Regenerate every number and figure of the report, in order.

Usage (from the repository root):
    python main.py           # run the four steps
    python main.py --list    # show the steps and what each one writes

All simulations use fixed seeds, so the JSON files and figures are reproduced exactly; the only values
that change between machines are the run times measured in results/critical_checks.json.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("src/icpd_repro.py", "reimplementation of iCPD, scenarios A, B, C, H and no change -> results/reproduction.json"),
    ("src/critical_checks.py", "exact posterior vs MCMC, false alarms, costs -> results/critical_checks.json"),
    ("src/plots.py", "report figures (trigger, posterior, replicas, false alarms) -> figures/"),
    ("src/blind_spots.py", "blind spots: CUSUM comparison and prior uncertainty -> results/blind_spots.json, figures/"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args()
    if args.list:
        for script, what in STEPS:
            print(f"{script:24s} {what}")
        return
    for script, _ in STEPS:
        t0 = time.perf_counter()
        print(f">> python {script}")
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
        print(f"   done in {time.perf_counter() - t0:.1f} s")
    print(">> finished; outputs are in results/ and figures/")


if __name__ == "__main__":
    main()
