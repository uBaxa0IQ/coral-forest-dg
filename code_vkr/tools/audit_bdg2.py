"""Recompute the descriptive full-data survey from verified official CSV files."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.audit import survey

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/bdg2")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "vkr/results/bdg2_survey")
    args = parser.parse_args()
    result = survey(args.data, args.output)
    print("Done:", result["metadata_buildings"], "buildings;", result["metadata_sites"], "sites.")
