"""Disabled legacy script — points to the new LLM-consensus retraining pipeline."""

from __future__ import annotations

import sys


def main() -> int:
    print(
        "ERROR: scripts/collect_and_train.py is disabled.\n"
        "It previously trained on ML self-labels without consensus filtering or leakage gates.\n"
        "Use the automated pipeline instead:\n"
        "  1. Collect & consensus-label: python -m brandpulse.live_pipeline --once\n"
        "  2. Retrain with promotion gate: python scripts/retrain.py --task <category|format|hook|sentiment>\n",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
