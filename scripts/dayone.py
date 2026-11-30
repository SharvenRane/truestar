"""One command per new chip: a verified, bitwise checked, timed result row (docs/DAY_ONE.md).

    PYTHONPATH=src python scripts/dayone.py --platform {cuda,rocm,metal,tpu,cpu} --out DIR
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from truestar.dayone import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
