"""Recurrent MDD vs. single depressive episode (DEP) classification on T1 dark-fluid TIRM.

Wrapper around `train/classify_downstream.py` matching Section 2.7, Table 5, and
Appendix G of the manuscript (n=250: 125 recurrent MDD vs. 125 DEP, single 3.0-T
T1 dark-fluid TIRM protocol, frozen 20,480-D ATUN-S encoder features, stratified
5-fold CV with inner-validation early stopping and Youden's J thresholding).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from classify_downstream import main

if __name__ == "__main__":
    # Convenience defaults when invoked with --meta-csv / --lmdb-path / --ckpt-path
    if "--pos-label" not in sys.argv:
        sys.argv.extend(["--pos-label", "MDD"])
    if "--neg-label" not in sys.argv:
        sys.argv.extend(["--neg-label", "DEP"])
    main()
