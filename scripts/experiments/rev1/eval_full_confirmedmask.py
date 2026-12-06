"""Canonical evaluation with the seismic mask restricted to catalogue-confirmed tsunamis.

scripts/eval_full.py is run unchanged; only data.dataset_v0.seismic_mask is replaced in memory, by the definition in
scripts/experiments/rev1/train_confirmedmask.py (one definition for training and evaluation). It masks exactly the hour windows of the
manuscript's rule (from 1 h before the earthquake to 72, 96 or 168 h after it, by magnitude), but only for the
(gauge, earthquake) pairs for which the NOAA NCEI catalogue lists a run-up within 1,000 km of the gauge
(catalog/rev1_seismic_confirmed_pairs.csv from scripts/experiments/rev1/seismic_mask_check.py).

Evaluations made with this script carry tags ending in _cmask.
Usage: as scripts/eval_full.py, with --tag NAME
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts/rev1')
import train_confirmedmask                                  # replaces data.dataset_v0.seismic_mask and load_station on import
src = open(f'{ROOT}/scripts/eval_full.py').read(); assert src.count('from data.dataset_v0 import load_station, ROOT') == 1
exec(compile(src, f'{ROOT}/scripts/eval_full.py', 'exec'))
