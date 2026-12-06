"""Canonical evaluation with the forcing standardised by the mean and s.d. of the EVALUATED period.

The reanalysis product changes in 2017 (finer wind over land from then on), so the wind statistics at a gauge shift. The
submitted protocol standardises a gauge's forcing with the mean and s.d. of its whole record. Here scripts/eval_full.py is
run unchanged except for two lines patched in memory: with --years A B --scalars outside, the forcing mean and s.d. come
from the rows INSIDE years A..B, and the surge scale stays that of the whole record. Gauges with fewer than 3,000 rows
inside the block are dropped (as eval_full.py does for 'outside').
Usage: python3 scripts/experiments/rev1/eval_full_periodscalars.py <eval_full arguments> --years 2017 2026 --scalars outside --tag NAME
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys
ROOT = _ROOT; src = open(f'{ROOT}/scripts/eval_full.py').read()
A1 = "        ref = a[(t < YB[0]) | (t > YB[1])]\n"; A2 = "        tstd = float(ref[:, 0].std())+1e-6; a[:, 1:] = (a[:, 1:]-ref[:, 1:].mean(0))/(ref[:, 1:].std(0)+1e-6)\n"
assert src.count(A1) == 1 and src.count(A2) == 1
src = src.replace(A1, "        ref = a[(t >= YB[0]) & (t <= YB[1])]\n").replace(A2, "        a[:, 1:] = (a[:, 1:]-ref[:, 1:].mean(0))/(ref[:, 1:].std(0)+1e-6)\n")
exec(compile(src, f'{ROOT}/scripts/eval_full.py', 'exec'))
