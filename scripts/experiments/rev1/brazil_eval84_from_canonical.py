"""84-gauge table for the Brazil comparison, taken from the canonical evaluation of a run.

scripts/experiments/rev1/brazil_eval.py --fold test writes outputs/rev1/brazil/eval84_<tag>.csv on the CPU in about 13 minutes.
For a run of the baseline recipe the chain has already written the same numbers with scripts/eval_full.py
(outputs/eval_full_lstmq_<tag>_cont.csv). This script copies the columns the Brazil scripts read, after checking on a
run that has both files (--check, default rev1_A1) that the two code paths agree.
It must not be used for a run trained with --extra_csv: the canonical evaluation does not put the extra gauges into
the static-feature standardisation.
Usage: python3 scripts/experiments/rev1/brazil_eval84_from_canonical.py rev1_A2 rev1_A3 [--check rev1_A1]
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse
import numpy as np, pandas as pd
ROOT = _ROOT; OUT = f'{ROOT}/outputs/rev1/brazil'
COLS = ['stn', 'nwin', 'rmse_p', 'prmse_p', 'n_storm', 'r4', 'p4', 'r8', 'p8', 'r12', 'p12', 'r24', 'p24', 'r48', 'p48', 's8_m', 's8_p']
ap = argparse.ArgumentParser(); ap.add_argument('tags', nargs='+'); ap.add_argument('--check', default='rev1_A1'); args = ap.parse_args()
canon = lambda t: pd.read_csv(f'{ROOT}/outputs/eval_full_lstmq_{t}_cont.csv')[COLS]
A, B = pd.read_csv(f'{OUT}/eval84_{args.check}.csv')[COLS], canon(args.check)
assert (A.stn.values == B.stn.values).all(), 'gauge order differs between the two code paths'
num = [c for c in COLS if c != 'stn']; d = (A[num].astype(float) - B[num].astype(float)).abs(); rel = (d / B[num].astype(float).abs().clip(lower=1e-9)).max().max()
sk = lambda T, m, p: 100 * (1 - T[m].mean() / T[p].mean())
print(f'check on {args.check}: {len(A)} gauges, same order; largest absolute difference {d.max().max():.2e} (column {d.max().idxmax()}), largest relative difference {rel:.2e}; '
      f'8-h skill {sk(A, "r8", "p8"):.3f} vs {sk(B, "r8", "p8"):.3f}; pooled {sk(A, "rmse_p", "prmse_p"):.3f} vs {sk(B, "rmse_p", "prmse_p"):.3f}')
assert rel < 1e-4, 'the two code paths disagree; run brazil_eval.py --fold test instead'
for t in args.tags:
    T = canon(t); assert len(T) == 84 and (T.stn.values == A.stn.values).all(), f'{t}: gauge list differs'
    T.to_csv(f'{OUT}/eval84_{t}.csv', index=False)
    print(f'{t}: 84 gauges | 4-h {sk(T, "r4", "p4"):.2f} | 8-h {sk(T, "r8", "p8"):.2f} | 12-h {sk(T, "r12", "p12"):.2f} | 24-h {sk(T, "r24", "p24"):.2f} | 48-h {sk(T, "r48", "p48"):.2f} | pooled {sk(T, "rmse_p", "prmse_p"):.2f} -> outputs/rev1/brazil/eval84_{t}.csv')
