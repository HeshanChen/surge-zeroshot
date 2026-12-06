"""Cross-fitted evaluation with the two tidal statics cross-fitted as well.

scripts/eval_full.py --scalars crossfit cuts each gauge's record at its midpoint row and scores each half with the
surge scale and the forcing mean and s.d. of the other half. The two tidal statics the model reads (tidal range and
form factor) stay at their catalogue values there. This wrapper runs the same evaluation with those two statics also
taken from the other side of the cut (outputs/rev1/tidal_halves.csv, written by scripts/experiments/rev1/tidal_halves.py):
windows before the cut read the statics fitted after it, windows after the cut read the statics fitted before it.
Position statics and the standardisation by the training gauges are unchanged.

eval_full.py is not edited: its source is read, three lines are added in memory, and the result is executed. The
wrapper stops if any of the three anchor lines is no longer found exactly once, and the evaluation stops if the cut
it computes for a gauge differs from the cut the tidal fits were made for.
Usage: the arguments of scripts/eval_full.py, with --scalars crossfit, for example
  python3 -u scripts/experiments/rev1/eval_full_tidalxfit.py --model lstmq --ckpt models/deploy_760_best.pt --residual --device mps --continuous_only \
      --split exp_split_final.csv --tag lstmq_rev1_S0_crossfit_tides --leads 4 6 8 10 12 24 36 48 --scalars crossfit
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
ROOT = _ROOT; src = open(f'{ROOT}/scripts/eval_full.py').read()
A1 = "for n in SF: SF[n] = (SF[n]-smu)/ssd\n"
P1 = '''assert args.scalars == 'crossfit', "the tidal cross-fit needs --scalars crossfit"
_TH = pd.read_csv(f'{ROOT}/outputs/rev1/tidal_halves.csv').set_index('name'); SFH = {}
for n in te:
    if n not in _TH.index or not np.isfinite(_TH.loc[n, ['range_late', 'form_late', 'range_early', 'form_early']].values.astype(float)).all(): continue
    _v = []
    for _side in ('late', 'early'):                        # row 0: statics for windows before the cut (fitted after it); row 1: for windows after the cut (fitted before it)
        _f = sfeat(n).copy(); _f[3] = float(_TH.loc[n, f'range_{_side}']); _f[4] = float(_TH.loc[n, f'form_{_side}']); _v.append((_f-smu)/ssd)
    SFH[n] = np.stack(_v).astype('float32')
print(f'[T] tidal statics taken from the other side of the cut at {len(SFH)} of {len(te)} test gauges; the rest keep their catalogue values', flush=True)
'''
A2 = "        cut = len(a)//2; h0, h1 = a[:cut], a[cut:]\n"
P2 = "        assert name not in SFH or int(t[cut]) == int(_TH.loc[name, 'cut_hour']), f'{name}: the cut differs from the one in tidal_halves.csv'\n"
A3 = "    s = torch.tensor(SF[name]).unsqueeze(0).expand(len(ws), -1)\n"
P3 = "    if half is not None and name in SFH: s = torch.tensor(SFH[name][half]).float(); WIN['tidal_xfit_gauges'] += 1\n"
for anchor, patch in [(A1, P1), (A2, P2), (A3, P3)]:
    assert src.count(anchor) == 1, f'anchor line not found exactly once in scripts/eval_full.py: {anchor!r}'
    src = src.replace(anchor, anchor + patch)
exec(compile(src, f'{ROOT}/scripts/eval_full.py [tidal statics cross-fitted in memory]', 'exec'), {'__name__': '__main__'})
