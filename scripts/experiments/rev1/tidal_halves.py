"""Tidal statics of the test gauges fitted on each side of the cross-fit cut.

The model reads two tidal statics per gauge: tidal range 2(M2+S2+K1+O1) and form factor (K1+O1)/(M2+S2). The submitted
pipeline fits them on the most recent ten years of the gauge's level record (scripts/pipeline/build_static_attributes.py), so
they can contain evaluation hours. The cross-fitted evaluation (scripts/eval_full.py --scalars crossfit) cuts each
gauge's joined record at its midpoint row. This script takes the time of that row and repeats the catalogue's own fit
on each side of it:
  early : the ten years of level data that end at the cut           (for evaluation windows after the cut)
  late  : the most recent ten years of level data after the cut     (for evaluation windows before the cut)
The whole-record fit is repeated as well and compared with catalog/static_attributes.csv, to confirm that this script
reproduces the catalogue numbers.
Usage: python3 scripts/experiments/rev1/tidal_halves.py [--split exp_split_final.csv] [--fold test] [--workers 8]
Output: outputs/rev1/tidal_halves.csv
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, argparse, warnings; warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src'); MINH = 180 * 24

def fit(wl, lat):                                             # the steps of scripts/pipeline/build_static_attributes.py
    from utide import solve; from data.clean_surge import _td64, _amp
    if len(wl) < MINH: return dict(range=np.nan, form=np.nan, hours=len(wl), first='', last='')
    wl = wl[wl.index >= wl.index.max() - pd.Timedelta(days=3650)]
    c = solve(_td64(wl.index), wl.values, lat=lat, method='ols', conf_int='none', trend=False, verbose=False)
    A = {k: (_amp(c, k) or 0.0) for k in ['M2', 'S2', 'N2', 'K1', 'O1']}
    return dict(range=round(2 * (A['M2'] + A['S2'] + A['K1'] + A['O1']), 3), form=round((A['K1'] + A['O1']) / max(A['M2'] + A['S2'], 1e-6), 3),
                hours=len(wl), first=str(wl.index.min())[:10], last=str(wl.index.max())[:10])

def proc(name):
    from data.dataset_v0 import load_station; from data.clean_surge import to_hourly
    try:
        a, t = load_station(name, return_time=True); cut = len(a) // 2; tcut = int(t[cut]); T = pd.Timestamp(tcut * 3600, unit='s', tz='UTC')
        raw = pd.read_parquet(f'{ROOT}/data/raw/gesla/{name}.parquet', columns=['date_time', 'sea_level', 'use_flag', 'lat', 'lon'])
        raw = raw.set_index(pd.to_datetime(raw['date_time'])); lat = float(raw.lat.iloc[0])
        wl, _ = to_hourly(raw['sea_level'].where(raw['use_flag'] == 1)); wl = wl.dropna()
        d = dict(name=name, cut_hour=tcut, cut_date=str(T)[:10], joined_rows=len(a))
        for side, part in [('full', wl), ('early', wl[wl.index < T]), ('late', wl[wl.index >= T])]:
            d.update({f'{k}_{side}': v for k, v in fit(part, lat).items()})
        return d
    except Exception as e: return dict(name=name, error=repr(e)[:160])

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='exp_split_final.csv'); ap.add_argument('--fold', default='test'); ap.add_argument('--workers', type=int, default=8); args = ap.parse_args()
    sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv').set_index('name'); sp = pd.read_csv(f'{ROOT}/catalog/{args.split}'); names = [n for n in sp[sp.fold == args.fold].name if n in sa.index]
    print(f'{len(names)} {args.fold} gauges of {args.split}', flush=True)
    try:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex: res = list(ex.map(proc, names, chunksize=2))
    except (PermissionError, OSError) as e:
        print(f'worker pool not available here ({e!r}); running in one process', flush=True); res = [proc(n) for n in names]
    R = pd.DataFrame(res).set_index('name')
    if 'error' in R.columns and R.error.notna().any(): print('FAILED:\n', R[R.error.notna()].error.to_string())
    R['range_cat'] = sa.loc[R.index, 'tidal_range_m'].values; R['form_cat'] = sa.loc[R.index, 'form_factor'].values
    cols = ['cut_date', 'cut_hour', 'joined_rows', 'range_cat', 'range_full', 'range_early', 'range_late', 'form_cat', 'form_full', 'form_early', 'form_late',
            'hours_early', 'first_early', 'last_early', 'hours_late', 'first_late', 'last_late']
    R = R[[c for c in cols if c in R.columns] + (['error'] if 'error' in R.columns else [])]; os.makedirs(f'{ROOT}/outputs/rev1', exist_ok=True); R.to_csv(f'{ROOT}/outputs/rev1/tidal_halves.csv')
    ok = R.dropna(subset=['range_full']); print(f"whole-record refit against the catalogue: largest difference in tidal range {(ok.range_full - ok.range_cat).abs().max():.3f} m, in form factor {(ok.form_full - ok.form_cat).abs().max():.3f} ({len(ok)} gauges)")
    for side in ('early', 'late'):
        k = R.dropna(subset=[f'range_{side}']); dr = (k[f'range_{side}'] - k.range_cat); rel = 100 * dr / k.range_cat.clip(lower=0.05); df = k[f'form_{side}'] - k.form_cat
        print(f"{side:5s} half against the catalogue, {len(k)} gauges: tidal range difference median {dr.abs().median():.3f} m, largest {dr.abs().max():.3f} m ({k.index[dr.abs().values.argmax()]}); "
              f"relative (range floored at 0.05 m) median {rel.abs().median():.1f}%, largest {rel.abs().max():.1f}%; form factor difference median {df.abs().median():.3f}, largest {df.abs().max():.3f} ({k.index[df.abs().values.argmax()]})")
        if len(k) < len(R): print(f"   no fit (fewer than {MINH} hourly values on that side): {sorted(set(R.index) - set(k.index))}")
    print('wrote outputs/rev1/tidal_halves.csv')
