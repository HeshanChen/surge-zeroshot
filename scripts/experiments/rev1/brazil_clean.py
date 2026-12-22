"""Cleaning of the IBGE consolidated hourly series before the paper's surge pipeline.

Why: the consolidated files carry no quality flags and contain filler that the UHSLC research-quality copies of the same
stations mark as missing: (a) one day's values pasted over many days, (b) smooth arcs with no tide (interpolation across
outages), (c) frozen values, (d) blocks of wrong time or level. The surge pipeline of the paper (hourly, de-tide, 30-day
high-pass, 25-h spike filter) removes none of these because they last hours to days.

Rules (all intrinsic to the level record and the tide; no weather input, so the cleaning cannot leak forcing information):
  R1 repeat     a run of >= 6 consecutive hourly values identical (to the mm) to the values 24 h x k earlier or later (k = 1..15)
  R2 no_tide    24-h windows in which the hour-to-hour changes of the record no longer follow the tide: correlation between the
                hourly differences of the record and of the tide prediction below 0.5, or their s.d. ratio below 0.4, while the
                predicted tide moves (s.d. of its hourly differences above 1.5 cm)
  R3 frozen     >= 4 consecutive identical values
  R4 jump       hour-to-hour change of (record - tide) above max(10 cm, 10 robust s.d. of that change); +-3 h are masked
  R5 tide_shift 48-h windows in which (record - tide) carries a semidiurnal oscillation above max(6 cm, 12% of the tide's own
                semidiurnal amplitude): the signature of a clock error
  R6 fragment   valid stretches shorter than 24 h left between masked or missing hours
The tide used by the rules is the station's own harmonic prediction fitted here with utide on the record after R1 and R3
(8-year blocks, as in the pipeline), so the rules do not depend on the agency's prediction column.

Outputs per station:
  data/rev1/brazil/level_clean/<name>.parquet   level (m, UTC), cleaned level, tide, one boolean column per rule
  outputs/rev1/brazil/clean_flags_<name>.csv    hours removed per rule and year
Usage: python3 scripts/experiments/rev1/brazil_clean.py [name ...]
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
from utide import solve, reconstruct
from data.clean_surge import _td64

def runs(mask, minlen):
    """boolean array -> True only inside runs of True of length >= minlen"""
    m = np.asarray(mask, bool); out = np.zeros(len(m), bool)
    if not m.any(): return out
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]])); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
    for a, b in zip(st, en):
        if b - a >= minlen: out[a:b] = True
    return out

def rule_repeat(x, minrun=6, kmax=15):
    v = np.round(x.values * 1000).astype('float64'); ok = np.isfinite(v); flag = np.zeros(len(v), bool)
    for k in range(1, kmax + 1):
        L = 24 * k; eq = np.zeros(len(v), bool); eq[L:] = ok[L:] & ok[:-L] & (v[L:] == v[:-L]); r = runs(eq, minrun)
        flag |= r; flag[:-L] |= r[L:]                                  # both copies: which one is the original cannot be known
    return flag

def rule_frozen(x, minrun=4):
    v = x.values; same = np.zeros(len(v), bool); same[1:] = np.isfinite(v[1:]) & np.isfinite(v[:-1]) & (v[1:] == v[:-1])
    r = runs(same, minrun - 1); r[:-1] |= r[1:]; return r

def fit_tide(x, lat, seg=8):
    """segmented harmonic prediction on the hours of x that are finite; returned on the full index"""
    y0, y1 = int(x.index.year.min()), int(x.index.year.max()); tide = pd.Series(np.nan, index=x.index); ys = y0
    while ys <= y1:
        ye = min(ys + seg - 1, y1); blk = x.loc[str(ys):str(ye)]; good = blk.dropna();
        if len(good) >= 180 * 24:
            c = solve(_td64(good.index), good.values, lat=lat, method='ols', conf_int='none', trend=True, verbose=False)
            tide.loc[blk.index] = reconstruct(_td64(blk.index), c, verbose=False).h
        ys = ye + 1
    return tide

def rule_no_tide(x, tide, win=24, cmin=0.5, rmin=0.4, tmin=0.015):
    dx, dt = x.diff(), tide.diff(); ok = dx.notna() & dt.notna(); dx, dt = dx.where(ok), dt.where(ok)
    n = ok.rolling(win, center=True, min_periods=1).sum()
    c = dx.rolling(win, center=True, min_periods=12).corr(dt); sx = dx.rolling(win, center=True, min_periods=12).std(); st = dt.rolling(win, center=True, min_periods=12).std()
    bad = ((c < cmin) | (sx / st < rmin)) & (st > tmin) & (n >= 12)
    return bad.fillna(False).rolling(win, center=True, min_periods=1).max().astype(bool).values & x.notna().values      # the whole window the statistic was computed on

def rule_jump(res, kmad=10.0, floor=0.10, pad=3):
    d = res.diff(); sig = 1.4826 * float((d - d.median()).abs().median()); thr = max(floor, kmad * sig)
    j = (d.abs() > thr).fillna(False).values; out = np.zeros(len(j), bool)
    for i in np.where(j)[0]: out[max(0, i - pad):i + pad + 1] = True
    return out & res.notna().values, thr

def rule_tide_shift(res, tide, win=48, floor=0.06, frac=0.12):
    """semidiurnal amplitude of the residual by complex demodulation at 12.42 h, against the tide's own"""
    t = (res.index.values.astype('datetime64[s]').astype('int64') / 3600.0); w = 2 * np.pi / 12.4206
    def amp(s):
        z = (s - s.rolling(25, center=True, min_periods=13).mean()) * np.exp(-1j * w * t)
        re = pd.Series(z.values.real, index=s.index).rolling(win, center=True, min_periods=36).mean(); im = pd.Series(z.values.imag, index=s.index).rolling(win, center=True, min_periods=36).mean()
        return 2 * np.sqrt(re ** 2 + im ** 2)
    a_res, a_tide = amp(res), amp(tide); thr = np.maximum(floor, frac * a_tide)
    bad = (a_res > thr).fillna(False)
    return bad.rolling(win // 2, center=True, min_periods=1).max().astype(bool).values & res.notna().values, a_res

def rule_fragment(valid, minlen=24):
    v = np.asarray(valid, bool); keep = runs(v, minlen); return v & ~keep

def clean(level, lat):
    """level: hourly pd.Series (m, UTC, NaN where missing). Returns DataFrame with flags and the cleaned level."""
    x = level.copy(); f = pd.DataFrame(index=x.index); f['level'] = x
    f['R1_repeat'] = rule_repeat(x) & x.notna().values; f['R3_frozen'] = rule_frozen(x) & x.notna().values
    x1 = x.mask(f.R1_repeat | f.R3_frozen)
    tide = fit_tide(x1, lat); f['tide'] = tide
    f['R2_no_tide'] = rule_no_tide(x1, tide)
    x2 = x1.mask(f.R2_no_tide); res = x2 - tide
    res = res - res.rolling(30 * 24, center=True, min_periods=15 * 24).mean()
    f['R4_jump'], thr = rule_jump(res); x3 = x2.mask(f.R4_jump); res = res.mask(f.R4_jump)
    f['R5_tide_shift'], a_res = rule_tide_shift(res, tide); x4 = x3.mask(f.R5_tide_shift)
    f['R6_fragment'] = rule_fragment(x4.notna().values); x5 = x4.mask(f.R6_fragment)
    f['clean'] = x5; f.attrs['jump_threshold_m'] = thr
    return f

if __name__ == '__main__':
    from brazil_process import STATIONS
    want = set(sys.argv[1:]); os.makedirs(f'{ROOT}/data/rev1/brazil/level_clean', exist_ok=True)
    for code, name, lat, lon, setting in STATIONS:
        if want and name not in want: continue
        lv = pd.read_parquet(f'{ROOT}/data/rev1/brazil/level/{name}.parquet'); x = lv.obser
        x = x.loc[x.first_valid_index():x.last_valid_index()]
        f = clean(x, lat); f.to_parquet(f'{ROOT}/data/rev1/brazil/level_clean/{name}.parquet')
        rules = [c for c in f.columns if c[0] == 'R']; n0 = int(f.level.notna().sum()); n1 = int(f.clean.notna().sum())
        by = f[rules].groupby(f.index.year).sum().astype(int); by['valid_before'] = f.level.notna().groupby(f.index.year).sum(); by['valid_after'] = f.clean.notna().groupby(f.index.year).sum()
        by.to_csv(f'{ROOT}/outputs/rev1/brazil/clean_flags_{name}.csv')
        print(f'{name}: {n0} valid hours -> {n1} after cleaning ({100 * (n0 - n1) / n0:.2f}% removed) | ' + ' '.join(f'{r} {int(f[r].sum())}' for r in rules) + f' | jump threshold {100 * f.attrs["jump_threshold_m"]:.1f} cm', flush=True)
