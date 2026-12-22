"""Observation-backed version of the IBGE consolidated hourly series.

The consolidated files carry no flags and contain filler (pasted days, interpolated arcs, values where the station was not
recording). The raw daily files of the same archive show which hours were really observed. An hour of the consolidated
series is kept only if a second archive copy of the same gauge agrees with it within TOL:
  raw file       at least one raw sensor has >= 3 samples within +-30 min of that hour and
                 |consolidated - raw hourly mean (or the on-the-hour sample) - local offset| <= TOL, where the local offset is
                 the running median of the difference over +-36 h (the raw reference level changes at maintenance visits), or
  UHSLC file     the UHSLC research-quality hourly value exists and |consolidated - UHSLC - yearly datum constant| <= TOL
                 (the raw daily archive is incomplete in some years, e.g. Macae 2006-2007, where UHSLC holds the data), and
  B3             the hour is not part of a pasted run (rule R1 of brazil_clean.py), a frozen run (R3) or a stretch shorter
                 than 6 h between removed hours (R6).
TOL = 5 cm. Nothing here uses weather data or the tide prediction.
Outputs: data/rev1/brazil/level_backed/<name>.parquet (level, backed level, the three flags, best raw sensor),
         outputs/rev1/brazil/backed_flags_<name>.csv (hours per year), then the unchanged surge pipeline on the backed level:
         data/rev1/brazil/surge/<name>_backed.parquet and one row in outputs/rev1/brazil/processing_qc_ibge_backed.csv
Usage: python3 scripts/experiments/rev1/brazil_ibge_composite.py IMB [MAC ARC FOR]
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/scripts/rev1')
from data.clean_surge import compute_storm_surge
from brazil_clean import rule_repeat, rule_frozen, rule_fragment, runs
from brazil_process import STATIONS
TOL = 0.05; CODE = {'IMB': 'EMIMB', 'MAC': 'EMMAC', 'ARC': 'EMARC', 'FOR': 'EMFOR', 'SAL': 'EMSAL'}
UHSLC = {'IMB': 'imbituba-718a-bra-uhslc', 'MAC': 'macae-719a-bra-uhslc', 'FOR': 'fortaleza-283c-bra-uhslc_rq2024'}
TWIN = {'imbituba-718a-bra-uhslc': 'imbituba-718-bra-ibge', 'macae-719a-bra-uhslc': 'macae-719-bra-ibge'}
OTHERS = ['imbituba-718a-bra-uhslc', 'imbituba-718-bra-ibge', 'macae-719a-bra-uhslc', 'macae-719-bra-ibge', 'salvador-708-bra-ibge', 'fortaleza-283-bra-ibge', 'arraial_do_cabo-178-bra-ibge', 'santana-716-bra-ibge']
os.makedirs(f'{ROOT}/data/rev1/brazil/level_backed', exist_ok=True); rows = []
for sta in sys.argv[1:]:
    code, name, lat, lon, setting = [s for s in STATIONS if s[0] == CODE[sta]][0]
    lv = pd.read_parquet(f'{ROOT}/data/rev1/brazil/level/{name}.parquet').obser; lv = lv.loc[lv.first_valid_index():lv.last_valid_index()]
    dh = pd.read_parquet(f'{ROOT}/data/rev1/brazil/ibge_daily_hourly/{sta}.parquet').reindex(lv.index)
    sensors = [c[:-2] for c in dh.columns if c.endswith('_n')]
    f = pd.DataFrame({'level': lv}); best = pd.Series(np.inf, index=lv.index); f['sensor'] = ''
    f['n_raw_max'] = dh[[f'{s}_n' for s in sensors]].max(axis=1).fillna(0).astype(int)
    for s in sensors:
        ok = dh[f'{s}_n'] >= 3
        for kind in ('mean', 'at'):                                  # hourly mean of the raw samples, or the sample taken on the hour
            d = (lv - dh[f'{s}_{kind}']).where(ok); off = d.rolling(73, center=True, min_periods=12).median(); r = (d - off).abs()
            take = r < best; best = best.where(~take, r); f.loc[take, 'sensor'] = s
    f['B1_backed'] = f.n_raw_max >= 3; f['resid_cm'] = (best * 100).where(np.isfinite(best))
    f['B2_consistent'] = f.B1_backed & (best <= TOL)
    # second copy: the UHSLC research-quality file of the same gauge (hourly, UTC), compared after removing the yearly datum constant
    f['U_agrees'] = False; f['U_present'] = False
    if sta in UHSLC:
        gl = pd.read_parquet(f'{ROOT}/data/rev1/brazil/level/{UHSLC[sta]}.parquet').obser.reindex(lv.index)
        d = lv - gl; d = d - d.groupby(d.index.year).transform('median'); f['U_present'] = gl.notna().values; f['U_agrees'] = (d.abs() <= TOL).fillna(False).values
    f['confirmed'] = f.B2_consistent | f.U_agrees
    # R7 misfiled: the record follows ANOTHER gauge. Two gauges hundreds of km apart have different tides, so their hourly
    # levels cannot differ by a constant for a day; a run of >= 24 h in which the 24-h running s.d. of the difference stays
    # below 5 cm and the 24-h correlation above 0.98 is a block of the other gauge's data filed under this one (found at Imbituba, February 2008: Macae data).
    f['R7_misfiled'] = False
    for other in OTHERS:
        if other.startswith(name.split('-')[0]) or {name.split('-')[0], other.split('-')[0]} == {'macae', 'arraial_do_cabo'}: continue      # not against itself, nor the 60-km pair with near-equal tides
        try: oy = pd.read_parquet(f'{ROOT}/data/rev1/brazil/level/{other}.parquet').obser.reindex(lv.index)
        except Exception: continue
        d = lv - oy; sd = d.rolling(24, center=True, min_periods=20).std(); cc = lv.rolling(24, center=True, min_periods=20).corr(oy)
        hit = runs(((sd < 0.05) & (cc > 0.98)).fillna(False).values, 24)
        if hit.any():
            hit = pd.Series(hit, index=lv.index).rolling(25, center=True, min_periods=1).max().astype(bool).values & lv.notna().values
            # whose water is it? keep the block at the gauge whose own tide it fits, remove it at the other one
            own = pd.read_parquet(f'{ROOT}/data/rev1/brazil/level_clean/{name}.parquet').tide.reindex(lv.index)
            oth = pd.read_parquet(f'{ROOT}/data/rev1/brazil/level_clean/{TWIN.get(other, other)}.parquet').tide.reindex(lv.index)
            st_, en_ = [np.where(np.diff(np.concatenate([[0], hit.view(np.int8), [0]])) == k)[0] for k in (1, -1)]
            for a_, b_ in zip(st_, en_):
                seg = lv.iloc[a_:b_]; v_own = float((seg - own.iloc[a_:b_]).std()); v_oth = float((seg - oth.iloc[a_:b_]).std()); mine = v_own < 0.6 * v_oth          # kept only when it clearly fits this gauge's own tide
                verdict = 'kept (fits its own tide)' if mine else 'removed (does not fit its own tide)'
                print(f'   R7: {b_ - a_} h of {name} equal {other}, {str(lv.index[a_])[:13]}..{str(lv.index[b_ - 1])[:13]}: s.d. about its own tide {100 * v_own:.1f} cm, about the tide of the other gauge {100 * v_oth:.1f} cm -> {verdict}')
                if not mine: f.iloc[a_:b_, f.columns.get_loc('R7_misfiled')] = True
    x = lv.where(f.confirmed & ~f.R7_misfiled)
    f['R1_repeat'] = rule_repeat(lv) & lv.notna().values; f['R3_frozen'] = rule_frozen(lv) & lv.notna().values
    x = x.mask(f.R1_repeat | f.R3_frozen); f['R6_fragment'] = rule_fragment(x.notna().values, minlen=6); x = x.mask(f.R6_fragment)
    f['backed'] = x; f.to_parquet(f'{ROOT}/data/rev1/brazil/level_backed/{name}.parquet')
    v = lv.notna()
    by = pd.DataFrame({'consolidated_hours': v.groupby(lv.index.year).sum(), 'confirmed_by_raw_file': (v & f.B2_consistent).groupby(lv.index.year).sum(), 'confirmed_by_UHSLC_only': (v & ~f.B2_consistent & f.U_agrees).groupby(lv.index.year).sum(),
                       'no_second_copy': (v & ~f.B1_backed & ~f.U_present).groupby(lv.index.year).sum(), 'second_copy_disagrees': (v & ~f.confirmed & (f.B1_backed | f.U_present)).groupby(lv.index.year).sum(),
                       'pasted_or_frozen': (v & f.confirmed & (f.R1_repeat | f.R3_frozen)).groupby(lv.index.year).sum(), 'follows_another_gauge': (v & f.R7_misfiled).groupby(lv.index.year).sum(), 'short_fragment': f.R6_fragment.groupby(lv.index.year).sum(), 'kept': x.notna().groupby(lv.index.year).sum()}).astype(int)
    by.to_csv(f'{ROOT}/outputs/rev1/brazil/backed_flags_{name}.csv')
    n0, n1 = int(v.sum()), int(x.notna().sum())
    print(f'\n{name}: {n0} consolidated hours -> {n1} kept ({100 * (n0 - n1) / n0:.1f}% removed): confirmed by the raw daily file {int(by.confirmed_by_raw_file.sum())}, by the UHSLC file only {int(by.confirmed_by_UHSLC_only.sum())}; removed: no second copy {int(by.no_second_copy.sum())}, second copy disagrees {int(by.second_copy_disagrees.sum())}, pasted or frozen {int(by.pasted_or_frozen.sum())}, follows another gauge {int(by.follows_another_gauge.sum())}, short fragment {int(by.short_fragment.sum())} | raw sensors {sensors}')
    print(by.T.to_string())
    surge, qc = compute_storm_surge(x, lat=lat)
    qc.update(name=name + '_backed', lat=lat, lon=lon, hours_before=n0, hours_kept=n1, valid_years=round(n1 / 8766, 2), calendar_span_rule=int(x.dropna().index.year.max() - x.dropna().index.year.min() + 1))
    if surge is not None:
        s = surge.dropna(); pd.DataFrame({'surge': s}).to_parquet(f'{ROOT}/data/rev1/brazil/surge/{name}_backed.parquet')
        qc.update(surge_hours=len(s), surge_p999_cm=round(float(s.quantile(.999)) * 100, 1), surge_max_cm=round(float(s.max()) * 100, 1), surge_min_cm=round(float(s.min()) * 100, 1))
    rows.append(qc); print({k: qc.get(k) for k in ('name', 'status', 'reason', 'span_years', 'gap_frac', 'valid_years', 'M2_cm', 'M2_leak_cm', 'std_cm', 'n_spike_removed', 'surge_p999_cm', 'surge_max_cm', 'surge_min_cm')}, flush=True)
p = f'{ROOT}/outputs/rev1/brazil/processing_qc_ibge_backed.csv'
old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(); new = pd.DataFrame(rows)
if len(old): old = old[~old.name.isin(new.name)]
pd.concat([old, new]).to_csv(p, index=False)
