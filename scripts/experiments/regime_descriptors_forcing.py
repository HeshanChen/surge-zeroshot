"""Open-product storm-climatology descriptors per gauge from the ERA5 point forcing (data/raw/era5/<gauge>.parquet, hourly
wind_speed_10m, pressure_msl): wind-speed std, q99, q99.9, share of hours at or above 15 m/s, gale days per year (daily max
>= 17 m/s), MSLP std, MSLP 1st percentile anomaly, largest 24-h pressure fall (q99.9 of -dP/24h). Output:
outputs/regime_forcing_descriptors.csv"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import glob, os, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ROOT = _ROOT
def one(f):
    n = os.path.basename(f)[:-8]
    try:
        e = pd.read_parquet(f, columns=['wind_speed_10m', 'pressure_msl'])
        ws = pd.to_numeric(e.wind_speed_10m, errors='coerce'); mp = pd.to_numeric(e.pressure_msl, errors='coerce')
        if ws.notna().sum() < 8760: return None
        dmax = ws.resample('D').max(); yrs = max(len(dmax) / 365.25, 0.5)
        dp = (mp - mp.shift(24))
        return dict(stn=n, n_hours=int(ws.notna().sum()), ws_std=float(ws.std()), ws_q99=float(ws.quantile(0.99)), ws_q999=float(ws.quantile(0.999)),
                    ws_frac15=float((ws >= 15).mean()), gale_days_yr=float((dmax >= 17).sum() / yrs), mslp_std=float(mp.std()),
                    mslp_q01_anom=float(mp.quantile(0.01) - mp.mean()), dp24_q999=float((-dp).quantile(0.999)))
    except Exception as ex:
        return dict(stn=n, error=str(ex)[:80])
if __name__ == '__main__':
    fs = sorted(glob.glob(f'{ROOT}/data/raw/era5/*.parquet'))
    with ThreadPoolExecutor(8) as ex: rows = [r for r in ex.map(one, fs) if r]
    d = pd.DataFrame(rows); d.to_csv(f'{ROOT}/outputs/regime_forcing_descriptors.csv', index=False)
    print(len(d), 'gauges;', d.get('error', pd.Series(dtype=object)).notna().sum() if 'error' in d else 0, 'errors'); print(d.describe().T[['mean', '50%', 'min', 'max']].round(2))
