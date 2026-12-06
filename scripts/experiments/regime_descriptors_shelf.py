"""Open-product geomorphic descriptors per gauge from ETOPO 2022 (60 arc-second surface elevation, data/raw/etopo/):
mean sea depth within 25, 50 and 100 km; shelf width = distance from the gauge to the nearest cell deeper than 200 m
(searched out to 600 km); sea fraction within 50 and 100 km (enclosure / coastal complexity); open-ocean exposure = share of
36 azimuths along which a 300-km ray reaches 200 m depth before crossing land. Works for any coastal point, so the same
function serves the global map. Output: outputs/regime_shelf_descriptors.csv"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import numpy as np, pandas as pd, sys
from netCDF4 import Dataset
ROOT = _ROOT
nc = Dataset(f'{ROOT}/data/raw/etopo/ETOPO_2022_v1_60s_N90W180_surface.nc')
lat = nc.variables['lat'][:].astype('float64'); lon = nc.variables['lon'][:].astype('float64')
Z = nc.variables['z'][:].astype('float32'); Z = np.asarray(Z.filled(np.nan) if hasattr(Z, 'filled') else Z)   # (lat, lon), 10800 x 21600
dlat = float(lat[1] - lat[0]); dlon = float(lon[1] - lon[0]); KM_LAT = 111.2
def idx(la, lo):
    lo = ((lo + 180) % 360) - 180; return int(round((la - lat[0]) / dlat)), int(round((lo - lon[0]) / dlon)) % len(lon)
def window(i, j, km):
    ri = int(km / (KM_LAT * dlat)) + 1; rj = int(km / (KM_LAT * dlon * max(np.cos(np.radians(lat[i])), 0.05))) + 1
    i0, i1 = max(i - ri, 0), min(i + ri + 1, len(lat)); jj = (np.arange(j - rj, j + rj + 1)) % len(lon)
    sub = Z[i0:i1][:, jj]; la = lat[i0:i1][:, None]; lo = lon[jj][None, :]
    d = np.sqrt(((la - lat[i]) * KM_LAT) ** 2 + ((((lo - lon[j] + 180) % 360) - 180) * KM_LAT * np.cos(np.radians(lat[i]))) ** 2)
    return sub, d
def descriptors(la, lo):
    i, j = idx(la, lo); out = {}
    sub, d = window(i, j, 100)
    sea = sub < 0
    for km in (25, 50, 100):
        m = (d <= km); out[f'depth_mean_{km}'] = float(-sub[m & sea].mean()) if (m & sea).any() else np.nan
        if km > 25: out[f'sea_frac_{km}'] = float((m & sea).sum() / m.sum())
    # shelf width: nearest cell deeper than 200 m, searched in growing windows
    sw = np.nan
    for km in (100, 300, 600):
        s2, d2 = (sub, d) if km == 100 else window(i, j, km)
        deep = (s2 <= -200) & (d2 <= km)
        if deep.any(): sw = float(d2[deep].min()); break
    out['shelf_width_km'] = sw if np.isfinite(sw) else 600.0
    # exposure: rays of 300 km; a ray is "open" if it reaches 200 m depth before its first land cell after leaving the coast
    s3, d3 = window(i, j, 300); open_rays = 0; nray = 36
    ci, cj = (s3.shape[0] - 1) // 2, (s3.shape[1] - 1) // 2   # window is centred on the gauge cell
    for az in np.arange(0, 360, 360 / nray):
        reached, blocked, left_coast = False, False, False
        for r in np.arange(3, 300, 3):
            di = int(round(r * np.cos(np.radians(az)) / (KM_LAT * dlat))); dj = int(round(r * np.sin(np.radians(az)) / (KM_LAT * dlon * max(np.cos(np.radians(la)), 0.05))))
            ii, jj = ci + di, cj + dj
            if ii < 0 or ii >= s3.shape[0] or jj < 0 or jj >= s3.shape[1]: break
            z = s3[ii, jj]
            if not np.isfinite(z): break
            if z < 0: left_coast = True
            if z <= -200: reached = True; break
            if z >= 0 and left_coast and r > 10: blocked = True; break
        open_rays += int(reached and not blocked)
    out['exposure'] = open_rays / nray
    return out
if __name__ == '__main__':
    sa = pd.read_csv(f'{ROOT}/catalog/static_attributes.csv')
    rows = []
    for k, r in sa.iterrows():
        try: rows.append(dict(stn=r['name'], **descriptors(float(r.lat), float(r.lon))))
        except Exception as ex: rows.append(dict(stn=r['name'], error=str(ex)[:60]))
        if k % 200 == 0: print(k, flush=True)
    d = pd.DataFrame(rows); d.to_csv(f'{ROOT}/outputs/regime_shelf_descriptors.csv', index=False)
    print(len(d), 'gauges'); print(d.describe().T[['mean', '50%', 'min', 'max']].round(2))
