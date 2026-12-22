"""Brazilian tide gauges from the IBGE permanent network (RMPG): the unchanged surge-extraction pipeline of the paper
(src/data/clean_surge.py: hourly, gross clip, segmented 8-year harmonic de-tide, 30-day high-pass, spike removal, the
>= 1 valid year and <= 50% gap gates) applied to the IBGE consolidated hourly series.

The only step added before the pipeline is the time base: IBGE distributes local standard time (UTC-3 all year, stated in
each station report and confirmed against the GESLA copies), so 3 h are added to obtain UTC.
Coordinates are the SIRGAS 2000 positions of the IBGE station reports (GESLA's Macae position is 35 km off).

Outputs (nothing under data/processed or catalog/ is touched):
  data/rev1/brazil/surge/<name>.parquet     column 'surge' (m), hourly UTC index, same layout as data/processed
  data/rev1/brazil/level/<name>.parquet     hourly observed level, IBGE prediction and 168-h mean, UTC
  outputs/rev1/brazil/processing_qc_ibge.csv   one row per station, same columns as catalog/processing_qc.csv
Usage: python3 scripts/experiments/rev1/brazil_process.py
"""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
ROOT = _ROOT; sys.path.insert(0, f'{ROOT}/src')
from data.clean_surge import compute_storm_surge
STATIONS = [  # IBGE code, dataset-style name, latitude, longitude, setting
    ('EMIMB', 'imbituba-718-bra-ibge',        -28.2311, -48.6503, 'open-coast port behind a breakwater, southern shelf'),
    ('EMFOR', 'fortaleza-283-bra-ibge',        -3.7146, -38.4768, 'open-coast port (Mucuripe), equatorial margin'),
    ('EMMAC', 'macae-719-bra-ibge',           -22.3856, -41.7694, 'open-coast terminal (Imbetiba)'),
    ('EMARC', 'arraial_do_cabo-178-bra-ibge', -22.9725, -42.0136, 'open-coast port (Porto do Forno), upwelling cape'),
    ('EMSAL', 'salvador-708-bra-ibge',        -12.9740, -38.5172, 'mouth of Todos os Santos Bay'),
    ('EMSAN', 'santana-716-bra-ibge',          -0.0614, -51.1679, 'Amazon River port, about 150 km from the sea'),
    ('EMBEL', 'belem-229-bra-ibge',            -1.4422, -48.4963, 'Para River estuary'),
]
if __name__ == '__main__':
    os.makedirs(f'{ROOT}/data/rev1/brazil/surge', exist_ok=True); os.makedirs(f'{ROOT}/data/rev1/brazil/level', exist_ok=True); rows = []
    for code, name, lat, lon, setting in STATIONS:
        d = pd.read_parquet(f'{ROOT}/data/rev1/brazil/ibge_hourly/{code}.parquet')
        d.index = (d.index + pd.Timedelta(hours=3)).tz_localize('UTC'); d.index.name = 'date_time'          # UTC-3 -> UTC
        d.to_parquet(f'{ROOT}/data/rev1/brazil/level/{name}.parquet')
        obs = d.obser.dropna(); obs = obs.loc[obs.index.min():obs.index.max()]
        surge, qc = compute_storm_surge(d.obser.loc[obs.index.min():obs.index.max()], lat=lat)
        qc.update(name=name, code=code, lat=lat, lon=lon, setting=setting, first=str(obs.index.min())[:10], last=str(obs.index.max())[:10],
                  calendar_span_rule=int(obs.index.year.max() - obs.index.year.min() + 1), n_valid_hours=int(len(obs)), valid_years=round(len(obs) / 8766, 2))
        if surge is not None:
            s = surge.dropna(); pd.DataFrame({'surge': s}).to_parquet(f'{ROOT}/data/rev1/brazil/surge/{name}.parquet')
            qc.update(surge_hours=int(len(s)), surge_p99_cm=round(float(s.quantile(.99)) * 100, 1), surge_p999_cm=round(float(s.quantile(.999)) * 100, 1), surge_max_cm=round(float(s.max()) * 100, 1), surge_min_cm=round(float(s.min()) * 100, 1))
        rows.append(qc); print({k: qc.get(k) for k in ('name', 'status', 'reason', 'span_years', 'gap_frac', 'valid_years', 'n_tide_segments', 'M2_cm', 'M2_leak_cm', 'std_cm', 'lowfreq_frac_pct', 'n_spike_removed', 'n_gross_removed')}, flush=True)
    q = pd.DataFrame(rows); q.to_csv(f'{ROOT}/outputs/rev1/brazil/processing_qc_ibge.csv', index=False); print('wrote outputs/rev1/brazil/processing_qc_ibge.csv')
