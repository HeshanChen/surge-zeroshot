"""Parse the IBGE RMPG consolidated hourly series (Rede Maregrafica Permanente para Geodesia; public archive at
geoftp.ibge.gov.br/informacoes_sobre_posicionamento_geodesico/rmpg/pagina_rmpg/series_consolidadas/).
Columns in the source: date; hour; obser (observed level, m, station datum); previ (IBGE tide prediction); nm168 (168-h mean level).
Output: data/rev1/brazil/ibge_hourly/<code>.parquet with a UTC-naive-as-given hourly index named 'time' and float columns obser, previ, nm168.
The time base of the source is set in scripts/experiments/rev1/brazil_process.py; nothing is shifted here."""
import os as _os
_ROOT = _os.environ.get('SURGE_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..'))
import glob, os, pandas as pd, numpy as np
ROOT = _ROOT; SRC = f'{ROOT}/data/raw/rev1/ibge_rmpg/consolidated'; OUT = f'{ROOT}/data/rev1/brazil/ibge_hourly'
os.makedirs(OUT, exist_ok=True); rows = []
for f in sorted(glob.glob(f'{SRC}/EM*.txt')):
    code = os.path.basename(f).split('_')[0]
    d = pd.read_csv(f, sep=';', decimal=',', header=0, names=['date', 'hour', 'obser', 'previ', 'nm168'], dtype={'date': str, 'hour': str}, encoding='latin-1')
    h24 = d.hour.str.strip() == '24:00'                                   # Fortaleza 2008-2012 writes midnight as 24:00 of the day before
    t = pd.to_datetime(d.date + ' ' + d.hour.where(~h24, '00:00'), format='%d/%m/%Y %H:%M', errors='coerce') + pd.to_timedelta(h24.astype(int), unit='D'); bad_t = int(t.isna().sum())
    d = d.assign(time=t).dropna(subset=['time']).set_index('time')[['obser', 'previ', 'nm168']].apply(pd.to_numeric, errors='coerce')
    dup = int(d.index.duplicated().sum()); d = d[~d.index.duplicated(keep='first')].sort_index()
    full = pd.date_range(d.index.min(), d.index.max(), freq='1h'); miss_rows = len(full) - len(d)
    d.to_parquet(f'{OUT}/{code}.parquet')
    o = d.obser.dropna()
    rows.append(dict(code=code, file=os.path.basename(f), rows=len(d), unparsed_times=bad_t, midnight_as_24=int(h24.sum()), duplicate_times=dup, hours_absent_from_file=miss_rows, first_row=d.index.min(), last_row=d.index.max(),
                     first_obs=o.index.min(), last_obs=o.index.max(), n_obs=len(o), obs_years=round(len(o)/8766, 2), span_years=round((o.index.max()-o.index.min()).days/365.25, 2),
                     gap_frac_in_span=round(1-len(o)/(((o.index.max()-o.index.min()).total_seconds()/3600)+1), 3), obs_min=o.min(), obs_p001=o.quantile(.001), obs_median=o.median(), obs_p999=o.quantile(.999), obs_max=o.max(),
                     zeros=int((o == 0).sum()), on_the_hour=bool((d.index.minute == 0).all())))
q = pd.DataFrame(rows); q.to_csv(f'{ROOT}/outputs/rev1/brazil/ibge_parse_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); print(q.T.to_string())
