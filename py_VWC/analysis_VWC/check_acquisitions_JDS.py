"""
Controllo delle acquisizioni nel DB per JDS nelle stagioni del grano (nov anno-1 -> lug anno).

Per ogni orbita e data dell'unione dei layer VV, VH (masked 0), classe VH (masked 2), SSM e alpha2:
  - presenza del file nel DB e sul disco;
  - % di pixel dei campi ESU di grano dell'anno non validi: VV/VH <= 0 o NaN (gli zeri sono le zone non
    coperte dall'acquisizione), SSM/alpha2 NaN, nodata o <= 0, classe VH 0 (nodata);
  - intervallo dalla data VV precedente (buchi > 12 giorni).
Poi, per ogni campo, le date in situ e il bare2veg V18 (mediana sul campo, ciclo 1) con le date t-1..t-3,
segnando quelle con dati mancanti.
Sola lettura.
"""
import os, sqlite3
import numpy as np
import pandas as pd
import rasterio

SITO = 'JDS'
V = 18
ANNI = [2021, 2022, 2023, 2024]
RONS = ['A117', 'D95']
CROPS = ['SOFT WHEAT', 'DURUM WHEAT', 'SEED WHEAT']
SEASON = ((11, 1), (7, 15))          # (mese, giorno) inizio nell'anno precedente, fine nell'anno
MISS_PCT = 50                        # data "mancante" sui campi se > MISS_PCT % di pixel non validi
DB = '/home/rossi/PySQLite/sentinel1_metadata.db'
LANDUSE = '/home/rossi/mnt/hav/soil/work/data_SR/JDS/rasters/landuse_upd_{anno}.tif'
MAP_DIR = f'/home/rossi/mnt/hav/soil/work/data_SR/VWC/roughness_V{V}/{SITO}/mappe_per_VWC_{{anno}}_S1_{{ron}}'
PAIRS = f'/home/rossi/VWC/{SITO}/diagnosi_sottostima_V{V}/diagnosi_coppie_merged.xlsx'
OUT = f'/home/rossi/VWC/{SITO}/diagnosi_sottostima_V{V}/acquisizioni_grano.xlsx'


def query(table, ron, extra=''):
    con = sqlite3.connect(DB)
    q = pd.read_sql(f"SELECT date, filepath FROM {table} WHERE site=? AND orbit=? AND track=? {extra}",
                    con, params=[SITO, ron[0], ron[1:]])
    con.close()
    q['date'] = pd.to_datetime(q['date'].astype(str), format='%Y%m%d')
    return q.drop_duplicates('date').set_index('date')['filepath']


def bad_pct(path, idx, kind, shape):
    if not os.path.exists(path):
        return np.nan, 'file assente'
    with rasterio.open(path) as s:
        a = s.read(1).astype('float64'); nd = s.nodata
    if a.shape != shape:
        return np.nan, f'griglia {a.shape}'
    v = a[idx]
    bad = ~np.isfinite(v)
    if nd is not None and np.isfinite(nd):
        bad |= v == nd
    bad |= v == -9999
    if kind in ('VV', 'VH', 'SSM'):
        bad |= v <= 0
    elif kind == 'classe':
        bad |= v == 0
    return 100 * bad.mean(), ''


pairs = pd.read_excel(PAIRS, 'coppie')
pairs = pairs[pairs.CROP.isin(CROPS)]
rows, field_rows = [], []
for anno in ANNI:
    fids = sorted(pairs.loc[pairs.ANNO == anno, 'Field_ID'].unique())
    if not fids:
        continue
    with rasterio.open(LANDUSE.format(anno=anno)) as s:
        lu = s.read(1)
    idx = np.isin(lu, fids)
    t0 = pd.Timestamp(anno - 1, *SEASON[0]); t1 = pd.Timestamp(anno, *SEASON[1])
    for ron in RONS:
        layers = {'VV': query('S1_clipped', ron, "AND pol='vv' AND masked=0 AND sens='S1'"),
                  'VH': query('S1_clipped', ron, "AND pol='vh' AND masked=0 AND sens='S1'"),
                  'classe': query('S1_clipped', ron, "AND pol='vh' AND masked=2 AND sens='S1'"),
                  'SSM': query('SSM_clipped', ron),
                  'alpha2': query('alpha2_decorr', ron)}
        dates = sorted(set().union(*[set(s.index[(s.index >= t0) & (s.index <= t1)]) for s in layers.values()]))
        prev = None
        for d in dates:
            r = dict(ANNO=anno, RON=ron, data=d.date(), campi=','.join(map(str, fids)))
            note = []
            for k, s in layers.items():
                if d in s.index:
                    p, msg = bad_pct(s[d], idx, k, lu.shape)
                    r[f'{k}_%nonvalidi'] = None if np.isnan(p) else round(p, 1)
                    if msg:
                        note.append(f'{k}: {msg}')
                else:
                    r[f'{k}_%nonvalidi'] = 'manca nel DB'
            r['giorni_da_VV_prec'] = (d - prev).days if (prev is not None and d in layers['VV'].index) else None
            if d in layers['VV'].index:
                prev = d
            r['note'] = '; '.join(note)
            rows.append(r)
        # date chiave per campo: bare2veg (t-1..t-3) e date in situ
        dr = open(f'{MAP_DIR.format(anno=anno, ron=ron)}/date_run_{SITO}_{anno}_{ron}_cycle1.txt').read()
        import re
        run_dates = [pd.Timestamp(x) for _, x in re.findall(r'^\s*(\d+)\s+(\d{4}-\d{2}-\d{2})', dr, re.M)]
        with rasterio.open(f'{MAP_DIR.format(anno=anno, ron=ron)}/mappa_bare2veg_{SITO}_10_cycle1.tif') as s:
            b2v = s.read(1).astype(float)
        b2v[b2v == -9999] = np.nan
        for fid in fids:
            m = lu == fid
            bb = b2v[m]
            k = np.nanmedian(bb) if np.isfinite(bb).any() else np.nan
            fr = dict(ANNO=anno, RON=ron, campo=fid, pct_b2v=round(100 * np.isfinite(bb).mean(), 1),
                      date_run_ciclo1=len(run_dates), primo=run_dates[0].date(), ultimo=run_dates[-1].date())
            if np.isfinite(k):
                k = int(k)
                for off, lab in ((0, 't-1 (b2v)'), (-1, 't-2'), (-2, 't-3'), (1, 't')):
                    if 0 <= k + off < len(run_dates):
                        fr[lab] = run_dates[k + off].date()
            # buchi tra date della serie usata dal main
            gaps = [(a.date(), b.date(), (b - a).days) for a, b in zip(run_dates[:-1], run_dates[1:]) if (b - a).days > 12]
            fr['buchi_>12gg_nella_serie'] = '; '.join(f'{a}->{b} ({g} gg)' for a, b, g in gaps)
            field_rows.append(fr)

A = pd.DataFrame(rows)
F = pd.DataFrame(field_rows)
with pd.ExcelWriter(OUT) as xw:
    A.to_excel(xw, sheet_name='date', index=False)
    F.to_excel(xw, sheet_name='campi_bare2veg', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_rows', 500); pd.set_option('display.max_columns', 20)


def is_bad(x):
    return x == 'manca nel DB' or (isinstance(x, (int, float)) and np.isfinite(x) and x > MISS_PCT)


cols = [c for c in A.columns if c.endswith('_%nonvalidi')]
flag = A[cols].apply(lambda r: any(is_bad(x) for x in r), axis=1) | (A['giorni_da_VV_prec'].fillna(0) > 12)
print(A[flag].to_string(index=False))
print(F.to_string(index=False))
print(f'salvato: {OUT}')
