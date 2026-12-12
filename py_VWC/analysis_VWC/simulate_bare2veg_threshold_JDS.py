"""
Simulazione del bare2veg (ciclo 1) con soglie VH/VV diverse sui campi JDS.

Stessa regola del main (run_dynamic_roughness_alpha2): bare2veg = t-1 alla prima data t (3 <= t <= n-3)
con VH/VV(t-1) < soglia e VH/VV(t), (t+1), (t+2) >= soglia (NaN conta come vegetato, come nel main).
VH/VV lineare da VV e VH non mascherati e non smoothati (VV <= 0 -> NaN), sulle date del ciclo 1
lette da date_run_*_cycle1.txt. Con la soglia attuale (-7.7 dB) il risultato deve coincidere con
mappa_bare2veg del run V18 (controllo stampato).

Per ogni soglia e coltura (tutti i campi della coltura nel raster landuse, non solo gli ESU):
  % pixel con bare2veg, data mediana e quota di date "precoci" (prima di EARLY_BEFORE[coltura]).
Sola lettura: non modifica mappe né valori.
"""
import os, re, sqlite3
import numpy as np
import pandas as pd
import rasterio

SITO = 'JDS'
V = 18
ANNI = [2021, 2022, 2023, 2024]
RONS = ['A117', 'D95']
SOGLIE_DB = [-7.7, -8.0, -8.5, -9.0, -9.5, -10.0]
CROPS = ['SOFT WHEAT', 'BARLEY', 'DURUM WHEAT', 'MAIZE', 'RICE', 'SOYBEAN']
# bare2veg prima di questa data (mese, giorno dell'anno del ciclo) = sospetto per colture estive
EARLY_BEFORE = {'MAIZE': (4, 1), 'RICE': (4, 15), 'SOYBEAN': (4, 15)}
ESU_FIELDS_FROM = '/home/rossi/VWC/JDS/diagnosi_sottostima_V18/diagnosi_coppie_merged.xlsx'

DB = '/home/rossi/PySQLite/sentinel1_metadata.db'
MAP_DIR = f'/home/rossi/mnt/hav/soil/work/data_SR/VWC/roughness_V{V}/{SITO}/mappe_per_VWC_{{anno}}_S1_{{ron}}'
LANDUSE = '/home/rossi/mnt/hav/soil/work/data_SR/JDS/rasters/landuse_upd_{anno}.tif'
CROPMAP = '/home/rossi/VWC/JDS/fieldscale_vv_S1'
OUT_DIR = f'/home/rossi/VWC/{SITO}/diagnosi_sottostima_V{V}'
os.makedirs(OUT_DIR, exist_ok=True)


def read(p):
    with rasterio.open(p) as s:
        return s.read(1).astype('float64')


def cycle_dates(anno, ron):
    txt = open(f'{MAP_DIR.format(anno=anno, ron=ron)}/date_run_{SITO}_{anno}_{ron}_cycle1.txt').read()
    return [pd.Timestamp(d) for _, d in re.findall(r'^\s*(\d+)\s+(\d{4}-\d{2}-\d{2})', txt, re.M)]


def s1_files(anno, ron, pol):
    con = sqlite3.connect(DB)
    q = pd.read_sql("SELECT date, filepath FROM S1_clipped WHERE site=? AND pol=? AND orbit=? AND track=? "
                    "AND masked=0 AND sens='S1' AND year BETWEEN ? AND ?", con,
                    params=[SITO, pol, ron[0], ron[1:], anno - 1, anno])
    con.close()
    q['date'] = pd.to_datetime(q['date'], format='%Y%m%d')
    return q.drop_duplicates('date').set_index('date')['filepath']


def field_crops(anno, ron):
    out = {}
    for f in os.listdir(CROPMAP):
        if f.startswith('VV_') and f.endswith(f'_mean_fieldscale_{anno}_{ron}.xlsx'):
            d = pd.read_excel(f'{CROPMAP}/{f}', usecols=['RASTER_ID', 'CROP'])
            out.update(dict(zip(d['RASTER_ID'], d['CROP'])))
    return out


def bare2veg(vhvv, thr):
    """vhvv: (T, N). Indice bare2veg per pixel (NaN se non trovato)."""
    T = vhvv.shape[0]
    with np.errstate(invalid='ignore'):
        bare = vhvv < thr
    veg = ~bare
    out = np.full(vhvv.shape[1], np.nan)
    for t in range(3, T - 2):
        ok = bare[t - 1] & veg[t] & veg[t + 1] & veg[t + 2] & np.isnan(out)
        out[ok] = t - 1
    return out


esu = pd.read_excel(ESU_FIELDS_FROM, 'coppie')
rows, checks = [], []
for anno in ANNI:
    lu = read(LANDUSE.format(anno=anno)).astype(int)
    for ron in RONS:
        dates = cycle_dates(anno, ron)
        fvv, fvh = s1_files(anno, ron, 'vv'), s1_files(anno, ron, 'vh')
        crops = field_crops(anno, ron)
        ids = [i for i, c in crops.items() if c in CROPS]
        sel = np.isin(lu, ids)
        pix_id = lu[sel]
        stack = np.full((len(dates), sel.sum()), np.nan)
        for k, d in enumerate(dates):
            if d in fvv.index and d in fvh.index:
                vv, vh = read(fvv[d])[sel], read(fvh[d])[sel]
                with np.errstate(divide='ignore', invalid='ignore'):
                    stack[k] = np.where(vv > 0, vh / vv, np.nan)
        # controllo: soglia attuale vs mappa V18
        ref = read(f'{MAP_DIR.format(anno=anno, ron=ron)}/mappa_bare2veg_{SITO}_10_cycle1.tif')[sel]
        ref[ref == -9999] = np.nan
        b_now = bare2veg(stack, 10 ** (-7.7 / 10))
        same = (np.isnan(ref) & np.isnan(b_now)) | (ref == b_now)
        checks.append(dict(ANNO=anno, RON=ron, n_px=sel.sum(), pct_uguale_V18=round(100 * same.mean(), 2)))
        crop_px = np.array([crops[i] for i in pix_id])
        esu_ids = set(esu.loc[(esu.ANNO == anno) & (esu.RON == ron), 'Field_ID'])
        is_esu = np.isin(pix_id, list(esu_ids))
        for thr_db in SOGLIE_DB:
            b = bare2veg(stack, 10 ** (thr_db / 10))
            darr = pd.DatetimeIndex(dates).values
            bdate = np.where(np.isfinite(b), darr[np.nan_to_num(b, nan=0).astype(int)], np.datetime64('NaT'))
            for crop in CROPS:
                for grp, m in (('tutti i campi', crop_px == crop), ('campi ESU', (crop_px == crop) & is_esu)):
                    if not m.any():
                        continue
                    found = np.isfinite(b[m])
                    dd = pd.to_datetime(bdate[m][found])
                    r = dict(ANNO=anno, RON=ron, soglia_dB=thr_db, CROP=crop, gruppo=grp, n_px=int(m.sum()),
                             n_campi=len(np.unique(pix_id[m])), pct_b2v=100 * found.mean(),
                             b2v_mediana=pd.Series(dd).median().date() if found.any() else None,
                             b2v_doy_med=float(np.median((dd - pd.Timestamp(anno, 1, 1)).days + 1)) if found.any() else np.nan)
                    if crop in EARLY_BEFORE and found.any():
                        mo, dy = EARLY_BEFORE[crop]
                        r['pct_b2v_precoce'] = 100 * (dd < pd.Timestamp(anno, mo, dy)).mean()
                    rows.append(r)
        print(f'{anno} {ron}: {sel.sum()} pixel, {len(dates)} date')

C = pd.DataFrame(checks)
R = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print(C.to_string(index=False))
S = (R.groupby(['gruppo', 'CROP', 'soglia_dB'])
       .apply(lambda g: pd.Series(dict(n_px=g.n_px.sum(),
                                       pct_b2v=np.average(g.pct_b2v, weights=g.n_px),
                                       pct_b2v_precoce=np.nanmean(g['pct_b2v_precoce']) if 'pct_b2v_precoce' in g else np.nan,
                                       b2v_doy_mediana=np.nanmedian(g.b2v_doy_med))))
       .round(1))
print(S.to_string())
out = f'{OUT_DIR}/simulazione_bare2veg_soglie.xlsx'
with pd.ExcelWriter(out) as xw:
    S.to_excel(xw, sheet_name='riepilogo')
    R.round(2).to_excel(xw, sheet_name='dettaglio', index=False)
    C.to_excel(xw, sheet_name='controllo_V18', index=False)
print(f'salvato: {out}')
