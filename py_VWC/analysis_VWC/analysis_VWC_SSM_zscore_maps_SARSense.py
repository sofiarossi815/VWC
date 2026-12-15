"""Mappe di z-score stagionale per pixel (VWC SAR e SSM) sull'area SARSense (Cologne).

Per ogni orbita, stagione e anno legge le mappe medie stagionali a 250 m (postproc_VWC / postproc_SSM),
le ritaglia sull'area del sito (stessa AREA di analysis_VWC_SSM_multiyear_SARSense.py) e porta l'SSM sulla
griglia del VWC (le mappe VWC di tutte le orbite sono già sulla stessa griglia, REF_GRID di postproc_VWC):
  - SSM: ricampionata con media pesata delle celle sovrapposte (Resampling.average, NaN ignorati),
    / SSM_SCALE -> m3/m3;
  - VWC: valori per pixel, zeri compresi (VWC_ZERI = 'valore': 0 = suolo nudo per tutta la stagione;
    'nan': gli zeri sono esclusi). Residui negativi ~1e-7 -> 0.
Per ogni pixel, fonte, orbita e stagione:
  z_anno = (X_anno - media) / std, media e std (ddof=1) sugli anni Z_ANNI_REF con almeno MIN_DATES date
  nella stagione; servono almeno MIN_ANNI_REF anni validi e std > 0, altrimenti z = NaN.
'media orbite' = media degli z delle orbite (almeno MIN_ORBITE orbite con z valido).
Correlazione per pixel tra z VWC e z SSM sugli anni di riferimento (Pearson, almeno MIN_ANNI_REF coppie).

Uscite (OUT_DIR, stessa cartella delle altre analisi SARSense):
  - zmap_{VWC,SSM}_{orbita}_{stagione}.tif: una banda per anno (descrizione = anno), griglia VWC;
  - zmap_corr_{orbita}_{stagione}.tif: r di Pearson per pixel; zmap_corr_n_{orbita}_{stagione}.tif: coppie;
  - zmap_SARSense_{stagione}.png: righe = anni; colonne = z VWC, z SSM (media orbite) e concordanza
    (entrambi < -1, entrambi > +1, segni opposti oltre ±1);
  - zmap_corr_SARSense.png: mappe di r, righe = orbite + media orbite, colonne = stagioni;
  - zmap_SARSense_riepilogo.xlsx: quote di pixel per classe (per orbita, stagione, anno) e
    statistiche delle mappe di r.
"""
import os
import re
import sqlite3

import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from rasterio.features import geometry_mask
from shapely.geometry import box, mapping
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

warnings.filterwarnings('ignore', category=RuntimeWarning)   # medie/std di pixel tutti NaN

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = 'Cologne'
SENS = 'S1'
V = 18
version = f'_V{V}'
bpp = 0.12
RONs = ['D37', 'A88', 'D139', 'A15']
ANNI = list(range(2015, 2026))
Z_ANNI_REF = list(range(2016, 2026))
MIN_DATES = 5            # stagioni con meno date: fuori dal riferimento (z comunque calcolato)
MIN_ANNI_REF = 6         # anni validi minimi per pixel per media/std e per la correlazione
MIN_ORBITE = 2           # orbite minime con z valido per la media orbite
Z_SOGLIA = 1.0           # soglia per le classi di concordanza
VWC_ZERI = 'valore'      # 'valore': zeri inclusi (suolo nudo); 'nan': zeri esclusi

SHP = '/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp'
AREA = 'bbox'            # 'bbox': rettangolo che contiene tutti i campi; 'campi': solo i poligoni
BUFFER_M = 0
ALL_TOUCHED = True

DIR_VWC_AVG = f'/home/rossi/output_VWC{version}_avg_250m/{SITO}'
DIR_SSM_AVG = f'/home/rossi/output_SSM_avg_250m/{SITO}'
SSM_SCALE = 10000.
ROOT_SSM = "/home/rossi/mnt/ocean/SMOSAR_v3/SMOSAR_v3_0_sites/Output_P_SSM_maps/"
SSM_PATH_DICT = {'D37': f"{ROOT_SSM}Cologne_S1_D037_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                 'A88': f"{ROOT_SSM}Cologne_S1_A088_S1_GTC_MN02_RL5090/STCD_run_v3_0_20260611/",
                 'D139': f"{ROOT_SSM}Cologne_S1_D139_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                 'A15': f"{ROOT_SSM}Cologne_S1_A015_S1_GTC_MN02_RL5100/STCD_run_v3_0_20260611/"}
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

OUT_DIR = f'/home/rossi/VWC/{SITO}/multiyear{version}_SARSense'
os.makedirs(OUT_DIR, exist_ok=True)

PERIODI = ['winter', 'spring', 'summer', 'autumn']
PERIODO_MMDD = {'winter': ('0101', '0320'), 'spring': ('0321', '0620'), 'summer': ('0621', '0922'),
                'autumn': ('0923', '1231')}
PERIODO_LABEL = {'winter': 'winter (1/1-20/3)', 'spring': 'spring (21/3-20/6)',
                 'summer': 'summer (21/6-22/9)', 'autumn': 'autumn (23/9-31/12)'}
MEDIA = 'media orbite'
FS = 1.4
plt.rcParams['font.size'] = 10 * FS

# classi di concordanza (z media orbite)
CLASSI = {0: ('nessuna anomalia comune', '#eeeeee'),
          1: (f'VWC < -{Z_SOGLIA:g} e SSM < -{Z_SOGLIA:g}', '#d7301f'),
          2: (f'VWC > +{Z_SOGLIA:g} e SSM > +{Z_SOGLIA:g}', '#2166ac'),
          3: (f'VWC < -{Z_SOGLIA:g} e SSM > +{Z_SOGLIA:g}', '#fdae61'),
          4: (f'VWC > +{Z_SOGLIA:g} e SSM < -{Z_SOGLIA:g}', '#9e7cc1')}


############################################
# ---------------- HELPERS -----------------
############################################
def site_area():
    g = gpd.read_file(SHP).to_crs(4326)
    geom = g.geometry.union_all() if hasattr(g.geometry, 'union_all') else g.geometry.unary_union
    if AREA == 'bbox':
        geom = box(*g.total_bounds)
    elif AREA != 'campi':
        raise ValueError(f"AREA non gestita: {AREA}")
    if BUFFER_M:
        s = gpd.GeoSeries([geom], crs=4326)
        s = s.to_crs(s.estimate_utm_crs()).buffer(BUFFER_M).to_crs(4326)
        geom = s.envelope.iloc[0] if AREA == 'bbox' else s.iloc[0]
    return geom, g


def vwc_path(ron, anno, per):
    return os.path.join(DIR_VWC_AVG, f'VWC_avg_{SENS}_{ron}_{bpp}_{anno}_{per}_250m_smooth.tif')


def ssm_path(ron, anno, per):
    return os.path.join(DIR_SSM_AVG, f'SSM_avg_{SENS}_{ron}_{anno}_{per}_250m.tif')


def target_grid(geom):
    """Finestra della griglia VWC che copre l'area (pixel toccati inclusi) + maschera dell'area."""
    ref = next(vwc_path(r, a, p) for r in RONs for a in ANNI for p in PERIODI if os.path.exists(vwc_path(r, a, p)))
    with rasterio.open(ref) as s:
        tr, crs = s.transform, s.crs
        minx, miny, maxx, maxy = geom.bounds
        c0, c1 = int(np.floor((minx - tr.c) / tr.a)), int(np.ceil((maxx - tr.c) / tr.a))
        r0, r1 = int(np.floor((maxy - tr.f) / tr.e)), int(np.ceil((miny - tr.f) / tr.e))
        win = Window(c0, r0, c1 - c0, r1 - r0)
        wtr = s.window_transform(win)
    inside = ~geometry_mask([mapping(geom)], out_shape=(win.height, win.width), transform=wtr,
                            all_touched=ALL_TOUCHED)
    return win, wtr, crs, inside


def read_vwc(path, win, inside):
    with rasterio.open(path) as s:
        a = s.read(1, window=win, boundless=True, fill_value=np.nan).astype(np.float64)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
    a[a < 0] = 0.                      # residui numerici negativi
    if VWC_ZERI == 'nan':
        a[a == 0] = np.nan
    a[~inside] = np.nan
    return a


def read_ssm_on_grid(path, wtr, crs, shape, inside):
    dst = np.full(shape, np.nan, dtype=np.float64)
    with rasterio.open(path) as s:
        src = s.read(1).astype(np.float64)
        if s.nodata is not None:
            src[src == s.nodata] = np.nan
        reproject(src, dst, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan,
                  dst_transform=wtr, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
    dst = dst / SSM_SCALE
    dst[~inside] = np.nan
    return dst


def count_by_period(dates):
    dates = pd.Series(pd.to_datetime(sorted(set(dates))))
    out = {}
    for anno in ANNI:
        md = dates[dates.dt.year == anno].dt.strftime('%m%d')
        for per, (a, b) in PERIODO_MMDD.items():
            out[(anno, per)] = int(((md >= a) & (md <= b)).sum())
    return out


def n_dates(ron):
    """{fonte: {(anno, periodo): n date}}: VWC dal DB (merged), SSM dai nomi dei file originali."""
    out = {}
    orb, trk = re.match(r'([A-Z])(\d+)', ron).groups()
    try:
        with sqlite3.connect(DB_NAME) as con:
            d = pd.read_sql("SELECT DISTINCT date FROM VWC_clipped WHERE site=? AND orbit=? AND track=? "
                            "AND bpp=? AND vers=? AND type='merged' AND sens=?",
                            con, params=(SITO, orb, trk, bpp, V, SENS))
        out['VWC'] = count_by_period(pd.to_datetime(d['date'].astype(str).str[:8], format='%Y%m%d'))
    except Exception as e:
        print(f"  [{ron}] date VWC non lette dal DB ({e})")
        out['VWC'] = {}
    p = SSM_PATH_DICT.get(ron)
    if p and os.path.isdir(p):
        d = [m.group(1) for f in os.listdir(p) if f.endswith('MAP.img_STmean250')
             for m in [re.match(r'SSM_P_(\d{8})_', f)] if m]
        out['SSM'] = count_by_period(pd.to_datetime(d, format='%Y%m%d'))
    else:
        out['SSM'] = {}
    return out


def zscore_stack(stack, anni, ref_ok):
    """stack (anni, y, x) -> z (anni, y, x); media/std per pixel sugli anni con ref_ok."""
    ref = stack[ref_ok]
    n = np.isfinite(ref).sum(axis=0)
    with np.errstate(all='ignore'):
        mu = np.nanmean(ref, axis=0)
        sd = np.nanstd(ref, axis=0, ddof=1)
        z = (stack - mu) / sd
    z[:, (n < MIN_ANNI_REF) | ~(sd > 0)] = np.nan
    return z


def corr_map(zv, zs, ref_ok):
    """Pearson r per pixel tra z VWC e z SSM sugli anni di riferimento."""
    a, b = zv[ref_ok], zs[ref_ok]
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(axis=0)
    a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
    with np.errstate(all='ignore'):
        da, db = a - np.nanmean(a, axis=0), b - np.nanmean(b, axis=0)
        r = np.nansum(da * db, axis=0) / np.sqrt(np.nansum(da ** 2, axis=0) * np.nansum(db ** 2, axis=0))
    r[n < MIN_ANNI_REF] = np.nan
    return r, n


def save_tif(path, arr, wtr, crs, descr=None):
    arr = np.atleast_3d(arr) if arr.ndim == 3 else arr[None]
    prof = dict(driver='GTiff', height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                dtype='float32', crs=crs, transform=wtr, nodata=np.nan, compress='lzw')
    with rasterio.open(path, 'w', **prof) as d:
        d.write(arr.astype('float32'))
        if descr:
            for i, t in enumerate(descr, 1):
                d.set_band_description(i, str(t))


def classes(zv, zs):
    c = np.zeros(zv.shape, dtype=float)
    c[(zv < -Z_SOGLIA) & (zs < -Z_SOGLIA)] = 1
    c[(zv > Z_SOGLIA) & (zs > Z_SOGLIA)] = 2
    c[(zv < -Z_SOGLIA) & (zs > Z_SOGLIA)] = 3
    c[(zv > Z_SOGLIA) & (zs < -Z_SOGLIA)] = 4
    c[~(np.isfinite(zv) & np.isfinite(zs))] = np.nan
    return c


def map_axes(ax, extent, f_bound):
    """Contorni dei campi, niente assi, rapporto d'aspetto corretto per mappe in gradi."""
    f_bound.plot(ax=ax, color='k', lw=0.35)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians((extent[2] + extent[3]) / 2)))


############################################
# ----------------- MAIN -------------------
############################################
geom, fields = site_area()
win, wtr, crs, inside = target_grid(geom)
shape = (win.height, win.width)
extent = (wtr.c, wtr.c + wtr.a * shape[1], wtr.f + wtr.e * shape[0], wtr.f)
print(f"===== {SITO} SARSense: mappe z-score, area '{AREA}', griglia {shape[0]}x{shape[1]} "
      f"({int(inside.sum())} pixel nell'area) =====")

Z = {}        # (fonte, ron, per) -> z (anni, y, x)
REF = {}      # (fonte, ron, per) -> ref_ok per anno
CORR = {}     # (ron, per) -> (r, n)
for ron in RONs:
    nd = n_dates(ron)
    for per in PERIODI:
        for fonte in ['VWC', 'SSM']:
            stack = np.full((len(ANNI),) + shape, np.nan)
            for i, anno in enumerate(ANNI):
                if fonte == 'VWC':
                    p = vwc_path(ron, anno, per)
                    if os.path.exists(p):
                        stack[i] = read_vwc(p, win, inside)
                else:
                    p = ssm_path(ron, anno, per)
                    if os.path.exists(p):
                        stack[i] = read_ssm_on_grid(p, wtr, crs, shape, inside)
            ref_ok = np.array([a in Z_ANNI_REF and nd[fonte].get((a, per), MIN_DATES) >= MIN_DATES
                               and np.isfinite(stack[i]).any() for i, a in enumerate(ANNI)])
            z = zscore_stack(stack, ANNI, ref_ok)
            Z[(fonte, ron, per)], REF[(fonte, ron, per)] = z, ref_ok
            save_tif(os.path.join(OUT_DIR, f'zmap_{fonte}_{ron}_{per}.tif'), z, wtr, crs, ANNI)
        ref_both = REF[('VWC', ron, per)] & REF[('SSM', ron, per)]
        CORR[(ron, per)] = corr_map(Z[('VWC', ron, per)], Z[('SSM', ron, per)], ref_both)
        save_tif(os.path.join(OUT_DIR, f'zmap_corr_{ron}_{per}.tif'), CORR[(ron, per)][0], wtr, crs)
        save_tif(os.path.join(OUT_DIR, f'zmap_corr_n_{ron}_{per}.tif'), CORR[(ron, per)][1].astype(float), wtr, crs)
    print(f"  {ron}: fatto")

# media orbite
for per in PERIODI:
    for fonte in ['VWC', 'SSM']:
        zz = np.stack([Z[(fonte, r, per)] for r in RONs])
        n = np.isfinite(zz).sum(axis=0)
        with np.errstate(all='ignore'):
            m = np.nanmean(zz, axis=0)
        m[n < MIN_ORBITE] = np.nan
        Z[(fonte, MEDIA, per)] = m
        REF[(fonte, MEDIA, per)] = np.array([a in Z_ANNI_REF for a in ANNI])
        save_tif(os.path.join(OUT_DIR, f'zmap_{fonte}_media_orbite_{per}.tif'), m, wtr, crs, ANNI)
    CORR[(MEDIA, per)] = corr_map(Z[('VWC', MEDIA, per)], Z[('SSM', MEDIA, per)], REF[('VWC', MEDIA, per)])
    save_tif(os.path.join(OUT_DIR, f'zmap_corr_media_orbite_{per}.tif'), CORR[(MEDIA, per)][0], wtr, crs)

# riepilogo
rows, rows_c = [], []
for ron in RONs + [MEDIA]:
    for per in PERIODI:
        for i, anno in enumerate(ANNI):
            zv, zs = Z[('VWC', ron, per)][i], Z[('SSM', ron, per)][i]
            c = classes(zv, zs)
            nval = int(np.isfinite(c).sum())
            row = dict(orbita=ron, periodo=per, anno=anno, n_pixel=nval,
                       in_riferimento=bool(REF[('VWC', ron, per)][i] and REF[('SSM', ron, per)][i]),
                       z_VWC_mediana=np.nanmedian(zv) if np.isfinite(zv).any() else np.nan,
                       z_SSM_mediana=np.nanmedian(zs) if np.isfinite(zs).any() else np.nan,
                       pct_VWC_basso=100 * np.nanmean(zv[np.isfinite(zv)] < -Z_SOGLIA) if np.isfinite(zv).any() else np.nan,
                       pct_SSM_bassa=100 * np.nanmean(zs[np.isfinite(zs)] < -Z_SOGLIA) if np.isfinite(zs).any() else np.nan)
            for k, (lab, _) in CLASSI.items():
                row[f'pct_{lab}'] = 100 * (c == k).sum() / nval if nval else np.nan
            rows.append(row)
        r, n = CORR[(ron, per)]
        v = r[np.isfinite(r)]
        rows_c.append(dict(orbita=ron, periodo=per, n_pixel=v.size, r_mediana=np.median(v) if v.size else np.nan,
                           r_q25=np.percentile(v, 25) if v.size else np.nan,
                           r_q75=np.percentile(v, 75) if v.size else np.nan,
                           pct_r_pos=100 * (v > 0).mean() if v.size else np.nan,
                           pct_r_gt_0_6=100 * (v > 0.6).mean() if v.size else np.nan,
                           pct_r_lt_m0_6=100 * (v < -0.6).mean() if v.size else np.nan,
                           n_anni_mediana=np.median(n[np.isfinite(r)]) if v.size else np.nan))
out = os.path.join(OUT_DIR, 'zmap_SARSense_riepilogo.xlsx')
with pd.ExcelWriter(out) as xw:
    pd.DataFrame(rows).to_excel(xw, sheet_name='classi_per_anno', index=False)
    pd.DataFrame(rows_c).to_excel(xw, sheet_name='correlazione_pixel', index=False)
print(f"  salvato {out}")
print(pd.DataFrame(rows_c).round(2).to_string(index=False))

# figure per stagione: righe = anni, colonne = z VWC, z SSM, classi (media orbite)
cmap_z = plt.get_cmap('RdBu')
cmap_c = ListedColormap([CLASSI[k][1] for k in sorted(CLASSI)])
norm_c = BoundaryNorm(np.arange(-0.5, len(CLASSI)), cmap_c.N)
ZL = 2.5
f_bound = fields.boundary
for per in PERIODI:
    anni_plot = [a for i, a in enumerate(ANNI) if np.isfinite(Z[('VWC', MEDIA, per)][i]).any()
                 or np.isfinite(Z[('SSM', MEDIA, per)][i]).any()]
    H = len(anni_plot) * 2.9 + 2.4
    fig, axes = plt.subplots(len(anni_plot), 3, figsize=(3 * 4.2, H), squeeze=False)
    for j, anno in enumerate(anni_plot):
        i = ANNI.index(anno)
        zv, zs = Z[('VWC', MEDIA, per)][i], Z[('SSM', MEDIA, per)][i]
        for k, (arr, cm, nm) in enumerate([(zv, cmap_z, None), (zs, cmap_z, None), (classes(zv, zs), cmap_c, norm_c)]):
            ax = axes[j, k]
            kw = dict(norm=nm) if nm is not None else dict(vmin=-ZL, vmax=ZL)
            im = ax.imshow(arr, cmap=cm, extent=extent, interpolation='nearest', **kw)
            map_axes(ax, extent, f_bound)
            if k == 0:
                rif = '' if anno in Z_ANNI_REF else ' (fuori rif.)'
                ax.set_ylabel(f'{anno}{rif}', fontsize=9 * FS)
            if j == 0:
                ax.set_title(['z VWC SAR', 'z SSM', 'concordanza'][k], fontsize=9 * FS, fontweight='bold')
            if k < 2 and j == 0:
                zim = im
    fig.subplots_adjust(top=1 - 1.1 / H, bottom=1.3 / H, hspace=0.06, wspace=0.04)
    cax = fig.add_axes([0.13, 0.55 / H, 0.48, 0.12 / H])
    fig.colorbar(zim, cax=cax, orientation='horizontal', label='z-score (media orbite)', extend='both')
    fig.legend(handles=[Patch(color=CLASSI[k][1], label=CLASSI[k][0]) for k in sorted(CLASSI)],
               loc='lower right', bbox_to_anchor=(0.92, 0.0), fontsize=7 * FS, frameon=False)
    fig.suptitle(f'{SITO} SARSense: z-score per pixel, {PERIODO_LABEL[per]}\nmedia delle orbite '
                 f'{", ".join(RONs)}; riferimento {Z_ANNI_REF[0]}-{Z_ANNI_REF[-1]}, VWC zeri: {VWC_ZERI}, '
                 f'SSM ricampionata (average)', fontsize=9.5 * FS, y=0.995)
    path = os.path.join(OUT_DIR, f'zmap_SARSense_{per}.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato {path}")

# mappe di correlazione
rows_lab = RONs + [MEDIA]
H = len(rows_lab) * 2.9 + 2.2
fig, axes = plt.subplots(len(rows_lab), len(PERIODI), figsize=(len(PERIODI) * 4.2, H), squeeze=False)
for i, ron in enumerate(rows_lab):
    for j, per in enumerate(PERIODI):
        ax = axes[i, j]
        r, n = CORR[(ron, per)]
        im = ax.imshow(r, cmap='RdBu', vmin=-1, vmax=1, extent=extent, interpolation='nearest')
        map_axes(ax, extent, f_bound)
        v = r[np.isfinite(r)]
        if v.size:
            ax.text(0.02, 0.03, f'mediana r = {np.median(v):.2f}\nr > 0: {100 * (v > 0).mean():.0f}% px',
                    transform=ax.transAxes, fontsize=6.5 * FS, va='bottom',
                    bbox=dict(facecolor='white', alpha=.75, lw=0))
        if i == 0:
            ax.set_title(PERIODO_LABEL[per], fontsize=9 * FS, fontweight='bold')
        if j == 0:
            ax.set_ylabel(ron, fontsize=9 * FS)
fig.subplots_adjust(top=1 - 1.1 / H, bottom=1.1 / H, hspace=0.06, wspace=0.04)
cax = fig.add_axes([0.3, 0.45 / H, 0.4, 0.12 / H])
fig.colorbar(im, cax=cax, orientation='horizontal', label='r di Pearson tra z VWC e z SSM (per pixel, tra anni)')
fig.suptitle(f'{SITO} SARSense: correlazione per pixel tra z-score stagionali di VWC SAR {version[1:]} e SSM\n'
             f'anni {Z_ANNI_REF[0]}-{Z_ANNI_REF[-1]} con almeno {MIN_DATES} date, minimo {MIN_ANNI_REF} anni per pixel',
             fontsize=9.5 * FS, y=0.995)
path = os.path.join(OUT_DIR, 'zmap_corr_SARSense.png')
fig.savefig(path, dpi=120, bbox_inches='tight')
plt.close(fig)
print(f"  salvato {path}")
