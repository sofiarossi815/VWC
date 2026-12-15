"""Correlazione tra VWC SAR e SSM sull'area SARSense (Cologne), per orbita e stagione.

Per ogni orbita e data di acquisizione si calcola, nell'area del sito (AREA, come in
analysis_VWC_SSM_multiyear_SARSense.py):
  - VWC: mediana dei pixel > 0 della mappa VWC_250m_sm_avg_YYYYMMDD (postproc_VWC: filtrata, media
    mobile su 3 date, aggregata 3x3); si salvano anche la mediana con gli zeri e la quota di zeri;
  - SSM: mediana dei pixel validi della mappa SMOSAR *MAP.img_STmean250 (0 = nodata, / SSM_SCALE ->
    m3/m3); le slice della stessa data sono unite (vale la prima dove si sovrappongono).
Le coppie VWC-SSM sono della stessa orbita e della stessa data. Una data entra nella correlazione
se entrambe le mediane si basano su almeno MIN_PIX pixel.

Uscite (OUT_DIR):
  - corr_VWC_SSM_SARSense.xlsx: 'per_data' (una riga per orbita e data), 'correlazioni' (Pearson e
    Spearman per orbita e stagione, più 'tutte'), 'correlazioni_per_anno' (per orbita, stagione e anno).
  - corr_VWC_SSM_SARSense_scatter.png: righe = orbite, colonne = stagioni, colore = anno.
La tabella per data viene salvata anche in CACHE: con USE_CACHE=True le mappe non vengono rilette.
"""
import os
import re

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.features import geometry_mask
from shapely.geometry import box, mapping
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = 'Cologne'
SENS = 'S1'
V = 18
version = f'_V{V}'
bpp = 0.12
RONs = ['D37', 'A88', 'D139', 'A15']
ANNI = list(range(2016, 2026))     # 2015: poche date e stagioni incomplete

SHP = '/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp'
AREA = 'bbox'            # 'bbox': rettangolo che contiene tutti i campi; 'campi': solo i poligoni
BUFFER_M = 0             # allargamento dell'area in metri (0 = nessuno)
ALL_TOUCHED = True
MIN_PIX = 20             # pixel minimi (VWC > 0 e SSM validi) perché una data entri nella correlazione
MIN_N_CORR = 5           # coppie minime per calcolare una correlazione

DIR_VWC = (f'/home/rossi/mnt/hav/soil/work/data_SR/VWC/output_VWC{version}/{SITO}/'
           f'output_VWC_{SENS}_{{RON}}_{bpp}_{{ANNO}}_merged')
VWC_PARAM = 'VWC_250m_sm_avg'
ROOT_SSM = "/home/rossi/mnt/ocean/SMOSAR_v3/SMOSAR_v3_0_sites/Output_P_SSM_maps/"
SSM_PATH_DICT = {'D37': f"{ROOT_SSM}Cologne_S1_D037_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                 'A88': f"{ROOT_SSM}Cologne_S1_A088_S1_GTC_MN02_RL5090/STCD_run_v3_0_20260611/",
                 'D139': f"{ROOT_SSM}Cologne_S1_D139_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                 'A15': f"{ROOT_SSM}Cologne_S1_A015_S1_GTC_MN02_RL5100/STCD_run_v3_0_20260611/"}
SSM_SCALE = 10000.       # mappe SSM: m3/m3 x 10000, 0 = nodata

OUT_DIR = f'/home/rossi/VWC/{SITO}/multiyear{version}_SARSense'
os.makedirs(OUT_DIR, exist_ok=True)
CACHE = os.path.join(OUT_DIR, f'corr_VWC_SSM_per_data_{AREA}_{BUFFER_M}m.csv')
USE_CACHE = True

PERIODI_PLOT = ['winter', 'spring', 'summer', 'autumn']
PERIODO_MMDD = {'winter': ('0101', '0320'), 'spring': ('0321', '0620'), 'summer': ('0621', '0922'),
                'autumn': ('0923', '1231')}
PERIODO_LABEL = {'winter': 'winter (1/1-20/3)', 'spring': 'spring (21/3-20/6)',
                 'summer': 'summer (21/6-22/9)', 'autumn': 'autumn (23/9-31/12)', 'tutte': 'tutte le date'}
FS = 1.5
plt.rcParams['font.size'] = 10 * FS


############################################
# ---------------- HELPERS -----------------
############################################
def site_area():
    """Geometria dell'area di analisi in EPSG:4326 (come analysis_VWC_SSM_multiyear_SARSense)."""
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
    return geom


def read_area_2d(path, geom):
    """Ritaglio 2D della mappa sull'area: NaN fuori dall'area e sui nodata dichiarati. None se fuori mappa."""
    with rasterio.open(path) as s:
        try:
            out, tr = mask(s, [mapping(geom)], crop=True, all_touched=ALL_TOUCHED, filled=False)
        except ValueError:
            return None
        inside = ~geometry_mask([mapping(geom)], out_shape=out.shape[1:], transform=tr,
                                all_touched=ALL_TOUCHED)
        a = out[0].data.astype(np.float64)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
    a[~inside] = np.nan
    return a


def periodo_of(dates):
    md = pd.Series(dates).dt.strftime('%m%d')
    out = pd.Series('', index=md.index)
    for per, (a, b) in PERIODO_MMDD.items():
        out[(md >= a) & (md <= b)] = per
    return out.values


def vwc_per_date(ron, geom):
    rows = []
    for anno in ANNI:
        d = DIR_VWC.format(RON=ron, ANNO=anno)
        if not os.path.isdir(d):
            print(f"  [{ron} {anno}] cartella VWC non trovata: {d}")
            continue
        for f in sorted(os.listdir(d)):
            m = re.fullmatch(rf'{VWC_PARAM}_(\d{{8}})\.tif', f)
            if not m:
                continue
            a = read_area_2d(os.path.join(d, f), geom)
            if a is None:
                continue
            v = a[np.isfinite(a)]
            pos = v[v > 0]
            rows.append(dict(orbita=ron, data=pd.to_datetime(m.group(1)), VWC_q50_pos=np.median(pos) if pos.size else np.nan,
                             VWC_q50_con_zeri=np.median(v) if v.size else np.nan, VWC_n_pos=pos.size,
                             VWC_n_validi=v.size, VWC_frac_zero=(v <= 0).mean() if v.size else np.nan))
    return pd.DataFrame(rows)


def ssm_per_date(ron, geom):
    p = SSM_PATH_DICT[ron]
    files = {}
    for f in sorted(os.listdir(p)):
        m = re.match(r'SSM_P_(\d{8})_', f)
        if m and f.endswith('MAP.img_STmean250') and int(m.group(1)[:4]) in ANNI:
            files.setdefault(m.group(1), []).append(os.path.join(p, f))
    rows = []
    for date, paths in files.items():
        merged = None
        for fp in paths:                    # slice della stessa data: vale la prima dove si sovrappongono
            a = read_area_2d(fp, geom)
            if a is None:
                continue
            a[a <= 0] = np.nan              # 0 = nodata
            merged = a if merged is None else np.where(np.isfinite(merged), merged, a)
        if merged is None:
            continue
        v = merged[np.isfinite(merged)] / SSM_SCALE
        rows.append(dict(orbita=ron, data=pd.to_datetime(date), SSM_q50=np.median(v) if v.size else np.nan,
                         SSM_n_validi=v.size, SSM_n_slice=len(paths)))
    return pd.DataFrame(rows)


def build_table(geom):
    if USE_CACHE and os.path.exists(CACHE):
        print(f"  tabella per data letta da {CACHE}")
        return pd.read_csv(CACHE, parse_dates=['data'])
    parts = []
    for ron in RONs:
        print(f"  {ron}: lettura VWC e SSM per data...")
        vw, ss = vwc_per_date(ron, geom), ssm_per_date(ron, geom)
        t = vw.merge(ss, on=['orbita', 'data'], how='outer')
        print(f"    date VWC {len(vw)}, SSM {len(ss)}, in comune {int((t[['VWC_n_validi', 'SSM_n_validi']].notna().all(axis=1)).sum())}")
        parts.append(t)
    t = pd.concat(parts, ignore_index=True).sort_values(['orbita', 'data'])
    t['anno'] = t['data'].dt.year
    t['periodo'] = periodo_of(t['data'])
    t['usata'] = (t['VWC_n_pos'] >= MIN_PIX) & (t['SSM_n_validi'] >= MIN_PIX)
    t.to_csv(CACHE, index=False)
    return t


def corr_row(g, **keys):
    g = g.dropna(subset=['VWC_q50_pos', 'SSM_q50'])
    row = dict(keys, n=len(g))
    if len(g) >= MIN_N_CORR and g['VWC_q50_pos'].nunique() > 1 and g['SSM_q50'].nunique() > 1:
        r, p = pearsonr(g['SSM_q50'], g['VWC_q50_pos'])
        rs, ps = spearmanr(g['SSM_q50'], g['VWC_q50_pos'])
        row.update(pearson_r=r, pearson_p=p, spearman_rho=rs, spearman_p=ps)
    return row


def plot_scatter(u, cor):
    anni = sorted(u['anno'].unique())
    cmap = plt.get_cmap('viridis', len(anni))
    col_of = {a: cmap(i) for i, a in enumerate(anni)}
    cols = PERIODI_PLOT + ['tutte']
    fig, axes = plt.subplots(len(RONs), len(cols), figsize=(4.6 * len(cols), 4.0 * len(RONs)),
                             sharex=True, sharey=True, squeeze=False)
    for i, ron in enumerate(RONs):
        for j, per in enumerate(cols):
            ax = axes[i, j]
            g = u[u.orbita == ron] if per == 'tutte' else u[(u.orbita == ron) & (u.periodo == per)]
            for a in anni:
                ga = g[g.anno == a]
                ax.scatter(ga['SSM_q50'], ga['VWC_q50_pos'], s=14, color=col_of[a], alpha=.8, lw=0)
            c = cor[(cor.orbita == ron) & (cor.periodo == per)]
            if not c.empty and np.isfinite(c['pearson_r'].iloc[0]):
                c = c.iloc[0]
                ax.text(0.03, 0.97, f"r = {c.pearson_r:.2f} (p={c.pearson_p:.3f})\n"
                                    f"ρ = {c.spearman_rho:.2f} (p={c.spearman_p:.3f})\nn = {int(c.n)}",
                        transform=ax.transAxes, ha='left', va='top', fontsize=7 * FS,
                        bbox=dict(facecolor='white', alpha=.75, lw=0))
            ax.grid(alpha=.3)
            ax.tick_params(labelsize=8 * FS)
            if i == 0:
                ax.set_title(PERIODO_LABEL[per], fontsize=9 * FS, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{ron}\nVWC SAR pixel > 0 [kg/m²]', fontsize=8 * FS)
            if i == len(RONs) - 1:
                ax.set_xlabel('SSM [m³/m³]', fontsize=8 * FS)
    handles = [plt.Line2D([], [], marker='o', lw=0, color=col_of[a], label=str(a)) for a in anni]
    fig.legend(handles=handles, loc='upper center', ncol=len(anni), fontsize=8 * FS, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    area_txt = ('rettangolo dei campi' if AREA == 'bbox' else 'campi') + (f' + {BUFFER_M} m' if BUFFER_M else '')
    fig.suptitle(f'{SITO} SARSense ({area_txt}): VWC SAR {version[1:]} (bpp={bpp}) vs SSM per data, '
                 f'{anni[0]}-{anni[-1]}\nmediana dell\'area (VWC: pixel > 0), date con almeno {MIN_PIX} pixel',
                 fontsize=10 * FS, y=1.0)
    fig.subplots_adjust(top=0.9, hspace=0.12, wspace=0.08)
    path = os.path.join(OUT_DIR, 'corr_VWC_SSM_SARSense_scatter.png')
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato {path}")


############################################
# ----------------- MAIN -------------------
############################################
geom = site_area()
print(f"===== {SITO} SARSense: correlazione VWC-SSM per data, area '{AREA}' (buffer {BUFFER_M} m) =====")
t = build_table(geom)
u = t[t['usata']]
print(f"  coppie usate {len(u)} su {len(t)} righe "
      f"(scartate: VWC>0 < {MIN_PIX} px {int((t['VWC_n_pos'] < MIN_PIX).sum())}, "
      f"SSM < {MIN_PIX} px {int((t['SSM_n_validi'] < MIN_PIX).sum())}, date senza l'altra fonte "
      f"{int(t[['VWC_n_validi', 'SSM_n_validi']].isna().any(axis=1).sum())})")

cor = pd.DataFrame([corr_row(g, orbita=r, periodo=p) for (r, p), g in u.groupby(['orbita', 'periodo'])] +
                   [corr_row(g, orbita=r, periodo='tutte') for r, g in u.groupby('orbita')])
cor_y = pd.DataFrame([corr_row(g, orbita=r, periodo=p, anno=a)
                      for (r, p, a), g in u.groupby(['orbita', 'periodo', 'anno'])])
order = {p: i for i, p in enumerate(PERIODI_PLOT + ['tutte'])}
cor = cor.sort_values(['periodo', 'orbita'], key=lambda s: s.map(order) if s.name == 'periodo' else s)
out = os.path.join(OUT_DIR, 'corr_VWC_SSM_SARSense.xlsx')
with pd.ExcelWriter(out) as xw:
    t.to_excel(xw, sheet_name='per_data', index=False)
    cor.to_excel(xw, sheet_name='correlazioni', index=False)
    cor_y.to_excel(xw, sheet_name='correlazioni_per_anno', index=False)
print(f"  salvato {out}")
print(cor.round(3).to_string(index=False))
plot_scatter(u, cor)
