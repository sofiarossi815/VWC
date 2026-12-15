"""Analisi pluriennale delle medie stagionali a 250 m sull'area SARSense (Cologne).

Per ogni orbita, anno e periodo (winter, spring, summer, autumn, annuale) legge le mappe medie
stagionali a 250 m di
  - VWC SAR {version} (postproc_VWC.py, kg/m²): 0 = suolo nudo per tutta la stagione;
  - SSM SMOSAR (postproc_SSM.py, m3/m3 x 10000): nelle mappe medie i nodata sono già NaN;
le ritaglia sull'area del sito (AREA: rettangolo che contiene i campi dello shapefile SARSense,
oppure solo i poligoni dei campi, più un eventuale buffer) e ne calcola le statistiche.

Uscite (OUT_DIR):
  - stagionali_per_anno_SARSense_statistiche.xlsx: foglio 'statistiche' (una riga per fonte, orbita,
    anno, periodo) e foglio 'trend' (pendenza lineare per anno della mediana e della media, per fonte,
    orbita e periodo, solo stagioni con almeno MIN_DATES date) e foglio 'zscore' (z-score di ogni anno
    rispetto agli anni Z_ANNI_REF della stessa fonte, orbita e stagione).
  - zscore_per_anno_SARSense_{mediana,media}.png: z-score per stagione e anno, VWC e SSM, orbite
    affiancate, asse y uguale per tutti i pannelli.
  - foglio 'zscore_corr' e zscore_corr_SARSense_{mediana,media}.png: correlazione tra z VWC e z SSM
    (anni di riferimento). Per orbita e stagione coincide con la correlazione dei valori (lo z è una
    trasformazione lineare); i gruppi nuovi sono 'tutte le stagioni' (z di più stagioni insieme: il
    ciclo stagionale è tolto) e 'media orbite' (z medio delle orbite per anno e stagione).
  - stagionali_per_anno_SARSense_{mediana,media}[_barre].png: per ogni stagione VWC dei pixel > 0 e
    SSM, assi y uguali per tutte le stagioni; asse x = anno, orbite affiancate. Barra tratteggiata /
    punto vuoto: meno di MIN_DATES date. La quota di pixel VWC a zero resta solo nell'xlsx.
Le SSM nei grafici e nell'xlsx sono convertite in m3/m3 (/ SSM_SCALE); le mappe non vengono modificate.
"""
import os
import re
import sqlite3

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.features import geometry_mask
from shapely.geometry import box, mapping
from scipy.stats import linregress, pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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

SHP = '/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp'
# 'bbox': rettangolo che contiene tutti i campi; 'campi': solo i poligoni dei campi
AREA = 'bbox'
BUFFER_M = 0             # allargamento dell'area in metri (0 = nessuno)
ALL_TOUCHED = True       # pixel toccati dal bordo dell'area: tenuti

DIR_VWC_AVG = f'/home/rossi/output_VWC{version}_avg_250m/{SITO}'
DIR_SSM_AVG = f'/home/rossi/output_SSM_avg_250m/{SITO}'
SSM_SCALE = 10000.       # mappe SSM: m3/m3 x 10000

# mappe SSM originali: servono solo per contare le date di ogni stagione
ROOT_SSM = "/home/rossi/mnt/ocean/SMOSAR_v3/SMOSAR_v3_0_sites/Output_P_SSM_maps/"
SSM_PATH_DICT = {'D37': f"{ROOT_SSM}Cologne_S1_D037_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                 'A88': f"{ROOT_SSM}Cologne_S1_A088_S1_GTC_MN02_RL5090/STCD_run_v3_0_20260611/",
                 'D139': f"{ROOT_SSM}Cologne_S1_D139_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                 'A15': f"{ROOT_SSM}Cologne_S1_A015_S1_GTC_MN02_RL5100/STCD_run_v3_0_20260611/"}
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

OUT_DIR = f'/home/rossi/VWC/{SITO}/multiyear{version}_SARSense'
os.makedirs(OUT_DIR, exist_ok=True)

PERIODI = ['winter', 'spring', 'summer', 'autumn', 'annual']
PERIODI_PLOT = ['winter', 'spring', 'summer', 'autumn']   # l'annuale resta solo nell'xlsx
# stesse finestre di postproc_VWC / postproc_SSM (anno solare), come MMDD
PERIODO_MMDD = {'winter': ('0101', '0320'), 'spring': ('0321', '0620'), 'summer': ('0621', '0922'),
                'autumn': ('0923', '1231'), 'annual': ('0101', '1231')}
PERIODO_LABEL = {'winter': 'winter (1/1-20/3)', 'spring': 'spring (21/3-20/6)',
                 'summer': 'summer (21/6-22/9)', 'autumn': 'autumn (23/9-31/12)', 'annual': 'annuale'}

SEASON_STATS = ['median', 'mean']   # una figura per voce
PLOT_STYLE = 'bar'                  # 'bar': barre affiancate per orbita; 'point': punti e linee
BAR_W = 0.2                         # larghezza delle barre (anni distanti 1)
N_COLS = 2                          # stagioni affiancate per riga della figura
MIN_DATES = 5                       # stagioni con meno date: punto vuoto, escluse da riferimento e trend
# Z-score tra anni: z = (X_anno - media degli anni) / std degli anni, per fonte, orbita e stagione
# (X = mediana o media dell'area). Media e std (ddof=1) sugli anni Z_ANNI_REF con almeno MIN_DATES date;
# lo z viene calcolato per tutti gli anni (anche quelli fuori riferimento, segnalati nel foglio).
Z_ANNI_REF = list(range(2016, 2026))
FS = 1.5
plt.rcParams['font.size'] = 10 * FS

ORBIT_COLORS = ['#f47230', '#00b894', '#8e5ad8', '#d63a5e']
RON_COLOR = {r: ORBIT_COLORS[i] for i, r in enumerate(RONs)}

STAT_INFO = {
    'median': dict(c='q50', lo='q25', hi='q75', agg='median', nome='mediana',
                   desc='valore = mediana dei pixel dell\'area, barra = 25-75% (VWC: pixel > 0)'),
    'mean': dict(c='media', lo='m_lo', hi='m_hi', agg='mean', nome='media',
                 desc='valore = media dei pixel dell\'area, barra = ± 1 deviazione standard (VWC: pixel > 0)'),
}


############################################
# ---------------- HELPERS -----------------
############################################
def site_area():
    """Geometria dell'area di analisi in EPSG:4326."""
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


def read_area(path, geom):
    """Valori della mappa nell'area: (pixel validi, numero di pixel dell'area)."""
    with rasterio.open(path) as s:
        if s.crs is not None and s.crs.to_epsg() != 4326:
            geom = gpd.GeoSeries([geom], crs=4326).to_crs(s.crs).iloc[0]
        try:
            out, tr = mask(s, [mapping(geom)], crop=True, all_touched=ALL_TOUCHED, filled=False)
        except ValueError:          # area fuori dalla mappa
            return np.array([]), 0
        inside = ~geometry_mask([mapping(geom)], out_shape=out.shape[1:], transform=tr,
                                all_touched=ALL_TOUCHED)
        v = out[0].data.astype(np.float64)[inside]
        if s.nodata is not None:
            v[v == s.nodata] = np.nan
    return v[np.isfinite(v)], int(inside.sum())


def map_path(fonte, ron, anno, periodo):
    sfx = '' if periodo == 'annual' else f'_{periodo}'
    if fonte == 'VWC':
        return os.path.join(DIR_VWC_AVG, f'VWC_avg_{SENS}_{ron}_{bpp}_{anno}{sfx}_250m_smooth.tif')
    return os.path.join(DIR_SSM_AVG, f'SSM_avg_{SENS}_{ron}_{anno}{sfx}_250m.tif')


def count_by_period(dates):
    """{(anno, periodo): numero di date} con le finestre di PERIODO_MMDD."""
    dates = pd.Series(pd.to_datetime(sorted(set(dates))))
    out = {}
    for anno in ANNI:
        md = dates[dates.dt.year == anno].dt.strftime('%m%d')
        for per, (a, b) in PERIODO_MMDD.items():
            out[(anno, per)] = int(((md >= a) & (md <= b)).sum())
    return out


def dates_vwc(ron):
    """Date del merged VWC nel DB (come analysis_VWC_multiyear)."""
    orb, trk = re.match(r'([A-Z])(\d+)', ron).groups()
    try:
        with sqlite3.connect(DB_NAME) as con:
            d = pd.read_sql("SELECT DISTINCT date FROM VWC_clipped WHERE site=? AND orbit=? AND track=? "
                            "AND bpp=? AND vers=? AND type='merged' AND sens=?",
                            con, params=(SITO, orb, trk, bpp, V, SENS))
    except Exception as e:
        print(f"  [{ron}] date VWC non lette dal DB ({e}): n_date = NaN")
        return None
    return count_by_period(pd.to_datetime(d['date'].astype(str).str[:8], format='%Y%m%d'))


def dates_ssm(ron):
    """Date delle mappe SSM a 250 m dai nomi dei file (SSM_P_YYYYMMDD_...); slice della stessa data = 1 data."""
    p = SSM_PATH_DICT.get(ron)
    if p is None or not os.path.isdir(p):
        print(f"  [{ron}] cartella SSM non trovata ({p}): n_date = NaN")
        return None
    d = [m.group(1) for f in os.listdir(p) if f.endswith('MAP.img_STmean250')
         for m in [re.match(r'SSM_P_(\d{8})_', f)] if m]
    return count_by_period(pd.to_datetime(d, format='%Y%m%d'))


def area_stats(geom):
    rows = []
    for ron in RONs:
        n_dates = {'VWC': dates_vwc(ron), 'SSM': dates_ssm(ron)}
        for fonte in ['VWC', 'SSM']:
            for anno in ANNI:
                for per in PERIODI:
                    p = map_path(fonte, ron, anno, per)
                    if not os.path.exists(p):
                        continue
                    v, n_area = read_area(p, geom)
                    nd = n_dates[fonte]
                    row = {'fonte': fonte, 'orbita': ron, 'anno': anno, 'periodo': per,
                           'n_date': nd.get((anno, per), np.nan) if nd else np.nan,
                           'n_pixel_area': n_area, 'n_validi': v.size, 'file': os.path.basename(p)}
                    if fonte == 'SSM':
                        val = v / SSM_SCALE
                    else:
                        n_zero = int((v <= 0).sum())   # zeri (e residui numerici negativi ~1e-7)
                        row.update(n_zero=n_zero, frac_zero=n_zero / v.size if v.size else np.nan,
                                   media_con_zeri=v.mean() if v.size else np.nan)
                        val = v[v > 0]
                    row['n_stat'] = val.size
                    if val.size:
                        row.update(dict(zip(['q05', 'q25', 'q50', 'q75', 'q95'],
                                            np.percentile(val, [5, 25, 50, 75, 95]))),
                                   media=val.mean(), std=val.std())
                    rows.append(row)
    return pd.DataFrame(rows)


def trend_table(st):
    """Pendenza lineare per anno di mediana e media, per fonte, orbita e periodo."""
    rows = []
    for (fonte, ron, per), g in st.groupby(['fonte', 'orbita', 'periodo']):
        g = g[(g['n_date'] >= MIN_DATES) | g['n_date'].isna()]
        for col in ['q50', 'media'] + (['frac_zero'] if fonte == 'VWC' else []):
            s = g[['anno', col]].dropna() if col in g else pd.DataFrame()
            row = dict(fonte=fonte, orbita=ron, periodo=per, statistica=col, n_anni=len(s))
            if len(s) >= 3 and s[col].nunique() > 1:
                r = linregress(s['anno'], s[col])
                row.update(anno_ini=int(s['anno'].min()), anno_fin=int(s['anno'].max()),
                           pendenza_per_anno=r.slope, p_value=r.pvalue, r=r.rvalue)
            rows.append(row)
    return pd.DataFrame(rows)


def zscore_table(st):
    """z = (X_anno - media) / std tra gli anni, per fonte, orbita, periodo e statistica (q50, media).
    Media e std sugli anni Z_ANNI_REF con almeno MIN_DATES date (o n_date sconosciuto)."""
    rows = []
    for (fonte, ron, per), g in st.groupby(['fonte', 'orbita', 'periodo']):
        ref_ok = g['anno'].isin(Z_ANNI_REF) & ((g['n_date'] >= MIN_DATES) | g['n_date'].isna())
        for col in ['q50', 'media']:
            ref = g.loc[ref_ok, col].dropna()
            mu, sd = (ref.mean(), ref.std(ddof=1)) if len(ref) >= 3 else (np.nan, np.nan)
            for _, r in g.iterrows():
                rows.append(dict(fonte=fonte, orbita=ron, periodo=per, statistica=col, anno=r['anno'],
                                 n_date=r['n_date'], valore=r[col], media_rif=mu, std_rif=sd, n_anni_rif=len(ref),
                                 in_riferimento=bool(ref_ok[_] and np.isfinite(r[col])),
                                 z=(r[col] - mu) / sd if sd and np.isfinite(sd) and sd > 0 else np.nan))
    return pd.DataFrame(rows)


def plot_zscore(zt, stat='median'):
    """Z-score per stagione (colonne come plot_season_summary): pannello VWC e pannello SSM per stagione,
    barre per orbita, asse y simmetrico e uguale per tutti i pannelli; linee a ±1 e ±2."""
    info = STAT_INFO[stat]
    col = 'q50' if stat == 'median' else 'media'
    z = zt[(zt.statistica == col) & zt.periodo.isin(PERIODI_PLOT)].rename(columns={'z': 'zval'})
    if z['zval'].notna().sum() == 0:
        print("  nessuno z-score calcolabile, figura saltata")
        return
    anni = sorted(z['anno'].unique())
    anni_range = range(anni[0], anni[-1] + 1)
    rons = [r for r in RONs if r in set(z['orbita'])]
    off = {r: (i - (len(rons) - 1) / 2) * BAR_W for i, r in enumerate(rons)}
    zmax = np.ceil(np.nanmax(np.abs(z['zval'])) * 2) / 2 + 0.25

    n = len(PERIODI_PLOT)
    ncol = min(N_COLS, n)
    nblk = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(3 * nblk, ncol, figsize=(14 * ncol * 0.85, 5.0 * nblk + 1.5), sharex=True,
                             squeeze=False, gridspec_kw={'height_ratios': [0.28, 2.2, 2.2] * nblk,
                                                         'hspace': 0.14, 'wspace': 0.16})
    for b in range(nblk):
        for c in range(ncol):
            axes[3 * b, c].set_visible(False)
            if b * ncol + c >= n:
                for i in range(1, 3):
                    axes[3 * b + i, c].set_visible(False)
    for k, per in enumerate(PERIODI_PLOT):
        b, c = divmod(k, ncol)
        a_v, a_s = axes[3 * b + 1, c], axes[3 * b + 2, c]
        a_s.tick_params(labelbottom=True)
        for ax, fonte, ylab in [(a_v, 'VWC', 'z VWC SAR\npixel > 0'), (a_s, 'SSM', 'z SSM')]:
            sp = z[(z.periodo == per) & (z.fonte == fonte)]
            for a in anni_range:
                if a not in set(sp['anno']):
                    ax.axvspan(a - 0.5, a + 0.5, color='#e6e6e6', lw=0, zorder=0)
                elif a not in Z_ANNI_REF:          # anno fuori dal riferimento
                    ax.axvspan(a - 0.5, a + 0.5, color='#f4f0e0', lw=0, zorder=0)
            ax.axhline(0, color='#333', lw=0.8, zorder=1)
            for y in (-2, -1, 1, 2):
                ax.axhline(y, color='#999', ls='--' if abs(y) == 1 else ':', lw=0.8, zorder=1)
            if PLOT_STYLE == 'bar':
                draw_points(ax, sp, 'zval', None, None, anni_range, rons, off, 40)
            else:
                draw_points(ax, sp, 'zval', None, None, anni_range, rons,
                            {r: (i - (len(rons) - 1) / 2) * 0.16 for i, r in enumerate(rons)}, 40)
            ax.set_ylim(-zmax, zmax)
            ax.set_ylabel(ylab, fontsize=8 * FS)
            ax.grid(axis='y', alpha=.3)
            ax.tick_params(labelsize=8 * FS)
        a_v.set_title(PERIODO_LABEL[per], fontsize=9.5 * FS, loc='left', fontweight='bold')
    axes[-1, 0].set_xticks(list(anni_range))
    axes[-1, 0].set_xlim(anni[0] - 0.6, anni[-1] + 0.6)
    handles = [Patch(color=RON_COLOR[r], label=r) for r in rons] + \
              [Patch(facecolor='white', edgecolor='#555', hatch='///', label=f'< {MIN_DATES} date nel periodo'),
               Line2D([], [], color='#999', ls='--', lw=1, label='±1'),
               Line2D([], [], color='#999', ls=':', lw=1, label='±2')]
    if any(a not in Z_ANNI_REF for a in anni):
        handles.append(Patch(color='#f4f0e0', label='anno fuori riferimento'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize=8 * FS, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    area_txt = ('rettangolo dei campi' if AREA == 'bbox' else 'campi') + (f' + {BUFFER_M} m' if BUFFER_M else '')
    fig.suptitle(f'{SITO} SARSense ({area_txt}): z-score tra anni delle stagioni, VWC SAR {version[1:]} '
                 f'(bpp={bpp}) e SSM a 250 m\nz = ({info["nome"]} stagione anno - media {Z_ANNI_REF[0]}-'
                 f'{Z_ANNI_REF[-1]}) / std {Z_ANNI_REF[0]}-{Z_ANNI_REF[-1]}, per orbita (VWC: pixel > 0)',
                 fontsize=10 * FS, y=1.0)
    fig.subplots_adjust(top=0.92, bottom=0.03, left=0.09, right=0.98)
    path = os.path.join(OUT_DIR, f"zscore_per_anno_SARSense_{info['nome']}.png")
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato {path}")


def zscore_pairs(zt, col):
    """Coppie (z VWC, z SSM) per orbita, stagione e anno, solo anni nel riferimento per entrambe le fonti.
    Aggiunge l'orbita 'media orbite': z medio delle orbite disponibili per anno e stagione."""
    z = zt[(zt.statistica == col) & zt.periodo.isin(PERIODI_PLOT) & zt.in_riferimento]
    w = z.pivot_table(index=['orbita', 'periodo', 'anno'], columns='fonte', values='z').dropna()
    w = w.reset_index()
    if w.empty:
        return w
    m = w.groupby(['periodo', 'anno'])[['VWC', 'SSM']].mean().reset_index().assign(orbita='media orbite')
    return pd.concat([w, m], ignore_index=True)


def zscore_corr_table(zt):
    rows = []
    for col in ['q50', 'media']:
        w = zscore_pairs(zt, col)
        if w.empty:
            continue
        for ron in RONs + ['media orbite']:
            for per in PERIODI_PLOT + ['tutte']:
                g = w[w.orbita == ron] if per == 'tutte' else w[(w.orbita == ron) & (w.periodo == per)]
                row = dict(statistica=col, orbita=ron, periodo=per, n=len(g))
                if len(g) >= 5 and g['VWC'].nunique() > 1 and g['SSM'].nunique() > 1:
                    r, pv = pearsonr(g['SSM'], g['VWC'])
                    rs, ps = spearmanr(g['SSM'], g['VWC'])
                    row.update(pearson_r=r, pearson_p=pv, spearman_rho=rs, spearman_p=ps)
                rows.append(row)
    return pd.DataFrame(rows)


def plot_zscore_corr(zt, zc, stat='median'):
    """Griglia righe = orbite + media orbite, colonne = stagioni + tutte; x = z SSM, y = z VWC, colore = anno."""
    info = STAT_INFO[stat]
    col = 'q50' if stat == 'median' else 'media'
    w = zscore_pairs(zt, col)
    if w.empty:
        print("  nessuna coppia di z-score, figura saltata")
        return
    rows_lab = [r for r in RONs if r in set(w.orbita)] + ['media orbite']
    cols = PERIODI_PLOT + ['tutte']
    anni = sorted(w['anno'].unique())
    cmap = plt.get_cmap('viridis', len(anni))
    col_of = {a: cmap(i) for i, a in enumerate(anni)}
    lim = np.ceil(np.nanmax(np.abs(w[['VWC', 'SSM']].to_numpy())) * 2) / 2 + 0.25
    fig, axes = plt.subplots(len(rows_lab), len(cols), figsize=(4.4 * len(cols), 4.0 * len(rows_lab)),
                             sharex=True, sharey=True, squeeze=False)
    for i, ron in enumerate(rows_lab):
        for j, per in enumerate(cols):
            ax = axes[i, j]
            g = w[w.orbita == ron] if per == 'tutte' else w[(w.orbita == ron) & (w.periodo == per)]
            ax.axhline(0, color='#999', lw=0.7)
            ax.axvline(0, color='#999', lw=0.7)
            for a in anni:
                ga = g[g.anno == a]
                ax.scatter(ga['SSM'], ga['VWC'], s=30 if per != 'tutte' else 18, color=col_of[a], lw=0)
            c = zc[(zc.statistica == col) & (zc.orbita == ron) & (zc.periodo == per)]
            if not c.empty and 'pearson_r' in c and np.isfinite(c['pearson_r'].iloc[0]):
                c = c.iloc[0]
                ax.text(0.03, 0.97, f"r = {c.pearson_r:.2f} (p={c.pearson_p:.3f})\n"
                                    f"ρ = {c.spearman_rho:.2f} (p={c.spearman_p:.3f})\nn = {int(c.n)}",
                        transform=ax.transAxes, ha='left', va='top', fontsize=7 * FS,
                        bbox=dict(facecolor='white', alpha=.75, lw=0))
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.grid(alpha=.3)
            ax.tick_params(labelsize=8 * FS)
            if i == 0:
                ax.set_title(PERIODO_LABEL.get(per, per) if per != 'tutte' else 'tutte le stagioni',
                             fontsize=9 * FS, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{ron}\nz VWC SAR', fontsize=8 * FS)
            if i == len(rows_lab) - 1:
                ax.set_xlabel('z SSM', fontsize=8 * FS)
    handles = [Line2D([], [], marker='o', lw=0, color=col_of[a], label=str(a)) for a in anni]
    fig.legend(handles=handles, loc='upper center', ncol=len(anni), fontsize=8 * FS, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    area_txt = ('rettangolo dei campi' if AREA == 'bbox' else 'campi') + (f' + {BUFFER_M} m' if BUFFER_M else '')
    fig.suptitle(f'{SITO} SARSense ({area_txt}): correlazione tra z-score stagionali VWC SAR {version[1:]} '
                 f'e SSM\nz della {info["nome"]} dell\'area (VWC: pixel > 0), anni {Z_ANNI_REF[0]}-'
                 f'{Z_ANNI_REF[-1]} con almeno {MIN_DATES} date', fontsize=10 * FS, y=1.0)
    fig.subplots_adjust(top=0.9, hspace=0.12, wspace=0.08)
    path = os.path.join(OUT_DIR, f"zscore_corr_SARSense_{info['nome']}.png")
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato {path}")


def draw_points(ax, sp, ycol, lo, hi, anni_range, rons, off, size):
    """Una serie per orbita: barre lo-hi (se date), linea guida e punti (vuoti se < MIN_DATES date)."""
    for r in rons:
        s = sp[sp.orbita == r]
        if s.empty or s[ycol].notna().sum() == 0:
            continue
        s = s.set_index('anno').reindex(anni_range).rename_axis('anno').reset_index()
        ok_y = s.dropna(subset=[ycol])['anno']
        s = s[s['anno'].between(ok_y.min(), ok_y.max())]
        x = s['anno'] + off[r]
        col = RON_COLOR[r]
        few = (s['n_date'] < MIN_DATES).values
        y = s[ycol]
        if PLOT_STYLE == 'bar':
            # barra piena; meno di MIN_DATES date: barra chiara tratteggiata
            ax.bar(x[~few], y[~few], width=BAR_W, color=col, edgecolor=col, lw=0.6, zorder=2)
            ax.bar(x[few], y[few], width=BAR_W, color='white', edgecolor=col, hatch='///', lw=0.8, zorder=2)
            if lo is not None:
                ax.vlines(x, s[lo], s[hi], color='#333', lw=0.9, alpha=.7, zorder=3)
            continue
        if lo is not None:
            ax.vlines(x, s[lo], s[hi], color=col, lw=1.2, alpha=.45, zorder=2)
        ax.plot(x, y, color=col, lw=0.8, alpha=.5, zorder=2)
        ax.scatter(x[~few], y[~few], color=col, s=size, zorder=3, edgecolor='white', lw=0.8)
        ax.scatter(x[few], y[few], facecolor='white', edgecolor=col, s=size, zorder=3, lw=1.5)


def plot_season_summary(st, stat='median'):
    """Per stagione due pannelli: VWC pixel > 0 e SSM. Asse x = anno; asse y uguale per tutte le
    stagioni (uno per il VWC, uno per l'SSM). Linea tratteggiata: valore pluriennale (stagioni con
    almeno MIN_DATES date). Grigio: anni senza mappe di quella fonte per nessuna orbita."""
    info = STAT_INFO[stat]
    st = st.assign(m_lo=st['media'] - st['std'], m_hi=st['media'] + st['std'])
    C, LO, HI, AGG = info['c'], info['lo'], info['hi'], info['agg']
    anni = sorted(st['anno'].unique())
    anni_range = range(anni[0], anni[-1] + 1)
    rons = [r for r in RONs if r in set(st['orbita'])]
    step = BAR_W if PLOT_STYLE == 'bar' else 0.16
    off = {r: (i - (len(rons) - 1) / 2) * step for i, r in enumerate(rons)}
    mancanti = {f: [a for a in anni_range if a not in set(st.loc[st.fonte == f, 'anno'])] for f in ['VWC', 'SSM']}

    # limiti y comuni a tutte le stagioni del grafico, per fonte (barre e VWC partono da 0)
    ylims = {}
    for fonte in ['VWC', 'SSM']:
        sp = st[(st.fonte == fonte) & st.periodo.isin(PERIODI_PLOT)]
        hi_max = np.nanmax(sp[[C, HI]].to_numpy()) if not sp.empty else 1.
        lo_min = np.nanmin(sp[[C, LO]].to_numpy()) if not sp.empty else 0.
        bottom = 0. if (fonte == 'VWC' or PLOT_STYLE == 'bar') else lo_min - 0.05 * (hi_max - lo_min)
        ylims[fonte] = (bottom, hi_max + 0.05 * (hi_max - bottom))

    n = len(PERIODI_PLOT)
    ncol = min(N_COLS, n)
    nblk = int(np.ceil(n / ncol))
    # per stagione (blocco di righe): riga vuota (spazio per il titolo), VWC, SSM;
    # stagioni disposte su ncol colonne
    fig, axes = plt.subplots(3 * nblk, ncol, figsize=(14 * ncol * 0.85, 5.0 * nblk + 1.5), sharex=True,
                             squeeze=False, gridspec_kw={'height_ratios': [0.28, 2.2, 2.2] * nblk,
                                                         'hspace': 0.14, 'wspace': 0.16})
    for b in range(nblk):
        for c in range(ncol):
            axes[3 * b, c].set_visible(False)
            if b * ncol + c >= n:                     # posto vuoto nell'ultima riga
                for i in range(1, 3):
                    axes[3 * b + i, c].set_visible(False)
    for k, per in enumerate(PERIODI_PLOT):
        b, c = divmod(k, ncol)
        a_v, a_s = axes[3 * b + 1, c], axes[3 * b + 2, c]
        a_s.tick_params(labelbottom=True)             # anni sotto ogni stagione
        panels = [(a_v, 'VWC', 'VWC SAR pixel > 0\n[kg/m²]'),
                  (a_s, 'SSM', 'SSM\n[m³/m³]')]
        for ax, fonte, ylab in panels:
            sp = st[(st.periodo == per) & (st.fonte == fonte)]
            ok = sp[(sp['n_date'] >= MIN_DATES) | sp['n_date'].isna()]
            ref = ok[C].agg(AGG) if not ok.empty else np.nan
            if np.isfinite(ref):
                ax.axhline(ref, color='#777', ls='--', lw=1, zorder=1)
            for a in mancanti[fonte]:
                ax.axvspan(a - 0.5, a + 0.5, color='#e6e6e6', lw=0, zorder=0)
            draw_points(ax, sp, C, LO, HI, anni_range, rons, off, 40)
            ax.set_ylim(*ylims[fonte])
            ax.set_ylabel(ylab, fontsize=8 * FS)
            ax.grid(axis='y', alpha=.3)
            ax.tick_params(labelsize=8 * FS)
        a_v.set_title(PERIODO_LABEL[per], fontsize=9.5 * FS, loc='left', fontweight='bold')
    axes[-1, 0].set_xticks(list(anni_range))
    axes[-1, 0].set_xlim(anni[0] - 0.6, anni[-1] + 0.6)
    if PLOT_STYLE == 'bar':
        handles = [Patch(color=RON_COLOR[r], label=r) for r in rons] + \
                  [Patch(facecolor='white', edgecolor='#555', hatch='///', label=f'< {MIN_DATES} date nel periodo')]
    else:
        handles = [Line2D([], [], color=RON_COLOR[r], marker='o', ms=8, lw=1.2, label=r) for r in rons] + \
                  [Line2D([], [], color='#555', marker='o', ms=8, mfc='white', mew=1.5, lw=0,
                          label=f'< {MIN_DATES} date nel periodo')]
    handles += [Line2D([], [], color='#777', ls='--', lw=1, label=f"{info['nome']} pluriennale")]
    if any(mancanti.values()):
        handles.append(Patch(color='#e6e6e6', label='nessuna mappa'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize=8 * FS, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    area_txt = 'rettangolo dei campi' if AREA == 'bbox' else 'campi'
    area_txt += f' + {BUFFER_M} m' if BUFFER_M else ''
    fig.suptitle(f'{SITO} SARSense ({area_txt}): VWC SAR {version[1:]} (bpp={bpp}) e SSM medi stagionali '
                 f'a 250 m, confronto tra anni\n{info["desc"]}', fontsize=10 * FS, y=1.0)
    fig.subplots_adjust(top=0.92, bottom=0.03, left=0.09, right=0.98)
    path = os.path.join(OUT_DIR, f"stagionali_per_anno_SARSense_{info['nome']}{'_barre' if PLOT_STYLE == 'bar' else ''}.png")
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato {path}")


############################################
# ----------------- MAIN -------------------
############################################
geom = site_area()
print(f"===== {SITO} SARSense: area '{AREA}' (buffer {BUFFER_M} m), bounds {np.round(geom.bounds, 5)} =====")
st = area_stats(geom)
if st.empty:
    raise SystemExit(f"Nessuna mappa trovata in {DIR_VWC_AVG} / {DIR_SSM_AVG}")
for (fonte, ron), g in st.groupby(['fonte', 'orbita']):
    print(f"  {fonte} {ron}: {len(g)} mappe, pixel nell'area {int(g['n_pixel_area'].median())}, "
          f"validi (mediana) {int(g['n_validi'].median())}")
tr = trend_table(st)
zt = zscore_table(st)
zc = zscore_corr_table(zt)
out = os.path.join(OUT_DIR, 'stagionali_per_anno_SARSense_statistiche.xlsx')
with pd.ExcelWriter(out) as xw:
    st.to_excel(xw, sheet_name='statistiche', index=False)
    tr.to_excel(xw, sheet_name='trend', index=False)
    zt.to_excel(xw, sheet_name='zscore', index=False)
    zc.to_excel(xw, sheet_name='zscore_corr', index=False)
print(f"  salvato {out}")
for stat in SEASON_STATS:
    plot_season_summary(st, stat)
    plot_zscore(zt, stat)
    plot_zscore_corr(zt, zc, stat)
