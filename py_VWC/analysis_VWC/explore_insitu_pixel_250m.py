"""
Confronto puntuale tra VWC SAR a 250 m e VWC misurato in situ.

Invece della media di campo, per ogni prelievo si prende il pixel della mappa VWC (TYPE,
di default 250m_sm_avg) che contiene il punto di misura. Servono le coordinate dei singoli
prelievi, disponibili solo per:
  - SENSAGRI 2017 e 2018 (ApulianTav): lat/lon di ogni prelievo nei file BIOM&YIELD non ordinati;
  - SARAGRI 2022 (ApulianTav): 3 ESU per coltura con lat/lon.
(SARSense, ICOS e ISAFORM hanno solo il valore medio del campo.)

Passi:
  1. prelievi con coordinate e VWC misurato (solo le colture in INCLUDE_CROPS);
  2. per ogni anno/orbita/bpp: pixel della griglia VWC che contiene il punto; i prelievi della
     stessa data nello stesso pixel sono mediati (una coppia per pixel e data, n_prelievi in colonna);
  3. data SAR più vicina alla misura entro T_DAYS giorni (come negli script a scala di campo);
  4. valore del pixel in quella data; NaN (nessuna stima) restano nella tabella e sono contati,
     gli zeri (suolo nudo) restano come dati;
  5. scatter e metriche per anno (tutte le orbite) e su tutti gli anni.
"""
import os
import re
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))       # /home/rossi/VWC
if root_dir not in sys.path:
    sys.path.append(root_dir)

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, linregress

from py_VWC.utils.utils import calc_stats_std
from py_VWC.utils.utils_SQLite_quaries import get_VWC_data

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SITO = 'ApulianTav'
SENS = 'S1'
V = 18
version = f'_V{V}'
TYPE = '250m_sm_avg'            # mappe da cui estrarre il pixel ('merged' per il pixel a 100 m)
RONs = ['A146', 'D124', 'A44']
bpp_list = [0.1]
T_DAYS = 5                      # distanza massima [giorni] tra misura e data SAR
INCLUDE_CROPS = ['Durum Wheat']  # colture dei prelievi usate (come negli script a scala di campo)

# Prelievi con coordinate: file, colonne (ID, data, lat, lon, coltura, VWC [kg/m²]), nome campagna
CAMPAIGNS = {
    2017: dict(file='/home/rossi/VWC/SENSAGRI/ITALY_BIOM&YIELD_2017_Fresh_Biomass.xlsx', name='SENSAGRI',
               cols=dict(id='Ref_N', date='Date', lat='Latitude', lon='Longitude', crop='Crop-EN', vwc='VWC_kg_m2')),
    2018: dict(file='/home/rossi/VWC/SENSAGRI/JC_ITALY_BIOM&YIELD_2018_Fresh_Biomass.xlsx', name='SENSAGRI',
               cols=dict(id='Ref_N', date='Date', lat='Latitude', lon='Longitude', crop='Crop-EN', vwc='VWC_kg_m2')),
    2022: dict(file='/home/rossi/VWC/SARAGRI/Dataset_SARAGRI_CREA_Durum Wheat & Mustard_2022.xlsx', name='SARAGRI',
               cols=dict(id='Ref_N', date='Date', lat='Latitude', lon='Longitude', crop='Crop-EN', vwc='VWC_avg')),
}

OUT_DIR = f'/home/rossi/VWC/{SITO}/insitu_pixel{version}_{TYPE}'

# Grafica come explore_multicampaign_VWC
UNIT = 'kg/m²'
VWC_MAX = 4                     # limite degli assi; i punti oltre restano nelle metriche
FS, FS_TICK, FW = 20, 24, 'bold'
COLORS = {'D37': 'tab:blue', 'A88': 'tab:red', 'D139': 'tab:green', 'A146': 'tab:purple', 'D124': 'tab:orange', 'A44': 'tab:olive', 'A15': 'tab:pink'}
MARKERS = {'D37': 'o', 'A88': 's', 'D139': '^', 'A146': 'D', 'D124': 'v', 'A44': '<', 'A15': '>'}
MARKER_LIST = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']


############################################
# -------------- FUNCTIONS -----------------
############################################
def clean_text(s):
    """Toglie gli spazi a larghezza zero (presenti nell'Excel SARAGRI) e gli spazi ai bordi."""
    return s.astype(str).str.replace('​', '', regex=False).str.strip()


def load_samples(anno):
    """Prelievi dell'anno: Ref_N, date, lat, lon, crop, vwc (solo colture INCLUDE_CROPS, VWC valido)."""
    cfg = CAMPAIGNS[anno]
    x = pd.read_excel(cfg['file'])
    x.columns = [str(c).replace('​', '').strip() for c in x.columns]
    c = cfg['cols']
    d = pd.DataFrame({
        'Ref_N': clean_text(x[c['id']]),
        'date': pd.to_datetime(x[c['date']], errors='coerce'),
        'lat': pd.to_numeric(x[c['lat']], errors='coerce'),
        'lon': pd.to_numeric(x[c['lon']], errors='coerce'),
        'crop': clean_text(x[c['crop']]),
        'vwc': pd.to_numeric(x[c['vwc']], errors='coerce'),
    })
    n0 = len(d)
    d = d[d['crop'].isin(INCLUDE_CROPS)].dropna(subset=['date', 'lat', 'lon', 'vwc'])
    d['campaign'] = cfg['name']
    print(f"[{anno}] {cfg['name']}: {len(d)}/{n0} prelievi usati (colture {INCLUDE_CROPS}, con coordinate e VWC)")
    return d.reset_index(drop=True)


def pixel_index(d, ref_path):
    """Riga/colonna del pixel della griglia di ref_path che contiene ogni punto (NaN se fuori)."""
    with rasterio.open(ref_path) as src:
        xs, ys = d['lon'].to_numpy(), d['lat'].to_numpy()
        if src.crs is not None and src.crs.to_epsg() != 4326:
            xs, ys = warp_transform('EPSG:4326', src.crs, xs, ys)
        rows, cols = rasterio.transform.rowcol(src.transform, xs, ys)
        rows, cols = np.asarray(rows, float), np.asarray(cols, float)
        out = (rows < 0) | (cols < 0) | (rows >= src.height) | (cols >= src.width)
        rows[out], cols[out] = np.nan, np.nan
    return rows, cols


def read_pixel(path, row, col):
    with rasterio.open(path) as src:
        v = src.read(1, window=((int(row), int(row) + 1), (int(col), int(col) + 1)), masked=True)
    return float(v.filled(np.nan)[0, 0]) if v.size else np.nan


def pairs_for(samples, anno, ron, bpp):
    """Coppie misura - pixel per un anno/orbita/bpp."""
    orb, trk = re.match(r'([A-Z])(\d+)', ron).groups()
    df_vwc = get_VWC_data(DB_NAME, SITO, anno, 1, 12, orb, trk, bpp, SENS, V, TYPE)
    if df_vwc is None or df_vwc.empty:
        print(f"  [{anno} {ron} bpp {bpp}] nessuna mappa VWC {TYPE} V{V} nel DB: salto")
        return None
    df_vwc = df_vwc.sort_values('date').drop_duplicates('date')

    s = samples.copy()
    s['row'], s['col'] = pixel_index(s, df_vwc['filepath'].iloc[0])
    n_out = int(s['row'].isna().sum())
    if n_out:
        print(f"  [{anno} {ron}] {n_out} prelievi fuori dalla mappa")
    s = s.dropna(subset=['row'])

    # Una coppia per pixel e data: media dei prelievi dello stesso pixel
    g = (s.groupby(['date', 'row', 'col'])
         .agg(biom_value=('vwc', 'mean'), biom_std=('vwc', 'std'), n_prelievi=('vwc', 'size'),
              Ref_N=('Ref_N', lambda r: ', '.join(sorted(r))), lat=('lat', 'mean'), lon=('lon', 'mean'),
              campaign=('campaign', 'first'))
         .reset_index().sort_values('date'))

    # Data SAR più vicina entro T_DAYS
    sar = df_vwc[['date', 'filepath']].rename(columns={'date': 'date_vwc'}).sort_values('date_vwc')
    m = pd.merge_asof(g.rename(columns={'date': 'date_biom'}), sar, left_on='date_biom', right_on='date_vwc',
                      direction='nearest', tolerance=pd.Timedelta(days=T_DAYS))
    n_nodate = int(m['date_vwc'].isna().sum())
    m = m.dropna(subset=['date_vwc'])
    m['days_difference'] = (m['date_vwc'] - m['date_biom']).dt.days.abs()
    m['VWC'] = [read_pixel(p, r, c) for p, r, c in zip(m['filepath'], m['row'], m['col'])]
    m['ANNO'], m['RON'], m['bpp'] = anno, ron, bpp
    n_nan = int(m['VWC'].isna().sum())
    print(f"  [{anno} {ron} bpp {bpp}] {len(g)} pixel-data, {len(m)} con data SAR entro {T_DAYS} giorni "
          f"({n_nodate} senza), {n_nan} pixel senza stima (NaN), {int((m['VWC'] == 0).sum())} pixel a zero")
    return m.drop(columns=['filepath'])


def metrics(d, label):
    """Metriche su tutti i punti validi (outlier inclusi)."""
    d = d.dropna(subset=['biom_value', 'VWC'])
    x, y = d['biom_value'].to_numpy(), d['VWC'].to_numpy()
    out = dict(group=label, n=len(x))
    if len(x) < 3:
        return out
    r, p = pearsonr(x, y)
    lr = linregress(x, y)
    diff = y - x
    out.update(r=r, r2=r ** 2, p=p, slope=lr.slope, intercept=lr.intercept,
               rmse=np.sqrt(np.mean(diff ** 2)), bias=diff.mean(),
               ubrmse=np.sqrt(np.mean(diff ** 2) - diff.mean() ** 2))
    return out


def plot_scatter(d, hue_col, marker_col, title, out_path, xlabel='in situ VWC (point)', ylabel=None):
    """Scatter VWC in situ (x) vs VWC del pixel (y), con lo stesso riquadro statistiche del multicampagna."""
    d = d.dropna(subset=['biom_value', 'VWC'])
    if len(d) <= 2:
        print(f"  punti insufficienti ({len(d)}) per: {title}")
        return
    hue_vals = sorted(d[hue_col].unique(), key=str)
    mk_vals = sorted(d[marker_col].unique(), key=str)
    cmap = {v: COLORS.get(v, plt.cm.tab10(k % 10)) for k, v in enumerate(hue_vals)}
    mmap = ({v: MARKERS.get(v, 'o') for v in mk_vals} if marker_col == 'RON'
            else {v: MARKER_LIST[k % len(MARKER_LIST)] for k, v in enumerate(mk_vals)})

    fig, ax = plt.subplots(figsize=[9, 9])
    for hv in hue_vals:
        for mv in mk_vals:
            sub = d[(d[hue_col] == hv) & (d[marker_col] == mv)]
            if not sub.empty:
                ax.scatter(sub['biom_value'], sub['VWC'], s=80, color=cmap[hv], marker=mmap[mv],
                           alpha=0.8, edgecolor='k', linewidth=0.8)
    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(d['biom_value'].values, d['VWC'].values)
    if len(x_line):
        ax.plot(x_line, y_line, 'k--', lw=3, alpha=0.7)
    if len(x_out):
        ax.scatter(x_out, y_out, color='red', marker='x', s=120, linewidths=3, zorder=10)
    stats_text = f"{str(stats_text).rstrip()}\nBias = {np.mean(np.asarray(y) - np.asarray(x)):.2f} {UNIT}" \
        if len(x) else str(stats_text)

    gmax = min(max(d['biom_value'].max(), d['VWC'].max()), VWC_MAX)
    ax.set_xlim(-0.2, gmax + 0.5)
    ax.set_ylim(-0.1, gmax + 0.5)
    n_off = int(((d['biom_value'] > VWC_MAX) | (d['VWC'] > VWC_MAX)).sum())
    if n_off:
        print(f"  {n_off} punti oltre {VWC_MAX} {UNIT}: fuori scala nel grafico, inclusi nelle metriche")
    ax.set_xlabel(f'{xlabel} [{UNIT}]', fontsize=FS, fontweight=FW)
    ax.set_ylabel(f'{ylabel or f"VWC from S1, {TYPE} pixel"} [{UNIT}]', fontsize=FS, fontweight=FW)
    ax.tick_params(axis='both', labelsize=FS_TICK)
    plt.setp(ax.get_xticklabels(), fontweight=FW)
    plt.setp(ax.get_yticklabels(), fontweight=FW)

    if hue_col == marker_col:
        handles = [Line2D([], [], ls='', marker=mmap[v], color=cmap[v], mec='k', ms=11, label=str(v))
                   for v in hue_vals]
    else:
        handles = [Line2D([], [], ls='', marker='o', color=cmap[v], mec='k', ms=11, label=str(v)) for v in hue_vals]
        handles += [Line2D([], [], ls='', marker=mmap[v], color='lightgray', mec='k', ms=11, label=str(v))
                    for v in mk_vals]
    # testo sopra la legenda, blocco a destra degli assi centrato in verticale
    txt = ax.text(1.02, 0.5, stats_text, ha='left', va='top', transform=ax.transAxes, fontsize=FS - 2,
                  fontweight=FW, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    leg = ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0,
                    prop={'weight': FW, 'size': FS - 4}, framealpha=0.9)
    fig.canvas.draw()
    inv, rend, gap = ax.transAxes.inverted(), fig.canvas.get_renderer(), 0.03
    h_txt = txt.get_bbox_patch().get_window_extent(rend).transformed(inv).height
    h_leg = leg.get_window_extent(rend).transformed(inv).height
    top = 0.5 + (h_txt + gap + h_leg) / 2
    txt.set_y(top)
    leg.set_bbox_to_anchor((1.02, top - h_txt - gap), transform=ax.transAxes)
    fig.suptitle(title, fontsize=FS, fontweight=FW, y=0.96)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato: {os.path.basename(out_path)} ({len(d)} punti)")


############################################
# ----------------- MAIN -------------------
############################################
if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    all_pairs = []
    for anno in CAMPAIGNS:
        samples = load_samples(anno)
        if samples.empty:
            continue
        for ron in RONs:
            for bpp in bpp_list:
                p = pairs_for(samples, anno, ron, bpp)
                if p is not None and not p.empty:
                    all_pairs.append(p)
    if not all_pairs:
        sys.exit("Nessuna coppia: controllare anni, orbite, bpp e TYPE.")

    pairs = pd.concat(all_pairs, ignore_index=True)
    cols = ['ANNO', 'campaign', 'RON', 'bpp', 'date_biom', 'date_vwc', 'days_difference', 'Ref_N', 'n_prelievi',
            'lat', 'lon', 'row', 'col', 'biom_value', 'biom_std', 'VWC']
    pairs = pairs[cols]

    rows = []
    for bpp in bpp_list:
        pb = pairs[pairs['bpp'] == bpp]
        for anno, d in pb.groupby('ANNO'):
            camp = d['campaign'].iloc[0]
            plot_scatter(d, 'RON', 'RON', f'{SITO} - VWC {TYPE} pixel - bpp {bpp} - {camp} {anno} - {T_DAYS} days',
                         f'{OUT_DIR}/pixel_vs_insitu_{TYPE}_{anno}_bpp_{bpp}_{T_DAYS}d.png')
            for ron, dr in d.groupby('RON'):
                rows.append(metrics(dr, f'{anno} {ron} bpp {bpp}'))
            rows.append(metrics(d, f'{anno} tutte le orbite bpp {bpp}'))
        plot_scatter(pb.assign(ANNO=pb['ANNO'].astype(str)), 'RON', 'ANNO',
                     f'{SITO} - VWC {TYPE} pixel - bpp {bpp} - all years - {T_DAYS} days',
                     f'{OUT_DIR}/pixel_vs_insitu_{TYPE}_allyears_bpp_{bpp}_{T_DAYS}d.png')
        rows.append(metrics(pb, f'tutti gli anni, tutte le orbite bpp {bpp}'))

    out_xlsx = f'{OUT_DIR}/pixel_vs_insitu_{TYPE}_{T_DAYS}d.xlsx'
    with pd.ExcelWriter(out_xlsx) as w:
        pd.DataFrame(rows).to_excel(w, sheet_name='metriche', index=False)
        pairs.to_excel(w, sheet_name='coppie', index=False)
        pd.DataFrame([dict(SITO=SITO, TYPE=TYPE, V=V, T_DAYS=T_DAYS, INCLUDE_CROPS=', '.join(INCLUDE_CROPS),
                           bpp=', '.join(map(str, bpp_list)), RONs=', '.join(RONs))]) \
            .to_excel(w, sheet_name='parametri', index=False)
    print(f"\nSalvato: {out_xlsx}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
