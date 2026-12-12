"""
Confronto delle stime di VWC ottenute dalla SSM in situ (stazioni) con
  (a) il VWC misurato in campo   e   (b) il VWC stimato da Sentinel-1 a scala di campo.

Per ogni anno:
  1. verifica quali stazioni cadono dentro i poligoni dei campi della campagna di misura
     (con una distanza minima opzionale dal bordo) e salva una mappa di controllo;
  2. per le stazioni interne, prende le coppie già prodotte per la regressione multi-anno
     (data_for_regression.xlsx: data S1, VWC da S1 del campo, VWC misurato) e aggiunge
     la stima da SSM in situ della stazione alla stessa data S1, per la stessa orbita e lo stesso bpp;
  3. sulle terne ottenute calcola metriche e grafici per anno e cumulati su tutti gli anni.

Le stime da SSM in situ sono lette dalla tabella riepilogativa VWC_insitu_stazioni prodotta
dallo script delle stime da dati in situ (una per sito e anno).
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, linregress
from .utils import *

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = 'ApulianTav'         # 'Cologne' oppure 'ApulianTav'

SENS = 'S1'
V = 11
TYPE = 'merged'              # tipo di VWC degli script per anno: 'merged' oppure '250m_sm_avg'
version = f'_V{V}'

# --- Stime di VWC da SSM in situ: configurazione da usare (righe della tabella VWC_insitu_stazioni) ---
FLAG = 'down+smth'          # come 'flag' nello script delle stime da in situ
SMOOTH_WIND = '12D'
DOWNSAMP = '24h'            # una delle DOWNSAMP_LIST
N_PIX = 3                   # finestra di estrazione n x n usata per la stazione
INSITU_ROOT = '/home/rossi/VWC/VWC_from_insitu_data'

# --- Stazioni dentro i campi ---
MIN_DIST_EDGE_M = 0         # distanza minima dal bordo del campo [m]; es. 15 per una finestra 3x3 a 10 m
T_MATCH = '0 days'          # tolleranza tra la data della stima in situ e la data S1 della coppia

DROP_NEGATIVE = True        # scarta le stime di VWC negative (come nello script delle stime da in situ)

# Configurazione per sito (anni, orbite, bpp e percorsi come nel confronto multi-anno)
#   campaign(anno) -> (cartella radice delle tabelle data_for_regression, nome campagna)
#   fields(anno)   -> poligoni dei campi della campagna: percorso, colonna ID, filtro opzionale (colonna, valore)
#   stations(anno) -> shapefile delle stazioni (colonna 'station')
#   exclude        -> coppie (ANNO, RON) da scartare; None = qualsiasi valore
SITES = {
    'Cologne': dict(
        anni=[2015, 2016, 2019],
        rons=['D37', 'A88', 'D139', 'A15'],
        bpp=[0.12, 0.14],
        campaign=lambda anno: ("/home/rossi/VWC/SARSense", "SARSense") if anno == 2019
                              else ("/home/rossi/VWC/ICOS_field", "ICOS"),
        fields=lambda anno: dict(
            path='/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp',
            id_col='Field_ID',
            query=None if anno == 2019 else ('LUSE_NOTES', 'ICOS field')),
        stations=lambda anno: [
            '/home/rossi/mnt/ocean/data/insitu_data/calibration/rur_calibration/rur_coords/rur_coords.shp'],
        exclude=[
             (2018, 'A88'),
        ],
    ),
    'ApulianTav': dict(
        anni=[2017, 2022],
        rons=['A146', 'D124', 'A44'],
        bpp=[0.1, 0.12],
        campaign=lambda anno: ("/home/rossi/VWC/SARAGRI", "SARAGRI") if anno == 2022
                              else ("/home/rossi/VWC/SENSAGRI", "SENSAGRI"),
        fields=lambda anno: dict(
            path=('/home/rossi/mnt/ocean/projects/ASI_SARAGRI_multimission_multifrequency/ground_data/'
                  'ApulianTavoliere/SARAGRI_campagna2022/2022_FRUMENTO/FRUMENTO.shp') if anno == 2022
                 else f'/home/rossi/VWC/SENSAGRI/boundaries_{anno}/boundaries_{anno}.shp',
            id_col='id' if anno == 2022 else 'Ref',
            query=None),
        stations=lambda anno: (
            ['/home/rossi/mnt/ocean/data/insitu_data/calibration/AT_c_temp/AT_coords/AT_coords.shp']
            + (['/home/rossi/mnt/ocean/data/insitu_data/calibration/AT_c_temp/AT_temp_stat_coord/AT_temp_stat_coord.shp']
               if anno == 2022 else [])),
        exclude=[
            # (2017, 'D124'),
        ],
    ),
}

# Confronti: colonne della tabella delle terne (x, y) ed etichette; plot=False -> solo metriche
UNIT = 'kg/m²'
COMPARISONS = {
    'insitu_vs_misurato': dict(x='biom_value', y='VWC_insitu', plot=True,
                               xlabel=f'measured VWC [{UNIT}]', ylabel=f'VWC from in situ SSM [{UNIT}]'),
    'insitu_vs_S1':       dict(x='VWC_insitu', y='VWC_S1', plot=True,
                               xlabel=f'VWC from in situ SSM [{UNIT}]', ylabel=f'VWC from S1 [{UNIT}]'),
    # riferimento: S1 contro misura sugli stessi punti
    'S1_vs_misurato':     dict(x='biom_value', y='VWC_S1', plot=False,
                               xlabel=f'measured VWC [{UNIT}]', ylabel=f'VWC from S1 [{UNIT}]'),
}

# Posizione di testo statistiche + legenda, fuori dagli assi e centrati: 'right' oppure 'bottom'
LEGEND_POS = 'right'

OUT_DIR = f"{INSITU_ROOT}/confronto_campi_{FLAG}_smooth_{SMOOTH_WIND}/{SITO}_{DOWNSAMP}_{N_PIX}px{version}"

FS = 20
FW = 'bold'
COLORS = {'D37': 'tab:blue', 'A88': 'tab:red', 'D139': 'tab:green',
          'A146': 'tab:purple', 'D124': 'tab:orange', 'A44': 'tab:olive', 'A15': 'tab:pink'}
MARKERS = {'D37': 'o', 'A88': 's', 'D139': '^', 'A146': 'D', 'D124': 'v', 'A44': '<', 'A15': '>'}
MARKER_LIST = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']

############################################
# -------------- FUNCTIONS -----------------
############################################

def norm_id(v):
    """ID di campo/stazione confrontabile: testo minuscolo senza spazi, '1.0' -> '1'."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def is_excluded(anno, ron, exclude):
    for ex_anno, ex_ron in exclude:
        if (ex_anno is None or ex_anno == anno) and (ex_ron is None or ex_ron == ron):
            return True
    return False


def load_stations(cfg, anno):
    """Unisce gli shapefile delle stazioni dell'anno (riproiettati sul CRS del primo), senza duplicati."""
    gdfs = []
    for path in cfg['stations'](anno):
        if not os.path.exists(path):
            print(f"  stazioni: file mancante {path}")
            continue
        g = gpd.read_file(path)
        if 'station' not in g.columns:
            raise KeyError(f"{path}: manca la colonna 'station' (colonne: {list(g.columns)})")
        if gdfs and g.crs is not None and gdfs[0].crs is not None and g.crs != gdfs[0].crs:
            g = g.to_crs(gdfs[0].crs)
        gdfs.append(g[['station', 'geometry']])
    if not gdfs:
        return None
    st = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=gdfs[0].crs)
    st['station'] = st['station'].astype(str).str.strip()
    dup = st['station'][st['station'].duplicated()].unique()
    if len(dup):
        print(f"  ATTENZIONE: stazioni duplicate, tengo la prima occorrenza: {list(dup)}")
        st = st.drop_duplicates('station').reset_index(drop=True)
    return st


def load_fields(cfg, anno):
    """Poligoni dei campi della campagna dell'anno, con colonna field_id normalizzata."""
    spec = cfg['fields'](anno)
    if not os.path.exists(spec['path']):
        print(f"  campi: file mancante {spec['path']}")
        return None
    fl = gpd.read_file(spec['path'])
    if spec['query'] is not None:
        col, val = spec['query']
        fl = fl[fl[col].astype(str).str.strip() == val]
    if spec['id_col'] not in fl.columns:
        raise KeyError(f"{spec['path']}: manca la colonna '{spec['id_col']}' (colonne: {list(fl.columns)})")
    fl = fl.assign(field_id=fl[spec['id_col']].map(norm_id))[['field_id', 'geometry']]
    return fl[fl.geometry.notna() & ~fl.geometry.is_empty].reset_index(drop=True)


def stations_in_fields(st, fl, min_dist):
    """
    Per ogni stazione: campo che la contiene e distanza dal bordo [m].
    Le stazioni fuori da tutti i campi hanno distanza negativa (= distanza dal campo più vicino).
    Il calcolo è fatto in un CRS metrico (UTM stimato se i dati sono in coordinate geografiche).
    """
    if fl.crs is None:
        raise ValueError("Lo shapefile dei campi non ha un CRS")
    if st.crs is None:
        print("  ATTENZIONE: stazioni senza CRS, assumo lo stesso CRS dei campi")
        st = st.set_crs(fl.crs)
    work = fl.estimate_utm_crs() if fl.crs.is_geographic else fl.crs
    st_w, fl_w = st.to_crs(work), fl.to_crs(work)

    rows = []
    for _, s in st_w.iterrows():
        pt = s.geometry
        cont = fl_w[fl_w.contains(pt)]
        if len(cont):
            f = cont.iloc[0]
            d = f.geometry.boundary.distance(pt)
            ok = d >= min_dist
            note = 'ok' if ok else f'troppo vicina al bordo (< {min_dist} m)'
            if len(cont) > 1:
                note += f' - contenuta in più campi {list(cont.field_id)}, uso {f.field_id}'
            rows.append(dict(station=s.station, field_id=f.field_id, dist_edge_m=round(d, 1),
                             inside=ok, note=note))
        else:
            d = fl_w.distance(pt).min() if len(fl_w) else np.nan
            rows.append(dict(station=s.station, field_id=np.nan, dist_edge_m=round(-d, 1),
                             inside=False, note='fuori dai campi'))
    return pd.DataFrame(rows), st_w, fl_w


def plot_station_map(st_w, fl_w, rel, title, out_path):
    """Mappa di controllo: poligoni dei campi, stazioni interne (verdi) ed escluse (rosse)."""
    fig, ax = plt.subplots(figsize=[10, 10])
    fl_w.boundary.plot(ax=ax, color='k', lw=1)
    for _, f in fl_w.iterrows():
        c = f.geometry.representative_point()
        ax.annotate(f'campo {f.field_id}', (c.x, c.y), xytext=(0, -18), textcoords='offset points',
                    fontsize=FS - 8, color='gray', ha='center')
    ok = st_w.merge(rel[['station', 'inside']], on='station')
    for flag_in, col, lab in [(True, 'tab:green', 'stazione nel campo'), (False, 'tab:red', 'stazione esclusa')]:
        sub = ok[ok['inside'] == flag_in]
        if len(sub):
            sub.plot(ax=ax, color=col, markersize=60, edgecolor='k', label=lab, zorder=5)
            for _, s in sub.iterrows():
                ax.annotate(s.station, (s.geometry.x, s.geometry.y), xytext=(4, 4),
                            textcoords='offset points', fontsize=FS - 8, fontweight=FW)
    ax.set_title(title, fontsize=FS, fontweight=FW)
    ax.legend(prop={'weight': FW, 'size': FS - 6})
    ax.set_aspect('equal')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def load_pairs(cfg, anno, ron, bpp):
    """Coppie S1 - in situ del confronto multi-anno: field_id, date_vwc, VWC_S1, date_biom, biom_value."""
    orbita, track = re.match(r"([a-zA-Z])(\d+)", ron).groups()
    root, source = cfg['campaign'](anno)
    path = f"{root}/fieldscale_{anno}_{SENS}_{orbita}{track}_{bpp}/data_for_regression_{TYPE}.xlsx"
    if not os.path.exists(path):
        print(f"  mancante: {path}")
        return None, source
    d = pd.read_excel(path)
    d = d.loc[:, ~d.columns.astype(str).str.contains('^Unnamed')]
    id_col = 'Field_ID' if 'Field_ID' in d.columns else 'Original_Ref'     # SENSAGRI usa Original_Ref
    if d.empty or id_col not in d.columns:
        return None, source
    d = d.assign(field_id=d[id_col].map(norm_id),
                 VWC_S1=pd.to_numeric(d['VWC'], errors='coerce'),
                 biom_value=pd.to_numeric(d['biom_value'], errors='coerce'),
                 date_vwc=pd.to_datetime(d['date_vwc']).dt.normalize(),
                 date_biom=pd.to_datetime(d['date_biom']))
    return d[['field_id', 'date_vwc', 'VWC_S1', 'date_biom', 'biom_value']].dropna(), source


def load_insitu_vwc(anno):
    """
    Stime di VWC da SSM in situ dalla tabella VWC_insitu_stazioni (formato largo, una colonna per data),
    filtrate su DOWNSAMP e N_PIX. Ritorna il formato lungo: station, RON, b_pp, date, VWC_insitu.
    """
    rdir = f"{INSITU_ROOT}/riepilogo_{FLAG}_smooth_{SMOOTH_WIND}/{SITO}"
    tag = f"{SITO}_{anno}_{FLAG}_smooth_{SMOOTH_WIND}".replace("+", "_")
    files = sorted(glob.glob(os.path.join(glob.escape(rdir), f"*VWC_insitu_stazioni*{tag}*.xlsx")),
                   key=os.path.getmtime)
    if not files:
        print(f"  stime da in situ: nessun file VWC_insitu_stazioni per {tag} in {rdir}")
        return None
    if len(files) > 1:
        print(f"  più file trovati, uso il più recente: {os.path.basename(files[-1])}")
    t = pd.read_excel(files[-1])
    t = t.loc[:, ~t.columns.astype(str).str.contains('^Unnamed')]
    t = t[(t['downsamp_wind'].astype(str) == DOWNSAMP) & (t['n_pix'] == N_PIX)]
    if t.empty:
        print(f"  stime da in situ: nessuna riga con downsamp_wind={DOWNSAMP} e n_pix={N_PIX}")
        return None
    date_cols = [c for c in t.columns if str(c).endswith('_VWC')]
    long = t.melt(id_vars=['station', 'RON', 'b_pp'], value_vars=date_cols,
                  var_name='date', value_name='VWC_insitu')
    long['date'] = pd.to_datetime(long['date'].str.replace('_VWC', '', regex=False))
    long['VWC_insitu'] = pd.to_numeric(long['VWC_insitu'], errors='coerce')
    long['station'] = long['station'].astype(str).str.strip()
    long['b_pp'] = pd.to_numeric(long['b_pp'], errors='coerce')
    return long.dropna(subset=['VWC_insitu'])


def build_triplets(pairs, inside, ins, ron, bpp, tol):
    """
    Per ogni stazione interna a un campo: righe di data_for_regression del campo + stima in situ della
    stazione alla stessa data S1 (stessa orbita e bpp, entro tol). Ritorna (terne, copertura).
    """
    out, cov = [], []
    ins_rb = ins[(ins['RON'] == ron) & np.isclose(ins['b_pp'], bpp)]
    for _, r in inside.iterrows():
        p = pairs[pairs['field_id'] == r.field_id].sort_values('date_vwc')
        s = (ins_rb[ins_rb['station'] == r.station][['date', 'VWC_insitu']]
             .sort_values('date').rename(columns={'date': 'date_insitu'}))
        n_m = 0
        if len(p) and len(s):
            left = p.assign(key=p['date_vwc'].astype('datetime64[ns]'))
            right = s.assign(key=s['date_insitu'].astype('datetime64[ns]'))
            m = pd.merge_asof(left, right, on='key', direction='nearest', tolerance=tol).drop(columns='key')
            m = m.dropna(subset=['VWC_insitu'])
            m.insert(0, 'station', r.station)
            m['dist_edge_m'] = r.dist_edge_m
            n_m = len(m)
            if n_m:
                out.append(m)
        cov.append(dict(station=r.station, field_id=r.field_id, RON=ron, bpp=bpp,
                        n_coppie_campo=len(p), n_stime_insitu=len(s), n_terne=n_m))
    trip = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return trip, pd.DataFrame(cov)


def metrics(x, y, label):
    """Metriche su tutti i punti (outlier inclusi), stesse unità su x e y."""
    n = len(x)
    if n < 3:
        return dict(group=label, n=n)
    r, p = pearsonr(x, y)
    lr = linregress(x, y)
    diff = y - x
    return dict(group=label, n=n, r=r, r2=r**2, p=p, slope=lr.slope, intercept=lr.intercept,
                rmse=np.sqrt(np.mean(diff**2)), bias=np.mean(diff), ubrmse=np.std(diff),
                mean_x=np.mean(x), mean_y=np.mean(y))


def color_map(col, values):
    if col == 'RON':
        return {v: COLORS.get(v, 'gray') for v in values}
    pal = sns.color_palette('tab10' if len(values) <= 10 else 'tab20', n_colors=max(len(values), 1))
    return dict(zip(values, pal))


def marker_map(col, values):
    if col == 'RON':
        return {v: MARKERS.get(v, 'o') for v in values}
    return {v: MARKER_LIST[k % len(MARKER_LIST)] for k, v in enumerate(values)}


def add_units(stats_text):
    """Aggiunge l'unità alle righe di ubRMSE e delle medie nel testo di calc_stats_std."""
    lines = str(stats_text).split('\n')
    n_hit = 0
    for k, line in enumerate(lines):
        if UNIT in line:
            continue
        if re.search(r'ub\s*-?\s*rmse|unbiased|mean|media|avg|\\bar|\\overline|¯|µ', line.lower()):
            lines[k] = line.rstrip() + f' {UNIT}'
            n_hit += 1
    if n_hit == 0:
        print("  ATTENZIONE: righe ubRMSE/medie non trovate nel testo di calc_stats_std, unità non aggiunte")
    return '\n'.join(lines)


def plot_pooled(d, hue_col, marker_col, xlabel, ylabel, title, out_path):
    """Scatter x vs y (stesse unità): colore per hue_col, simbolo per marker_col, testo e legenda fuori dagli assi."""
    if len(d) <= 2:
        print(f"  punti insufficienti ({len(d)}) per: {title}")
        return False

    hue_vals = sorted(d[hue_col].unique(), key=str)
    mk_vals = sorted(d[marker_col].unique(), key=str)
    cmap = color_map(hue_col, hue_vals)
    mmap = marker_map(marker_col, mk_vals)

    fig, ax = plt.subplots(1, 1, figsize=[9, 9])
    for hv in hue_vals:
        for mv in mk_vals:
            sub = d[(d[hue_col] == hv) & (d[marker_col] == mv)]
            if not sub.empty:
                ax.scatter(sub['x'], sub['y'], s=80, color=cmap[hv], marker=mmap[mv],
                           alpha=0.8, edgecolor='k', linewidth=0.8)

    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(d['x'].values, d['y'].values)
    stats_text = add_units(stats_text)
    ax.plot(x_line, y_line, 'k--', lw=3, alpha=0.7)
    if len(x_out) > 0:
        ax.scatter(x_out, y_out, color='red', marker='x', s=120, linewidths=3, zorder=10)

    gmax = max(d['x'].max(), d['y'].max())
    ax.set_xlim([-0.2, gmax + 0.5])
    ax.set_ylim([-0.1, gmax + 0.5])
    ax.set_xlabel(xlabel, fontsize=FS, fontweight=FW)
    ax.set_ylabel(ylabel, fontsize=FS, fontweight=FW)
    ax.tick_params(axis='both', labelsize=FS)
    plt.setp(ax.get_xticklabels(), fontweight=FW)
    plt.setp(ax.get_yticklabels(), fontweight=FW)

    handles = []
    if hue_col == marker_col:
        handles += [Line2D([], [], linestyle='', marker=mmap[v], color=cmap[v], markeredgecolor='k',
                           markersize=11, label=str(v)) for v in hue_vals]
    else:
        handles += [Line2D([], [], linestyle='', marker='o', color=cmap[v], markeredgecolor='k',
                           markersize=11, label=str(v)) for v in hue_vals]
        handles += [Line2D([], [], linestyle='', marker=mmap[v], color='lightgray', markeredgecolor='k',
                           markersize=11, label=str(v)) for v in mk_vals]
    handles.append(Line2D([], [], color='k', linestyle='--', lw=3, label='Regression (all)'))
    if len(x_out) > 0:
        handles.append(Line2D([], [], color='red', marker='x', linestyle='', markersize=11,
                              markeredgewidth=3, label='Outliers (>2s)'))

    # Testo sopra la legenda, blocco centrato fuori dagli assi (misura le altezze e riposiziona)
    text_kw = dict(transform=ax.transAxes, fontsize=FS - 2, fontweight=FW,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    leg_kw = dict(handles=handles, prop={'weight': FW, 'size': FS - 4}, framealpha=0.9)
    gap = 0.03
    inv = ax.transAxes.inverted()

    def extent(artist):
        bb = artist.get_bbox_patch() if hasattr(artist, 'get_bbox_patch') and artist.get_bbox_patch() else artist
        return bb.get_window_extent(fig.canvas.get_renderer()).transformed(inv)

    if LEGEND_POS == 'bottom':
        txt = ax.text(0.5, -0.13, stats_text, ha='center', va='top', **text_kw)
        leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=min(len(handles), 4), **leg_kw)
        fig.canvas.draw()
        leg.set_bbox_to_anchor((0.5, extent(txt).y0 - gap), transform=ax.transAxes)
    else:
        txt = ax.text(1.02, 0.5, stats_text, ha='left', va='top', **text_kw)
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0, **leg_kw)
        fig.canvas.draw()
        h_txt, h_leg = extent(txt).height, extent(leg).height
        top = 0.5 + (h_txt + gap + h_leg) / 2
        txt.set_y(top)
        leg.set_bbox_to_anchor((1.02, top - h_txt - gap), transform=ax.transAxes)

    fig.suptitle(title, fontsize=FS, fontweight=FW, y=0.96)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato: {os.path.basename(out_path)} ({len(d)} punti)")
    return True


def comparison_data(trip, c):
    """Colonne x, y del confronto c, senza NaN (e senza VWC negativi se DROP_NEGATIVE)."""
    d = trip.assign(x=trip[c['x']], y=trip[c['y']]).dropna(subset=['x', 'y'])
    if DROP_NEGATIVE:
        d = d[(d['x'] >= 0) & (d['y'] >= 0)]
    return d

############################################
# ---------------- MAIN --------------------
############################################
if SITO not in SITES:
    raise ValueError(f"SITO '{SITO}' non configurato. Valori ammessi: {list(SITES)}")
cfg = SITES[SITO]
tol = pd.Timedelta(T_MATCH)

os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

rel_all, cov_all, trip_all = [], [], []

# 1. Stazioni nei campi e terne, anno per anno
for anno in cfg['anni']:
    print(f"\n=== {SITO} {anno} ===")
    st = load_stations(cfg, anno)
    fl = load_fields(cfg, anno)
    if st is None or fl is None or fl.empty:
        print("  stazioni o campi non disponibili, anno saltato")
        continue

    rel, st_w, fl_w = stations_in_fields(st, fl, MIN_DIST_EDGE_M)
    rel.insert(0, 'ANNO', anno)
    rel_all.append(rel)
    plot_station_map(st_w, fl_w, rel, f'{SITO} {anno} - stazioni nei campi',
                     f'{OUT_DIR}/mappa_stazioni_campi_{SITO}_{anno}.png')
    inside = rel[rel['inside']]
    print(f"  stazioni nei campi: {len(inside)}/{len(rel)} -> "
          + ", ".join(f"{r.station} ({r.field_id})" for _, r in inside.iterrows()))
    if inside.empty:
        continue

    ins = load_insitu_vwc(anno)
    if ins is None:
        continue

    for ron in cfg['rons']:
        if is_excluded(anno, ron, cfg['exclude']):
            print(f"  escluso: {anno} {ron}")
            continue
        for bpp in cfg['bpp']:
            pairs, source = load_pairs(cfg, anno, ron, bpp)
            if pairs is None:
                continue
            trip, cov = build_triplets(pairs, inside, ins, ron, bpp, tol)
            cov.insert(0, 'ANNO', anno)
            cov_all.append(cov)
            if trip.empty:
                continue
            trip = trip.assign(ANNO=anno, RON=ron, bpp=bpp, SOURCE=source)
            trip_all.append(trip)

if rel_all:
    with pd.ExcelWriter(f'{OUT_DIR}/stazioni_nei_campi_{SITO}.xlsx') as xw:
        pd.concat(rel_all, ignore_index=True).to_excel(xw, sheet_name='stazioni', index=False)
        if cov_all:
            pd.concat(cov_all, ignore_index=True).to_excel(xw, sheet_name='copertura', index=False)

if not trip_all:
    raise SystemExit("Nessuna terna stazione/misura/S1 trovata: controlla stazioni nei campi, tabelle e parametri.")
TRIP = pd.concat(trip_all, ignore_index=True)

# 2. Grafici e metriche, per bpp
for bpp, T in TRIP.groupby('bpp'):
    print(f"\n=== {SITO} - bpp {bpp} ===")
    summary = []
    for cname, c in COMPARISONS.items():
        d_all = comparison_data(T, c)
        if d_all.empty:
            continue

        # per anno: colore = stazione, simbolo = orbita
        for anno, d in d_all.groupby('ANNO'):
            summary.append({'confronto': cname, **metrics(d['x'].values, d['y'].values, f'{anno} - all RON')})
            for ron, d_r in d.groupby('RON'):
                summary.append({'confronto': cname, **metrics(d_r['x'].values, d_r['y'].values, f'{anno} - {ron}')})
            if c['plot']:
                src = d['SOURCE'].iloc[0]
                plot_pooled(d, 'station', 'RON', c['xlabel'], c['ylabel'],
                            f'{SITO} - {cname} - bpp: {bpp} - {anno} ({src})',
                            f'{OUT_DIR}/{cname}_{SITO}_{anno}_bpp_{bpp}_{TYPE}.png')

        # tutti gli anni: colore = anno, simbolo = orbita
        summary.append({'confronto': cname, **metrics(d_all['x'].values, d_all['y'].values, 'ALL')})
        for st_id, d_s in d_all.groupby('station'):
            summary.append({'confronto': cname, **metrics(d_s['x'].values, d_s['y'].values, f'station {st_id}')})
        if c['plot']:
            anni_in = sorted(d_all['ANNO'].unique())
            plot_pooled(d_all, 'ANNO', 'RON', c['xlabel'], c['ylabel'],
                        f'{SITO} - {cname} - bpp: {bpp} - all years ({"+".join(map(str, anni_in))})',
                        f'{OUT_DIR}/{cname}_{SITO}_allyears_bpp_{bpp}_{TYPE}.png')

    with pd.ExcelWriter(f'{OUT_DIR}/confronto_VWC_insitu_{SITO}_bpp_{bpp}_{TYPE}.xlsx') as xw:
        pd.DataFrame(summary).round(4).to_excel(xw, sheet_name='metrics', index=False)
        T.to_excel(xw, sheet_name='terne', index=False)
        pd.DataFrame(dict(parametro=['FLAG', 'SMOOTH_WIND', 'DOWNSAMP', 'N_PIX', 'MIN_DIST_EDGE_M',
                                     'T_MATCH', 'DROP_NEGATIVE'],
                          valore=[FLAG, SMOOTH_WIND, DOWNSAMP, N_PIX, MIN_DIST_EDGE_M, T_MATCH, DROP_NEGATIVE])
                     ).to_excel(xw, sheet_name='parametri', index=False)
