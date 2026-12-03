"""
Regressioni cumulate multi-anno contro il VWC in situ.

Legge i file di coppie SAR - in situ già prodotti dagli script per anno
(uno per combinazione ANNO / RON / bpp) e genera, per il sito (SITO) e la variabile (VAR) scelti:
  1. un grafico per anno con tutte le orbite (con le esclusioni applicate);
  2. un grafico unificato con tutti gli anni e tutte le orbite, indipendentemente
     dalla campagna di provenienza dei dati in situ;
  3. una tabella riassuntiva delle metriche per ogni sottoinsieme graficato;
  4. (se COMBINE_SITES) un grafico unico con tutti i siti in SITES_ALL, con relativa tabella.

VAR = 'VWC'  -> VWC stimato vs VWC in situ   (data_for_regression.xlsx, uno per bpp)
VAR = 'VHVV' -> VH/VV vs VWC in situ          (data_for_regression_VHVV.xlsx, non dipende da bpp)

Anni, orbite, bpp, percorsi ed esclusioni di ogni sito sono definiti in SITES.
"""
import os
import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, linregress
from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *

############################################
# -------------- FUNCTIONS -----------------
############################################

def is_excluded(anno, ron, exclude):
    for ex_anno, ex_ron in exclude:
        if (ex_anno is None or ex_anno == anno) and (ex_ron is None or ex_ron == ron):
            return True
    return False


def load_regression(cfg, vcfg, anno, ron, bpp, sito):
    """Legge il file di coppie per una combinazione; x = VWC in situ, y = variabile SAR."""
    orbita, track = re.match(r"([a-zA-Z])(\d+)", ron).groups()
    root, source = cfg['campaign'](anno)
    # VWC: cartella con la versione (fieldscale_..._{bpp}_V18), scritta dagli script per anno;
    # VH/VV: non dipende dalla versione, cartella senza versione
    suffix = version if vcfg['per_bpp'] else ''
    path = f"{root}/fieldscale_{anno}_{SENS}_{orbita}{track}_{bpp}{suffix}/{vcfg['file']}"
    if not os.path.exists(path):
        print(f"  mancante: {path}")
        return None

    d = pd.read_excel(path)
    d = d.loc[:, ~d.columns.astype(str).str.contains('^Unnamed')]
    if d.empty or not {vcfg['ycol'], 'biom_value'} <= set(d.columns):
        return None
    d['x'] = pd.to_numeric(d['biom_value'], errors='coerce')
    d['y'] = pd.to_numeric(d[vcfg['ycol']], errors='coerce')
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=['x', 'y'])
    d['SITO'] = sito
    d['ANNO'] = anno
    d['RON'] = ron
    d['bpp'] = bpp
    d['SOURCE'] = source

    # Colture escluse (EXCLUDE_CROPS), dove lo shapefile dei campi indica la coltura
    crops = cfg['crops'](anno) if cfg.get('crops') else None
    if crops:
        id_col = 'Original_Ref' if 'Original_Ref' in d.columns else 'Field_ID'
        d['CROP'] = d[id_col].astype(str).str.strip().str.lower().map(crops)
        excl = d['CROP'].isin(EXCLUDE_CROPS)
        if excl.any():
            print(f"  {sito} {anno} {ron} bpp {bpp}: esclusi {int(excl.sum())} punti di "
                  f"{sorted(d.loc[excl, 'CROP'].unique())}")
        d = d[~excl]
    return d


_crop_cache = {}
def sensagri_crops(anno):
    """Ref del campo (minuscolo) -> coltura, dallo shapefile SENSAGRI dell'anno."""
    if anno not in _crop_cache:
        import geopandas as gpd
        shp = gpd.read_file(f'/home/rossi/VWC/SENSAGRI/boundaries_{anno}/boundaries_{anno}.shp')
        shp = shp[shp['Ref'].notna()]
        _crop_cache[anno] = dict(zip(shp['Ref'].astype(str).str.strip().str.lower(), shp['CROP']))
    return _crop_cache[anno]


def load_site(sito, cfg, vcfg, bpp):
    """Tutte le combinazioni ANNO / RON non escluse di un sito, per un valore di bpp."""
    parts = []
    for anno in cfg['anni']:
        for ron in cfg['rons']:
            if is_excluded(anno, ron, cfg['exclude']):
                print(f"  escluso: {sito} {anno} {ron}")
                continue
            d = load_regression(cfg, vcfg, anno, ron, bpp, sito)
            if d is not None:
                parts.append(d)
    return parts


def metrics(d, label, one_to_one):
    """Metriche su tutti i punti (outlier inclusi). RMSE/bias solo se x e y hanno le stesse unità."""
    x, y = d['x'].values, d['y'].values
    n = len(x)
    if n < 3:
        return dict(group=label, n=n)
    r, p = pearsonr(x, y)
    lr = linregress(x, y)
    out = dict(group=label, n=n, r=r, r2=r**2, p=p, slope=lr.slope, intercept=lr.intercept,
               rmse_fit=np.sqrt(np.mean((y - (lr.slope * x + lr.intercept))**2)))
    if one_to_one:
        diff = y - x
        out.update(rmse=np.sqrt(np.mean(diff**2)), bias=np.mean(diff), ubrmse=np.sqrt(np.sqrt(np.mean(diff**2))**2 - np.mean(diff)**2))
    return out


def color_map(col, values):
    if col == 'RON':
        return {v: COLORS.get(v, 'gray') for v in values}
    if col == 'SITO':
        return {v: SITE_COLORS.get(v, 'gray') for v in values}
    pal = sns.color_palette('tab10', n_colors=max(len(values), 1))
    return dict(zip(values, pal))


def marker_map(col, values):
    if col == 'RON':
        return {v: MARKERS.get(v, 'o') for v in values}
    return {v: MARKER_LIST[k % len(MARKER_LIST)] for k, v in enumerate(values)}


def format_stats_text(stats_text, x_in, y_in, x_line, y_line, vcfg):
    """
    Testo del riquadro statistiche.
    - VWC (one_to_one): parte dal testo di calc_stats_std e aggiunge l'unità di misura
      alle righe dell'ubRMSE e delle medie di x e y.
    - VH/VV: solo pendenza della retta disegnata e correlazione sui punti usati per il fit.
    """
    if vcfg['one_to_one']:
        lines = str(stats_text).split('\n')
        n_hit = 0
        for k, line in enumerate(lines):
            low = line.lower()
            if UNIT in line:
                continue
            if re.search(r'ub\s*-?\s*rmse|unbiased|<x>|<y>|avg|\\bar|\\overline|¯|µ', low):
                lines[k] = line.rstrip() + f' {UNIT}'
                n_hit += 1
        if n_hit == 0:
            print("  ATTENZIONE: nel testo di calc_stats_std non ho trovato le righe di ubRMSE/medie, "
                  "unità non aggiunte. Testo ricevuto:\n" + str(stats_text))
        return '\n'.join(lines)

    # Pendenza: quella della retta effettivamente disegnata; R: Pearson sui punti del fit
    slope = (y_line[-1] - y_line[0]) / (x_line[-1] - x_line[0])
    r = pearsonr(np.asarray(x_in, dtype=float), np.asarray(y_in, dtype=float))[0]
    return f"slope = {slope:.2f} {vcfg['slope_unit']}\nR = {r:.2f}"


def add_bias_rmse(stats_text, x, y):
    """Aggiunge al testo bias (y - x) e RMSE, calcolati sugli stessi punti di calc_stats_std (outlier esclusi), così il riquadro è coerente."""
    diff = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
    bias = np.mean(diff)
    rmse = np.sqrt(np.mean(diff**2))
    return f"{str(stats_text).rstrip()}\nBias = {bias:.2f} {UNIT}"


def plot_pooled(d, vcfg, hue_col, marker_col, title, out_path):
    """Scatter VWC in situ (x) vs variabile SAR (y): colore per hue_col, simbolo per marker_col."""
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
            if sub.empty:
                continue
            ax.scatter(sub['x'], sub['y'], s=80, color=cmap[hv], marker=mmap[mv],
                       alpha=0.8, edgecolor='k', linewidth=0.8)

    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(d['x'].values, d['y'].values)
    stats_text = format_stats_text(stats_text, x, y, x_line, y_line, vcfg)
    if vcfg['one_to_one']:
        # Bias e RMSE hanno senso solo con le stesse unità su x e y (non per VH/VV)
        stats_text = add_bias_rmse(stats_text, x, y)
    ax.plot(x_line, y_line, 'k--', lw=3, alpha=0.7)
    if len(x_out) > 0:
        ax.scatter(x_out, y_out, color='red', marker='x', s=120, linewidths=3, zorder=10)

    # Limiti: contengono tutti i punti e la retta (testo e legenda sono fuori dagli assi)
    if vcfg['one_to_one']:
        # Stesse unità sui due assi: limiti uguali, oltre il massimo dei due assi
        gmax = max(d['x'].max(), d['y'].max(), np.max(x_line), np.max(y_line))
        gmax = min(gmax, VWC_MAX)
        x_lo, x_hi = -0.2, gmax + 0.5
        y_lo, y_hi = -0.1, gmax + 0.5
    else:
        # Unità diverse: limiti automatici con un piccolo margine
        xr = d['x'].max() - d['x'].min()
        yr = d['y'].max() - d['y'].min()
        x_lo = max(-0.2, d['x'].min() - 0.05 * xr)
        x_hi = max(d['x'].max(), np.max(x_line)) + 0.1 * xr
        y_lo = min(d['y'].min(), np.min(y_line)) - 0.1 * yr
        y_hi = max(d['y'].max(), np.max(y_line)) + 0.1 * yr
        x_hi = min(x_hi, VWC_MAX + 0.1 * xr)   # l'asse x è sempre VWC in situ
    n_off = int(((d['x'] > VWC_MAX) | (vcfg['one_to_one'] & (d['y'] > VWC_MAX))).sum())
    if n_off:
        print(f"  {n_off} punti oltre {VWC_MAX} {UNIT}: fuori scala nel grafico, inclusi nelle metriche")
    ax.set_xlim([x_lo, x_hi])
    ax.set_ylim([y_lo, y_hi])

    ax.set_xlabel(f'in situ VWC (nearest) [{UNIT}]', fontsize=FS, fontweight=FW)
    ax.set_ylabel(vcfg['ylabel'], fontsize=FS, fontweight=FW)
    ax.tick_params(axis='both', labelsize=FS_TICK)
    plt.setp(ax.get_xticklabels(), fontweight=FW)
    plt.setp(ax.get_yticklabels(), fontweight=FW)

        # Voci di legenda: colori (hue) + simboli (marker) se diversi, poi regressione e outlier
    def leg_label(col, v):
        return SITE_LABELS.get(v, str(v)) if col == 'SITO' else str(v)

    handles = []
    if hue_col == marker_col:
        handles += [Line2D([], [], linestyle='', marker=mmap[v], color=cmap[v], markeredgecolor='k',
                           markersize=11, label=leg_label(hue_col, v)) for v in hue_vals]
    else:
        handles += [Line2D([], [], linestyle='', marker='o', color=cmap[v], markeredgecolor='k',
                           markersize=11, label=leg_label(hue_col, v)) for v in hue_vals]
        handles += [Line2D([], [], linestyle='', marker=mmap[v], color='lightgray', markeredgecolor='k',
                           markersize=11, label=leg_label(marker_col, v)) for v in mk_vals]

    # Testo sopra la legenda, blocco centrato FUORI dagli assi (come negli altri script):
    # si creano in posizione provvisoria, se ne misura l'altezza e si riposizionano
    text_kw = dict(transform=ax.transAxes, fontsize=FS - 2, fontweight=FW,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    leg_kw = dict(handles=handles, prop={'weight': FW, 'size': FS - 4}, framealpha=0.9)
    gap = 0.03                                   # spazio tra testo e legenda (coordinate assi)
    inv = ax.transAxes.inverted()

    def extent(artist):
        bb = artist.get_bbox_patch() if hasattr(artist, 'get_bbox_patch') and artist.get_bbox_patch() else artist
        return bb.get_window_extent(fig.canvas.get_renderer()).transformed(inv)

    if LEGEND_POS == 'bottom':
        # Sotto gli assi: testo centrato, legenda subito sotto
        txt = ax.text(0.5, -0.13, stats_text, ha='center', va='top', **text_kw)
        leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=min(len(handles), 4), **leg_kw)
        fig.canvas.draw()
        leg.set_bbox_to_anchor((0.5, extent(txt).y0 - gap), transform=ax.transAxes)
    else:
        # A destra degli assi: testo sopra la legenda, blocco centrato in verticale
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

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = 'Cologne'            # 'Cologne' oppure 'ApulianTav'
VAR = 'VWC'                 # 'VWC' oppure 'VHVV'
VHVV_DB = True              # solo per VAR='VHVV': True -> VH/VV in dB, False -> rapporto lineare

SENS = 'S1'
V = 18
version = f'_V{V}'
t_days = '5 days'           # solo per titoli/nomi file: deve coincidere con gli script per anno

# Configurazione per sito.
#   campaign(anno) -> (cartella radice, nome della campagna in situ)
#   exclude: coppie (ANNO, RON) da scartare; None = qualsiasi valore
#     (2018, 'A88')  -> esclude solo A88 nel 2018
#     (2020, None)   -> esclude tutto il 2020
#     (None, 'D139') -> esclude D139 in tutti gli anni
SITES = {
    'Cologne': dict(
        anni=[2015, 2016, 2019, 2023],
        rons=['D37', 'A88', 'D139'],
        bpp=[0.1, 0.12, 0.14],
        campaign=lambda anno: ("/home/rossi/VWC/SARSense", "SARSense") if anno == 2019
                              else ("/home/rossi/VWC/ICOS_field", "ICOS field"),
        exclude=[

        ],
    ),
    'ApulianTav': dict(
        anni=[2017, 2018, 2022],
        rons=['A146', 'D124'],
        bpp=[0.1, 0.12],
        campaign=lambda anno: ("/home/rossi/VWC/SARAGRI", "SARAGRI") if anno == 2022
                              else ("/home/rossi/VWC/SENSAGRI", "SENSAGRI"),
        # coltura di ogni campo (per EXCLUDE_CROPS): solo SENSAGRI, i campi SARAGRI sono tutti frumento
        crops=lambda anno: sensagri_crops(anno) if anno in (2017, 2018) else None,
        exclude=[

        ],
    ),
}

# Colture escluse da tutti i grafici e dalle metriche (dove la coltura del campo è nota)
EXCLUDE_CROPS = ['Chickpea', 'Olive', 'Vetch']

# Configurazione per variabile
VARS = {
    'VWC': dict(file='data_for_regression.xlsx', ycol='VWC',
                ylabel='retrieved VWC [kg/m²]', one_to_one=True, per_bpp=True),
    'VHVV': dict(file='data_for_regression_VHVV.xlsx', ycol='VHVV_dB' if VHVV_DB else 'VHVV',
                 ylabel='VH/VV [dB]' if VHVV_DB else 'VH/VV [ratio]', one_to_one=False, per_bpp=False,
                 slope_unit='dB/(kg/m²)' if VHVV_DB else 'm²/kg'),
}

# Colorazione del grafico unificato: 'ANNO' oppure 'SOURCE' (campagna in situ)
HUE_ALL = 'ANNO'

# Grafico con tutti i siti insieme (punto 4)
COMBINE_SITES = True
SITES_ALL = list(SITES)     # siti da unire
HUE_SITES = 'SITO'          # colorazione: 'SITO', 'ANNO' oppure 'SOURCE' (simbolo sempre per RON)
SITE_COLORS = {'Cologne': 'tab:blue', 'ApulianTav': 'tab:red'}
# Etichette dei siti in legenda (il nome interno resta invariato per percorsi, file e tabelle)
SITE_LABELS = {'Cologne': 'Rur', 'ApulianTav': 'Apulian\nTavoliere'}
# bpp da usare per ciascun sito (calibrato sulle colture locali), solo per VAR='VWC'.
# Ogni dizionario della lista produce un grafico; i valori devono essere tra i bpp del sito in SITES.
BPP_SITES = [
    {'Cologne': 0.12, 'ApulianTav': 0.1},
]
OUT_FIG_SITES = f"/home/rossi/VWC/combined_figures_allsites{version}"

# Unità di misura del VWC (assi e riquadro statistiche)
UNIT = 'kg/m²'
# Valore massimo di VWC mostrato sugli assi.
# I punti oltre questo valore restano nelle metriche ma finiscono fuori scala.
VWC_MAX = 4

# Posizione di testo statistiche + legenda, FUORI dagli assi:
#   'right'  -> a destra, testo sopra la legenda, centrati in verticale
#   'bottom' -> sotto, testo sopra la legenda, centrati in orizzontale
LEGEND_POS = 'right'

OUT_FIG = f"/home/rossi/VWC/combined_figures_{SITO}{version}"

FS = 20
FS_TICK = 24                # font delle etichette dei tick
FW = 'bold'
COLORS = {'D37': 'tab:blue', 'A88': 'tab:red', 'D139': 'tab:green',
          'A146': 'tab:purple', 'D124': 'tab:orange'}
MARKERS = {'D37': 'o', 'A88': 's', 'D139': '^', 'A146': 'D', 'D124': 'v'}
MARKER_LIST = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']

############################################
# ---------------- MAIN --------------------
############################################
if SITO not in SITES:
    raise ValueError(f"SITO '{SITO}' non configurato. Valori ammessi: {list(SITES)}")
if VAR not in VARS:
    raise ValueError(f"VAR '{VAR}' non configurata. Valori ammessi: {list(VARS)}")
if LEGEND_POS not in ('right', 'bottom'):
    raise ValueError(f"LEGEND_POS '{LEGEND_POS}' non valido. Valori ammessi: 'right', 'bottom'")
cfg = SITES[SITO]
vcfg = VARS[VAR]

os.makedirs(OUT_FIG, exist_ok=True)
sns.set_theme(style="whitegrid")

# VH/VV non dipende da bpp: basta leggere i file di un solo valore di bpp
bpp_loop = cfg['bpp'] if vcfg['per_bpp'] else cfg['bpp'][:1]

for bpp in bpp_loop:
    tag_bpp = f'bpp_{bpp}' if vcfg['per_bpp'] else 'nobpp'
    tit_bpp = f'bpp: {bpp} - ' if vcfg['per_bpp'] else ''
    print(f"\n=== {SITO} - {VAR} - {tag_bpp} ===")

    parts = load_site(SITO, cfg, vcfg, bpp)

    if not parts:
        print("  nessun dato disponibile.")
        continue
    ALL = pd.concat(parts, ignore_index=True)
    summary = []

    # 1. Un grafico per anno, tutte le orbite non escluse
    for anno, d_anno in ALL.groupby('ANNO'):
        rons_in = sorted(d_anno['RON'].unique())
        camp = cfg['campaign'](anno)[1]

        src = d_anno['SOURCE'].iloc[0]
        ok = plot_pooled(d_anno, vcfg, 'RON', 'RON',
                         f'{SITO} - {VAR} - {tit_bpp}- {camp} - {", ".join(rons_in)} - {t_days} - {anno} ({src})',
                         f'{OUT_FIG}/regress_{VAR}_{SITO}_{anno}_{"_".join(rons_in)}_{tag_bpp}_{t_days}.png')
        if ok:
            summary.append(metrics(d_anno, f'{camp} - {anno} - all RON', vcfg['one_to_one']))
        for ron, d_ron in d_anno.groupby('RON'):
            summary.append(metrics(d_ron, f'{anno} - {ron}', vcfg['one_to_one']))

    # 2. Grafico unificato: tutti gli anni, tutte le orbite, tutte le campagne
    anni_in = sorted(ALL['ANNO'].unique())
    camp_all = ", ".join(dict.fromkeys(cfg['campaign'](a)[1] for a in anni_in))
    plot_pooled(ALL, vcfg, HUE_ALL, 'RON',
                f'{SITO} - {VAR} - {tit_bpp} {camp_all} - ({", ".join(map(str, anni_in))}) - {t_days}',
                f'{OUT_FIG}/regress_{VAR}_{SITO}_allyears_{"_".join(map(str, anni_in))}_{tag_bpp}_{t_days}.png')
    summary.append(metrics(ALL, 'ALL', vcfg['one_to_one']))
    for ron, d_ron in ALL.groupby('RON'):
        summary.append(metrics(d_ron, f'all years - {ron}', vcfg['one_to_one']))
    for src, d_src in ALL.groupby('SOURCE'):
        summary.append(metrics(d_src, f'source {src}', vcfg['one_to_one']))

    # 3. Dati e metriche
    with pd.ExcelWriter(f'{OUT_FIG}/regress_{VAR}_{SITO}_allyears_{tag_bpp}_{t_days}.xlsx') as xw:
        pd.DataFrame(summary).to_excel(xw, sheet_name='metrics', index=False)
        ALL.to_excel(xw, sheet_name='data', index=False)
        pd.DataFrame(cfg['exclude'], columns=['ANNO', 'RON']).to_excel(xw, sheet_name='excluded', index=False)

# 4. Grafico con tutti i siti: tutti gli anni, tutte le orbite, ciascun sito con le sue esclusioni
if COMBINE_SITES:
    os.makedirs(OUT_FIG_SITES, exist_ok=True)
    if vcfg['per_bpp']:
        # un bpp per sito, come definito in BPP_SITES
        for bpp_by_site in BPP_SITES:
            for s in SITES_ALL:
                if s not in bpp_by_site:
                    raise ValueError(f"BPP_SITES: manca il bpp per il sito '{s}'")
                if bpp_by_site[s] not in SITES[s]['bpp']:
                    print(f"  ATTENZIONE: bpp {bpp_by_site[s]} non elencato in SITES['{s}']['bpp']")
        bpp_runs = BPP_SITES
    else:
        # VH/VV non dipende da bpp: per ogni sito basta il primo valore
        bpp_runs = [{s: SITES[s]['bpp'][0] for s in SITES_ALL}]

    for bpp_by_site in bpp_runs:
        if vcfg['per_bpp']:
            tag_bpp = 'bpp_' + '_'.join(f'{s}{bpp_by_site[s]}' for s in SITES_ALL)
            tit_bpp = 'bpp: ' + ', '.join(f'{s} {bpp_by_site[s]}' for s in SITES_ALL) + ' - '
        else:
            tag_bpp, tit_bpp = 'nobpp', ''
        print(f"\n=== {' + '.join(SITES_ALL)} - {VAR} - {tag_bpp} ===")

        parts = []
        for s in SITES_ALL:
            parts += load_site(s, SITES[s], vcfg, bpp_by_site[s])
        if not parts:
            print("  nessun dato disponibile.")
            continue
        ALLS = pd.concat(parts, ignore_index=True)
        sites_in = list(dict.fromkeys(ALLS['SITO']))
        tag_sites = "_".join(sites_in)

        plot_pooled(ALLS, vcfg, HUE_SITES, 'RON',
                    f'{" + ".join(sites_in)} - {VAR} - {tit_bpp}all years - {t_days}',
                    f'{OUT_FIG_SITES}/regress_{VAR}_{tag_sites}_allyears_{tag_bpp}_{t_days}.png')

        summary = [metrics(ALLS, 'ALL sites', vcfg['one_to_one'])]
        for s, d_s in ALLS.groupby('SITO'):
            summary.append(metrics(d_s, f'{s} - all years', vcfg['one_to_one']))
        for (s, ron), d_sr in ALLS.groupby(['SITO', 'RON']):
            summary.append(metrics(d_sr, f'{s} - all years - {ron}', vcfg['one_to_one']))
        for src, d_src in ALLS.groupby('SOURCE'):
            summary.append(metrics(d_src, f'source {src}', vcfg['one_to_one']))

        excl = pd.DataFrame([(s, a, r) for s in SITES_ALL for a, r in SITES[s]['exclude']],
                            columns=['SITO', 'ANNO', 'RON'])
        with pd.ExcelWriter(f'{OUT_FIG_SITES}/regress_{VAR}_{tag_sites}_allyears_{tag_bpp}_{t_days}.xlsx') as xw:
            pd.DataFrame(summary).to_excel(xw, sheet_name='metrics', index=False)
            ALLS.to_excel(xw, sheet_name='data', index=False)
            excl.to_excel(xw, sheet_name='excluded', index=False)
