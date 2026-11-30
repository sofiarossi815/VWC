import os
import re
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

from utils import *
from utils_analysis import *

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = "ApulianTav"
ANNO = 2022
RON = 'A146'
SENS = 'S1'
crops = ['Winter cereals', 'Tomato']    # un pannello per crop, in quest'ordine

PLOT_FIELDS = [15, 1383]                # <-- RASTER_ID dei campi da mostrare
LEGEND_SHOW_ID = False                  # True -> "VV (ID 45)" (utile se ci sono più campi per crop)

# Parametri da mostrare in ogni pannello e loro stile (aggiungi 'VH' per vederlo)
PARAMS_TO_PLOT = ['VV', 'VHVV']
PARAM_STYLES = {
    'VV':   dict(label='VV',    color='tab:blue',   ls='-',  marker='o'),
    'VHVV': dict(label='VH/VV', color='tab:orange', ls='--', marker='s'),
    'VH':   dict(label='VH',    color='tab:purple', ls='-.', marker='^'),
}

# Soglie
VHVV_THRESHOLD_DB = -7.7                  # VH/VV <  soglia -> suolo nudo
VH_THRESHOLD_DB = -14                   # VH    >  soglia -> volume

# Linee orizzontali di soglia (param -> (valore dB, etichetta)); None per non disegnarla
THRESHOLDS = {
    'VHVV': (VHVV_THRESHOLD_DB, 'Bare soil threshold'),
    'VH': (VH_THRESHOLD_DB, 'Volume threshold'),   # visibile solo se 'VH' è in PARAMS_TO_PLOT
    'VV': None,
}

# Sfondo colorato per fase
SHOW_PHASES = True
PHASE_COLORS = {
    'Bare soil': '#C69C6D',             # marrone
    'Attenuated soil': '#E8DC7A',       # giallo
    'Volume': '#7FBF7F',                # verde
}

CROP_DATE_RANGES = {
    'Winter cereals': ('2021-11-01', '2022-09-30'),
    'Tomato': ('2021-11-01', '2022-09-30'),
}

PHASE_ALPHA = 0.40

# ---- Grafici di confronto tra crop: un pannello per crop, impilati, asse temporale comune ----
CROP_COLORS = {'Winter cereals': '#D4A017', 'Tomato': 'red'}      # colore linee per crop
CROP_MARKERS = {'Winter cereals': 'o', 'Tomato': 's'}
STACK_WIDTH = 14                        # larghezza della figura
STACK_PANEL_HEIGHT = 4.5                # altezza di ogni pannello (figura = n_crop x questo)
STACK_SHARE_Y = True                    # True -> stessa scala y in tutti i pannelli
SHOW_THRESHOLDS_COMPARE = False         # True -> disegna la soglia del parametro
MAX_DATE_TICKS = 35                     # oltre questo numero di date, tacche ogni 1 e 15 del mese

# Grafico 1: VH/VV di entrambi i crop, sfondo = "fase vegetata".
# Per ogni crop: quali fasi contano come vegetate (vengono unite in un'unica fascia).
VEGETATED_LABEL = 'Vegetated phase'
VEGETATED_PHASES_BY_CROP = {
    'Winter cereals': ['Attenuated soil'],
    'Tomato': ['Attenuated soil', 'Volume'],
}
VEGETATED_ALPHA = 0.20                  # più leggero: con 2 crop le fasce si sovrappongono

# Grafico 2: VH di entrambi i crop, sfondo = fasi scelte per ogni crop.
COMPARE_VH_PHASES_BY_CROP = {
    'Winter cereals': ['Attenuated soil'],
    'Tomato': ['Attenuated soil', 'Volume'],
}
# Stile di ogni (crop, fase): colore + eventuale tratteggio (hatch) per distinguerle se si sovrappongono
COMPARE_VH_STYLES = {
    ('Winter cereals', 'Attenuated soil'): dict(color='#D4A017', hatch='//'),
    ('Tomato', 'Attenuated soil'): dict(color=PHASE_COLORS['Attenuated soil'], hatch=None),
    ('Tomato', 'Volume'): dict(color=PHASE_COLORS['Volume'], hatch=None),
}

# Grafici 3 e 4: come i grafici 1 e 2, ma al posto del grano ApulianTav c'è il frumento SARAGRI,
# con il VWC misurato in campo su un asse y secondario.
SARAGRI_DIR = '/home/rossi/VWC/SARAGRI'
SARAGRI_VHVV_FILE = f'{SARAGRI_DIR}/fieldscale_{ANNO}_S1_{RON}/VHVV_mean_fieldscale_{ANNO}_{RON}.xlsx'
SARAGRI_VH_FILE = f'{SARAGRI_DIR}/fieldscale_{ANNO}_S1_{RON}/VH_mean_fieldscale_{ANNO}_{RON}.xlsx'
                                        # None -> niente grafico VH e fase vegetata = VH/VV >= soglia
SARAGRI_FIELD_ID = 3                    # valore della colonna 'id'
SARAGRI_LABEL = 'Durum wheat'
SARAGRI_COLOR = '#D4A017'
SARAGRI_MARKER = 'o'
SARAGRI_AS_CROP = 'Winter cereals'      # il frumento usa fasi vegetate e stili VH di questo crop
SARAGRI_DATE_RANGE = None               # es. ('2022-01-01', '2022-07-15'); None = nessun filtro
SARAGRI_OTHER_CROPS = ['Tomato']        # crop ApulianTav che restano nei grafici SARAGRI

VWC_FILE = f'{SARAGRI_DIR}/fieldscale_{ANNO}_S1_{RON}_0.1_V11/data_for_regression.xlsx'
VWC_FIELD_ID = SARAGRI_FIELD_ID         # valore di Field_ID (campo 1 = ESU1)
VWC_VALUE_COL = 'biom_value'            # VWC in situ [kg/m^2] (= VWC_avg del dataset CREA)
VWC_DATE_COL = 'date_biom'              # 'date_biom' = data del rilievo; 'date_vwc' = data S1 abbinata
VWC_LABEL = f'Wheat VWC in situ'
VWC_STYLE = dict(color='tab:green', ls=':', marker='D')
SHOW_VWC_ON_VH = False                   # VWC sull'asse secondario anche nel grafico VH SARAGRI
SHOW_VWC_ON_COMPARE = True               # VWC SARAGRI anche nel pannello 'Winter cereals' del grafico 1
                                         # (VH/VV ApulianTav); attenzione: è misurato sul campo SARAGRI

# Grafici 3 e 4: pomodoro ISAFORM (poligono avg_field) al posto del pomodoro ApulianTav,
# con il VWC in situ SMARTIES sull'asse y secondario del suo pannello.
# File prodotti dallo script di estrazione ISAFORM (polygon_get_field_scale_info).
USE_ISAFORM_TOMATO = True               # False -> nei grafici 3-4 torna SARAGRI_OTHER_CROPS (ApulianTav)
ISAFORM_DIR = '/home/rossi/VWC/ISAFORM_2021_2022'
ISAFORM_VHVV_FILE = f'{ISAFORM_DIR}/fieldscale_{ANNO}_S1_{RON}/VHVV_mean_fieldscale_{ANNO}_{RON}.xlsx'
ISAFORM_VH_FILE = f'{ISAFORM_DIR}/fieldscale_{ANNO}_S1_{RON}/VH_mean_fieldscale_{ANNO}_{RON}.xlsx'
ISAFORM_FIELD_ID = 1                    # colonna 'id': nel 2022 c'è solo avg_field -> id 1
ISAFORM_LABEL = 'Tomato'
ISAFORM_COLOR = CROP_COLORS['Tomato']
ISAFORM_MARKER = CROP_MARKERS['Tomato']
ISAFORM_AS_CROP = 'Tomato'              # usa fasi vegetate e stili VH di questo crop
ISAFORM_DATE_RANGE = None               # es. ('2022-04-01', '2022-09-20'); None = nessun filtro
ISAFORM_INSITU_FILE = f'{ISAFORM_DIR}/SMARTIES_{ANNO}.xlsx'
ISAFORM_INSITU_FIELD = 'avg_field'      # valore della colonna 'field' nel file SMARTIES
ISAFORM_VWC_COL = 'Plant_VWC_Avg_kg_m2'
ISAFORM_DROP_NO_WET = True              # scarta le date senza biomassa fresca (come nell'estrazione)
ISAFORM_VWC_LABEL = 'Tomato VWC in situ'
ISAFORM_VWC_STYLE = dict(color='tab:green', ls=':', marker='D')
ISAFORM_VWC_ON_VH = True                # VWC del pomodoro anche nel grafico VH (4)

# Nuovo ciclo colturale: una seconda fase vegetata sulla stessa linea, separata dalla prima
# da almeno NEW_CYCLE_MIN_GAP_DAYS giorni senza vegetazione (es. ricrescita dopo la raccolta).
# Vale per i grafici di confronto (1-4). Per il riconoscimento conta ogni data non "Bare soil".
DETECT_NEW_CYCLE = True
NEW_CYCLE_MIN_GAP_DAYS = 45             # pause più brevi = stesso ciclo (es. un'acquisizione
                                        # (il nuovo ciclo non ha sfondo colorato)

# Caselle di testo sulle fasce di sfondo (al posto delle voci in legenda) nei grafici di confronto
PHASE_TEXTS = True
BARE_TEXT = 'Bare'                      # grafici VH/VV: dove non c'è vegetazione
VEGETATED_TEXT = 'Vegetated'            # grafici VH/VV: fase vegetata
VH_PHASE_TEXTS = {'Attenuated soil': 'Attenuated\n soil', 'Volume': 'Volume'}   # grafici VH
PHASE_TEXT_SIZE = 16
PHASE_TEXT_X_GAP = 0.005                # spazio minimo tra due caselle vicine (frazione dell'asse)
PHASE_TEXT_Y = 0.97                     # posizione verticale (frazione dell'asse) del bordo alto delle caselle
PHASE_TEXT_ROW_SPACING = 0.01           # spazio tra due righe di caselle (frazione dell'asse)
PHASE_TEXT_GAP = 0.03                   # spazio tra le caselle e il valore più alto dei dati
                                        # (l'asse y viene allungato in alto per fare posto alle caselle;
                                        #  si aggiunge una riga solo se due caselle si sovrappongono)

# Linee verticali di stagione (opzionali)
SHOW_SEASON_LINES = False
SEASON_DATES = {                        # per crop: start / end
    'Winter cereals': {'start': ['2022-03-15'], 'end': ['2022-06-20']},
    'Tomato': {'start': [], 'end': []},
}
SEASON_WINDOW_DAYS = 5                  # 0 = solo linea; >0 = fascia +-N giorni

# Grafica
FIGSIZE_COMBINED = (15, 6)
FONT_LABEL, FONT_TICKS, FONT_TITLE, FONT_LEGEND = 18, 16, 22, 16
LINE_WIDTH, MARKER_SIZE, VLINE_WIDTH, THRESH_WIDTH = 3.5, 10, 3, 3

PRES_DIR = '/home/rossi/VWC/presentation_plots'
os.makedirs(PRES_DIR, exist_ok=True)

ORBITA, TRACK = re.match(r"([a-zA-Z])(\d+)", RON).groups()
BASE = f'/home/rossi/VWC/{SITO}'
DIRS = {
    'VV': f'{BASE}/fieldscale_vv_{SENS}',
    'VH': f'{BASE}/fieldscale_vh_{SENS}',
    'VHVV': f'{BASE}/fieldscale_vhvv_{SENS}',
}


############################################
# ----------------- HELPERS ----------------
############################################
def to_dB(s):
    """Da lineare a dB (valori <= 0 diventano NaN)."""
    return 10 * np.log10(s.where(s > 0))


def load_param_mean(param, crop):
    """Carica il dataframe 'mean' fieldscale per param/crop, con lo stesso filtro n_pixels dello script principale."""
    crop_fn = crop.replace(" ", "_")
    vv_g = load_fieldscale_group(DIRS['VV'], f'VV_{crop_fn}', ANNO, ORBITA, TRACK)
    df_pixels = vv_g['mean'][['RASTER_ID', 'n_pixels']].copy()

    g = load_fieldscale_group(DIRS[param], f'{param}_{crop_fn}', ANNO, ORBITA, TRACK)
    cleaned, _ = clean_and_order_df(g['mean'], df_pixels)
    return cleaned


def filter_dates(s, crop):
    """Tiene solo le date dentro CROP_DATE_RANGES[crop] (estremi inclusi)."""
    rng = CROP_DATE_RANGES.get(crop)
    if not rng:
        return s
    start, end = rng
    if start is not None:
        s = s[s.index >= pd.to_datetime(start)]
    if end is not None:
        s = s[s.index <= pd.to_datetime(end)]
    return s


def get_fields_series(param, crop, raster_ids):
    """Restituisce {rid: serie in dB indicizzata per data} per un singolo param/crop."""
    wanted = {str(int(r)) for r in raster_ids}
    out = {}
    try:
        df = load_param_mean(param, crop).copy()
    except Exception as e:
        print(f"ATTENZIONE: impossibile leggere {param}/{crop}: {e}")
        return out

    df['RASTER_ID'] = df['RASTER_ID'].astype('int64').astype(str)
    date_cols = {}
    for c in df.columns:
        if c in ('RASTER_ID', 'n_pixels'):
            continue
        d = pd.to_datetime(str(c), errors='coerce')
        if pd.notna(d):
            date_cols[c] = d

    for _, row in df[df['RASTER_ID'].isin(wanted)].iterrows():
        s = pd.Series({date_cols[c]: pd.to_numeric(row[c], errors='coerce')
                       for c in date_cols}).sort_index()
        s = filter_dates(to_dB(s).dropna(), crop)
        if s.empty:
            print(f"ATTENZIONE: {param}/{crop} ID {row['RASTER_ID']}: nessuna data nella finestra "
                  f"{CROP_DATE_RANGES.get(crop)}")
            continue
        out[row['RASTER_ID']] = s
    return out


############################################
# ------------- FASI VEGETATIVE ------------
############################################
def classify_phases(vhvv, vh):
    """
    Classifica ogni data:
      VH/VV < VHVV_THRESHOLD_DB          -> Bare soil
      altrimenti VH > VH_THRESHOLD_DB    -> Volume
      altrimenti                         -> Attenuated soil
    Le date in cui manca VH o VH/VV non vengono classificate.
    """
    df = pd.concat({'vhvv': vhvv, 'vh': vh}, axis=1).dropna()
    phase = np.where(df['vhvv'] < VHVV_THRESHOLD_DB, 'Bare soil',
                     np.where(df['vh'] > VH_THRESHOLD_DB, 'Volume', 'Attenuated soil'))
    return pd.Series(phase, index=df.index)


def phase_spans(phases, only=None):
    """Fasce [(inizio, fine, fase)]: ogni data copre fino a metà strada dalle acquisizioni
    adiacenti; date consecutive con la stessa fase vengono unite. only = fasi da tenere."""
    if phases is None or phases.empty:
        return []
    dates = list(phases.index)
    if len(dates) == 1:
        half = pd.Timedelta(days=3)
        edges = [dates[0] - half, dates[0] + half]
    else:
        mids = [dates[i] + (dates[i + 1] - dates[i]) / 2 for i in range(len(dates) - 1)]
        edges = ([dates[0] - (dates[1] - dates[0]) / 2] + mids +
                 [dates[-1] + (dates[-1] - dates[-2]) / 2])

    run_id = (phases != phases.shift()).cumsum().values
    spans = []
    i = 0
    while i < len(dates):
        j = i
        while j + 1 < len(dates) and run_id[j + 1] == run_id[i]:
            j += 1
        ph = phases.iloc[i]
        if only is None or ph in only:
            spans.append((edges[i], edges[j + 1], ph))
        i = j + 1
    return spans


def draw_phase_background(ax, phases, only=None, color_map=None, alpha=None, hatch_map=None):
    """Colora lo sfondo con le fasce di phase_spans; restituisce le fasce disegnate.
    only      -> insieme di fasi da disegnare (None = tutte)
    color_map -> colori per fase (default PHASE_COLORS)
    alpha     -> trasparenza (default PHASE_ALPHA)
    hatch_map -> tratteggio per fase, es. {'Attenuated soil': '//'} (default nessuno)"""
    hatch_map = hatch_map or {}
    color_map = color_map or PHASE_COLORS
    alpha = PHASE_ALPHA if alpha is None else alpha
    spans = phase_spans(phases, only)
    for x0, x1, ph in spans:
        h = hatch_map.get(ph)
        ax.axvspan(x0, x1, facecolor=color_map[ph],
                   edgecolor=color_map[ph] if h else 'none', hatch=h,
                   alpha=alpha, lw=0, zorder=0)
    return spans


def get_phases_for_crop(crop_data):
    """Usa il primo campo (nell'ordine di PLOT_FIELDS) che ha sia VH che VH/VV."""
    vhvv, vh = crop_data.get('VHVV', {}), crop_data.get('VH', {})
    for r in PLOT_FIELDS:
        rid = str(int(r))
        if rid in vhvv and rid in vh:
            n_fields = len(set(vhvv) & set(vh))
            if n_fields > 1:
                print(f"NOTA: più campi disponibili, fasi calcolate sul RASTER_ID {rid}")
            return classify_phases(vhvv[rid], vh[rid])
    return pd.Series(dtype=object)


############################################
# ------------------ PLOT ------------------
############################################
def draw_crop_panel(ax, crop, series_by_param, title, phases=None):
    """Disegna i parametri richiesti (in dB) di un crop sullo stesso asse."""
    if phases is not None:
        draw_phase_background(ax, phases)

    for param in PARAMS_TO_PLOT:
        st = PARAM_STYLES[param]
        for rid, s in series_by_param.get(param, {}).items():
            label = f"{st['label']} (ID {rid})" if LEGEND_SHOW_ID else st['label']
            ax.plot(s.index, s.values, ls=st['ls'], marker=st['marker'], color=st['color'],
                    lw=LINE_WIDTH, ms=MARKER_SIZE, label=label, zorder=3)

        thr = THRESHOLDS.get(param)
        if thr is not None:
            val, txt = thr

    if SHOW_SEASON_LINES:
        ymax = ax.get_ylim()[1]
        dates = SEASON_DATES.get(crop, {})
        for key, text, color in (('start', 'Start of season', 'tab:green'),
                                 ('end', 'End of season', 'tab:brown')):
            for d in dates.get(key, []):
                d = pd.to_datetime(d)
                if SEASON_WINDOW_DAYS > 0:
                    ax.axvspan(d - pd.Timedelta(days=SEASON_WINDOW_DAYS),
                               d + pd.Timedelta(days=SEASON_WINDOW_DAYS),
                               color=color, alpha=0.15)
                ax.axvline(d, color=color, ls='-.', lw=VLINE_WIDTH)
                ax.text(d, ymax, f' {text}', color=color, rotation=90, va='top', ha='right',
                        fontsize=FONT_LABEL, fontweight='bold')

    ax.set_ylabel('Backscatter [dB]', fontsize=FONT_LABEL, fontweight='bold')
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    ax.tick_params(labelsize=FONT_TICKS, width=2, length=6)
    for lab in ax.get_yticklabels():
        lab.set_fontweight('bold')
    for sp in ax.spines.values():
        sp.set_linewidth(1.8)
    ax.grid(True, ls='--', alpha=0.5, lw=1.2)

    # legenda: linee + fasi presenti nel pannello
    handles, labels = ax.get_legend_handles_labels()
    if phases is not None and not phases.empty:
        for ph, col in PHASE_COLORS.items():
            if (phases == ph).any():
                handles.append(Patch(facecolor=col, alpha=PHASE_ALPHA, edgecolor='none'))
                labels.append(ph)
    ax.legend(handles, labels, prop={'size': FONT_LEGEND, 'weight': 'bold'},
              loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0)


def load_data():
    """{crop: {param: {rid: serie}}}  VH e VH/VV servono sempre (fasi e grafici di confronto)."""
    params_needed = set(PARAMS_TO_PLOT) | {'VH', 'VHVV'}
    data = {crop: {p: get_fields_series(p, crop, PLOT_FIELDS) for p in params_needed}
            for crop in crops}

    found = {rid for crop in data.values() for ser in crop.values() for rid in ser}
    missing = {str(int(r)) for r in PLOT_FIELDS} - found
    if missing:
        print(f"ATTENZIONE: RASTER_ID non trovati per {RON}: {sorted(missing)}")
    return data if found else None


def style_axis(ax, title, ylabel, dates, handles, labels, rotation=90, legend_x=1.02, xaxis=True):
    """Formattazione comune: titolo, assi, date gg/mm, griglia, legenda a destra.
    xaxis=False -> non tocca l'asse x (pannelli superiori con asse x condiviso)."""
    if title:
        ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=FONT_LABEL, fontweight='bold')
    ax.tick_params(labelsize=FONT_TICKS, width=2, length=6)
    if xaxis:
        ax.set_xlabel('Date', fontsize=FONT_LABEL, fontweight='bold')
    if xaxis and dates:
        if len(dates) <= MAX_DATE_TICKS:
            ax.set_xticks(dates)
            ax.set_xticklabels([d.strftime('%d/%m') for d in dates], rotation=rotation)
        else:   # troppe date (es. crop con acquisizioni diverse): una tacca ogni ~2 settimane
            ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
            plt.setp(ax.get_xticklabels(), rotation=rotation)
        pad = pd.Timedelta(days=3)
        ax.set_xlim(dates[0] - pad, dates[-1] + pad)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')
    for sp in ax.spines.values():
        sp.set_linewidth(1.8)
    ax.grid(True, ls='--', alpha=0.5, lw=1.2)
    ax.legend(handles, labels, prop={'size': FONT_LEGEND, 'weight': 'bold'},
              loc='center left', bbox_to_anchor=(legend_x, 0.5), borderaxespad=0)


def save_fig(fig, out_path):
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato: {out_path}")


############################################
# ----------- NUOVO CICLO COLTURALE --------
############################################


############################################
# ------- GRAFICI DI CONFRONTO (1-4) -------
############################################
# Ogni linea del grafico è descritta da un "entry":
#   name, series=[(etichetta, serie)], ph=fasi, veg=fasi vegetate, key=crop per gli stili,
#   color, marker  (+ new_dates, aggiunto quando si disegna lo sfondo)

def crop_entry(data, crop, param, phases_by_crop):
    ser = data.get(crop, {}).get(param, {})
    return dict(name=crop,
                series=[(f'{crop} (ID {rid})' if LEGEND_SHOW_ID else crop, s) for rid, s in ser.items()],
                ph=phases_by_crop.get(crop, pd.Series(dtype=object)),
                veg=VEGETATED_PHASES_BY_CROP.get(crop, []), key=crop,
                color=CROP_COLORS.get(crop), marker=CROP_MARKERS.get(crop, 'o'))


def plot_entries(ax, entries):
    """Linee del parametro per ogni entry; restituisce le date usate."""
    dates = set()
    for e in entries:
        for label, s in e['series']:
            ax.plot(s.index, s.values, marker=e['marker'], color=e['color'], lw=LINE_WIDTH,
                    ms=MARKER_SIZE, label=label, zorder=3)
            dates |= set(s.index)
    return sorted(dates)


def add_threshold(ax, param):
    thr = THRESHOLDS.get(param)
    if SHOW_THRESHOLDS_COMPARE and thr is not None:
        val, txt = thr
        ax.axhline(val, color='black', ls='--', lw=THRESH_WIDTH,
                   label=f'{txt} {val} dB', zorder=2)


def draw_vegetated(ax, entries):
    """Sfondo 'fase vegetata' (fasi in e['veg']); il nuovo ciclo resta senza sfondo.
    Restituisce (caselle di testo [(inizio, fine, testo, colore, riga)],
                 fasce non nude di tutti i crop, usate per trovare dove scrivere 'Bare')."""
    veg = []
    not_bare = []
    for e in entries:
        ph = e['ph']

        if ph is None or ph.empty:
            continue
        mapped = ph.where(~ph.isin(e['veg']), 'Vegetated')

        veg.append((e, mapped))
        not_bare += phase_spans(ph.where(ph == 'Bare soil', 'Not bare'), only={'Not bare'})
    shaded = [(e, m) for e, m in veg if (m == 'Vegetated').any()]
    single = len(shaded) == 1

    texts = []
    for row, (e, mapped) in enumerate(veg):
        # con un solo crop uso il giallo delle fasi, con più crop il colore del crop
        col = PHASE_COLORS['Attenuated soil'] if single else e['color']
        alpha = PHASE_ALPHA if single else VEGETATED_ALPHA
        spans = draw_phase_background(ax, mapped, only={'Vegetated'},
                                      color_map={'Vegetated': col}, alpha=alpha)
        texts += [(x0, x1, VEGETATED_TEXT, col, row) for x0, x1, _ in spans]
    return texts, not_bare


def draw_vh_phases(ax, entries):
    """Sfondo con le fasi di COMPARE_VH_PHASES_BY_CROP[e['key']]; il nuovo ciclo resta senza sfondo.
    Restituisce le caselle di testo [(inizio, fine, testo, colore, riga)]."""
    texts = []
    row = 0
    for e in entries:
        ph = e['ph']

        if ph is None or ph.empty:
            continue
        ph_list = COMPARE_VH_PHASES_BY_CROP.get(e['key'], [])
        mod = ph.copy()

        styles = {p: COMPARE_VH_STYLES.get((e['key'], p), dict(color=PHASE_COLORS[p], hatch=None))
                  for p in ph_list}
        cmap = {p: s['color'] for p, s in styles.items()}
        spans = draw_phase_background(ax, mod, only=set(ph_list), color_map=cmap,
                                      hatch_map={p: s['hatch'] for p, s in styles.items() if s['hatch']})
        texts += [(x0, x1, VH_PHASE_TEXTS.get(p, p), cmap[p], row) for x0, x1, p in spans]
        row += 1
    return texts




def bare_texts(ax, not_bare):
    """Caselle 'Bare' negli intervalli dell'asse x non coperti da nessuna fascia non nuda."""
    xmin, xmax = ax.get_xlim()
    occ = sorted((mdates.date2num(a), mdates.date2num(b)) for a, b, _ in not_bare)
    gaps, cur = [], xmin
    for a, b in occ:
        if a > cur:
            gaps.append((cur, min(a, xmax)))
        cur = max(cur, b)
    if cur < xmax:
        gaps.append((cur, xmax))
    col = PHASE_COLORS['Bare soil']
    return [(a, b, BARE_TEXT, col, 0) for a, b in gaps if b > a]


def add_phase_texts(ax, texts):
    """Caselle di testo orizzontali centrate sulle fasce, tutte allineate in alto.
    Se due caselle si sovrappongono vengono spostate di lato (prima verso sinistra);
    solo se non c'è spazio su una riga le caselle in più scendono di una riga.
    Restituisce le caselle [(sinistra, destra, bordo basso)] in frazione d'asse: con
    ylim_top_needed / set_ylim_top si allunga l'asse y (e quello del VWC) solo quanto serve."""
    xmin, xmax = ax.get_xlim()
    items = []
    for x0, x1, txt, col, _ in texts:
        x0 = x0 if isinstance(x0, float) else mdates.date2num(x0)
        x1 = x1 if isinstance(x1, float) else mdates.date2num(x1)
        x0, x1 = max(x0, xmin), min(x1, xmax)          # solo la parte visibile
        if x1 > x0:
            items.append((x0, x1, txt, col))
    if not items:
        return []

    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    pad = 0.3 * PHASE_TEXT_SIZE * fig.dpi / 72 + 2      # bordo della casella in pixel
    ax_bb = ax.get_window_extent(renderer)
    gap = PHASE_TEXT_X_GAP

    # caselle orizzontali; posizioni x in frazione d'asse, centrate sulla propria fascia
    boxes = []                                          # [testo, centro, larghezza, altezza]
    for x0, x1, txt, col in items:
        cx = (ax.transData.transform(((x0 + x1) / 2, 0))[0] - ax_bb.x0) / ax_bb.width
        t = ax.text(cx, PHASE_TEXT_Y, txt, transform=ax.transAxes, rotation=0,
                    ha='center', va='top', fontsize=PHASE_TEXT_SIZE, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=col,
                              lw=2, alpha=0.85), zorder=5)
        bb = t.get_window_extent(renderer)
        boxes.append([t, cx, (bb.width + 2 * pad) / ax_bb.width,
                      (bb.height + 2 * pad) / ax_bb.height])
    boxes.sort(key=lambda b: b[1])

    # caselle che si sovrappongono: sposto a sinistra quella di sinistra (da destra verso
    # sinistra), poi, se si esce dal bordo sinistro, sposto a destra (da sinistra verso destra)
    left = [b[1] - b[2] / 2 for b in boxes]
    for i in range(len(boxes) - 1, -1, -1):
        limit = 1.0 if i == len(boxes) - 1 else left[i + 1] - gap
        left[i] = min(left[i], limit - boxes[i][2])
    for i in range(len(boxes)):
        limit = 0.0 if i == 0 else left[i - 1] + boxes[i - 1][2] + gap
        left[i] = max(left[i], limit)

    # se non ci stanno tutte su una riga (troppe/troppo larghe), quelle in più scendono di riga
    rows, row_of = [], []
    for b, l in zip(boxes, left):
        r = next((k for k, occ in enumerate(rows)
                  if all(l + b[2] + gap <= a or l >= e + gap for a, e in occ)), None)
        if r is None:
            r = len(rows)
            rows.append([])
        rows[r].append((l, l + b[2]))
        row_of.append(r)
        b[0].set_x(l + b[2] / 2)

    y = PHASE_TEXT_Y
    out = []                                            # (sinistra, destra, bordo basso) in frazione d'asse
    for i in range(len(rows)):
        row_h = max(b[3] for b, r in zip(boxes, row_of) if r == i)
        for b, r, l in zip(boxes, row_of, left):
            if r == i:
                b[0].set_y(y)
                out.append((l, l + b[2], y - b[3]))
        y -= row_h + PHASE_TEXT_ROW_SPACING
    return out


def ylim_top_needed(ax, boxes):
    """Limite superiore dell'asse y che serve perché le linee passino sotto le caselle.
    Conta solo i dati che stanno davvero sotto ciascuna casella (stessa x), quindi
    dove le linee sono basse non si aggiunge spazio vuoto."""
    lo, hi = ax.get_ylim()
    xmin, xmax = ax.get_xlim()
    need = hi
    for line in ax.get_lines():
        if not line.get_transform().contains_branch(ax.transData):   # es. axhline delle soglie
            continue
        xy = line.get_xydata()
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) == 0:
            continue
        fx, fy = (xy[:, 0] - xmin) / (xmax - xmin), xy[:, 1]
        for bl, br, bottom in boxes:
            lim = bottom - PHASE_TEXT_GAP               # i dati devono stare sotto questa quota
            if lim <= 0:
                continue
            vals = list(fy[(fx >= bl) & (fx <= br)])
            if len(fx) > 1:                             # la linea che attraversa i bordi della casella
                vals += [v for v in np.interp([bl, br], fx, fy, left=np.nan, right=np.nan)
                         if np.isfinite(v)]
            if vals:
                need = max(need, lo + (max(vals) - lo) / lim)
    return need


def set_ylim_top(ax, top):
    """Porta il limite superiore dell'asse y a `top`, tenendo le tacche solo nel range dei dati."""
    lo, hi = ax.get_ylim()
    if top <= hi:
        return
    ticks = [v for v in ax.get_yticks() if lo <= v <= hi]
    ax.set_ylim(lo, top)
    ax.set_yticks(ticks)


def add_vwc_axis(ax, vwc, label=VWC_LABEL, style=VWC_STYLE):
    """VWC su asse y secondario; restituisce (asse secondario, handles, labels)."""
    ax2 = ax.twinx()
    if vwc is not None and not vwc.empty:
        ax2.plot(vwc.index, vwc.values, lw=LINE_WIDTH, ms=MARKER_SIZE, label=label, **style)
        ax2.set_ylim(bottom=0)
    ax2.set_ylabel('VWC [kg/m²]', fontsize=FONT_LABEL, fontweight='bold', color=style['color'])
    ax2.tick_params(labelsize=FONT_TICKS, width=2, length=6, colors=style['color'])
    for lab in ax2.get_yticklabels():
        lab.set_fontweight('bold')
    h, l = ax2.get_legend_handles_labels()
    return ax2, h, l


def plot_param_entries(entries, param, title, out_path, vwc=None, vwc_on=SARAGRI_LABEL):
    """Grafico di confronto: un pannello per entry (crop), impilati con asse temporale comune.
    VH/VV con fase vegetata oppure VH con fasi attenuato/volume.
    Ogni entry può avere il suo VWC in situ (chiavi 'vwc', 'vwc_label', 'vwc_style'), disegnato
    su un asse secondario del suo pannello. `vwc` (se dato) va sul pannello dell'entry `vwc_on`."""
    entries = [e for e in entries if e['series']]
    if not entries:
        print(f"NOTA: nessun dato, grafico saltato: {out_path}")
        return
    if vwc is not None:
        i_on = next((i for i, e in enumerate(entries) if e['name'] == vwc_on), 0)
        entries[i_on] = dict(entries[i_on], vwc=vwc)

    n = len(entries)
    fig, axes = plt.subplots(n, 1, figsize=(STACK_WIDTH, STACK_PANEL_HEIGHT * n),
                             sharex=True, sharey=STACK_SHARE_Y, squeeze=False)
    axes = list(axes[:, 0])
    ylabel = 'VH/VV [dB]' if param == 'VHVV' else 'VH [dB]'
    all_dates = sorted({d for e in entries for _, s in e['series'] for d in s.index})
    vwcs = [e.get('vwc') for e in entries]
    for e, v in zip(entries, vwcs):
        if v is not None and v.empty:
            print(f"ATTENZIONE: VWC di {e['name']} vuoto, l'asse VWC resterà senza dati: {out_path}")
    # con un asse VWC a destra la legenda va spostata più in là (in tutti i pannelli, allineate)
    legend_x = 1.14 if any(v is not None for v in vwcs) else 1.02

    panels = []     # (ax, asse VWC o None, caselle di testo, fasce non nude)
    for i, (ax, e) in enumerate(zip(axes, entries)):
        if param == 'VHVV':
            texts, not_bare = draw_vegetated(ax, [e])
        else:
            texts, not_bare = draw_vh_phases(ax, [e]), None
        plot_entries(ax, [e])
        add_threshold(ax, param)

        handles, labels = ax.get_legend_handles_labels()
        ax2 = None
        if vwcs[i] is not None:
            ax2, h2, l2 = add_vwc_axis(ax, vwcs[i], e.get('vwc_label', VWC_LABEL),
                                       e.get('vwc_style', VWC_STYLE))
            handles, labels = handles + h2, labels + l2

        style_axis(ax, None, ylabel, all_dates, handles, labels,
                   legend_x=legend_x, xaxis=(i == n - 1))   # date solo sul pannello in basso
        ax.set_title(e['name'], fontsize=FONT_LABEL, fontweight='bold', loc='left')
        panels.append((ax, ax2, texts, not_bare))

    fig.suptitle(title, fontsize=FONT_TITLE, fontweight='bold')

    vwc_dates = [d for v in vwcs if v is not None and not v.empty for d in (v.index.min(), v.index.max())]
    if all_dates and vwc_dates:     # l'asse x contiene anche i rilievi di campo
        pad = pd.Timedelta(days=3)
        axes[-1].set_xlim(min([all_dates[0]] + vwc_dates) - pad,
                          max([all_dates[-1]] + vwc_dates) + pad)

    if PHASE_TEXTS:                 # dopo aver fissato i limiti x
        # impaginazione definitiva prima di misurare le caselle (le posizioni sono in frazione
        # d'asse: se tight_layout restringe l'asse dopo, le caselle finirebbero sovrapposte)
        fig.tight_layout()
        boxes = []
        for ax, ax2, texts, not_bare in panels:
            if not_bare is not None:
                texts = texts + bare_texts(ax, not_bare)
            boxes.append(add_phase_texts(ax, texts))
        # spazio in alto solo dove le linee finirebbero sotto le caselle
        tops = [ylim_top_needed(ax, b) for (ax, _, _, _), b in zip(panels, boxes)]
        if STACK_SHARE_Y:           # y condivisa: basta il più alto dei limiti richiesti
            set_ylim_top(axes[0], max(tops))
        else:
            for (ax, _, _, _), t in zip(panels, tops):
                set_ylim_top(ax, t)
        for (_, ax2, _, _), b in zip(panels, boxes):
            if ax2 is not None:
                set_ylim_top(ax2, ylim_top_needed(ax2, b))
    save_fig(fig, out_path)


def plot_compare_vhvv(data, phases_by_crop, vwc=None):
    """1) VH/VV di entrambi i crop + sfondo 'fase vegetata' (+ VWC sul pannello del grano)."""
    entries = [crop_entry(data, c, 'VHVV', phases_by_crop) for c in crops]
    suffix = '_VWC' if vwc is not None else ''
    plot_param_entries(entries, 'VHVV', f'VH/VV - {" vs ".join(crops)} - {RON} - {ANNO}',
                       f'{PRES_DIR}/VHVV_dB_compare_crops{suffix}_{ANNO}_{RON}.png',
                       vwc=vwc, vwc_on=SARAGRI_AS_CROP)


def plot_compare_vh(data, phases_by_crop):
    """2) VH di entrambi i crop + sfondo con le fasi di COMPARE_VH_PHASES_BY_CROP."""
    entries = [crop_entry(data, c, 'VH', phases_by_crop) for c in crops]
    plot_param_entries(entries, 'VH', f'VH - {" vs ".join(crops)} - {RON} - {ANNO}',
                       f'{PRES_DIR}/VH_dB_compare_crops_{ANNO}_{RON}.png')


############################################
# ------------- DATI SARAGRI ---------------
############################################
def _clean_text(x):
    """Toglie i caratteri invisibili (zero-width space) presenti nel dataset SARAGRI."""
    return str(x).replace('?', '').strip()


def load_saragri_series(path, field_id, date_range=None):
    """Serie in dB (indicizzata per data) del campo `field_id` da un file fieldscale SARAGRI."""
    df = pd.read_excel(path)
    df.columns = [_clean_text(c) for c in df.columns]
    id_col = 'id' if 'id' in df.columns else 'RASTER_ID'
    row = df[pd.to_numeric(df[id_col], errors='coerce') == field_id]
    if row.empty:
        raise ValueError(f"campo {field_id} non trovato in {path}")
    row = row.iloc[0]

    vals = {}
    for c in df.columns:
        if c in (id_col, 'n_pixels', 'CROP'):
            continue
        d = pd.to_datetime(c, format='%Y%m%d', errors='coerce')
        if pd.notna(d):
            vals[d] = pd.to_numeric(row[c], errors='coerce')
    s = to_dB(pd.Series(vals).sort_index()).dropna()

    if date_range:
        start, end = date_range
        if start is not None:
            s = s[s.index >= pd.to_datetime(start)]
        if end is not None:
            s = s[s.index <= pd.to_datetime(end)]
    return s


def load_vwc(path, field_id, value_col=VWC_VALUE_COL, date_col=VWC_DATE_COL):
    """Serie del VWC in situ di un campo da data_for_regression.xlsx."""
    df = pd.read_excel(path, sheet_name=0)
    df.columns = [_clean_text(c) for c in df.columns]
    df = df[pd.to_numeric(df['Field_ID'], errors='coerce') == field_id]
    s = pd.Series(pd.to_numeric(df[value_col], errors='coerce').values,
                  index=pd.to_datetime(df[date_col])).dropna().sort_index()
    if s.empty:
        print(f"ATTENZIONE: nessun valore di {value_col} per Field_ID {field_id} in {path}")
    return s


def load_saragri():
    """Carica VH/VV, VH (se c'è), fasi e VWC del campo SARAGRI. None se manca il VH/VV."""
    try:
        vhvv = load_saragri_series(SARAGRI_VHVV_FILE, SARAGRI_FIELD_ID, SARAGRI_DATE_RANGE)
    except Exception as e:
        print(f"ATTENZIONE: impossibile leggere il VH/VV SARAGRI: {e}")
        return None

    vh = None
    if SARAGRI_VH_FILE:
        try:
            vh = load_saragri_series(SARAGRI_VH_FILE, SARAGRI_FIELD_ID, SARAGRI_DATE_RANGE)
        except Exception as e:
            print(f"ATTENZIONE: VH SARAGRI non letto ({e}): niente grafico VH, fasi solo da VH/VV")

    try:
        vwc = load_vwc(VWC_FILE, VWC_FIELD_ID)
    except Exception as e:
        print(f"ATTENZIONE: impossibile leggere il VWC SARAGRI: {e}")
        vwc = pd.Series(dtype=float)

    ph, veg = phases_from_series(vhvv, vh, SARAGRI_AS_CROP)
    return dict(vhvv=vhvv, vh=vh, ph=ph, veg=veg, vwc=vwc)


def phases_from_series(vhvv, vh, as_crop):
    """Fasi di un campo esterno (SARAGRI/ISAFORM) e fasi che contano come vegetate."""
    if vh is not None:      # fasi complete, come per i crop ApulianTav
        ph = classify_phases(vhvv, vh)
        veg = VEGETATED_PHASES_BY_CROP.get(as_crop, ['Attenuated soil'])
    else:                   # solo soglia VH/VV: non si separa attenuato/volume
        ph = pd.Series(np.where(vhvv < VHVV_THRESHOLD_DB, 'Bare soil', 'Vegetated'), index=vhvv.index)
        veg = ['Vegetated']
    return ph, veg


def saragri_entry(sar, param, with_vwc=False):
    s = sar[param.lower()]
    e = dict(name=SARAGRI_LABEL, series=[(SARAGRI_LABEL, s)] if s is not None else [],
             ph=sar['ph'], veg=sar['veg'], key=SARAGRI_AS_CROP,
             color=SARAGRI_COLOR, marker=SARAGRI_MARKER)
    if with_vwc:
        e.update(vwc=sar['vwc'], vwc_label=VWC_LABEL, vwc_style=VWC_STYLE)
    return e


############################################
# --------- DATI POMODORO ISAFORM ----------
############################################
def load_vwc_smarties(path, field, value_col, drop_no_wet):
    """VWC in situ di un campo dal file SMARTIES (una riga per data e campo), come nello
    script di estrazione ISAFORM: drop_no_wet=True scarta le date senza biomassa fresca."""
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df['field'] = df['field'].astype(str).str.strip()
    df = df[df['field'] == field]
    if drop_no_wet and 'Plant_Weat_Biomass_Avg_kg_m2' in df.columns:
        df = df[df['Plant_Weat_Biomass_Avg_kg_m2'].notna()]
    s = pd.Series(pd.to_numeric(df[value_col], errors='coerce').values,
                  index=pd.to_datetime(df['data']).dt.normalize()).dropna().sort_index()
    s = s.groupby(level=0).mean()           # eventuali righe doppie nella stessa data
    if s.empty:
        print(f"ATTENZIONE: nessun valore di {value_col} per il campo {field} in {path}")
    return s


def load_isaform():
    """Carica VH/VV, VH (se c'è), fasi e VWC in situ del pomodoro ISAFORM. None se manca il VH/VV."""
    try:
        vhvv = load_saragri_series(ISAFORM_VHVV_FILE, ISAFORM_FIELD_ID, ISAFORM_DATE_RANGE)
    except Exception as e:
        print(f"ATTENZIONE: impossibile leggere il VH/VV ISAFORM: {e}")
        return None

    vh = None
    try:
        vh = load_saragri_series(ISAFORM_VH_FILE, ISAFORM_FIELD_ID, ISAFORM_DATE_RANGE)
    except Exception as e:
        print(f"ATTENZIONE: VH ISAFORM non letto ({e}): niente pannello VH, fasi solo da VH/VV")

    try:
        vwc = load_vwc_smarties(ISAFORM_INSITU_FILE, ISAFORM_INSITU_FIELD,
                                ISAFORM_VWC_COL, ISAFORM_DROP_NO_WET)
    except Exception as e:
        print(f"ATTENZIONE: impossibile leggere il VWC ISAFORM: {e}")
        vwc = pd.Series(dtype=float)

    ph, veg = phases_from_series(vhvv, vh, ISAFORM_AS_CROP)
    return dict(vhvv=vhvv, vh=vh, ph=ph, veg=veg, vwc=vwc)


def isaform_entry(isa, param, with_vwc=True):
    s = isa[param.lower()]
    e = dict(name=ISAFORM_LABEL, series=[(ISAFORM_LABEL, s)] if s is not None else [],
             ph=isa['ph'], veg=isa['veg'], key=ISAFORM_AS_CROP,
             color=ISAFORM_COLOR, marker=ISAFORM_MARKER)
    if with_vwc:
        e.update(vwc=isa['vwc'], vwc_label=ISAFORM_VWC_LABEL, vwc_style=ISAFORM_VWC_STYLE)
    return e


def other_entries(data, phases_by_crop, isa, param, with_vwc):
    """Pannelli sotto il frumento SARAGRI: pomodoro ISAFORM se caricato, altrimenti SARAGRI_OTHER_CROPS."""
    if isa is not None:
        return [isaform_entry(isa, param, with_vwc)]
    return [crop_entry(data, c, param, phases_by_crop) for c in SARAGRI_OTHER_CROPS]


def plot_compare_vhvv_saragri(data, phases_by_crop, sar, isa=None):
    """3) VH/VV frumento SARAGRI + pomodoro (ISAFORM o ApulianTav), fase vegetata, VWC in situ."""
    entries = [saragri_entry(sar, 'VHVV', with_vwc=True)]
    entries += other_entries(data, phases_by_crop, isa, 'VHVV', with_vwc=True)
    others = [e['name'] for e in entries[1:]]
    tag = 'ISAFORM' if isa is not None else '_'.join(others)
    plot_param_entries(entries, 'VHVV', f'VH/VV - {" vs ".join([SARAGRI_LABEL] + others)} - {RON} - {ANNO}',
                       f'{PRES_DIR}/VHVV_dB_SARAGRI_vs_{tag}_VWC_{ANNO}_{RON}.png')


def plot_compare_vh_saragri(data, phases_by_crop, sar, isa=None):
    """4) VH frumento SARAGRI + pomodoro (ISAFORM o ApulianTav), fasi attenuato/volume, VWC (opzionale)."""
    if sar['vh'] is None:
        print("NOTA: VH SARAGRI non disponibile, grafico VH SARAGRI saltato")
        return
    entries = [saragri_entry(sar, 'VH', with_vwc=SHOW_VWC_ON_VH)]
    entries += other_entries(data, phases_by_crop, isa, 'VH', with_vwc=ISAFORM_VWC_ON_VH)
    others = [e['name'] for e in entries[1:]]
    tag = 'ISAFORM' if isa is not None else '_'.join(others)
    suffix = '_VWC' if any('vwc' in e for e in entries) else ''
    plot_param_entries(entries, 'VH', f'VH - {" vs ".join([SARAGRI_LABEL] + others)} - {RON} - {ANNO}',
                       f'{PRES_DIR}/VH_dB_SARAGRI_vs_{tag}{suffix}_{ANNO}_{RON}.png')


def plot_combined(data):
    for crop in crops:
        out_path = f'{PRES_DIR}/VV_VHVV_dB_{crop.replace(" ", "_")}_{ANNO}_{RON}.png'
        fig, ax = plt.subplots(1, 1, figsize=FIGSIZE_COMBINED)


        phases = get_phases_for_crop(data[crop]) if SHOW_PHASES else None
        title = f'{crop} - {" & ".join(PARAM_STYLES[p]["label"] for p in PARAMS_TO_PLOT)} - {RON} - {ANNO}'
        draw_crop_panel(ax, crop, data[crop], title, phases=phases)

        # date (gg/mm) solo di questo crop; limiti x = sua finestra temporale
        crop_dates = sorted({d for p in PARAMS_TO_PLOT
                             for s in data[crop].get(p, {}).values() for d in s.index})
        if crop_dates:
            ax.set_xticks(crop_dates)
            ax.set_xticklabels([d.strftime('%d/%m') for d in crop_dates], rotation=45)
            for lab in ax.get_xticklabels():
                lab.set_fontweight('bold')
            pad = pd.Timedelta(days=3)
            ax.set_xlim(crop_dates[0] - pad, crop_dates[-1] + pad)

        ax.set_xlabel('Date', fontsize=FONT_LABEL, fontweight='bold')

        plt.tight_layout()

        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight')
        plt.close(fig)
        print(f"Salvato: {out_path}")


############################################
# ----------------- MAIN -------------------
############################################
data = load_data()
if data is None:
    print("Nessun dato da plottare")
else:
    phases_by_crop = {crop: get_phases_for_crop(data[crop]) for crop in crops}
    plot_combined(data)                        # un grafico per crop (VV & VH/VV)
    sar = load_saragri()
    vwc_compare = sar['vwc'] if (sar is not None and SHOW_VWC_ON_COMPARE) else None
    plot_compare_vhvv(data, phases_by_crop, vwc_compare)   # VH/VV dei due crop + fase vegetata (+ VWC)
    plot_compare_vh(data, phases_by_crop)      # VH dei due crop + attenuato/volume pomodoro
    if sar is not None:
        isa = load_isaform() if USE_ISAFORM_TOMATO else None
        if USE_ISAFORM_TOMATO and isa is None:
            print("NOTA: pomodoro ISAFORM non disponibile, nei grafici SARAGRI uso SARAGRI_OTHER_CROPS")
        plot_compare_vhvv_saragri(data, phases_by_crop, sar, isa)  # VH/VV frumento SARAGRI + pomodoro ISAFORM + VWC
        plot_compare_vh_saragri(data, phases_by_crop, sar, isa)    # VH frumento SARAGRI + pomodoro ISAFORM (+ VWC)
