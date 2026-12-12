import os
import re
import shutil
import sys
import traceback

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend non interattivo: evita accumulo di finestre/figure
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import rioxarray  # noqa: F401 (registra l'accessor .rio sugli oggetti xarray)
from rasterio.enums import Resampling

from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *
from py_VWC.utils import utils_field_flags as uff
import xarray as xr

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
# Da riga di comando (opzionale): python analysis_VWC_tempAp_debug.py SITO [ANNO ANNO ...]
SITO = sys.argv[1] if len(sys.argv) > 1 else "ApulianTav"
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'     # 'S1' (Sentinel-1) oppure 'SAO1' (SAOCOM-1)

SENS_LABEL = {'S1': 'Sentinel-1', 'SAO1': 'SAOCOM-1'}

# Parametri ottici: dipendono solo dal sito
ORBIT_S2 = "U"
TRACK_S2 = "0"

if SENS == 'S1':
    RON_S1 = None   # il controllo incrociato si fa solo con SAOCOM
    if SITO == 'ApulianTav':
        crops = ['Tomato', 'Winter cereals']
        bpp_list = [0.1]
        #ANNI = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
        ANNI = [2019, 2020]
        RONs = ['A146', 'D124']
        EASICROM_PATH = '/home/rossi/ApulianTav/EASICROM_LAI_forcing_2022.xlsx'
    elif SITO == 'Cologne':
        crops = ['Winter soft wheat', 'Spring soft wheat', 'Winter barley', 'Sugar beet']
        bpp_list = [0.12]
        ANNI = [2021, 2022, 2023, 2024, 2025]
        RONs = ['A88', 'D139', 'D37']
        EASICROM_PATH = None
    elif SITO == 'JDS':
        # colture dei campi con ESU (shapefile ESU_{anno}); le colture assenti in un anno vengono saltate
        crops = ['MAIZE', 'SOYBEAN', 'BARLEY', 'SOFT WHEAT', 'DURUM WHEAT', 'SEED WHEAT', 'RICE']
        bpp_list = [0.1]
        ANNI = [2021, 2022, 2023, 2024, 2025]
        RONs = ['A117', 'D95']
        EASICROM_PATH = None
    else:
        raise ValueError(f"SITO non gestito: {SITO}")

elif SENS == 'SAO1':
    if SITO == 'ApulianTav':
        crops = ['Tomato', 'Winter cereals']
        bpp_list =  [ 0.02]
        RONs = ['AS4', 'AS3', 'DS4']
        ANNI = [ 2025]
        RON_S1 = 'A146'   # orbita Sentinel-1 per il controllo incrociato
        EASICROM_PATH = '/home/rossi/ApulianTav/EASICROM_LAI_forcing_2022.xlsx'
    elif SITO == 'Cologne':
        crops = ['Winter soft wheat', 'Spring soft wheat', 'Winter barley', 'Sugar beet']
        bpp_list = [0.1, 0.12, 0.14, 0.2]
        RONs = ['AS4', 'AS3', 'DS4', 'DS3']
        RON_S1 = 'D37'    # orbita Sentinel-1 per il controllo incrociato
        EASICROM_PATH = None
    else:
        raise ValueError(f"SITO non gestito: {SITO}")

else:
    raise ValueError(f"SENS non gestito: {SENS}")

_cli = sys.argv[2:]
_cli_type = [a.split('=', 1)[1] for a in _cli if a.startswith('TYPE=')]
_cli_rons = [a.split('=', 1)[1] for a in _cli if a.startswith('RONS=')]
_cli_anni = [int(a) for a in _cli if '=' not in a]
if _cli_anni:           # anni da riga di comando al posto di ANNI del sito
    ANNI = _cli_anni
if _cli_rons:           # orbite da riga di comando, es. RONS=A44 oppure RONS=A44,A146
    RONs = _cli_rons[0].split(',')
# CWC ottico (S2) disponibile nel DB per il sito: senza, si estraggono solo le grandezze SAR
HAS_OPT = SITO in ('ApulianTav', 'Cologne', 'JDS')

# bpp di Sentinel-1 da usare nel controllo incrociato VWC SAOCOM vs S1.
# I file S1 corrispondenti devono già esistere (run precedente con SENS='S1' e quel bpp).
#  - None                            -> stesso bpp di SAOCOM (comportamento originale)
#  - 0.1                             -> ogni bpp SAOCOM confrontato con S1 bpp=0.1
#  - [0.1, 0.12]                     -> ogni bpp SAOCOM confrontato con tutti questi bpp S1
#  - {0.01: 0.1, 0.02: [0.1, 0.12]}  -> bpp S1 specifici per ogni bpp SAOCOM
#                                       (i bpp SAOCOM non presenti nel dizionario non vengono confrontati)
BPP_S1_CROSSCHECK = [0.1]

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
V = 18
version = f'_V{V}'
TYPE = '250m_sm_avg'
if _cli_type:           # es. python analysis_VWC_tempAp_debug.py JDS 2021 TYPE=250m_sm_avg
    TYPE = _cli_type[0]
print(f"SITO={SITO} SENS={SENS} ANNI={ANNI} RONs={RONs} TYPE={TYPE} CWC S2={'sì' if HAS_OPT else 'no'}")
CROP = "all"
METHOD = "Val"
R_THRESHOLD = 0.5   # soglia minima di |r| per considerare "buona" la correlazione
P_THRESHOLD = 0.05  # soglia massima di p-value per considerarla significativa
MAX_LEGEND_FIELDS = 20  # oltre questo numero di campi la legenda dello scatter viene omessa
MAX_DAYS_CROSSCHECK = 3  # distanza massima (giorni) tra acquisizione SAOCOM e Sentinel-1 accoppiate
# Parametri SAR confrontati tra SAOCOM e Sentinel-1 (oltre al VWC): nome -> etichetta degli assi
CROSSCHECK_PARAMS = {'VV': 'VV', 'VHVV': 'VH/VV', 'SSM': 'SSM'}
# VV e VH/VV: se entrambi i sensori sono in scala lineare (tutti i valori > 0) il confronto
# si fa in dB, più leggibile per il backscatter. Se i dati sono già in dB non cambia nulla.
CROSSCHECK_TO_DB = True
DEBUG = True        # stampa la diagnostica sul merge (duplicati, zeri, ...)
# Mappe di classe VH (ScattClass): nel DB S1_clipped hanno masked = 2 (come MASKED_VH_CLASS nel main)
MASKED_VH_CLASS = 2
# VWC molto alti: VWC_MAX [kg/m2] è la soglia. I pixel sopra soglia sono sempre contati per campo e
# data (file VWC_..._overmax_fieldscale_*.xlsx e riepilogo a schermo).
#   FILTER_VWC = True  -> esclusi da media/std del campo (comportamento storico)
#   FILTER_VWC = False -> restano nelle medie (per vedere le anomalie nei grafici)
FILTER_VWC = True
VWC_MAX = 10
# Zero trattato come "nessun dato": le immagini SAOCOM coprono solo parte dell'area e fuori
# dalla strisciata il valore è 0. Senza mascherarlo, i campi sul bordo avrebbero medie
# abbassate dagli zeri. Impostare a True anche per S1 se gli zeri sono inversioni fallite.
ZERO_AS_NODATA = (SENS == 'SAO1')
# Copertura parziale: in una data, la media VWC di un campo è tenuta solo se almeno questa
# frazione dei suoi pixel ha un valore valido (campi sul bordo della strisciata SAOCOM).
CHECK_COVERAGE = (SENS == 'SAO1')
MIN_VALID_FRACTION = 0.5
# Flag del main a scala di campo (solo con TYPE = 'merged'): per ogni pixel i flag del ciclo
# prevalente nelle date analizzate, tabella per campo, confronto flag / accordo con l'ottico.
# Solo segnalazione: i valori di VWC non vengono toccati.
FIELD_FLAGS = True
DIR_FLAG_MAPS = '/hav/soil/work/data_SR/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}'
DIRS_VWC_CYCLES = ['/home/rossi/VWC/output_VWC{sfx}{version}/{SITO}',          # fallback locale del main
                   '/hav/soil/work/data_SR/VWC/output_VWC{sfx}{version}/{SITO}']


############################################
# ----------------- HELPERS ----------------
############################################
def normalize_date_col(df, col='Date'):
    """Uniforma il formato delle date a YYYYMMDD (stringa)."""
    df = df.copy()
    df[col] = pd.to_datetime(df[col]).dt.strftime('%Y%m%d')
    return df


def normalize_raster_id(df, col='RASTER_ID'):
    """Porta RASTER_ID a int64, eliminando le righe senza ID valido.
    Serve a evitare merge vuoti dovuti a tipi diversi (float/int/str)."""
    df = df.copy()
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=[col])
    df[col] = df[col].astype('int64')
    return df


def save_stats(df, filename, stats_dir, sito):
    """Chiama get_stats (che salva sempre in /home/rossi/VWC/{sito}/stats_{filename})
    e poi sposta il file nella cartella stats_dir con il nome 'filename'."""
    get_stats(df, filename, sito)
    src = f'/home/rossi/VWC/{sito}/stats_{filename}'
    dst = os.path.join(stats_dir, filename)
    if os.path.exists(src):
        shutil.move(src, dst)
    else:
        print(f"ATTENZIONE: get_stats non ha prodotto il file atteso: {src}")


def dedup_dates(df, name):
    """Una sola riga per data, tenendo la prima (come concat_and_dedup nel main). Servono perché nel DB
    ci sono record ripetuti (stesso file registrato più volte) e date con due file (due slice)."""
    if df is None or df.empty:
        return df
    n0 = len(df)
    df = concat_and_dedup(df_curr=df)
    if len(df) < n0:
        print(f"  {name}: {n0 - len(df)} righe con data ripetuta, tenuta la prima")
    return df


def parse_ron(ron, sens):
    """'A146' -> ('A', '146') per S1; formato SAOCOM per SAO1.
    Errore esplicito se il sensore o il formato non sono validi."""
    if sens == 'S1':
        m = re.fullmatch(r"([a-zA-Z])(\d+)", ron)
    elif sens == 'SAO1':
        m = re.fullmatch(r"([AD])(\D\d)", ron)
    else:
        raise ValueError(f"Sensore non gestito in parse_ron: '{sens}'")
    if m is None:
        raise ValueError(f"Formato RON non valido per {sens}: '{ron}'")
    return m.group(1), m.group(2)


def scatter_by_field(df, xcol, ycol, xlabel, ylabel, title, out_path, figsize=(10, 8)):
    """Scatter colorato per campo con linea 1:1, salvato su disco e chiuso."""
    fig, ax = plt.subplots(figsize=figsize)
    raster_ids = df['RASTER_ID'].unique()
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    for i, r_id in enumerate(raster_ids):
        subset = df[df['RASTER_ID'] == r_id]
        ax.scatter(subset[xcol], subset[ycol], label=f"ID: {r_id}",
                   alpha=0.7, color=colors[i % 20])
    min_val = min(df[xcol].min(), df[ycol].min())
    max_val = max(df[xcol].max(), df[ycol].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Linea 1:1')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.5)
    if len(raster_ids) <= MAX_LEGEND_FIELDS:
        ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Scatter salvato: {out_path}")


# ---------- Helper per allineare gli stack alla griglia della mappa colture ----------
def open_raster_xa(path, masked=True, squeeze_band=True, chunks=None):
    """Apre un raster come xarray.DataArray (rioxarray), con CRS e trasformazione.
    Non sostituisce open_raster (usata da get_field_idx e da altri script).
    masked=True: il nodata diventa NaN (e i dati diventano float). Per mappe di
    classi/ID, se servono i valori interi, usare masked=False.
    squeeze_band=True: un raster a banda singola diventa 2D (y, x).
    chunks: es. 'auto' per caricarlo con dask in modo lazy."""
    da = rioxarray.open_rasterio(path, masked=masked, chunks=chunks)
    if squeeze_band and 'band' in da.dims and da.sizes['band'] == 1:
        da = da.squeeze('band', drop=True)
    if da.rio.crs is None:
        print(f"ATTENZIONE: {path} non ha un CRS definito")
    return da


def check_same_grid(stack, ref, name):
    """True se stack e ref hanno stesso CRS, dimensioni e trasformazione.
    Gli indici dei campi (get_field_idx) sono calcolati sulla griglia di ref:
    uno stack su un'altra griglia leggerebbe i pixel sbagliati senza dare errori."""
    issues = []
    s_crs, r_crs = stack.rio.crs, ref.rio.crs
    if s_crs is None or r_crs is None:
        issues.append(f"CRS mancante (stack: {s_crs}, mappa colture: {r_crs})")
    elif s_crs != r_crs:
        issues.append(f"CRS diverso: {s_crs} vs {r_crs}")
    if (stack.rio.height, stack.rio.width) != (ref.rio.height, ref.rio.width):
        issues.append(f"dimensioni diverse: {stack.rio.height}x{stack.rio.width} "
                      f"vs {ref.rio.height}x{ref.rio.width}")
    if not np.allclose(tuple(stack.rio.transform())[:6], tuple(ref.rio.transform())[:6]):
        issues.append(f"trasformazione diversa:\n      {stack.rio.transform()}\n      {ref.rio.transform()}")
    for msg in issues:
        print(f"  [{name}] {msg}")
    return not issues


def is_coarser_grid(path, ref, factor=1.5):
    """True se il raster in path ha pixel più grandi (di almeno factor) della griglia ref (mappa colture)."""
    with rasterio.open(path) as src:
        rx = abs(src.res[0])
    return rx > factor * abs(ref.rio.resolution()[0])


def prepare_stack(stack, name, ref, resampling=Resampling.bilinear, mask_zero=False):
    """Maschera gli zeri (se richiesto) e porta lo stack sulla griglia di ref.
    Gli zeri vanno mascherati PRIMA della riproiezione, altrimenti l'interpolazione
    mescola i pixel fuori copertura con quelli validi sul bordo.
    Resampling: bilinear per variabili continue, average se lo stack è molto più fine
    della mappa colture, nearest per maschere/classi."""
    if stack is None:
        return None
    if mask_zero:
        stack = stack.where(stack != 0)
    if check_same_grid(stack, ref, name):
        return stack
    if stack.rio.crs is None or ref.rio.crs is None:
        raise ValueError(f"[{name}] griglia diversa dalla mappa colture e CRS mancante: "
                         "impossibile riallineare")
    print(f"  [{name}] riproiezione sulla griglia della mappa colture ({resampling.name})")
    stack = stack.astype('float32').rio.write_nodata(np.nan, encoded=False)
    return stack.rio.reproject_match(ref, resampling=resampling, nodata=np.nan)


# ---------- Helper per il controllo incrociato SAOCOM vs Sentinel-1 ----------
def date_columns(df, exclude=('RASTER_ID', 'n_pixels')):
    """Colonne il cui nome è interpretabile come data (formato wide: una colonna per data)."""
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if pd.notna(pd.to_datetime(str(c), errors='coerce')):
            cols.append(c)
    return cols


def drop_empty_fields(df, label='', zero_is_empty=True):
    """Elimina i campi (righe) senza nessun valore valido nell'intera serie temporale.
    Con zero_is_empty=True anche gli 0 contano come dato mancante.
    Serve per i campi fuori dalla copertura dell'immagine (es. SAOCOM su metà dell'area)."""
    cols = date_columns(df)
    if not cols:
        return df
    vals = df[cols].apply(pd.to_numeric, errors='coerce')
    if zero_is_empty:
        vals = vals.mask(vals == 0)
    keep = vals.notna().any(axis=1)
    n_drop = int((~keep).sum())
    if n_drop:
        print(f"  {label}: {n_drop}/{len(df)} campi senza dati validi in tutta la serie, esclusi")
    return df[keep].copy()


def valid_fraction_per_field(field_indices, pixel_counts_dict, stack):
    """Frazione di pixel validi (non NaN) di ogni campo, per ogni data dello stack.
    Righe: RASTER_ID; colonne: date YYYYMMDD. Lo stack deve essere già sulla griglia
    della mappa colture (prepare_stack), altrimenti gli indici non corrispondono."""
    st = stack
    if 'band' in st.dims and st.sizes['band'] == 1:
        st = st.squeeze('band', drop=True)
    valid = np.isfinite(st.transpose('time', ...).values)          # (time, y, x)
    dates = pd.to_datetime(st['time'].values).strftime('%Y%m%d')
    rows = {}
    for fid, idx in field_indices.items():
        r, c = idx[-2], idx[-1]  # get_field_idx può restituire (band, riga, col) o (riga, col)
        rows[int(fid)] = valid[:, r, c].sum(axis=1) / pixel_counts_dict[fid]
    frac = pd.DataFrame.from_dict(rows, orient='index', columns=dates)
    # Più acquisizioni nello stesso giorno: si tiene la copertura migliore
    return frac.T.groupby(level=0).max().T


def mask_low_coverage(df, frac, min_frac, label=''):
    """Mette a NaN le medie per campo delle date in cui il campo è coperto meno di min_frac."""
    out = df.copy()
    f = frac.reindex(out['RASTER_ID'].values)
    n_masked, unmatched = 0, []
    for c in date_columns(out):
        d = pd.to_datetime(str(c)).strftime('%Y%m%d')
        if d not in f.columns:
            unmatched.append(c)
            continue
        low = (f[d].values < min_frac) & out[c].notna().values
        n_masked += int(low.sum())
        out.loc[low, c] = np.nan
    print(f"  {label}: {n_masked} valori campo/data con copertura < {min_frac:.0%} messi a NaN")
    if unmatched:
        print(f"  {label}: ATTENZIONE, {len(unmatched)} date senza corrispondenza nello stack "
              f"(es. {unmatched[:3]}): non controllate")
    return out


def to_long(df, value_name):
    """Da formato wide (RASTER_ID + colonne data) a long (RASTER_ID, Date datetime, valore)."""
    cols = date_columns(df)
    out = df.melt(id_vars=['RASTER_ID'], value_vars=cols, var_name='Date', value_name=value_name)
    out['Date'] = pd.to_datetime(out['Date'].astype(str))
    out[value_name] = pd.to_numeric(out[value_name], errors='coerce')
    out = normalize_raster_id(out)
    return out.dropna(subset=[value_name])


def match_nearest_dates(df_ref, col_ref, df_other, col_other, max_days):
    """Per ogni (campo, data) di df_ref cerca il valore di df_other più vicino nel tempo,
    entro max_days giorni. Le date di riferimento restano quelle di df_ref."""
    left = df_ref.sort_values('Date')
    right = df_other.rename(columns={'Date': 'Date_other'}).sort_values('Date_other')
    m = pd.merge_asof(left, right, left_on='Date', right_on='Date_other', by='RASTER_ID',
                      direction='nearest', tolerance=pd.Timedelta(days=max_days))
    m = m.dropna(subset=[col_ref, col_other])
    m['delta_days'] = (m['Date_other'] - m['Date']).dt.days
    return m


def s1_rons():
    """RON_S1 può essere una stringa ('D37') o una lista di orbite."""
    if RON_S1 is None:
        return []
    return [RON_S1] if isinstance(RON_S1, str) else list(RON_S1)


def s1_bpps_for(bpp_sao):
    """bpp Sentinel-1 da confrontare con un dato bpp SAOCOM, secondo BPP_S1_CROSSCHECK
    (None, numero, lista o dizionario {bpp_sao: bpp_s1 o lista}). Ritorna sempre una lista."""
    cfg = BPP_S1_CROSSCHECK
    if cfg is None:
        return [bpp_sao]
    if isinstance(cfg, dict):
        # confronto tollerante sui float (0.01 vs 0.010000001)
        for k, v in cfg.items():
            if np.isclose(float(k), float(bpp_sao)):
                cfg = v
                break
        else:
            print(f"  ATTENZIONE: bpp SAOCOM {bpp_sao} non presente in BPP_S1_CROSSCHECK: "
                  "controllo incrociato VWC saltato.")
            return []
    return list(cfg) if isinstance(cfg, (list, tuple)) else [cfg]


def s1_param_dir(key):
    """Cartella dei file per campo Sentinel-1 di un parametro SAR (vv, vhvv, ssm).
    Prima il nome attuale (con suffisso _S1), poi quello delle run più vecchie (senza suffisso)."""
    for d in (f'/home/rossi/VWC/{SITO}/fieldscale_{key}_S1', f'/home/rossi/VWC/{SITO}/fieldscale_{key}'):
        if os.path.isdir(d):
            return d
    return f'/home/rossi/VWC/{SITO}/fieldscale_{key}_S1'  # non esiste: serve solo per il messaggio


def load_s1_mean(d, prefix, anno, ron_s1, df_pixels, what):
    """Legge le medie per campo di Sentinel-1 già calcolate da una run con SENS='S1'."""
    orb, trk = parse_ron(ron_s1, 'S1')
    if not os.path.isdir(d):
        print(f"  ATTENZIONE: cartella S1 per {what} non trovata ({d}). "
              "Eseguire prima lo script con SENS='S1'.")
        return None
    try:
        g = load_fieldscale_group(d, prefix, anno, orb, trk)
    except Exception as e:
        print(f"  ATTENZIONE: impossibile leggere {what} S1 {ron_s1}: {e}")
        return None
    df, _ = clean_and_order_df(g['mean'], df_pixels)
    return normalize_raster_id(df)


def crosscheck_core(df_sao, df_s1, param, ron_sao, ron_s1, crop, out_dir, stats_dir,
                    file_tag, title_extra, s1_tag=''):
    """Confronto per campo SAOCOM vs Sentinel-1 di un parametro (VWC, VV, VHVV, SSM),
    accoppiando le acquisizioni più vicine nel tempo (entro MAX_DAYS_CROSSCHECK).
    s1_tag: suffisso aggiunto dopo l'orbita S1 nei nomi file (es. '_bpp_0.1' per il VWC),
    così confronti con bpp S1 diversi non si sovrascrivono.
    Salva density plot, grafici per data ed Excel; ritorna una riga di riassunto (o None)."""
    col_sao = f'{param}_SAO1_{ron_sao}'
    col_s1 = f'{param}_S1_{ron_s1}'
    sao_long = to_long(df_sao, col_sao)
    s1_long = to_long(df_s1, col_s1)
    label = CROSSCHECK_PARAMS.get(param, 'VWC SAR' if param == 'VWC' else param)

    # Backscatter: confronto in dB se entrambi i lati sono in scala lineare
    if CROSSCHECK_TO_DB and param in ('VV', 'VHVV') and len(sao_long) and len(s1_long):
        lin_sao = bool((sao_long[col_sao] > 0).all())
        lin_s1 = bool((s1_long[col_s1] > 0).all())
        if lin_sao and lin_s1:
            sao_long[col_sao] = 10 * np.log10(sao_long[col_sao])
            s1_long[col_s1] = 10 * np.log10(s1_long[col_s1])
            label = f'{label} [dB]'
        elif lin_sao != lin_s1:
            print(f"  ATTENZIONE: {param} sembra in scale diverse tra SAOCOM e S1 "
                  f"(lineare SAOCOM: {lin_sao}, lineare S1: {lin_s1}). Verificare le unità.")

    m = match_nearest_dates(sao_long, col_sao, s1_long, col_s1, MAX_DAYS_CROSSCHECK)
    print(f"  [{crop}/{ron_sao}] {param} SAOCOM vs S1 {ron_s1} ({title_extra}): {len(m)} coppie "
          f"(|dt| <= {MAX_DAYS_CROSSCHECK} giorni)")
    if len(m) < 3:
        return None

    prefix = f'crosscheck_{param}_{file_tag}_{ron_sao}_vs_S1_{ron_s1}{s1_tag}'
    xlabel = f'{label} - Sentinel-1 ({ron_s1})'
    ylabel = f'{label} - SAOCOM-1 ({ron_sao})'

    stats = density_plot_regression_no_outliers(
        m[col_s1], m[col_sao], xlabel=xlabel, ylabel=ylabel,
        title=f'{label} SAOCOM vs S1 - {title_extra}',
        out_path=os.path.join(out_dir, f'{prefix}.png'))

    # regression_by_date raggruppa per 'Date' (data SAOCOM) e la usa nel nome file
    m_date = m.copy()
    m_date['Date'] = m_date['Date'].dt.strftime('%Y%m%d')
    df_date = regression_by_date(
        m_date, col_s1, col_sao, xlabel=xlabel, ylabel=ylabel,
        out_dir=out_dir, out_prefix=f'{prefix}_date',
        title_prefix=f'{param} SAOCOM vs S1 {ron_s1}')

    with pd.ExcelWriter(os.path.join(stats_dir, f'{prefix}.xlsx')) as writer:
        m.to_excel(writer, sheet_name='coppie', index=False)
        df_date.to_excel(writer, sheet_name='per_data', index=False)

    row = dict(param=param, RON_S1=ron_s1, n_coppie=len(m), n_campi=m['RASTER_ID'].nunique(),
               dt_medio_giorni=m['delta_days'].abs().mean())
    if stats is not None:
        row.update(stats)
    return row


def save_crosscheck_summary(rows, stats_dir, filename, what):
    if rows:
        out_xlsx = os.path.join(stats_dir, filename)
        pd.DataFrame(rows).to_excel(out_xlsx, index=False)
        print(f"  Riassunto controllo incrociato salvato: {out_xlsx}")
    else:
        print(f"  ATTENZIONE: nessun confronto SAOCOM/S1 possibile per {what}.")


def crosscheck_sao_s1(df_mean_sao, ron_sao, crop, crop_for_filenames, anno, bpp_sao,
                      df_pixels, plot_dir, stats_dir, tag):
    """Confronto VWC SAOCOM (bpp_sao) vs Sentinel-1 per le orbite RON_S1.
    Il bpp di S1 è scelto indipendentemente tramite BPP_S1_CROSSCHECK (vedi s1_bpps_for)."""
    out_dir = os.path.join(plot_dir, 'crosscheck_S1')
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for ron_s1 in s1_rons():
        orb, trk = parse_ron(ron_s1, 'S1')
        for bpp_s1 in s1_bpps_for(bpp_sao):
            d = (f'/home/rossi/VWC/output_VWC{version}/{SITO}/'
                 f'fieldscale_{anno}_S1_{orb}{trk}_{bpp_s1}{version}')
            df_s1 = load_s1_mean(d, f'VWC_{crop_for_filenames}_bpp_{bpp_s1}_{TYPE}', anno, ron_s1,
                                 df_pixels, f'VWC bpp={bpp_s1}')
            if df_s1 is None or df_s1.empty:
                continue
            row = crosscheck_core(df_mean_sao, df_s1, 'VWC', ron_sao, ron_s1, crop, out_dir, stats_dir,
                                  file_tag=tag,
                                  title_extra=f'{crop} - bpp SAO={bpp_sao}, S1={bpp_s1}',
                                  s1_tag=f'_bpp_{bpp_s1}')
            if row is not None:
                row['bpp_SAO1'] = bpp_sao
                row['bpp_S1'] = bpp_s1
                rows.append(row)
    save_crosscheck_summary(rows, stats_dir, f'crosscheck_VWC_{tag}_{ron_sao}_vs_S1_riassunto.xlsx',
                            f'VWC {crop}/{ron_sao}/{bpp_sao}')


def crosscheck_sao_s1_params(sao_dfs, ron_sao, crop, crop_for_filenames, anno,
                             df_pixels, plot_dir, stats_dir):
    """Confronto SAOCOM vs Sentinel-1 dei parametri SAR (VV, VHVV, SSM), che non dipendono
    da bpp: si esegue una volta per RON. sao_dfs: {param: df medie per campo SAOCOM}."""
    out_dir = os.path.join(plot_dir, 'crosscheck_S1')
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for ron_s1 in s1_rons():
        for param, df_sao in sao_dfs.items():
            if df_sao is None or df_sao.empty:
                print(f"  [{crop}/{ron_sao}] {param} SAOCOM non disponibile: confronto saltato.")
                continue
            df_s1 = load_s1_mean(s1_param_dir(param.lower()), f'{param}_{crop_for_filenames}',
                                 anno, ron_s1, df_pixels, param)
            if df_s1 is None or df_s1.empty:
                continue
            row = crosscheck_core(df_sao, df_s1, param, ron_sao, ron_s1, crop, out_dir, stats_dir,
                                  file_tag=crop_for_filenames, title_extra=crop)
            if row is not None:
                rows.append(row)
    save_crosscheck_summary(rows, stats_dir,
                            f'crosscheck_SAR_{crop_for_filenames}_{ron_sao}_vs_S1_riassunto.xlsx',
                            f'VV/VHVV/SSM {crop}/{ron_sao}')


# ---------- Flag del main a scala di campo ----------
_FLAG_CACHE = {}
_FLAG_RUNS = {}
_OPT_COARSE = {}   # (ANNO, crop, TYPE) -> CWC S2 per campo sulla griglia grossolana del VWC   # coltura -> lista di (etichetta run, tabella Spearman), per la heatmap finale


def field_flag_maps(ANNO, ORBITA, TRACK, bpp, dates):
    """Mappe dei flag composte (ciclo prevalente per pixel) sulla griglia della mappa colture.
    In cache per (anno, orbita, bpp): si riusano per tutte le colture."""
    key = (ANNO, ORBITA, TRACK, bpp)
    if key in _FLAG_CACHE:
        return _FLAG_CACHE[key]
    _FLAG_CACHE[key] = None
    dir_rough = DIR_FLAG_MAPS.format(version=version, SITO=SITO, ANNO=ANNO, SENS=SENS,
                                     ORBITA=ORBITA, TRACK=TRACK)
    if not os.path.isdir(dir_rough):
        print(f"  [flag] cartella delle mappe dei flag non trovata: {dir_rough}. Salto.")
        return None
    sfx = '_SAO1' if SENS == 'SAO1' else ''
    dirs = [d.format(sfx=sfx, version=version, SITO=SITO) for d in DIRS_VWC_CYCLES]
    files = {c: uff.list_cycle_files(dirs, f'output_VWC_{SENS}_{ORBITA}{TRACK}_{bpp}_{ANNO}_cycle{c}')
             for c in (1, 2)}
    if not files[1] and not files[2]:
        print(f"  [flag] output VWC dei cicli non trovati per {ANNO} {ORBITA}{TRACK} bpp={bpp}. Salto.")
        return None
    dom, n1, n2, ref = uff.dominant_cycle(files, dates)
    maps, missing = uff.composite_flag_maps(dir_rough, SITO, bpp, dom)
    if missing:
        print(f"  [flag] mappe non trovate: {', '.join(missing)}")
    maps.update({'ciclo': dom.astype(np.float32), 'n_att_c1': n1.astype(np.float32),
                 'n_att_c2': n2.astype(np.float32)})
    maps = uff.to_grid(maps, ref, crop_grid)
    maps['ciclo'] = np.nan_to_num(maps['ciclo']).astype(np.int8)
    print(f"  [flag] {ANNO} {ORBITA}{TRACK} bpp={bpp}: pixel ciclo 1 {int((maps['ciclo'] == 1).sum())}, "
          f"ciclo 2 {int((maps['ciclo'] == 2).sum())}, nessun ciclo {int((maps['ciclo'] == 0).sum())}")
    _FLAG_CACHE[key] = maps
    return maps


def field_flag_analysis(maps, df_mean_VWC, VWC_stack, merged_df, df_corr, col_s2, col_sar,
                        tag, ORBITA, TRACK, plot_dir, stats_dir, title, crop_shape, ANNO, crop, run_label):
    """Tabella flag per campo + accordo con l'ottico, gruppi, test e figure (cartella plot_dir/flag)."""
    ids = set(df_mean_VWC['RASTER_ID'].astype(int))
    fi = {k: v for k, v in field_indices.items() if int(k) in ids}
    df_flag = uff.field_flag_table(fi, maps)
    frac_valid = valid_fraction_per_field(fi, pixel_counts_dict, VWC_stack)
    df_cov = uff.temporal_coverage(df_mean_VWC, frac_valid)
    df_acc = uff.accuracy_per_field(merged_df, col_s2, col_sar)
    corr = df_corr.copy()
    corr['RASTER_ID'] = corr['RASTER_ID'].astype(int)
    df = (df_flag.merge(df_cov, on='RASTER_ID', how='left')
          .merge(corr, on='RASTER_ID', how='left').merge(df_acc, on='RASTER_ID', how='left'))
    groups = uff.flag_groups(df)
    cmp = uff.compare_groups(df, groups)
    cmp_ref = uff.compare_to_reference(df, groups)
    sp = uff.spearman_table(df)
    out_xlsx = os.path.join(stats_dir, f'flag_per_campo_{tag}_{ORBITA}{TRACK}.xlsx')
    with pd.ExcelWriter(out_xlsx) as w:
        df.merge(groups, on='RASTER_ID', suffixes=('', '_grp')).to_excel(w, sheet_name='per_campo', index=False)
        cmp.to_excel(w, sheet_name='gruppi', index=False)
        cmp_ref.to_excel(w, sheet_name='vs_riferimento', index=False)
        sp.to_excel(w, sheet_name='spearman', index=False)
        pd.DataFrame(uff.LEGENDA, columns=['colonne', 'significato']).to_excel(w, sheet_name='legenda', index=False)
    uff.plot_flag_boxplots(df, groups, f'{plot_dir}/flag_vs_accordo_{tag}_{ORBITA}{TRACK}.png', title)
    # --- figure (una cartella per non affollare plot_dir) ---
    flag_dir = os.path.join(plot_dir, 'flag')
    os.makedirs(flag_dir, exist_ok=True)
    ftag = f'{tag}_{ORBITA}{TRACK}'
    figs = [
        ('serie per gruppo', lambda: uff.plot_group_timeseries(merged_df, df, groups, col_s2, col_sar, ANNO,
                                                               flag_dir, ftag)),
        ('foresta', lambda: uff.plot_forest(cmp_ref, f'{flag_dir}/foresta_{ftag}.png', title)),
        ('mappe', lambda: uff.plot_flag_maps(crop_shape, df, groups, f'{flag_dir}/mappe_flag_{ftag}.png', title)),
        ('dispersione', lambda: uff.plot_fraction_scatter(df, f'{flag_dir}/dispersione_quote_{ftag}.png', title)),
        ('heatmap', lambda: uff.plot_spearman_heatmap(sp, f'{flag_dir}/heatmap_spearman_{ftag}.png', title)),
    ]
    for name, fn in figs:
        try:
            fn()
        except Exception as e:
            print(f"ATTENZIONE: figura dei flag '{name}' non riuscita: {e}")
            traceback.print_exc()
        finally:
            plt.close('all')
    _FLAG_RUNS.setdefault(crop, []).append((run_label, sp))
    # riepilogo a schermo
    print(f"  [flag] {len(df)} campi: ciclo prevalente 1/2/nessuno = "
          f"{(df.ciclo_prevalente == 1).sum()}/{(df.ciclo_prevalente == 2).sum()}/{(df.ciclo_prevalente == 0).sum()}")
    for col, lab in [('a2v_ripiego', 'att2vol da ripiego'), ('a2v_nessuno', 'senza att2vol'),
                     ('rsrc_estesa', 'R da ricerca estesa'), ('rsrc_nessuna', 'senza R'),
                     ('start_med_scena', 'VWC iniziale = mediana di scena'),
                     ('n_vol_senza_att2vol_frac_px', 'classe volume senza att2vol'),
                     ('n_alpha2_mancante_frac_px', 'alpha2 mancante')]:
        if col in df:
            print(f"  [flag]   campi con >=50% pixel {lab}: {int((df[col] >= 0.5).sum())}")
    if 'frac_NaN_stagione' in df:
        print(f"  [flag]   campi con date NaN in stagione: {int((df['frac_NaN_stagione'] > 0).sum())}, "
              f"gap max mediano {df['gap_max_giorni'].median():.0f} gg")
    sig = cmp[(cmp.p_kruskal < 0.05) & cmp.nel_test].drop_duplicates(['flag', 'metrica'])
    if not sig.empty:
        print("  [flag]   differenze significative tra gruppi (Kruskal p<0.05): "
              + ", ".join(f"{f}/{m} (p={p:.3g})" for f, m, p in sig[['flag', 'metrica', 'p_kruskal']].values))
    else:
        print("  [flag]   nessuna differenza significativa tra gruppi (Kruskal p<0.05)")
    if not cmp_ref.empty:
        s_ref = cmp_ref[cmp_ref.p_holm < 0.05]
        print("  [flag]   gruppi diversi dal riferimento (Mann-Whitney, Holm p<0.05): "
              + (", ".join(f"{f}:{g} vs {r} {m} {d:+.2f}" for f, g, r, m, d in
                           s_ref[['flag', 'gruppo', 'riferimento', 'metrica', 'diff_mediana']].values) or "nessuno"))
    print(f"  [flag] salvati {out_xlsx}, flag_vs_accordo_{ftag}.png e le figure in {flag_dir}")
    return df


############################################
# ----------------- MAIN -------------------
############################################
sns.set_theme(style="whitegrid")
sens_label = SENS_LABEL[SENS]

for ANNO in ANNI:
    print(f"\n\n########## ANNO {ANNO} | SENSORE {sens_label} ##########")

    # Nomi distinti per non essere sovrascritti da get_filtered_data nel ciclo RON
    df_shape_crop, df_raster_crop = get_crop_data(DB_NAME, SITO, ANNO)
    crop_shape_master = gpd.read_file(df_shape_crop['filepath'].iloc[0])
    print(crop_shape_master['CROP'].unique())
    crop_raster_path = df_raster_crop['filepath'].iloc[0]
    crop_raster = open_raster(crop_raster_path)      # formato originale: usato da get_field_idx
    crop_grid = open_raster_xa(crop_raster_path)     # xarray: solo riferimento per la griglia
    print(f"Griglia mappa colture: {crop_grid.rio.height}x{crop_grid.rio.width}, "
          f"CRS {crop_grid.rio.crs}, risoluzione {crop_grid.rio.resolution()}")
    # Indici dei pixel di ogni campo: dipendono solo dalla mappa colture, si calcolano una volta
    field_indices, pixel_counts_dict = get_field_idx(crop_raster)
    print(f"Campi nella mappa colture: {len(field_indices)}")

    for crop in crops:
        print(f"\n\n===== INIZIO CROP: {crop} =====\n")
        try:
            crop_for_filenames = crop.replace(" ", "_")
            # Match letterale (no regex) e NaN trattati come False
            crop_shape = crop_shape_master[
                crop_shape_master['CROP'].str.contains(crop, regex=False, na=False)].copy()

            df_EASICROM = None
            use_easicrom = (SITO == 'ApulianTav' and crop == 'Winter cereals' and ANNO == 2022)

            if SITO == 'ApulianTav':
                # Conversione numerica e filtro sulla colonna convertita
                crop_shape['AREA'] = pd.to_numeric(crop_shape['AREA'], errors='coerce')
                crop_shape = crop_shape[crop_shape['AREA'] > 10000].copy()

                if use_easicrom:
                    # Solo i cereali hanno l'id EASICROM: si eliminano i campi senza id
                    crop_shape = crop_shape.dropna(subset=['id']).copy()
                    id_to_raster = dict(zip(crop_shape['id'], crop_shape['RASTER_ID']))
                    df_EASICROM = pd.read_excel(EASICROM_PATH).copy()  # copy: evita PerformanceWarning (frame frammentato)
                    df_EASICROM['RASTER_ID'] = df_EASICROM['id'].map(id_to_raster)
                    df_EASICROM = normalize_raster_id(df_EASICROM)

            elif SITO == 'Cologne':
                crop_shape = crop_shape[crop_shape['AREA_HA'] > 1].copy()

            if crop_shape.empty:
                print(f"ATTENZIONE: nessun campo per '{crop}' dopo i filtri. Salto.")
                continue

            # --- Dati ottici VWC (comuni a tutti i RON/bpp di questo crop) ---
            dir_vwc_opt_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vwc_opt'
            vwc_opt_stack = None
            if HAS_OPT:
                df_VWC_opt = dedup_dates(get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE,
                                                              ORBIT_S2, TRACK_S2, METHOD, CROP), f'[{crop}] VWC_opt')
                vwc_opt_stack = prepare_stack(load_stack_from_df(df_VWC_opt, "VWC_opt"),
                                              'VWC_opt', crop_grid)
                print(f"[{crop}] Date VWC_opt disponibili: {len(df_VWC_opt['date'].values)}")

                os.makedirs(dir_vwc_opt_fieldscale, exist_ok=True)
                get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vwc_opt_stack,
                                          dir_vwc_opt_fieldscale, f'VWC_opt_{crop_for_filenames}',
                                          ANNO, ORBIT_S2, TRACK_S2)
            else:
                print(f"[{crop}] {SITO}: nessun CWC S2 nel DB, solo grandezze SAR")


            for RON in RONs:
                print(f"\n----- CROP: {crop} | RON: {RON} ({sens_label}) -----")
                try:
                    ORBITA, TRACK = parse_ron(RON, SENS)

                    # df_shape/df_raster del SAR tenuti separati da quelli della mappa colture
                    df_vv, df_vh, _df_shape_sar, _df_raster_sar, df_SSM, df_inc, df_text = get_filtered_data(
                        DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)

                    df_vh_masked = None
                    df_ndvi = None
                    if SENS == 'S1':
                        df_vh_masked = get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED_VH_CLASS, SENS)
                        df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
                    elif SENS == 'SAO1':
                        # Nessuna maschera per SAOCOM. NDVI preso dalle date S1.
                        # VERIFICARE la firma: nel ramo S1 get_NDVI_data riceve anche ORBITA, TRACK e SENS.
                        # Il try evita che un errore sull'NDVI faccia saltare l'intero RON.
                        try:
                            df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, 'S1')
                            df_ndvi = df_ndvi.drop_duplicates(subset='date', keep='first').reset_index(drop=True)
                        except Exception as e:
                            print(f"ATTENZIONE: NDVI non disponibile per {crop}/{RON}: {e}")
                            df_ndvi = None

                    # Una riga per data (record ripetuti nel DB, date con due slice)
                    df_vv = dedup_dates(df_vv, f'[{crop}/{RON}] VV')
                    df_vh = dedup_dates(df_vh, f'[{crop}/{RON}] VH')
                    df_SSM = dedup_dates(df_SSM, f'[{crop}/{RON}] SSM')
                    df_vh_masked = dedup_dates(df_vh_masked, f'[{crop}/{RON}] Mask')
                    df_ndvi = dedup_dates(df_ndvi, f'[{crop}/{RON}] NDVI')

                    # Tutti gli stack vengono portati sulla griglia della mappa colture.
                    # VH e VV vanno allineati PRIMA del rapporto VH/VV.
                    vh_stack = prepare_stack(load_stack_from_df(df_vh, "VH"), f'VH {RON}',
                                             crop_grid, mask_zero=ZERO_AS_NODATA)
                    vv_stack = prepare_stack(load_stack_from_df(df_vv, "VV"), f'VV {RON}',
                                             crop_grid, mask_zero=ZERO_AS_NODATA)
                    # NB: rapporto valido se gli stack sono in scala LINEARE.
                    # Se sono in dB usare invece: vhvv_stack = vh_stack - vv_stack
                    # Gli stack sono xarray (dask): si usa .where per mantenere coordinate (time, x, y).
                    # inf (divisione per zero) e NaN diventano NaN.
                    vhvv_stack = vh_stack / vv_stack
                    vhvv_stack = vhvv_stack.where(np.isfinite(vhvv_stack))
                    masked_vh_stack = (prepare_stack(load_stack_from_df(df_vh_masked, 'Mask'), f'Mask {RON}',
                                                     crop_grid, resampling=Resampling.nearest)
                                       if df_vh_masked is not None and not df_vh_masked.empty else None)
                    if SENS == 'S1' and masked_vh_stack is None:
                        print(f"ATTENZIONE: nessuna mappa di classe VH (masked={MASKED_VH_CLASS}) per {crop}/{RON}: MASK saltata.")
                    # SSM opzionale: per alcune orbite (es. SAOCOM DS4) la query può essere vuota
                    has_ssm = df_SSM is not None and not df_SSM.empty
                    ssm_stack = (prepare_stack(load_stack_from_df(df_SSM, "SSM"), f'SSM {RON}',
                                               crop_grid, mask_zero=ZERO_AS_NODATA)
                                 if has_ssm else None)
                    if not has_ssm:
                        print(f"ATTENZIONE: SSM vuoto per {crop}/{RON}: SSM saltato.")

                    has_ndvi = df_ndvi is not None and not df_ndvi.empty
                    ndvi_stack = (prepare_stack(load_stack_from_df(df_ndvi, "NDVI"), f'NDVI {RON}', crop_grid)
                                  if has_ndvi else None)
                    if not has_ndvi:
                        print(f"ATTENZIONE: NDVI vuoto per {crop}/{RON}: NDVI saltato.")

                    dirs = {
                        'vv': f'/home/rossi/VWC/{SITO}/fieldscale_vv_{SENS}',
                        'vh': f'/home/rossi/VWC/{SITO}/fieldscale_vh_{SENS}',
                        'vhvv': f'/home/rossi/VWC/{SITO}/fieldscale_vhvv_{SENS}',
                        'ssm': f'/home/rossi/VWC/{SITO}/fieldscale_ssm_{SENS}',
                        'mask': f'/home/rossi/VWC/{SITO}/fieldscale_mask_{SENS}',
                        'ndvi': f'/home/rossi/VWC/{SITO}/fieldscale_ndvi_{SENS}',
                    }
                    for d in dirs.values():
                        os.makedirs(d, exist_ok=True)

                    for key, stack, prefix in [('vhvv', vhvv_stack, 'VHVV'), ('vh', vh_stack, 'VH'),
                                               ('vv', vv_stack, 'VV'), ('ssm', ssm_stack, 'SSM'),
                                               ('ndvi', ndvi_stack, 'NDVI'), ('mask', masked_vh_stack, 'MASK')]:
                        if stack is None:
                            continue
                        get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, stack,
                                                  dirs[key], f'{prefix}_{crop_for_filenames}', ANNO, ORBITA, TRACK)

                    # --- Caricamento e pulizia dei dati che NON dipendono da bpp (una volta per RON) ---
                    vwc_opt_g = (load_fieldscale_group(dir_vwc_opt_fieldscale, f'VWC_opt_{crop_for_filenames}',
                                                       ANNO, ORBIT_S2, TRACK_S2) if HAS_OPT else None)
                    vv_g = load_fieldscale_group(dirs['vv'], f'VV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
                    vhvv_g = load_fieldscale_group(dirs['vhvv'], f'VHVV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
                    vh_g = load_fieldscale_group(dirs['vh'], f'VH_{crop_for_filenames}', ANNO, ORBITA, TRACK)
                    ssm_g = (load_fieldscale_group(dirs['ssm'], f'SSM_{crop_for_filenames}', ANNO, ORBITA, TRACK)
                             if has_ssm else None)
                    ndvi_g = (load_fieldscale_group(dirs['ndvi'], f'NDVI_{crop_for_filenames}', ANNO, ORBITA, TRACK)
                              if has_ndvi else None)

                    df_pixels = vv_g['mean'][['RASTER_ID', 'n_pixels']].copy()

                    to_clean = {"VV": vv_g['mean'], "VHVV": vhvv_g['mean'], "VH": vh_g['mean']}
                    if HAS_OPT:
                        to_clean["VWC_opt"] = vwc_opt_g['mean']
                    if has_ssm:
                        to_clean["SSM"] = ssm_g['mean']
                    if has_ndvi:
                        to_clean["NDVI"] = ndvi_g['mean']

                    ron_dfs = {}
                    for name, df in to_clean.items():
                        cleaned, _ = clean_and_order_df(df, df_pixels)
                        cleaned = normalize_raster_id(cleaned)
                        if name != "VWC_opt":
                            # prodotti SAR: via i campi fuori dalla copertura dell'immagine
                            cleaned = drop_empty_fields(cleaned, label=f'[{crop}/{RON}] {name}',
                                                        zero_is_empty=ZERO_AS_NODATA)
                        ron_dfs[name] = cleaned
                        print(f"[{crop}/{RON}] {name}: {len(cleaned)} righe dopo il filtro n_pixels>5")

                    df_mean_VV = ron_dfs["VV"]
                    df_mean_VHVV = ron_dfs["VHVV"]
                    df_mean_SSM = ron_dfs.get("SSM")
                    df_mean_VWC_opt = ron_dfs.get("VWC_opt")
                    df_mean_VH = ron_dfs["VH"]
                    df_mean_NDVI = ron_dfs.get("NDVI")

                    plot_dir = f'/home/rossi/VWC/{SITO}/plots_{ANNO}_{ORBITA}{TRACK}{version}_{SENS}'
                    os.makedirs(plot_dir, exist_ok=True)
                    # Tutti i file Excel vanno nella sottocartella 'stats' dei grafici
                    stats_dir = os.path.join(plot_dir, 'stats')
                    os.makedirs(stats_dir, exist_ok=True)

                    # Statistiche EASICROM (indipendenti da bpp)
                    if df_EASICROM is not None:
                        save_stats(df_EASICROM,
                                   f'VWC_EASICROM_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}.xlsx',
                                   stats_dir, SITO)

                    # --- Statistiche + grafici interattivi indipendenti da bpp ---
                    if df_mean_VWC_opt is not None:
                        save_stats(df_mean_VWC_opt,
                                   f'VWC_opt_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx',
                                   stats_dir, SITO)
                        create_interactive_plot(df_mean_VWC_opt, param='CWC_S2',
                            out_dir=f'{plot_dir}/VWC_opt_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.html',
                            connect_gaps=True)

                    for param, df_p in [('VH', df_mean_VH), ('VHVV', df_mean_VHVV), ('SSM', df_mean_SSM)]:
                        if df_p is None:
                            continue
                        save_stats(df_p,
                                   f'{param}_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx',
                                   stats_dir, SITO)
                        create_interactive_plot(df_p, param=param,
                            out_dir=f'{plot_dir}/{param}_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')

                    if df_mean_NDVI is not None:
                        create_interactive_plot(df_mean_NDVI, param='NDVI',
                            out_dir=f'{plot_dir}/NDVI_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')

                    ############################################
                    # --- CONTROLLO INCROCIATO SAOCOM/S1: VV, VHVV, SSM ---
                    ############################################
                    # Non dipendono da bpp: una volta per RON, prima del ciclo bpp
                    if SENS == 'SAO1':
                        try:
                            crosscheck_sao_s1_params(
                                {'VV': df_mean_VV, 'VHVV': df_mean_VHVV, 'SSM': df_mean_SSM},
                                RON, crop, crop_for_filenames, ANNO, df_pixels, plot_dir, stats_dir)
                        except Exception as e:
                            print(f"ERRORE nel controllo incrociato VV/VHVV/SSM ({crop}/{RON}): {e}")
                            traceback.print_exc()
                        finally:
                            plt.close('all')

                    for bpp in bpp_list:
                        print(f"\n--- CROP: {crop} | RON: {RON} | bpp: {bpp} ---")
                        try:
                            df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE,
                                                  ORBITA, TRACK, bpp, SENS, V, TYPE)
                            if df_VWC is None or df_VWC.empty:
                                print(f"[SKIP] nessuna mappa VWC {TYPE} V{V} per {ANNO} {RON} bpp={bpp}")
                                continue
                            df_VWC = dedup_dates(df_VWC, f'[{crop}/{RON}/{bpp}] VWC')
                            vwc_ref = df_VWC['filepath'].iloc[0]
                            if is_coarser_grid(vwc_ref, crop_grid):
                                # VWC più grossolano della mappa colture (es. 250m_sm_avg): niente interpolazione
                                # del VWC, si portano gli indici dei campi sulla sua griglia (nearest = sottopixel
                                # centrale) e lo stack resta com'è
                                crop_raster_VWC, pix_VWC = crop_raster_to_grid(crop_raster_path, vwc_ref)
                                fi_VWC, pc_VWC = get_field_idx(crop_raster_VWC)
                                VWC_raw = load_stack_from_df(df_VWC, "VWC")
                            else:
                                # 0 -> NaN (se ZERO_AS_NODATA) e poi allineamento alla mappa colture:
                                # i pixel fuori copertura non devono entrare nella media dei campi sul bordo
                                pix_VWC = None
                                fi_VWC, pc_VWC = field_indices, pixel_counts_dict
                                VWC_raw = prepare_stack(load_stack_from_df(df_VWC, "VWC"),
                                                        f'VWC {RON} bpp={bpp}', crop_grid, mask_zero=False)
                            if ZERO_AS_NODATA:
                                # Copertura per data dal VV (stesso RON): 0 fuori strisciata = nodata, 0 dentro = VWC nulla
                                spatial = [d for d in vv_stack.dims if d != 'time']
                                footprint = np.isfinite(vv_stack).any('time')                      # copertura generale
                                vv_al = vv_stack.reindex(time=VWC_raw.time, method='nearest',
                                                        tolerance=pd.Timedelta('1D'))
                                has_date = np.isfinite(vv_al).any(spatial)                         # data VV disponibile?
                                cov = xr.where(has_date, np.isfinite(vv_al), footprint)            # se manca, footprint generale
                                if pix_VWC is not None:   # VWC grossolano: copertura portata sulla sua griglia
                                    cov = (cov.astype('float32').rio.write_crs(vv_stack.rio.crs)
                                              .rio.reproject_match(VWC_raw, resampling=Resampling.nearest) > 0.5)
                                VWC_stack = VWC_raw.where(cov)
                            else:
                                VWC_stack = VWC_raw
                            dir_vwc_fieldscale = (f'/home/rossi/VWC/output_VWC{version}/{SITO}/'
                                                  f'fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}')
                            os.makedirs(dir_vwc_fieldscale, exist_ok=True)
                            vwc_prefix = f'VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}'
                            if pix_VWC is not None:
                                pix_VWC.to_excel(f"{dir_vwc_fieldscale}/{vwc_prefix}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx",
                                                 index=False)
                            get_field_scale_info_fast(fi_VWC, pc_VWC, crop_shape, VWC_stack,
                                                      dir_vwc_fieldscale, vwc_prefix, ANNO, ORBITA, TRACK,
                                                      vwc_max=VWC_MAX, vwc_filter=FILTER_VWC)
                            # Riepilogo dei pixel con VWC > VWC_MAX (contati anche se non filtrati)
                            ov = pd.read_excel(f"{dir_vwc_fieldscale}/{vwc_prefix}_overmax_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                            ov_vals = ov[date_columns(ov)].apply(pd.to_numeric, errors='coerce')
                            n_fd = int((ov_vals > 0).sum().sum())
                            if n_fd:
                                per_data = (ov_vals > 0).sum()
                                print(f"[{crop}/{RON}/{bpp}] VWC > {VWC_MAX} kg/m2: {int(ov_vals.sum().sum())} pixel in "
                                      f"{n_fd} campo-date, {int((ov_vals > 0).any(axis=1).sum())} campi "
                                      f"({'esclusi dalle medie' if FILTER_VWC else 'inclusi nelle medie'}); date con più campi: "
                                      + ", ".join(f"{d} ({n})" for d, n in per_data.sort_values(ascending=False).head(5).items() if n))
                            else:
                                print(f"[{crop}/{RON}/{bpp}] nessun pixel con VWC > {VWC_MAX} kg/m2")

                            vwc_g = load_fieldscale_group(dir_vwc_fieldscale, vwc_prefix, ANNO, ORBITA, TRACK)
                            if pix_VWC is not None:
                                # Selezione dei campi (n_pixels > 5) sui pixel della mappa colture, come con
                                # TYPE='merged': stessi campi nei due casi. I campi senza pixel sulla griglia
                                # grossolana hanno solo NaN e vengono tolti da drop_empty_fields.
                                for _k in ('mean', 'stds'):
                                    vwc_g[_k]['n_pixels'] = vwc_g[_k]['RASTER_ID'].map(
                                        {int(k): v for k, v in pixel_counts_dict.items()}).fillna(0).astype(int)
                            df_mean_VWC, _ = clean_and_order_df(vwc_g['mean'], df_pixels)
                            df_stds_VWC, _ = clean_and_order_df(vwc_g['stds'], df_pixels)
                            df_mean_VWC = normalize_raster_id(df_mean_VWC)
                            df_stds_VWC = normalize_raster_id(df_stds_VWC)
                            # Date in cui il campo è coperto solo in parte: media non affidabile -> NaN
                            if CHECK_COVERAGE:
                                frac_valid = valid_fraction_per_field(fi_VWC, pc_VWC, VWC_stack)
                                df_mean_VWC = mask_low_coverage(df_mean_VWC, frac_valid, MIN_VALID_FRACTION,
                                                                label=f'[{crop}/{RON}/{bpp}] VWC')
                            # Campi con VWC sempre nullo (fuori copertura): esclusi da tutte le analisi
                            df_mean_VWC = drop_empty_fields(df_mean_VWC, label=f'[{crop}/{RON}/{bpp}] VWC',
                                                            zero_is_empty=ZERO_AS_NODATA)
                            df_stds_VWC = df_stds_VWC[df_stds_VWC['RASTER_ID'].isin(df_mean_VWC['RASTER_ID'])].copy()
                            if df_mean_VWC.empty:
                                print(f"ATTENZIONE: nessun campo con VWC valido per {crop}/{RON}/{bpp}. Salto.")
                                continue
                            print(f"[{crop}/{RON}/{bpp}] VWC_mean: {len(df_mean_VWC)} righe dopo il filtro n_pixels>5")

                            tag = f'{crop_for_filenames}_bpp_{bpp}_{TYPE}'  # bpp sempre nel nome file

                            # --- CWC S2 alla stessa risoluzione del VWC SAR ---
                            # 250 m: media 3x3 come per il SAR (downsampling_stack) ed estrazione con gli
                            # stessi indici del VWC; a 100 m resta df_mean_VWC_opt
                            df_opt_cmp = df_mean_VWC_opt
                            if pix_VWC is not None and HAS_OPT:
                                _k = (ANNO, crop, TYPE)
                                if _k not in _OPT_COARSE:
                                    opt_c, _ = stack_to_vwc_grid(vwc_opt_stack, vwc_ref)
                                    _pfx = f'VWC_opt_{crop_for_filenames}_{TYPE}'
                                    get_field_scale_info_fast(fi_VWC, pc_VWC, crop_shape, opt_c,
                                                              dir_vwc_opt_fieldscale, _pfx, ANNO, ORBIT_S2, TRACK_S2)
                                    _g = load_fieldscale_group(dir_vwc_opt_fieldscale, _pfx, ANNO, ORBIT_S2, TRACK_S2)['mean']
                                    _g['n_pixels'] = _g['RASTER_ID'].map(
                                        {int(k): v for k, v in pixel_counts_dict.items()}).fillna(0).astype(int)
                                    _g, _ = clean_and_order_df(_g, df_pixels)
                                    _OPT_COARSE[_k] = normalize_raster_id(_g)
                                    print(f"[{crop}] CWC S2 aggregato sulla griglia del VWC {TYPE}: "
                                          f"{_OPT_COARSE[_k].shape[0]} campi")
                                df_opt_cmp = _OPT_COARSE[_k]

                            # --- EASICROM filtrato sui campi usati (definito PRIMA dei violin) ---
                            df_EASICROM_f = None
                            if use_easicrom and df_EASICROM is not None:
                                ids_used = df_mean_VWC['RASTER_ID'].values
                                df_EASICROM_f = df_EASICROM[df_EASICROM['RASTER_ID'].isin(ids_used)].copy()

                            # --- Statistiche + grafici interattivi VWC SAR ---
                            save_stats(df_mean_VWC,
                                       f'VWC_{tag}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx',
                                       stats_dir, SITO)
                            create_interactive_plot(df_mean_VWC, param='VWC',
                                out_dir=f'{plot_dir}/VWC_{tag}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}{version}.html')

                            # --- Violin plots ---
                            create_violin_plot(df_mean_VV, param='VV', crop=crop, RON=RON, bpp=bpp, anno=ANNO,
                                out_dir=f'{plot_dir}/VV_violin_{tag}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                            create_violin_plot(df_mean_VH, param='VH', crop=crop, RON=RON, bpp=bpp, anno=ANNO,
                                out_dir=f'{plot_dir}/VH_violin_{tag}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                            create_violin_plot(df_mean_VHVV, param='VHVV', crop=crop, RON=RON, bpp=bpp, anno=ANNO,
                                out_dir=f'{plot_dir}/VHVV_violin_{tag}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')

                            violin_vwc_path = f'{plot_dir}/VWC_violin_{tag}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html'
                            fig_viol = None
                            try:
                                # VWC SAR come base, VWC ottico sovrapposto
                                fig_viol = create_violin_plot(
                                    df_mean_VWC, param='VWC_mean', crop=crop, RON=RON, bpp=bpp, anno=ANNO,
                                    out_dir=violin_vwc_path)
                                if df_opt_cmp is not None:
                                    hold_on_violin_plot(fig_viol, df_opt_cmp, param='CWC_S2',
                                        crop=crop, RON=RON, bpp=bpp, anno=ANNO, out_dir=violin_vwc_path)
                            except Exception as e:
                                print(f"ERRORE nel violin VWC/VWC_opt ({crop}/{RON}/{bpp}): {e}")
                                traceback.print_exc()

                            if fig_viol is not None and df_EASICROM_f is not None and not df_EASICROM_f.empty:
                                try:
                                    hold_on_violin_plot(fig_viol, df_EASICROM_f, param='VWC_EASICROM',
                                        crop=crop, RON=RON, bpp=bpp, anno=ANNO,
                                        out_dir=violin_vwc_path.replace('.html', '_EASICROM_LAI_FORCING.html'))
                                except Exception as e:
                                    print(f"ERRORE nel violin EASICROM ({crop}/{RON}/{bpp}): {e}")
                                    traceback.print_exc()

                            ############################################
                            # ------------ PROXY FROM NDWI -------------
                            ############################################
                            col_sar = f'VWC_{ORBITA}{TRACK}'
                            col_s2 = f'VWC_{ORBIT_S2}{TRACK_S2}'
                            if df_opt_cmp is not None:
                                print(f"[{crop}/{RON}/{bpp}] righe VWC: {len(df_mean_VWC)} | righe CWC S2: {len(df_opt_cmp)}")

                                # Copie: interpolate_vwc_dates può modificare gli input (es. RASTER_ID -> str)
                                df_interp, date_cols_i = interpolate_vwc_dates(df_mean_VWC.copy(), df_opt_cmp.copy())
                                df_interp = normalize_raster_id(df_interp)
                                print(f"[{crop}/{RON}/{bpp}] righe df_interp (VWC_opt interpolato su date VWC): {len(df_interp)}")

                                df_mean_VWC_melt = normalize_date_col(df_mean_VWC.melt(
                                    id_vars=['RASTER_ID'], value_vars=date_cols_i,
                                    var_name='Date', value_name=col_sar))
                                df_interp_melt = normalize_date_col(df_interp.melt(
                                    id_vars=['RASTER_ID'], value_vars=date_cols_i,
                                    var_name='Date', value_name=col_s2))

                                # Chiavi dello stesso tipo su entrambi i lati prima del merge
                                df_mean_VWC_melt = normalize_raster_id(df_mean_VWC_melt)
                                df_interp_melt = normalize_raster_id(df_interp_melt)
                                merged_df = pd.merge(df_mean_VWC_melt, df_interp_melt, on=['RASTER_ID', 'Date'])

                                if DEBUG:
                                    for name, d in [(SENS, df_mean_VWC_melt), ('S2', df_interp_melt), ('merged', merged_df)]:
                                        n_dup = d.duplicated(['RASTER_ID', 'Date']).sum()
                                        print(f"{name}: {len(d)} righe | duplicati (RASTER_ID, Date): {n_dup}")
                                    per_data = merged_df.groupby('Date').agg(n_righe=('RASTER_ID', 'size'),
                                                                            n_campi=('RASTER_ID', 'nunique'))
                                    print(per_data[per_data['n_righe'] != per_data['n_campi']])  # date con duplicati
                                    print(f"campi in crop_shape: {crop_shape['RASTER_ID'].nunique()}")
                                    print(f"VWC SAR == 0: {(merged_df[col_sar] == 0).sum()}")

                                merged_df = merged_df.dropna(subset=[col_sar, col_s2])
                                print(f"[{crop}/{RON}/{bpp}] righe merged_df dopo merge+dropna: {len(merged_df)}")

                            else:
                                merged_df = pd.DataFrame(columns=['RASTER_ID', 'Date', col_sar, col_s2])

                            if df_opt_cmp is None:
                                print(f"[{crop}/{RON}/{bpp}] nessun CWC S2: confronto VWC-CWC saltato")
                            elif merged_df.empty:
                                print(f"ATTENZIONE: nessuna sovrapposizione dati VWC/VWC_opt per {crop}/{RON}/{bpp}. "
                                      "Salto lo scatter/density plot per questa combinazione.")
                                # --- Diagnostica: perché il merge è vuoto? ---
                                print(f"  date comuni (date_cols_i): {len(date_cols_i)} -> {list(date_cols_i)[:5]}")
                                print(f"  date {SENS} (melt): {df_mean_VWC_melt['Date'].unique()[:5]}")
                                print(f"  date S2 (melt): {df_interp_melt['Date'].unique()[:5]}")
                                ids_sar = set(df_mean_VWC_melt['RASTER_ID'])
                                ids_s2 = set(df_interp_melt['RASTER_ID'])
                                print(f"  RASTER_ID {SENS}: {len(ids_sar)} | S2: {len(ids_s2)} | in comune: {len(ids_sar & ids_s2)}")
                                print(f"  valori non-NaN {SENS}: {df_mean_VWC_melt[col_sar].notna().sum()} | "
                                      f"S2: {df_interp_melt[col_s2].notna().sum()}")
                            else:
                                # Stessi assi in tutti i grafici: x = VWC ottico (riferimento), y = VWC SAR
                                scatter_by_field(
                                    merged_df, col_s2, col_sar,
                                    xlabel=f'CWC ottico interpolato - Sentinel-2 ({ORBIT_S2}{TRACK_S2})',
                                    ylabel=f'VWC SAR - {sens_label} ({ORBITA}{TRACK})',
                                    title=f'Confronto VWC per campo - {crop} - {RON} - bpp={bpp}',
                                    out_path=f'{plot_dir}/scatter_{tag}_{ORBITA}{TRACK}_{ORBIT_S2}{TRACK_S2}.png')

                                density_plot_regression_no_outliers(
                                    merged_df[col_s2], merged_df[col_sar],
                                    xlabel=f'CWC optical - Sentinel-2 ({ORBIT_S2}{TRACK_S2})',
                                    ylabel=f'VWC SAR - {sens_label} ({ORBITA}{TRACK})',
                                    title='Density Plot VWC con Regressione Lineare (tutti i campi)',
                                    out_path=f'{plot_dir}/regression_{tag}_{ORBITA}{TRACK}_{ORBIT_S2}{TRACK_S2}.png'
                                )
                                df_corr = correlation_per_field(merged_df, col_s2, col_sar)
                                # VERIFICARE: se summarize_field_correlations accetta le soglie come argomenti,
                                # passarle qui (es. r_threshold=R_THRESHOLD, p_threshold=P_THRESHOLD),
                                # altrimenti usa i suoi valori di default.
                                df_summary, df_good = summarize_field_correlations(df_corr)
                                print(df_summary)

                                out_corr_path = os.path.join(stats_dir, f'correlazioni_per_campo_{tag}_{ORBITA}{TRACK}.xlsx')
                                with pd.ExcelWriter(out_corr_path) as writer:
                                    df_corr.to_excel(writer, sheet_name='per_campo', index=False)
                                    df_summary.to_excel(writer, sheet_name='riassunto', index=False)

                                print(f"[{crop}/{RON}/{bpp}] {df_summary['n_campi_buona_corr'].iloc[0]}/"
                                      f"{df_summary['n_campi_validi'].iloc[0]} campi con buona correlazione "
                                      f"(|r|>={R_THRESHOLD}, p<{P_THRESHOLD})")

                                # --- Flag del main a scala di campo (solo segnalazione) ---
                                if FIELD_FLAGS and TYPE == 'merged':
                                    try:
                                        dates_an = pd.to_datetime(df_VWC['date']).dt.strftime('%Y%m%d').tolist()
                                        fmaps = field_flag_maps(ANNO, ORBITA, TRACK, bpp, dates_an)
                                        if fmaps is not None:
                                            field_flag_analysis(
                                                fmaps, df_mean_VWC, VWC_stack, merged_df, df_corr, col_s2, col_sar,
                                                tag, ORBITA, TRACK, plot_dir, stats_dir,
                                                f'Flag e accordo VWC {sens_label} - CWC S2 - {crop} - {RON} - bpp={bpp}',
                                                crop_shape, ANNO, crop, f'{ANNO} {RON} b{bpp}')
                                    except Exception as e:
                                        print(f"ATTENZIONE: analisi dei flag fallita per {crop}/{RON}/{bpp}: {e}")
                                        traceback.print_exc()

                                # --- Mappa correlazione (r con segno: negativo=rosso, positivo=verde) ---
                                plot_field_metric_map(
                                    crop_shape, df_corr,
                                    value_col='r', p_col='p_value', p_threshold=P_THRESHOLD,
                                    cmap='RdYlGn', vmin=-1, vmax=1, cbar_label='R',
                                    title=f'R VWC {sens_label} - CWC S2 - {crop} - {RON} - bpp={bpp}',
                                    out_path=f'{plot_dir}/correlation_map_{tag}_{ORBITA}{TRACK}.png'
                                )

                                # --- Mappa RMSE per campo (basso=verde, alto=rosso) ---
                                rmse_max = df_corr['rmse'].quantile(0.95)  # robusto a outlier estremi
                                if pd.notna(rmse_max) and rmse_max > 0:
                                    plot_field_metric_map(
                                        crop_shape, df_corr,
                                        value_col='rmse', p_col=None,
                                        cmap='RdYlGn_r', vmin=0, vmax=rmse_max, cbar_label='RMSE [kg/m^2]',
                                        title=f'RMSE VWC {sens_label} - CWC Sentinel-2 - {crop} - {RON} - bpp={bpp}',
                                        out_path=f'{plot_dir}/rmse_map_{tag}_{ORBITA}{TRACK}.png'
                                    )
                                else:
                                    print(f"ATTENZIONE: RMSE non disponibile per {crop}/{RON}/{bpp}, mappa saltata.")

                                df_date_summary = regression_by_date(
                                    merged_df, col_s2, col_sar,
                                    xlabel=f'CWC optical - Sentinel-2 ({ORBIT_S2}{TRACK_S2})',
                                    ylabel=f'VWC SAR - {sens_label} ({ORBITA}{TRACK})',
                                    out_dir=plot_dir,
                                    out_prefix=f'regression_date_{tag}_{ORBITA}{TRACK}_{ORBIT_S2}{TRACK_S2}',
                                    title_prefix=f'VWC {SENS} vs CWC S2'
                                )
                                df_date_summary.to_excel(
                                    f'{stats_dir}/regression_by_date_{tag}_{ORBITA}{TRACK}_{ORBIT_S2}{TRACK_S2}.xlsx',
                                    index=False)
                                print(df_date_summary[['date', 'n_points', 'slope', 'r_value', 'rmse']])

                            ############################################
                            # ------- CONTROLLO INCROCIATO SAOCOM/S1 ----
                            ############################################
                            # bpp = bpp SAOCOM; i bpp S1 vengono da BPP_S1_CROSSCHECK
                            if SENS == 'SAO1':
                                try:
                                    crosscheck_sao_s1(df_mean_VWC.copy(), RON, crop, crop_for_filenames, ANNO, bpp,
                                                      df_pixels, plot_dir, stats_dir, tag)
                                except Exception as e:
                                    print(f"ERRORE nel controllo incrociato SAOCOM/S1 ({crop}/{RON}/{bpp}): {e}")
                                    traceback.print_exc()

                            ############################################
                            # --------------- EASICROM -----------------
                            ############################################
                            if df_EASICROM_f is not None and not df_EASICROM_f.empty:
                                df_interp_E, date_cols_E = interpolate_vwc_dates(df_mean_VWC.copy(), df_EASICROM_f.copy())
                                df_interp_E = normalize_raster_id(df_interp_E)

                                df_mean_VWC_melt_E = normalize_date_col(df_mean_VWC.melt(
                                    id_vars=['RASTER_ID'], value_vars=date_cols_E,
                                    var_name='Date', value_name=col_sar))
                                df_interp_E_melt = normalize_date_col(df_interp_E.melt(
                                    id_vars=['RASTER_ID'], value_vars=date_cols_E,
                                    var_name='Date', value_name='VWC_EASICROM'))

                                df_mean_VWC_melt_E = normalize_raster_id(df_mean_VWC_melt_E)
                                df_interp_E_melt = normalize_raster_id(df_interp_E_melt)
                                merged_df_E = pd.merge(df_mean_VWC_melt_E, df_interp_E_melt, on=['RASTER_ID', 'Date'])
                                merged_df_E = merged_df_E.dropna(subset=[col_sar, 'VWC_EASICROM'])
                                print(f"[{crop}/{RON}/{bpp}] righe merged_df EASICROM: {len(merged_df_E)}")

                                if merged_df_E.empty:
                                    print(f"ATTENZIONE: nessuna sovrapposizione VWC/EASICROM per {crop}/{RON}/{bpp}. Salto.")
                                else:
                                    scatter_by_field(
                                        merged_df_E, 'VWC_EASICROM', col_sar,
                                        xlabel='VWC EASICROM (interpolato)',
                                        ylabel=f'VWC SAR - {sens_label} ({ORBITA}{TRACK})',
                                        title=f'Confronto VWC SAR vs EASICROM - {crop} - {RON} - bpp={bpp}',
                                        out_path=f'{plot_dir}/scatter_{tag}_{ORBITA}{TRACK}_EASICROM_LAI_forcing.png',
                                        figsize=(8, 8))

                                    # Stessa regressione (senza outlier) usata per S2
                                    density_plot_regression_no_outliers(
                                        merged_df_E['VWC_EASICROM'], merged_df_E[col_sar],
                                        xlabel='VWC EASICROM',
                                        ylabel=f'VWC SAR - {sens_label} ({ORBITA}{TRACK})',
                                        title='Density Plot VWC con Regressione Lineare (tutti i campi)',
                                        out_path=f'{plot_dir}/regression_{tag}_{ORBITA}{TRACK}_EASICROM_LAI_forcing.png'
                                    )

                        except Exception as e:
                            print(f"ERRORE durante bpp={bpp} per {crop}/{RON}: {e}")
                            traceback.print_exc()
                            continue
                        finally:
                            plt.close('all')  # sicurezza: nessuna figura matplotlib resta aperta

                except Exception as e:
                    print(f"ERRORE durante RON={RON} per {crop}: {e}")
                    traceback.print_exc()
                    continue

        except Exception as e:
            print(f"ERRORE durante l'elaborazione del crop '{crop}': {e}")
            traceback.print_exc()
            continue

        print(f"\n===== FINE CROP: {crop} =====\n")

# Chiusura esplicita degli stack (dask/rasterio) ancora in memoria: senza, all'uscita di Python
# compaiono decine di "Error in sys.excepthook" vuoti (innocui, ma confondono il log)
# --- Riepilogo dei flag su tutti i run (anni x orbite x bpp): heatmap di Spearman per metrica ---
if _FLAG_RUNS:
    dir_flag_sum = f'/home/rossi/VWC/{SITO}/flag_riepilogo{version}_{SENS}'
    os.makedirs(dir_flag_sum, exist_ok=True)
    for _crop, _runs in _FLAG_RUNS.items():
        _cf = _crop.replace(' ', '_')
        _all = []
        for _m in ['bias', 'r', 'rmsd_rel', 'rmsd']:
            try:
                _a = uff.plot_runs_heatmap(_runs, _m, f'{dir_flag_sum}/heatmap_run_{_cf}_{_m}.png',
                                           f'Flag vs accordo VWC SAR - CWC S2 - {_crop} - {len(_runs)} run')
                plt.close('all')
            except Exception as e:
                print(f"ATTENZIONE: heatmap riepilogo {_crop}/{_m} non riuscita: {e}")
        _tab = pd.concat([sp.assign(run=lab) for lab, sp in _runs if sp is not None and not sp.empty],
                         ignore_index=True) if _runs else pd.DataFrame()
        if not _tab.empty:
            _tab.to_excel(f'{dir_flag_sum}/spearman_tutti_i_run_{_cf}.xlsx', index=False)
        print(f"[flag] riepilogo {_crop}: {len(_runs)} run, figure e tabella in {dir_flag_sum}")

import gc
for _n in [n for n, v in list(globals().items()) if isinstance(v, (xr.DataArray, xr.Dataset))]:
    del globals()[_n]
gc.collect()
