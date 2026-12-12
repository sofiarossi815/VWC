import os
import re
import sys
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.stats import pearsonr
from scipy.stats import t
import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator
from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *


############################################
# --------------- FUNZIONI -----------------
############################################

def match_sar_insitu(s_sar, df_biom, tolerance, value_name, field_id):
    """
    Abbina ogni data SAR (indice di s_sar in formato 'YYYYMMDD') alla misura in situ
    più vicina entro `tolerance`. df_biom deve avere le colonne 'date' e 'biom_value'.
    Ritorna: Field_ID, date_sar, <value_name>, date_biom, biom_value, days_difference.
    """
    cols = ['Field_ID', 'date_sar', value_name, 'date_biom', 'biom_value', 'days_difference']
    s = pd.to_numeric(s_sar, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty or df_biom is None or df_biom.empty:
        return pd.DataFrame(columns=cols)
    left = pd.DataFrame({'date': pd.to_datetime(s.index.astype(str), format='%Y%m%d', errors='coerce'),
                         value_name: s.values}).dropna(subset=['date']).sort_values('date')
    left['date'] = left['date'].astype('datetime64[ns]')
    right = df_biom[['date', 'biom_value']].copy()
    right['biom_value'] = pd.to_numeric(right['biom_value'], errors='coerce')
    right['date'] = pd.to_datetime(right['date'], errors='coerce')
    right = right.dropna().sort_values('date')
    right['date'] = right['date'].astype('datetime64[ns]')
    right['date_biom'] = right['date']
    if left.empty or right.empty:
        return pd.DataFrame(columns=cols)
    m = pd.merge_asof(left, right, on='date', direction='nearest', tolerance=tolerance).dropna(subset=['biom_value'])
    m = m.rename(columns={'date': 'date_sar'})
    m['days_difference'] = (m['date_sar'] - m['date_biom']).dt.days.abs()
    m['Field_ID'] = str(field_id)
    return m[cols]


def polygon_pixel_indices(df_ref, field_shape, all_touched=False, buffer_m=0.0,
                          min_pixels=1, export_path=None):
    """
    Calcola, per ogni poligono di field_shape (colonna 'id'), gli indici (righe, colonne)
    dei pixel della griglia del primo raster di df_ref['filepath'].
    Ogni poligono è rasterizzato separatamente, quindi poligoni sovrapposti
    (es. avg_field che contiene STR, AZ e WW) non si "rubano" pixel a vicenda.

    all_touched : False = solo pixel con il centro dentro il poligono;
                  True  = tutti i pixel toccati dal bordo (più pixel, ma con bordo misto).
    buffer_m    : buffer in metri applicato al poligono (negativo = escludo i bordi).
    min_pixels  : se con la regola scelta un poligono ha meno pixel di così,
                  si riprova con all_touched=True (utile per i poligoni molto piccoli).
    export_path : se indicato, salva i pixel come quadrati (.gpkg) per controllarli in QGIS.

    Ritorna: field_indices {id: (righe, colonne)}, pixel_counts {id: n}, shape della griglia.
    """
    from rasterio.features import geometry_mask
    from shapely.geometry import box

    with rasterio.open(df_ref['filepath'].iloc[0]) as src:
        transform, shape, crs = src.transform, (src.height, src.width), src.crs

    shp = field_shape.to_crs(crs) if field_shape.crs != crs else field_shape.copy()
    if buffer_m != 0:
        if shp.crs.is_geographic:
            utm = shp.estimate_utm_crs()
            shp = shp.to_crs(utm)
            shp['geometry'] = shp.buffer(buffer_m)
            shp = shp.to_crs(crs)
        else:
            shp['geometry'] = shp.buffer(buffer_m)

    field_indices, pixel_counts, pix_polys = {}, {}, []
    for _, row in shp.iterrows():
        id_, geom = row['id'], row.geometry
        if geom is None or geom.is_empty:
            continue
        touched = all_touched
        mask = geometry_mask([geom], out_shape=shape, transform=transform, invert=True, all_touched=touched)
        if mask.sum() < min_pixels and not touched:
            touched = True
            mask = geometry_mask([geom], out_shape=shape, transform=transform, invert=True, all_touched=True)
        idx = np.where(mask)
        if idx[0].size == 0:
            print(f"  campo id {id_}: nessun pixel nella griglia")
            continue
        field_indices[id_] = idx
        pixel_counts[id_] = int(idx[0].size)
        print(f"  campo id {id_} ({row.get('name', '')}): {idx[0].size} pixel"
              f"{' (all_touched)' if touched else ''}")
        if export_path:
            for r, c in zip(*idx):
                x0, y0 = transform * (c, r)
                x1, y1 = transform * (c + 1, r + 1)
                pix_polys.append({'id': id_, 'name': row.get('name', ''), 'row': int(r), 'col': int(c),
                                  'geometry': box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))})

    if export_path and pix_polys:
        gpd.GeoDataFrame(pix_polys, crs=crs).to_file(export_path, driver='GPKG')
        print(f"  pixel salvati in {export_path}")
    return field_indices, pixel_counts, shape


def polygon_get_field_scale_info(df_ref, field_shape, stack, out_dir, param, ANNO, ORBITA, TRACK,
                                 all_touched=False, buffer_m=0.0, min_pixels=1, export_pixels=False):
    """
    Come SARAGRI_get_field_scale_info_fast, ma i pixel di ogni campo si ricavano
    direttamente dai poligoni (nessun raster della coltura).
    df_ref : DataFrame con 'filepath' dei raster sulla stessa griglia di `stack`
             (df_vh per le grandezze S1, df_VWC_opt per l'ottico).
    Salva {param}_{mean|stds|nan|invalid}_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx
    con colonne: id, n_pixels, YYYYMMDD...
    """
    print(f"Estrazione {param} a scala di campo dai poligoni...")
    export_path = f'{out_dir}/pixels_{param}_{ANNO}_{ORBITA}{TRACK}.gpkg' if export_pixels else None
    field_indices, pixel_counts, grid_shape = polygon_pixel_indices(
        df_ref, field_shape, all_touched=all_touched, buffer_m=buffer_m,
        min_pixels=min_pixels, export_path=export_path)

    # Purezza: quota dell'area di ogni pixel che cade nel poligono (a 250 m i pixel sono spesso misti)
    from shapely.geometry import box
    with rasterio.open(df_ref['filepath'].iloc[0]) as src:
        tr, crs = src.transform, src.crs
    shp = field_shape.to_crs(crs) if field_shape.crs != crs else field_shape
    pur = []
    for id_, geom in zip(shp['id'], shp.geometry):
        idx = field_indices.get(id_)
        if idx is None:
            pur.append({'id': id_, 'n_pixels': 0, 'purezza_media': np.nan, 'purezza_min': np.nan})
            continue
        fr = []
        for r, c in zip(*idx):
            x0, y0 = tr * (c, r)
            x1, y1 = tr * (c + 1, r + 1)
            px = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            fr.append(px.intersection(geom).area / px.area)
        pur.append({'id': id_, 'n_pixels': len(fr), 'purezza_media': float(np.mean(fr)),
                    'purezza_min': float(np.min(fr))})
    df_pur = pd.DataFrame(pur)
    df_pur.to_excel(f'{out_dir}/{param}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx', index=False)
    print(f"  {param}: purezza media dei pixel {df_pur['purezza_media'].round(2).tolist()}")

    stack_shape = stack.isel(time=0).shape
    if tuple(stack_shape) != tuple(grid_shape):
        raise ValueError(f"{param}: la griglia dello stack {stack_shape} è diversa da quella "
                         f"del raster di riferimento {grid_shape}")

    ids = list(field_shape['id'])
    dates = [pd.to_datetime(tt).strftime('%Y%m%d') for tt in stack.time.values]
    results = {'mean': [], 'stds': [], 'nan': [], 'invalid': []}

    for ti in range(len(stack.time)):
        curr = np.asarray(stack.isel(time=ti).values, dtype=float)
        d = {k: [] for k in results}
        for id_ in ids:
            idx = field_indices.get(id_)
            if idx is None:
                for k in d:
                    d[k].append(np.nan)
                continue
            vals = curr[idx]
            is_nan = np.isnan(vals)
            is_invalid = np.isinf(vals) | (vals < 0)
            ok = vals[~(is_nan | is_invalid)]
            d['mean'].append(np.mean(ok) if ok.size else np.nan)
            d['stds'].append(np.std(ok) if ok.size else np.nan)
            d['nan'].append(int(is_nan.sum()))
            d['invalid'].append(int(is_invalid.sum()))
        for k in results:
            results[k].append(d[k])

    n_pixels = [pixel_counts.get(i, 0) for i in ids]
    for key, data in results.items():
        df = pd.DataFrame(np.array(data, dtype=float).T, columns=dates)
        df.insert(0, 'n_pixels', n_pixels)
        df.insert(0, 'id', ids)
        df.to_excel(f'{out_dir}/{param}_{key}_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx', index=False)
    return pixel_counts


def valid_xy(x, y, yerr=None):
    """Tiene solo le date con valore valido, così la linea non si spezza dove manca la stima."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if yerr is None:
        return x[ok], y[ok]
    return x[ok], y[ok], np.asarray(yerr, dtype=float)[ok]


def nearest_unique(lista, cols):
    """Concatena i match e tiene, per ogni misura in situ, solo la data SAR più vicina."""
    lista = [d for d in lista if d is not None and not d.empty]
    df = pd.concat(lista, ignore_index=True) if lista else pd.DataFrame(columns=cols)
    return (df.sort_values('days_difference')
              .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
              .sort_values(['Field_ID', cols[1]])
              .reset_index(drop=True))


def save_vhvv_regression(lista, out_path):
    """Coppie VH/VV - in situ (data SAR più vicina), con VH/VV in dB, salvate in Excel."""
    cols = ['Field_ID', 'date_sar', 'VHVV', 'date_biom', 'biom_value', 'days_difference']
    df = nearest_unique(lista, cols)
    v = pd.to_numeric(df['VHVV'], errors='coerce')
    df['VHVV_dB'] = 10 * np.log10(v.where(v > 0))
    df.to_excel(out_path, index=False)
    print(f"Salvate {len(df)} coppie VH/VV - in situ in {out_path}")
    return df


def add_bias_rmse(stats_text, x, y, unit='kg/m²'):
    """Aggiunge al testo bias (y - x, stimato - in situ) e RMSE, calcolati sugli stessi punti di calc_stats_std (outlier esclusi)."""
    diff = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
    diff = diff[np.isfinite(diff)]
    bias = np.mean(diff)
    rmse = np.sqrt(np.mean(diff**2))
    return f"{str(stats_text).rstrip()}\nBias = {bias:.2f} {unit}\n"


def load_insitu_tomato(path, value_col, std_col, drop_no_wet):
    """
    Legge il file SMARTIES (una riga per data e campo) e restituisce
    un DataFrame con colonne: field, Date_dt, VWC_avg, VWC_std.
    drop_no_wet=True scarta le date senza biomassa fresca (VWC non misurato direttamente).
    """
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df['field'] = df['field'].astype(str).str.strip()
    df['Date_dt'] = pd.to_datetime(df['data']).dt.normalize()
    if drop_no_wet and 'Plant_Weat_Biomass_Avg_kg_m2' in df.columns:
        scartate = df[df['Plant_Weat_Biomass_Avg_kg_m2'].isna() & df[value_col].notna()]
        if not scartate.empty:
            print(f"{os.path.basename(path)}: scartate {len(scartate)} righe senza biomassa fresca:\n"
                  f"{scartate[['field', 'data', value_col]].to_string(index=False)}")
        df = df[df['Plant_Weat_Biomass_Avg_kg_m2'].notna()]
    out = df[['field', 'Date_dt', value_col, std_col]].rename(columns={value_col: 'VWC_avg', std_col: 'VWC_std'})
    out['VWC_avg'] = pd.to_numeric(out['VWC_avg'], errors='coerce')
    return out.dropna(subset=['VWC_avg']).sort_values(['field', 'Date_dt']).reset_index(drop=True)


############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
SENS = 'S1'
POL = 'VV'
RONs = ['A146', 'D124', 'A44']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.1]
TYPE = '250m_sm_avg'
V = 18
version = f'_V{V}'

ORBIT_S2 = "U"
TRACK_S2 = "0"
METHOD = "Val"
CROP_OPT = "all"

CROP = 'TOMATO'

# Mesi letti dal DB e mesi usati nell'analisi (pomodoro: trapianto mag, raccolta set)
M_INIZIO = 4
M_FINE = 9
mese_inizio = 5
mese_fine = 9
DATA_FINE = '0920'     # ultima data inclusa (MMDD): fino al 20 settembre

# Colonna in situ da confrontare
INSITU_COL = 'Plant_VWC_Avg_kg_m2'
INSITU_STD_COL = 'Plant_VWC_Std_kg_m2'
# 2021: il 27/07 e l'11/08 c'è solo la biomassa secca, il valore di Plant_VWC (~0.3-0.5)
# non è coerente con le date vicine (~3): True = le escludo
DROP_NO_WET = True

# Tolleranza per l'abbinamento "nearest" SAR - in situ
t_days = '5 days'

# --- Impostazioni tipografiche comuni a tutti i plot ---
FS = 20
FW = 'bold'

# --- Stile degli scatter multi-anno (uguale nello script delle regressioni cumulate) ---
FS_TICK = 24                # font delle etichette dei tick
FIT_LW = 3                  # spessore della retta di regressione
TICK_STEP_X = 1             # passo dei tick sull'asse x [kg/m²]
TICK_STEP_Y = 1             # passo dei tick sull'asse y [kg/m²]
TEXT_BBOX = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='white')
AX_COLOR = '0.8'            # cornice e griglia grigio chiaro (come lo stile whitegrid di seaborn)
FIG_SIZE = (8, 8)        # larghezza, altezza [pollici] degli scatter multi-anno
VWC_MAX = 4
# Stessi limiti su x e y (stesse unità): testo e legenda sono fuori dagli assi, la fascia oltre VWC_MAX non serve più
AX_XLIM = (-0.2, VWC_MAX + 0.5)
AX_YLIM = (-0.2, VWC_MAX + 0.5)
# Stesso carattere in tutti gli script (Arial se installato, altrimenti DejaVu Sans)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']

############################################
# ----------------- INPUTS -----------------
############################################

BASE = "/home/rossi/VWC/ISAFORM_2021_2022"

field_shape_all = gpd.read_file(f'{BASE}/Pomodoro_ISAFORM/Pomodoro_ISAFORM.shp')
field_shape_all['name'] = field_shape_all['name'].astype(str).str.strip()
field_shape_all['ANNO'] = field_shape_all['ANNO'].astype(int)


# Per ogni anno: campi del shapefile da usare e file in situ
# (nel 2022 si usa solo il poligono avg_field, unione di STR, AZ e WW)
CAMPAGNE = {
    2021: {'fields': ['STR', 'WW'],   'insitu': f'{BASE}/SMARTIES_2021.xlsx'},
    2022: {'fields': ['avg_field'],   'insitu': f'{BASE}/SMARTIES_2022.xlsx'},
}

# Estrazione dai poligoni (nessun raster della coltura)
ALL_TOUCHED = False    # False: solo pixel col centro nel poligono; True: anche i pixel di bordo
BUFFER_M = 0.0         # buffer sui poligoni in metri (negativo = escludo i bordi)
MIN_PIXELS = 3         # sotto questa soglia il campo viene ri-estratto con all_touched=True
EXPORT_PIXELS = True   # salva i pixel usati in .gpkg per controllarli in QGIS
EXTRACT_KW = dict(all_touched=ALL_TOUCHED, buffer_m=BUFFER_M, min_pixels=MIN_PIXELS)

out_fig = f"{BASE}/figures{version}"
os.makedirs(out_fig, exist_ok=True)

tolleranza_giorni = pd.Timedelta(t_days)

# Coppie SAR - in situ di tutti gli anni, per lo scatter multi-anno finale
ALL_REGR = []

for ANNO, conf in CAMPAGNE.items():

    # ---- Poligoni dei campi dell'anno: id numerico progressivo + nome ----
    crop_shape = field_shape_all[(field_shape_all['ANNO'] == ANNO) &
                                 (field_shape_all['name'].isin(conf['fields']))].copy()
    crop_shape = crop_shape.reset_index(drop=True)
    crop_shape['id'] = np.arange(1, len(crop_shape) + 1)
    ID_TO_NAME = dict(zip(crop_shape['id'], crop_shape['name']))
    print(f"\n===== {ANNO}: campi {ID_TO_NAME} =====")

    # ---- In situ ----
    biom_crop = load_insitu_tomato(conf['insitu'], INSITU_COL, INSITU_STD_COL, DROP_NO_WET)
    biom_crop = biom_crop[biom_crop['field'].isin(conf['fields'])]

    # --- Dati VWC ottici (comuni, non dipendono da RON/bpp) ---
    df_VWC_opt = get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBIT_S2, TRACK_S2, METHOD, CROP_OPT)
    VWC_opt_stack = load_stack_from_df(df_VWC_opt, "VWC_opt")
    out_dir_vwc_opt = f"{BASE}/fieldscale_vwc_opt_{ANNO}"
    os.makedirs(out_dir_vwc_opt, exist_ok=True)
    polygon_get_field_scale_info(df_VWC_opt, crop_shape, VWC_opt_stack, out_dir_vwc_opt, "VWC_opt", ANNO, ORBIT_S2, TRACK_S2,
                                 export_pixels=EXPORT_PIXELS, **EXTRACT_KW)

    # Coppie in situ - SAR di tutte le orbite/bpp dell'anno (per il riepilogo finale)
    OPT_PARAM = {}   # TYPE -> nome del file del CWC S2 sulla griglia del VWC SAR
    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        for bpp in bpp_list:
            ############################################
            # ----------------- OUTPUTS -----------------
            ############################################
            out_dir_VWC = f"{BASE}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}"
            os.makedirs(out_dir_VWC, exist_ok=True)
            out_dir = f"{BASE}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}"
            os.makedirs(out_dir, exist_ok=True)
            tag = f"{ANNO}_{ORBITA}{TRACK}"

            ############################################
            # -------------- PROCESSING ----------------
            ############################################
            df_VWC =get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, TYPE)
            if df_VWC is None or df_VWC.empty:
                print(f"[SKIP] nessuna mappa VWC {TYPE} V{V} nel DB per {ANNO} {ORBITA}{TRACK} bpp={bpp}")
                continue
            VWC_stack = load_stack_from_df(df_VWC, "VWC")
            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
            df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
            df_alpha2 = concat_and_dedup(df_prec=df_alpha2)
            df_SSM = concat_and_dedup(df_prec = df_SSM)
            vh_stack = load_stack_from_df(df_vh, "VH")
            vv_stack = load_stack_from_df(df_vv, "VV")
            alpha2_stack = load_stack_from_df(df_alpha2, "alpha2")
            vhvv_stack = vh_stack / vv_stack
            ssm_stack = load_stack_from_df(df_SSM, "SSM")

            # CWC S2 alla stessa risoluzione del VWC SAR (250 m: media 3x3 come per il SAR), una volta per anno
            if TYPE not in OPT_PARAM:
                opt_c, opt_agg = stack_to_vwc_grid(VWC_opt_stack, df_VWC['filepath'].iloc[0])
                OPT_PARAM[TYPE] = f"VWC_opt_{TYPE}" if opt_agg else "VWC_opt"
                if opt_agg:
                    polygon_get_field_scale_info(df_VWC, crop_shape, opt_c, out_dir_vwc_opt, OPT_PARAM[TYPE], ANNO, ORBIT_S2, TRACK_S2, **EXTRACT_KW)
            opt_param = OPT_PARAM[TYPE]
            # Griglia del VWC (250 m o 100 m secondo TYPE): pixel col centro nel poligono = nearest sugli indici
            polygon_get_field_scale_info(df_VWC, crop_shape, VWC_stack, out_dir_VWC, f"VWC_{bpp}_{TYPE}", ANNO, ORBITA, TRACK,
                                         export_pixels=EXPORT_PIXELS, **EXTRACT_KW)
            for st, nm in [(vhvv_stack, "VHVV"), (vv_stack, "VV"), (ssm_stack, "SSM"),
                           (vh_stack, "VH"), (alpha2_stack, "alpha2")]:
                polygon_get_field_scale_info(df_vh, crop_shape, st, out_dir, nm, ANNO, ORBITA, TRACK, **EXTRACT_KW)

            ############################################
            # ----------- RESULTS ANALYSIS -------------
            ############################################
            df_mean_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_mean_fieldscale_{tag}.xlsx")
            df_stds_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_stds_fieldscale_{tag}.xlsx")
            df_nan_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_nan_fieldscale_{tag}.xlsx")
            df_invalid_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_invalid_fieldscale_{tag}.xlsx")
            df_mean_VV = pd.read_excel(f"{out_dir}/VV_mean_fieldscale_{tag}.xlsx")
            df_mean_VHVV = pd.read_excel(f"{out_dir}/VHVV_mean_fieldscale_{tag}.xlsx")
            df_mean_SSM = pd.read_excel(f"{out_dir}/SSM_mean_fieldscale_{tag}.xlsx")
            df_mean_alpha2 = pd.read_excel(f"{out_dir}/alpha2_mean_fieldscale_{tag}.xlsx")
            df_mean_VWC_opt = pd.read_excel(f"{out_dir_vwc_opt}/{opt_param}_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")

            df_pixels = df_mean_VV[['id', 'n_pixels']].copy()

            dataframes = {
                "VWC_mean": df_mean_VWC,
                "VWC_std": df_stds_VWC,
                "VV": df_mean_VV,
                "VHVV": df_mean_VHVV,
                "SSM": df_mean_SSM,
                "alpha2": df_mean_alpha2,
                "VWC_inv": df_invalid_VWC,
                "VWC_nan": df_nan_VWC
            }

            # 1. Intersezione temporale (solo le date presenti in tutti i dataframe)
            date_sets = []
            for df in dataframes.values():
                date_sets.append({str(c) for c in df.columns if str(c).isdigit() and len(str(c)) == 8})
            sorted_common_dates = sorted(set.intersection(*date_sets))
            new_order = ['id'] + sorted_common_dates + ['n_pixels']

            # 2. Allineamento strutturale dei DataFrame
            final_dfs = {}
            for name, df in dataframes.items():
                df = df.loc[:, ~df.columns.astype(str).str.contains('^Unnamed')]
                if 'n_pixels' not in df.columns:
                    df = df.merge(df_pixels, on='id', how='left')
                df.columns = [str(c) if str(c).isdigit() and len(str(c)) == 8 else c for c in df.columns]
                final_dfs[name] = df[new_order]

            df_mean_VWC = final_dfs["VWC_mean"]
            df_stds_VWC = final_dfs["VWC_std"]
            df_nan_VWC = final_dfs["VWC_nan"]
            df_invalid_VWC = final_dfs["VWC_inv"]
            df_mean_VV = final_dfs["VV"]
            df_mean_VHVV = final_dfs["VHVV"]
            df_mean_SSM = final_dfs["SSM"]
            df_mean_alpha2 = final_dfs["alpha2"]

            # Date nel periodo colturale, in ordine cronologico
            date_cols_filtered_sorted = sorted(d for d in sorted_common_dates
                                               if mese_inizio <= int(d[4:6]) <= mese_fine and d <= f'{ANNO}{DATA_FINE}')
            date_axis_datetime = pd.to_datetime(date_cols_filtered_sorted, format='%Y%m%d')
            date_cols_array = np.array(date_cols_filtered_sorted)
            print(f"{tag} bpp {bpp}: {len(date_cols_filtered_sorted)} date SAR tra i mesi {mese_inizio} e {mese_fine}")

            # ------------------------------------------------------------------
            # Correlazione VWC stimato - VH/VV, anche parziale rispetto a SSM
            # ------------------------------------------------------------------
            risultati_ssm = []
            risultati_avanzati = []
            for i in range(df_mean_VWC.shape[0]):
                id_ = df_mean_VWC['id'].iloc[i]
                n_pix = df_mean_VWC['n_pixels'].iloc[i]
                vwc = df_mean_VWC[date_cols_filtered_sorted].iloc[i].values.astype(float)
                vhvv = df_mean_VHVV[date_cols_filtered_sorted].iloc[i].values.astype(float)
                ssm = df_mean_SSM[date_cols_filtered_sorted].iloc[i].values.astype(float)

                mask = ~np.isnan(vwc) & np.isfinite(vhvv) & ~np.isnan(ssm)
                vwc_f, vhvv_f, ssm_f, date_f = vwc[mask], vhvv[mask], ssm[mask], date_cols_array[mask]

                if len(vwc_f) > 3:
                    r_vwc_vhvv, p_vwc_vhvv = pearsonr(vwc_f, vhvv_f)
                    r_vwc_ssm, p_vwc_ssm = pearsonr(vwc_f, ssm_f)
                    r_vhvv_ssm, p_vhvv_ssm = pearsonr(vhvv_f, ssm_f)

                    numeratore = r_vwc_vhvv - (r_vwc_ssm * r_vhvv_ssm)
                    denominatore = np.sqrt((1 - r_vwc_ssm**2) * (1 - r_vhvv_ssm**2))
                    corr_parziale, p_parziale = np.nan, np.nan
                    if denominatore != 0:
                        corr_parziale = numeratore / denominatore
                        df_stats = len(vwc_f) - 2 - 1
                        if df_stats > 0 and not np.isnan(corr_parziale) and abs(corr_parziale) < 1.0:
                            t_stat = corr_parziale * np.sqrt(df_stats / (1 - corr_parziale**2))
                            p_parziale = 2 * t.sf(np.abs(t_stat), df_stats)

                    if r_vwc_vhvv < 0.2:
                        risultato = analizza_dinamiche_complesse(vwc_f, vhvv_f, date_f, id_, visualizza_isteresi=False)
                        if risultato is not None:
                            risultati_avanzati.append(risultato)

                    risultati_ssm.append({
                        'RASTER_ID': id_, 'field': ID_TO_NAME.get(id_, id_),
                        'n_dates': len(vwc_f),
                        'corr_standard': r_vwc_vhvv, 'p_standard': p_vwc_vhvv,
                        'corr_parziale': corr_parziale, 'p_parziale': p_parziale,
                        'corr_suolo': r_vhvv_ssm, 'p_suolo': p_vhvv_ssm,
                        'n_pixels': n_pix
                    })

            pd.DataFrame(risultati_avanzati).to_excel(f'{out_dir}/VWC_VHVV_avanzato_correlation_results_{tag}_{TYPE}.xlsx', index=False)
            pd.DataFrame(risultati_ssm).to_excel(f'{out_dir}/VWC_VHVV_correlation_results_{tag}_{TYPE}.xlsx', index=False)

            df_interp_opt, date_cols_opt = interpolate_vwc_dates(df_mean_VWC, df_mean_VWC_opt, id_col='id')

            # ------------------------------------------------------------------
            # Match SAR - in situ "nearest" -> data_for_regression.xlsx
            # ------------------------------------------------------------------
            COLS_REGR = ['Field_ID', 'date_vwc', 'VWC', 'date_biom', 'biom_value', 'days_difference']
            lista_risultati = []
            lista_vhvv = []
            for i in range(df_mean_VWC.shape[0]):
                id_current = df_mean_VWC['id'].iloc[i]
                field_name = ID_TO_NAME[id_current]
                df_b = (biom_crop[biom_crop['field'] == field_name]
                        .rename(columns={'Date_dt': 'date', 'VWC_avg': 'biom_value'})[['date', 'biom_value']]
                        .dropna().sort_values('date'))
                if df_b.empty:
                    continue

                lista_vhvv.append(match_sar_insitu(df_mean_VHVV.iloc[i][date_cols_filtered_sorted], df_b,
                                                   tolleranza_giorni, 'VHVV', field_name))
                m = match_sar_insitu(df_mean_VWC.iloc[i][date_cols_filtered_sorted], df_b,
                                     tolleranza_giorni, 'VWC', field_name)
                lista_risultati.append(m.rename(columns={'date_sar': 'date_vwc'}))

            df_regr = nearest_unique(lista_risultati, COLS_REGR)
            df_regr['year'] = ANNO
            df_regr['RON'] = f'{ORBITA}{TRACK}'
            df_regr['bpp'] = bpp
            # Purezza dei pixel del campo sulla griglia del VWC (solo informativa)
            _pix = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") if os.path.exists(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") else None
            df_regr = add_purity(df_regr, 'Field_ID', _pix, {v: k for k, v in ID_TO_NAME.items()})
            df_regr.to_excel(f'{out_dir_VWC}/data_for_regression_{TYPE}.xlsx', index=False)
            ALL_REGR.append(df_regr)
            save_vhvv_regression(lista_vhvv, f'{out_dir_VWC}/data_for_regression_VHVV.xlsx')
            print(f"POMODORO {tag} bpp {bpp}: {len(df_regr)} coppie SAR-in situ entro {t_days}")

            # Scatter VWC stimato vs in situ (coppie nearest, tutti i campi dell'anno)
            if len(df_regr) > 2:
                xr_ = df_regr['biom_value'].values.astype(float)
                yr_ = df_regr['VWC'].values.astype(float)
                x, y, x_out, y_out, x_line, y_line, stats_text_n = calc_stats_std(xr_, yr_)
                fig_n, ax_n = plt.subplots(1, 1, figsize=[8, 8])
                for fname, g in df_regr.groupby('Field_ID'):
                    ax_n.scatter(g['biom_value'], g['VWC'], s=80, label=fname)
                ax_n.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
                gmax = np.nanmax([xr_.max(), yr_.max()]) + 0.5
                ax_n.plot([0, gmax], [0, gmax], color='gray', lw=1)
                ax_n.set_xlim([0, gmax]); ax_n.set_ylim([0, gmax])
                ax_n.set_xlabel(f'in situ VWC [kg/m²] (±{tolleranza_giorni.days} d)', fontsize=FS, fontweight=FW)
                ax_n.set_ylabel('retrieved VWC [kg/m²]', fontsize=FS, fontweight=FW)
                ax_n.text(0.05, 0.95, stats_text_n, transform=ax_n.transAxes, fontsize=FS - 6,
                          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                ax_n.tick_params(axis='both', labelsize=FS)
                ax_n.legend(loc='lower right', prop={'weight': FW, 'size': FS - 6})
                fig_n.suptitle(f'{CROP} {ANNO} - bpp: {bpp} - {ORBITA}{TRACK}', fontsize=FS, fontweight=FW, y=0.96)
                fig_n.savefig(f'{out_fig}/regress_nearest_{CROP}_{ANNO}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png', bbox_inches='tight')
                plt.close(fig_n)

            # ------------------------------------------------------------------
            # Regressione VWC ottico (interpolato) vs VWC S1
            # ------------------------------------------------------------------
            df_vwc_opt_melt = df_interp_opt.melt(id_vars=['id'], value_vars=date_cols_opt, var_name='date_str', value_name='VWC_opt')
            df_vwc_s1_melt = df_mean_VWC.melt(id_vars=['id'], value_vars=date_cols_opt, var_name='date_str', value_name='VWC_S1')
            merged_opt_s1 = pd.merge(df_vwc_s1_melt, df_vwc_opt_melt, on=['id', 'date_str'])
            merged_opt_s1[['VWC_opt', 'VWC_S1']] = merged_opt_s1[['VWC_opt', 'VWC_S1']].apply(pd.to_numeric, errors='coerce')
            merged_opt_s1 = merged_opt_s1.dropna(subset=['VWC_S1', 'VWC_opt'])
            if len(merged_opt_s1) > 2:
                density_plot_regression(
                    merged_opt_s1['VWC_opt'], merged_opt_s1['VWC_S1'],
                    xlabel='CWC ottico (S2, interpolato su date S1)', ylabel='VWC SAR (S1)',
                    title=f'{CROP} {ANNO} - CWC ottico (S2) vs VWC SAR - bpp {bpp} - {ORBITA}{TRACK}',
                    out_path=f'{out_fig}/regress_VWC_opt_vs_S1_{CROP}_{ANNO}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png')
            else:
                print(f"ATTENZIONE: nessuna sovrapposizione VWC_opt/VWC_S1 per {tag} bpp={bpp}.")

            # ------------------------------------------------------------------
            # Grafici per campo
            # ------------------------------------------------------------------
            VHVV_stacked = []
            VWC_inter_stacked = []
            for i in range(df_mean_VWC.shape[0]):
                id_current = df_mean_VWC['id'].iloc[i]
                field_name = ID_TO_NAME[id_current]
                n_pix = df_mean_VWC['n_pixels'].iloc[i]
                titolo = f'{CROP} {ANNO} - Field: {field_name} - bpp: {bpp} - {ORBITA}{TRACK}'
                suff = f'{CROP}_{ANNO}_{field_name}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}'

                biom_id = biom_crop[biom_crop['field'] == field_name].sort_values('Date_dt')

                # ----- In situ interpolato sulle date SAR (solo all'interno del periodo misurato) -----
                sentinel_dates = date_axis_datetime.normalize()
                if not biom_id.empty:
                    s_b = biom_id.set_index('Date_dt')['VWC_avg']
                    nuovo_indice = s_b.index.union(sentinel_dates).sort_values()
                    VWC_inter = (s_b.reindex(nuovo_indice).interpolate(method='time', limit_area='inside')
                                    .loc[sentinel_dates].values.astype(float))
                else:
                    VWC_inter = np.full(len(sentinel_dates), np.nan)

                VWC_retr = df_mean_VWC[date_cols_filtered_sorted].iloc[i].values.astype(float)

                # ---- Regressione VWC stimato vs in situ interpolato ----
                valid_reg = ~np.isnan(VWC_inter) & ~np.isnan(VWC_retr)
                stats_text = 'n.d.'
                if valid_reg.sum() > 2:
                    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(VWC_inter[valid_reg], VWC_retr[valid_reg])
                    fig_lin, ax_lin = plt.subplots(1, 1, figsize=[8, 8])
                    ax_lin.scatter(VWC_inter, VWC_retr)
                    ax_lin.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
                    ax_lin.set_xlabel('in situ VWC (interpolated)', fontsize=FS, fontweight=FW)
                    ax_lin.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
                    global_max = max(np.nanmax(VWC_inter[valid_reg]), np.nanmax(VWC_retr[valid_reg]))
                    ax_lin.set_xlim([0, global_max + 0.5]); ax_lin.set_ylim([0, global_max + 0.5])
                    fig_lin.suptitle(titolo, fontsize=FS, fontweight=FW, y=0.96)
                    if len(x_out) > 0:
                        ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                    ax_lin.text(0.05, 0.95, stats_text, transform=ax_lin.transAxes, fontsize=FS - 6,
                                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                    ax_lin.tick_params(axis='both', labelsize=FS)
                    if ax_lin.get_legend_handles_labels()[0]:
                        ax_lin.legend(prop={'weight': FW, 'size': 20})
                    fig_lin.savefig(f'{out_fig}/regress_pixels_field_{suff}.png')
                    plt.close(fig_lin)
                else:
                    print(f"Campo {field_name}: coppie in situ/SAR insufficienti per la regressione ({valid_reg.sum()}).")

                # ---- VWC ottico vs in situ ----
                VWC_opt_field = np.full(len(date_cols_filtered_sorted), np.nan)
                row_opt = df_interp_opt[df_interp_opt['id'] == id_current]
                if not row_opt.empty:
                    s_opt = pd.to_numeric(row_opt.iloc[0].reindex(date_cols_filtered_sorted), errors='coerce')
                    VWC_opt_field = s_opt.values.astype(float)
                    mask_opt_valid = ~np.isnan(VWC_opt_field) & ~np.isnan(VWC_inter)
                    if mask_opt_valid.sum() > 3:
                        x_opt, y_opt, x_out_opt, y_out_opt, x_line_opt, y_line_opt, stats_text_opt = calc_stats_std(
                            VWC_inter[mask_opt_valid], VWC_opt_field[mask_opt_valid])
                        fig_lin_opt, ax_lin_opt = plt.subplots(1, 1, figsize=[8, 8])
                        ax_lin_opt.scatter(VWC_inter[mask_opt_valid], VWC_opt_field[mask_opt_valid], color='darkorange')
                        ax_lin_opt.plot(x_line_opt, y_line_opt, 'orange', linestyle='--', alpha=0.7, lw=2)
                        ax_lin_opt.set_xlabel('in situ VWC (interpolated)', fontsize=FS, fontweight=FW)
                        ax_lin_opt.set_ylabel('CWC from S2 (interpolated)', fontsize=FS, fontweight=FW)
                        gmo = max(np.nanmax(VWC_inter[mask_opt_valid]), np.nanmax(VWC_opt_field[mask_opt_valid]))
                        ax_lin_opt.set_xlim([0, gmo + 0.5]); ax_lin_opt.set_ylim([0, gmo + 0.5])
                        fig_lin_opt.suptitle(f'{CROP} {ANNO} - Field: {field_name} - CWC from S2 vs in situ VWC',
                                             fontsize=FS, fontweight=FW, y=0.96)
                        ax_lin_opt.text(0.05, 0.95, stats_text_opt, transform=ax_lin_opt.transAxes, fontsize=FS - 6,
                                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                        ax_lin_opt.tick_params(axis='both', labelsize=FS)
                        fig_lin_opt.savefig(f'{out_fig}/regress_VWC_opt_vs_insitu_field_{suff}.png')
                        plt.close(fig_lin_opt)

                VHVV_stacked.append(df_mean_VHVV[date_cols_filtered_sorted].iloc[i].values.astype(float))
                VWC_inter_stacked.append(VWC_inter)

                # --- Barplot pixel NaN e negativi per data ---
                fig_bar, (ax_bar1, ax_bar2) = plt.subplots(2, 1, figsize=[12, 10], sharex=True)
                ax_bar1.bar(date_axis_datetime, df_nan_VWC[date_cols_filtered_sorted].iloc[i], width=5)
                ax_bar1.set_ylabel('N° pixels', fontsize=FS, fontweight=FW)
                ax_bar1.set_title('NaN pixels per date', fontsize=FS, fontweight=FW)
                ax_bar2.bar(date_axis_datetime, df_invalid_VWC[date_cols_filtered_sorted].iloc[i], width=5)
                ax_bar2.set_ylabel('N° pixels', fontsize=FS, fontweight=FW)
                ax_bar2.set_xlabel('Date', fontsize=FS, fontweight=FW)
                ax_bar2.set_title('Negative pixels per date', fontsize=FS, fontweight=FW)
                ax_bar2.set_xticks(date_axis_datetime)
                ax_bar2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                plt.setp(ax_bar2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax_bar1.get_yticklabels(), fontsize=FS, fontweight=FW)
                plt.setp(ax_bar2.get_yticklabels(), fontsize=FS, fontweight=FW)
                fig_bar.suptitle(f'{titolo}\n n° field pixels: {n_pix}', fontsize=FS, fontweight=FW, y=0.99)
                fig_bar.subplots_adjust(top=0.82, right=0.75, left=0.1, bottom=0.18)
                fig_bar.savefig(f'{out_fig}/invalid_pixels_field_{suff}.png')
                plt.close(fig_bar)

                # --- Serie temporale: VWC (sopra), alpha2 e SSM (sotto) ---
                fig, (axr1, axr2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
                ax1_twin = axr1.twinx()
                ax2_twin = axr2.twinx()
                l2, = ax1_twin.plot(*valid_xy(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i]),
                                color='green', marker='o', linestyle='--', label='estim VWC', linewidth=3, alpha=0.8)
                lines_1 = [l2]
                if not np.all(np.isnan(VWC_opt_field)):
                    l_opt, = ax1_twin.plot(*valid_xy(date_axis_datetime, VWC_opt_field), color='darkorange', marker='^',
                                           linestyle='-', linewidth=3, label='CWC from S2')
                    lines_1.append(l_opt)
                if not biom_id.empty:
                    l5, = ax1_twin.plot(biom_id['Date_dt'].values, biom_id['VWC_avg'].values,
                                    color='black', marker='*', markersize=12, linestyle='-', linewidth=3,
                                    label='in situ VWC')
                    lines_1.append(l5)
                ax1_twin.set_ylabel('VWC/CWC [kg/m²]', color='green', fontsize=FS, fontweight=FW, labelpad=40)

                l3, = axr2.plot(*valid_xy(date_axis_datetime, df_mean_alpha2[date_cols_filtered_sorted].iloc[i]),
                                color='blue', marker='s', linestyle='-', linewidth=3, label='alpha2')
                l4, = ax2_twin.plot(*valid_xy(date_axis_datetime, df_mean_SSM[date_cols_filtered_sorted].iloc[i].values.astype(float) / 10000),
                                    color='orange', marker='x', linestyle='--', linewidth=3, label='SSM')
                axr2.set_ylabel('alpha2', color='blue', fontsize=FS, fontweight=FW)
                ax2_twin.set_ylabel('SSM [m³/m³]', color='orange', fontsize=FS, fontweight=FW, labelpad=40)

                axr2.set_xlabel('Date', fontsize=FS, fontweight=FW)
                axr2.set_xticks(date_axis_datetime)
                axr2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                plt.setp(axr2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                for ax_ in (axr1, axr2, ax1_twin, ax2_twin):
                    plt.setp(ax_.get_yticklabels(), fontsize=FS, fontweight=FW)
                axr1.grid(True, linestyle='--', alpha=0.4)
                axr2.grid(True, linestyle='--', alpha=0.4)
                lines = lines_1 + [l3, l4]
                fig.legend(lines, [ln.get_label() for ln in lines], loc='center left', bbox_to_anchor=(0.7, 0.5),
                           prop={'weight': FW, 'size': 20})
                fig.suptitle(titolo, fontsize=FS, fontweight=FW)
                fig.subplots_adjust(top=0.82, right=0.6, left=0.1, bottom=0.18)
                fig.savefig(f'{out_fig}/time_pixels_field_{suff}.png')
                plt.close(fig)

                # --- Grafico semplice: VWC in situ vs stimato vs ottico ---
                fig_vwc, ax_vwc = plt.subplots(1, 1, figsize=[10, 7])
                l2, = ax_vwc.plot(*valid_xy(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i]),
                                color='green', marker='o', linestyle='--', label='estim VWC', linewidth=3, alpha=0.8)
                lines = [l2]
                if not np.all(np.isnan(VWC_opt_field)):
                    l_opt2, = ax_vwc.plot(*valid_xy(date_axis_datetime, VWC_opt_field), color='darkorange', marker='^',
                                          linestyle='-', linewidth=3, label='CWC from S2')
                    lines.append(l_opt2)
                if not biom_id.empty:
                    l5, = ax_vwc.plot(biom_id['Date_dt'].values, biom_id['VWC_avg'].values,
                                    color='black', marker='*', markersize=12, linestyle='-', linewidth=3,
                                    label='in situ VWC')
                    lines.append(l5)
                ax_vwc.set_ylabel('VWC/CWC [kg/m²]', fontsize=FS, fontweight=FW, labelpad=15)
                ax_vwc.set_xlabel('Date', fontsize=FS, fontweight=FW)
                ax_vwc.set_xticks(date_axis_datetime)
                ax_vwc.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                plt.setp(ax_vwc.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax_vwc.get_yticklabels(), fontsize=FS, fontweight=FW)
                ax_vwc.grid(True, linestyle='--', alpha=0.4)
                # Legenda e metriche fuori dall'area del grafico, a destra (legenda in alto, metriche in basso)
                ax_vwc.legend(lines, [ln.get_label() for ln in lines], loc='upper left', bbox_to_anchor=(1.02, 1.0),
                              borderaxespad=0, framealpha=0.9, prop={'weight': FW, 'size': FS - 4})
                ax_vwc.text(1.02, 0.0, stats_text, transform=ax_vwc.transAxes, fontsize=FS - 4,
                            verticalalignment='bottom', horizontalalignment='left',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.92, edgecolor='gray'))
                fig_vwc.suptitle(titolo, fontsize=FS, fontweight=FW, y=0.97)
                fig_vwc.subplots_adjust(top=0.88, bottom=0.22, left=0.1, right=0.97)
                fig_vwc.savefig(f'{out_fig}/vwc_insitu_vs_estim_field_{suff}.png', dpi=200, bbox_inches='tight')
                plt.close(fig_vwc)

            # ------------------------------------------------------------------
            # VWC in situ (interpolato) vs VH/VV [dB], tutti i campi dell'anno
            # ------------------------------------------------------------------
            x_all = np.concatenate(VWC_inter_stacked) if VWC_inter_stacked else np.array([])
            v_all = np.concatenate(VHVV_stacked) if VHVV_stacked else np.array([])
            y_all = 10 * np.log10(np.where(v_all > 0, v_all, np.nan))
            ok = np.isfinite(x_all) & np.isfinite(y_all)
            if ok.sum() > 2:
                x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(x_all[ok], y_all[ok])
                fig_lin, ax_lin = plt.subplots(1, 1, figsize=[8, 8])
                ax_lin.scatter(x_all[ok], y_all[ok], color='darkolivegreen')
                ax_lin.plot(x_line, y_line, 'k--', alpha=0.5, lw=2)
                ax_lin.set_xlabel('measured VWC [kg/m²] (interpolated)', fontsize=FS, fontweight=FW)
                ax_lin.set_ylabel('C-band VH/VV [dB]', fontsize=FS, fontweight=FW)
                ax_lin.tick_params(axis='both', labelsize=FS)
                fig_lin.suptitle(f'measured VWC vs VH/VV\n{CROP} {ANNO} - {ORBITA}{TRACK}', fontsize=FS, fontweight=FW, y=0.96)
                if len(x_out) > 0:
                    ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                    ax_lin.legend(prop={'weight': FW, 'size': 20})
                ax_lin.text(0.7, 0.05, stats_text, transform=ax_lin.transAxes, fontsize=FS - 6, fontweight=FW,
                            verticalalignment='bottom', horizontalalignment='left',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                fig_lin.savefig(f'{out_fig}/regress_VHVV_VWC_{CROP}_{ANNO}_{ORBITA}{TRACK}_{TYPE}.png')
                plt.close(fig_lin)
            else:
                print(f"{tag}: punti insufficienti per la regressione VH/VV - VWC in situ ({ok.sum()}).")


###########################################
# ------- SCATTER MULTI-ANNO PER ORBITA E BPP -------
############################################
# Coppie "nearest" (data SAR più vicina entro t_days) di tutti gli anni e campi.

def _stile_scatter(ax, fig, x_all, y_all, x_line, y_line, stats_text, title, out_path, n):
    """Parti comuni: fit, assi, metriche (con bias e RMSE) e legenda fuori dagli assi a destra, salvataggio."""
    # Limiti fissi AX_XLIM / AX_YLIM, uguali a quelli dello script delle regressioni cumulate
    n_off = int(((x_all > VWC_MAX) | (y_all > VWC_MAX)).sum())
    if n_off:
        print(f"  {n_off} punti oltre {VWC_MAX} kg/m²: fuori scala nel grafico, inclusi nelle metriche")

    ax.plot(x_line, y_line, 'k--', alpha=0.7, lw=FIT_LW)
    ax.set_xlim(AX_XLIM); ax.set_ylim(AX_YLIM)
    ax.set_aspect('equal', adjustable='box')    # 1 kg/m² ha la stessa lunghezza su x e y: riquadro quadrato
    ax.xaxis.set_major_locator(MultipleLocator(TICK_STEP_X))
    ax.yaxis.set_major_locator(MultipleLocator(TICK_STEP_Y))
    ax.set_xlabel('in situ VWC (nearest) [kg/m²]', fontsize=FS, fontweight=FW)
    ax.set_ylabel('retrieved VWC [kg/m²]', fontsize=FS, fontweight=FW)
    ax.tick_params(axis='both', labelsize=FS_TICK, length=0)      # niente trattini dei tick
    plt.setp(ax.get_xticklabels(), fontweight=FW)
    plt.setp(ax.get_yticklabels(), fontweight=FW)
    # Cornice e griglia sottili, grigio chiaro e continue (non nere e tratteggiate)
    for sp in ax.spines.values():
        sp.set_color(AX_COLOR)
        sp.set_linewidth(1.25)
    ax.grid(True, color=AX_COLOR, linestyle='-', linewidth=1)
    ax.set_axisbelow(True)

    # Testo sopra la legenda, blocco unico fuori dagli assi a destra e centrato in verticale:
    # si misurano le altezze (in frazione degli assi) e si riposiziona
    x0, gap = 1.02, 0.03
    inv = ax.transAxes.inverted()
    txt = ax.text(x0, 0.5, stats_text, transform=ax.transAxes, fontsize=FS - 2, fontweight=FW,
                  verticalalignment='top', horizontalalignment='left', multialignment='left',
                  zorder=20, bbox=TEXT_BBOX)
    leg = ax.legend(loc='upper left', bbox_to_anchor=(x0, 0.5), borderaxespad=0,
                    framealpha=0.9, prop={'weight': FW, 'size': FS - 4})
    leg.set_zorder(20)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    h_txt = txt.get_bbox_patch().get_window_extent(rend).transformed(inv).height
    h_leg = leg.get_window_extent(rend).transformed(inv).height
    top = 0.5 + (h_txt + gap + h_leg) / 2
    txt.set_y(top)
    leg.set_bbox_to_anchor((x0, top - h_txt - gap), transform=ax.transAxes)
    fig.suptitle(title, fontsize=FS, fontweight=FW, y=0.96)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato {out_path} ({n} coppie)")


def scatter_multi_anno(df, title, out_path):
    """Una orbita e un bpp: colore = anno, marker = campo."""
    if len(df) <= 2:
        print(f"{title}: coppie insufficienti ({len(df)})")
        return
    x_all = df['biom_value'].values.astype(float)
    y_all = df['VWC'].values.astype(float)
    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(x_all, y_all)
    stats_text = add_bias_rmse(stats_text, x, y)      # stessi punti del fit (outlier esclusi)

    fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
    anni = sorted(df['year'].unique())
    colori = dict(zip(anni, plt.cm.tab10.colors))
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
    campi = sorted(df['Field_ID'].unique())
    mk = {c: markers[k % len(markers)] for k, c in enumerate(campi)}
    for (anno, campo), g in df.groupby(['year', 'Field_ID']):
        ax.scatter(g['biom_value'], g['VWC'], s=80, color=colori[anno], marker=mk[campo], alpha=0.8,
                   edgecolor='k', linewidth=0.8, label=f'{anno} - {campo}', zorder=5)
    if len(x_out) > 0:
        ax.scatter(x_out, y_out, color='red', marker='x', s=120, linewidths=3, zorder=10)
    _stile_scatter(ax, fig, x_all, y_all, x_line, y_line, stats_text, title, out_path, len(df))


def scatter_multi_anno_multi_RON(df, title, out_path):
    """
    Tutti gli anni e tutte le orbite (un bpp): colore = anno, marker = orbita (RON).
    Legenda separata: un elemento per ogni anno (colore) e uno per ogni orbita (forma).
    """
    if len(df) <= 2:
        print(f"{title}: coppie insufficienti ({len(df)})")
        return
    x_all = df['biom_value'].values.astype(float)
    y_all = df['VWC'].values.astype(float)
    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(x_all, y_all)
    stats_text = add_bias_rmse(stats_text, x, y)      # stessi punti del fit (outlier esclusi)

    fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
    anni = sorted(df['year'].unique())
    colori = dict(zip(anni, plt.cm.tab10.colors))
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
    rons = sorted(df['RON'].unique())
    mk = {r: markers[k % len(markers)] for k, r in enumerate(rons)}

    for (anno, ron), g in df.groupby(['year', 'RON']):
        ax.scatter(g['biom_value'], g['VWC'], s=80, color=colori[anno], marker=mk[ron], alpha=0.8,
                   edgecolor='k', linewidth=0.8, zorder=5)
    if len(x_out) > 0:
        ax.scatter(x_out, y_out, color='red', marker='x', s=120, linewidths=3, zorder=10)

    # Voci di legenda "fittizie": colori per anno (cerchio), forme per orbita (grigio)
    for anno in anni:
        ax.scatter([], [], s=80, color=colori[anno], marker='o', edgecolor='k', linewidth=0.8, label=str(anno))
    for ron in rons:
        ax.scatter([], [], s=80, color='lightgray', marker=mk[ron], edgecolor='k', linewidth=0.8, label=ron)
    _stile_scatter(ax, fig, x_all, y_all, x_line, y_line, stats_text, title, out_path, len(df))


ALL_REGR = [d for d in ALL_REGR if d is not None and not d.empty]
if ALL_REGR:
    df_all = pd.concat(ALL_REGR, ignore_index=True)
    df_all.to_excel(f'{BASE}/data_for_regression_all_years{version}_{TYPE}.xlsx', index=False)
    anni_str = '-'.join(str(a) for a in sorted(df_all['year'].unique()))

    # Un grafico per ogni orbita e bpp
    for (ron, bpp), g in df_all.groupby(['RON', 'bpp']):
        scatter_multi_anno(g, f'{CROP} {anni_str} - bpp: {bpp} - {ron}',
                           f'{out_fig}/scatter_all_years_{CROP}_bpp_{bpp}_{ron}_{TYPE}.png')

    # Un grafico per ogni bpp con tutte le orbite
    for bpp, g in df_all.groupby('bpp'):
        ron_str = '-'.join(sorted(g['RON'].unique()))
        scatter_multi_anno_multi_RON(g, f'{CROP} {anni_str} - bpp: {bpp} - {ron_str}',
                                     f'{out_fig}/scatter_all_years_all_RON_{CROP}_bpp_{bpp}_{TYPE}.png')
else:
    print("Nessuna coppia SAR - in situ per lo scatter multi-anno.")
