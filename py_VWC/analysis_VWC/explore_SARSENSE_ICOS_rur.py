import os
import re
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
from rasterio.features import rasterize
import sqlite3
import geopandas as gpd
import glob
from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *
from scipy.stats import pearsonr
from scipy.stats import t
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

############################################
# -------------- FUNCTIONS ----------------
############################################

def interpolate_val_to_target(df_val, val_date_cols, target_dates_dt, target_date_labels, max_gap_days=15):
    """
    Interpola i valori VWC_Val (S2, date sparse) sulle date target (S1),
    campo per campo. Ritorna un DataFrame con la stessa struttura di
    RASTER_ID/CROP/Field_ID + colonne = target_date_labels.
    """
    val_dates_dt = pd.to_datetime(val_date_cols, format='%Y%m%d')
    x_target = target_dates_dt.values.astype('datetime64[D]').astype(float)

    records = []
    for idx, row in df_val.iterrows():
        s = pd.to_numeric(row[val_date_cols], errors='coerce')
        valid_mask = s.notna().values

        if valid_mask.sum() < 2:
            interp_values = np.full(len(target_dates_dt), np.nan)
        else:
            x_known = val_dates_dt[valid_mask].values.astype('datetime64[D]').astype(float)
            y_known = s.values[valid_mask]
            sort_idx = np.argsort(x_known)
            x_known = x_known[sort_idx]
            y_known = y_known[sort_idx]

            interp_values = np.interp(x_target, x_known, y_known, left=np.nan, right=np.nan)

            # Maschera i target troppo lontani dal punto S2 più vicino (niente estrapolazione azzardata)
            gap_too_far = np.array([np.min(np.abs(x_known - xt)) > max_gap_days for xt in x_target])
            interp_values[gap_too_far] = np.nan

        rec = {col: row[col] for col in ['RASTER_ID', 'CROP', 'Field_ID'] if col in row.index}
        rec.update(dict(zip(target_date_labels, interp_values)))
        records.append(rec)

    return pd.DataFrame(records)


def apply_crop(df, crop_by_field):
    """
    Se crop_by_field non è None, sostituisce la colonna CROP (presa dallo
    shapefile 2019) con la coltura dell'anno analizzato, letta dal file in situ.
    """
    df = df.copy()
    if crop_by_field is not None and 'Field_ID' in df.columns:
        df['CROP'] = df['Field_ID'].astype(str).str.strip().map(crop_by_field)
    return df


def select_fields(df, crop_by_field, sel_crops):
    """
    2019: filtra per coltura (sel_crops).
    Altri anni: tiene solo i campi presenti in crop_by_field (campo ICOS), qualunque sia la coltura.
    Ritorna la maschera booleana.
    """
    if crop_by_field is None:
        return df['CROP'].isin(sel_crops).values
    return df['Field_ID'].astype(str).str.strip().isin(crop_by_field.keys()).values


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


def save_vhvv_regression(lista, out_path):
    """
    Unisce le coppie VH/VV - in situ, tiene per ogni misura in situ la data SAR più vicina,
    aggiunge VH/VV in dB e salva in Excel (stessa struttura usata dal confronto multi-anno).
    """
    cols = ['Field_ID', 'date_sar', 'VHVV', 'date_biom', 'biom_value', 'days_difference']
    lista = [d for d in lista if d is not None and not d.empty]
    df = pd.concat(lista, ignore_index=True) if lista else pd.DataFrame(columns=cols)
    df = (df.sort_values('days_difference')
            .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
            .sort_values(['Field_ID', 'date_sar'])
            .reset_index(drop=True))
    v = pd.to_numeric(df['VHVV'], errors='coerce')
    df['VHVV_dB'] = 10 * np.log10(v.where(v > 0))
    df.to_excel(out_path, index=False)
    print(f"Salvate {len(df)} coppie VH/VV - in situ in {out_path}")
    return df

def biom_series_for_field(biom, search_term):
    """
    Estrae la serie in situ (date, valori) per un campo dal DataFrame biom in formato largo
    (colonna FID + una colonna per data).
    """
    row_ref = biom[biom['FID'].astype(str).str.strip().str.lower().str.contains(search_term, na=False, regex=False)]
    if row_ref.empty:
        return pd.DataFrame(columns=['FID', 'date', 'biom_value', 'date_biom'])

    df_b = row_ref.melt(id_vars=['FID'], var_name='date', value_name='biom_value')
    df_b['biom_value'] = pd.to_numeric(df_b['biom_value'], errors='coerce')
    df_b = df_b.dropna(subset=['biom_value'])
    df_b['date'] = pd.to_datetime(df_b['date'], errors='coerce')
    df_b = df_b.dropna(subset=['date']).sort_values('date')
    df_b['date'] = df_b['date'].astype('datetime64[ns]')
    df_b['date_biom'] = df_b['date']
    return df_b.reset_index(drop=True)


def icos_season(df, anno, crop=None):
    """
    Misure in situ di VWC del campo ICOS per una coltura: la prima misurata nell'anno `anno`
    (oppure `crop`), comprese le misure dell'anno precedente se la stessa coltura continua senza
    interruzioni (es. orzo seminato in autunno 2015 e raccolto nel 2016).
    Una stagione = blocco di misure consecutive (ordinate per data) con la stessa coltura.
    Ritorna (righe della stagione, nome della coltura) oppure (None, None).
    """
    d = df.dropna(subset=['Date', ICOS_CROP_COL]).sort_values('Date', kind='stable').reset_index(drop=True)
    d['crop_norm'] = d[ICOS_CROP_COL].astype(str).str.strip().str.lower()
    in_year = d[d['Date'].dt.year == anno]
    if in_year.empty:
        return None, None
    crop_n = in_year['crop_norm'].iloc[0] if crop is None else str(crop).strip().lower()
    rows = in_year[in_year['crop_norm'] == crop_n]
    if rows.empty:
        print(f"Colture misurate nel {anno}: {list(in_year[ICOS_CROP_COL].astype(str).unique())}")
        return None, None
    d['block'] = (d['crop_norm'] != d['crop_norm'].shift()).cumsum()
    season = d[d['block'] == d.loc[rows.index[0], 'block']]
    return season, str(season[ICOS_CROP_COL].iloc[0]).strip()


def dedup_matches(df, date_col):
    """Se la stessa misura in situ è associata a più date satellitari, tiene la più vicina."""
    dup_mask = df.duplicated(subset=['Field_ID', 'date_biom'], keep=False)
    if dup_mask.sum() > 0:
        print(f"ATTENZIONE: {dup_mask.sum()} righe con misura in situ riutilizzata su più date entro la tolleranza.")
        print(df.loc[dup_mask, ['Field_ID', date_col, 'date_biom', 'days_difference']])
    return (df.sort_values('days_difference')
              .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
              .sort_values(['Field_ID', date_col])
              .reset_index(drop=True))

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
import sys
ANNO = int(sys.argv[1]) if len(sys.argv) > 1 else 2019   # anno da riga di comando (default 2019 = SARSense)
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'
RONs = ['D37', 'A88', 'D139', 'A15']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.12]
TYPE = '250m_sm_avg'
flag_field_scale = 1
flag_field_scale_VWC = 1
V = 18
version = f'_V{V}'

sel_crops = ['Winter cereals', 'Spring cereals']   # usato solo per il 2019
# Gruppi di colture analizzati separatamente nel 2019 (nomi come nella colonna CROP dello shapefile).
# Il gruppo base (cereali) mantiene i nomi dei file di sempre (letti da explore_multicampaign_VWC);
# gli altri hanno il suffisso _{gruppo} nei file e le figure in {out_fig}/{gruppo}.
GRUPPO_BASE = 'cereals'
GRUPPI_2019 = {GRUPPO_BASE: sel_crops, 'corn': ['Maize'], 'sugar_beet': ['Sugar beet']}
GRUPPI = GRUPPI_2019 if ANNO == 2019 else {GRUPPO_BASE: sel_crops}   # altri anni: solo il campo ICOS
mese_inizio = 3
mese_fine = 9
t_days = '5 days'          # tolleranza match SAR - in situ
t_days_val = '15 days'     # tolleranza match ottico - in situ
max_gap_days_val = 16      # gap massimo per interpolazione S2

# --- Impostazioni tipografiche comuni a tutti i plot ---
FS = 20
FW = 'bold'


# --- Grafico in situ del campo ICOS: VWC misurato + SSM della stazione (nessuna stima da satellite) ---
SSM_STATION = 'selhausen' #'se_ec_001'     # stazione in situ (file {SSM_STATION}.csv)
SSM_DIR = '/home/rossi/mnt/ocean/data/insitu_data/calibration/rur_calibration/'
SSM_INSITU_SCALE = 1.0        # es. 0.01 se SM_mean è in % vol.
SSM_INSITU_TZ = 'UTC'         # fuso di Datetime nel CSV se non è indicato: 'UTC' oppure 'Europe/Berlin'
SSM_MARGIN_DAYS = 10          # margine SSM prima/dopo il periodo delle misure di VWC
ICOS_VWC_FILE = '/home/rossi/VWC/ICOS_field/VWC_ICOS_avg.xlsx'
ICOS_VAL_COL = 'VWC_kg_m2_avg'
ICOS_CROP_COL = 'CROP'
# Coltura da graficare: None = la prima coltura misurata nell'anno ANNO (es. 2016 -> orzo),
# oppure il nome come scritto nella colonna CROP (maiuscole/minuscole indifferenti)
ICOS_CROP = None

############################################
# ----------------- INPUTS -----------------
############################################
crop_shape = gpd.read_file('/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp')
crop_raster_path = '/home/rossi/VWC/SARSense/rasters/landuse_upd_SARSense_2019.tif'

# SSM in situ della stazione, in UTC senza fuso
in_situ_SSM = pd.read_csv(os.path.join(SSM_DIR, f'{SSM_STATION}.csv'))
in_situ_SSM['Datetime'] = pd.to_datetime(in_situ_SSM['Datetime'])
if in_situ_SSM['Datetime'].dt.tz is None:
    in_situ_SSM['Datetime'] = in_situ_SSM['Datetime'].dt.tz_localize(SSM_INSITU_TZ, ambiguous='NaT',
                                                                      nonexistent='NaT')
in_situ_SSM['Datetime'] = in_situ_SSM['Datetime'].dt.tz_convert('UTC').dt.tz_localize(None)
in_situ_SSM['SM_mean'] = pd.to_numeric(in_situ_SSM['SM_mean'], errors='coerce') * SSM_INSITU_SCALE
in_situ_SSM = in_situ_SSM.dropna(subset=['Datetime', 'SM_mean']).sort_values('Datetime')
print(f"SSM in situ {SSM_STATION}: {in_situ_SSM['Datetime'].min()} - {in_situ_SSM['Datetime'].max()} (UTC)")

if ANNO == 2019:
    biom = pd.read_excel('/home/rossi/VWC/SARSense/SARSENSE_VWC_org_agg.xlsx')
    out_fig = f"/home/rossi/VWC/SARSense/figures{version}"
    out_root = "/home/rossi/VWC/SARSense"
    crop_by_field = None   # nel 2019 vale la coltura dello shapefile
else:
    biom_long = pd.read_excel('/home/rossi/VWC/ICOS_field/VWC_ICOS_avg.xlsx')
    biom_long['Date'] = pd.to_datetime(biom_long['Date'])
    biom_long = biom_long[biom_long['Date'].dt.year == ANNO].copy()
    print(f"Misure in situ ICOS {ANNO}: {len(biom_long)} righe")
    if biom_long.empty:
        raise ValueError(f"Nessuna misura in situ ICOS per il {ANNO}")

    # Solo il poligono ICOS (la sua coltura nello shapefile viene ignorata)
    crop_shape = crop_shape[crop_shape['LUSE_NOTES'].astype(str).str.strip() == 'ICOS field'].copy()
    if crop_shape.empty:
        raise ValueError("Poligono 'ICOS field' non trovato nello shapefile (controlla LUSE_NOTES)")
    icos_id = str(crop_shape['Field_ID'].iloc[0]).strip()

    VAL_COL = 'VWC_kg_m2_avg'     # nome reale della colonna dei valori nel file ICOS
    CROP_COL = 'CROP'   # nome reale della colonna coltura nel file ICOS
    crops_year = biom_long[CROP_COL].dropna().astype(str).str.strip().unique()
    if len(crops_year) != 1:
        print(f"ATTENZIONE: colture trovate per il {ANNO}: {crops_year}")
    crop_by_field = {icos_id: crops_year[0]}
    print(f"Campo ICOS: {icos_id} - coltura {ANNO}: {crops_year[0]}")

    # Formato lungo -> largo (FID + una colonna per data), come il file 2019
    biom = (biom_long.assign(FID=icos_id)
                     .pivot_table(index='FID', columns='Date', values=VAL_COL, aggfunc='mean')
                     .reset_index())
    biom.columns.name = None
    out_fig = f"/home/rossi/VWC/ICOS_field/figures_{ANNO}{version}"
    out_root = "/home/rossi/VWC/ICOS_field"

print(biom)
os.makedirs(out_fig, exist_ok=True)

############################################
# --- GRAFICO IN SITU CAMPO ICOS: VWC + SSM -
############################################
icos_all = pd.read_excel(ICOS_VWC_FILE)
icos_all['Date'] = pd.to_datetime(icos_all['Date'], errors='coerce')
season, season_crop = icos_season(icos_all, ANNO, ICOS_CROP)
if season is None:
    print(f"Grafico in situ ICOS: nessuna misura di VWC per il {ANNO}"
          + (f" con coltura '{ICOS_CROP}'" if ICOS_CROP else ""))
else:
    vwc_ins = season.groupby('Date', as_index=False)[ICOS_VAL_COL].mean()
    t0 = vwc_ins['Date'].min() - pd.Timedelta(days=SSM_MARGIN_DAYS)
    t1 = vwc_ins['Date'].max() + pd.Timedelta(days=SSM_MARGIN_DAYS)
    ssm_st = in_situ_SSM[in_situ_SSM['Datetime'].between(t0, t1)]
    print(f"Grafico in situ ICOS: coltura '{season_crop}', VWC dal {vwc_ins['Date'].min():%Y-%m-%d} "
          f"al {vwc_ins['Date'].max():%Y-%m-%d} ({len(vwc_ins)} date), SSM: {len(ssm_st)} misure")

    fig_ins, ax_v = plt.subplots(1, 1, figsize=[14, 7])
    ax_s = ax_v.twinx()
    lines_ins = []

    # Asse sinistro: VWC in situ
    l_v, = ax_v.plot(vwc_ins['Date'], vwc_ins[ICOS_VAL_COL], color='darkgreen',                      linestyle='-', linewidth=3, label=f'in situ VWC ({season_crop})')
    lines_ins.append(l_v)
    ax_v.set_ylabel('VWC [kg/m²]', fontsize=FS, fontweight=FW)

    # Asse destro: SSM della stazione
    if ssm_st.empty:
        print(f"Grafico in situ ICOS: nessuna SSM ({SSM_STATION}) tra {t0:%Y-%m-%d} e {t1:%Y-%m-%d}")
    else:
        l_st, = ax_s.plot(ssm_st['Datetime'], ssm_st['SM_mean'], color='tab:blue', linewidth=1.5,
                           label=f'in situ SSM ({SSM_STATION})')
        lines_ins.append(l_st)
    ax_s.set_ylabel('SSM [m³/m³]', fontsize=FS, fontweight=FW, labelpad=15)
    ax_s.grid(False)

    ax_v.set_xlabel('Data', fontsize=FS, fontweight=FW)
    ax_v.set_xlim(t0, t1)
    ax_v.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.setp(ax_v.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
    plt.setp(ax_v.get_yticklabels(), fontsize=FS, fontweight=FW)
    plt.setp(ax_s.get_yticklabels(), fontsize=FS, fontweight=FW)
    ax_v.grid(True, linestyle='--', alpha=0.4)
    ax_v.legend(lines_ins, [ln.get_label() for ln in lines_ins], loc='upper left',
                framealpha=0.9, prop={'weight': FW, 'size': FS - 4})

    anni_season = sorted(vwc_ins['Date'].dt.year.unique())
    fig_ins.suptitle(f'ICOS field - {season_crop} {"-".join(map(str, anni_season))} - station {SSM_STATION}',
                     fontsize=FS, fontweight=FW, y=0.97)
    crop_tag = re.sub(r'\W+', '_', str(season_crop)).strip('_')
    fig_ins.savefig(f'{out_fig}/insitu_VWC_SSM_ICOS_{ANNO}_{crop_tag}.png', dpi=200, bbox_inches='tight')
    plt.close(fig_ins)

all_regr = {}   # (gruppo, bpp, RON) -> df_finale
ts_store = {}   # (gruppo, bpp, RON) -> dati per serie temporale
COLORS = {'D37': 'tab:blue', 'A88': 'tab:red', 'D139': 'tab:green', 'A15': 'tab:pink'}
MARKERS = {'D37': 'o', 'A88': 's', 'D139': '^', 'A15': '>'}

COLS_REGR = ['Field_ID', 'date_vwc', 'VWC', 'date_biom', 'biom_value', 'days_difference']
COLS_REGR_VAL = ['Field_ID', 'date_val', 'VWC_Val', 'date_biom', 'biom_value', 'days_difference']

for RON in RONs:
    match = re.match(r"([a-zA-Z])(\d+)", RON)
    ORBITA = match.group(1)
    TRACK = match.group(2)
    track_str = str(TRACK)
    orbit_str = str(ORBITA)
    print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

    for bpp in bpp_list:
        ############################################
        # ----------------- OUTPUTS -----------------
        ############################################
        out_dir_VWC = f"{out_root}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}"
        out_dir = f"{out_root}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}"
        os.makedirs(out_dir_VWC, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)

        ############################################
        # -------------- PROCESSING ----------------
        ############################################
        crop_raster = open_raster(crop_raster_path)
        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
            DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, orbit_str, track_str, MASKED, SENS)

        if flag_field_scale_VWC == 1:
            df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, orbit_str, track_str, bpp, SENS, V, TYPE)
            if df_VWC is None or df_VWC.empty:
                print(f"[SKIP] nessuna mappa VWC {TYPE} V{V} nel DB per {ANNO} {ORBITA}{TRACK} bpp={bpp}")
                continue
            df_VWC_Val = get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, 'U', '0', "Val", "all")
            df_SSM = concat_and_dedup(df_prec = df_SSM)
            print(f"df_VWC: {df_VWC.shape} - df_VWC_Val: {df_VWC_Val.shape}")
            VWC_stack = load_stack_from_df(df_VWC, "VWC")
            # Indici dei campi sulla griglia del VWC (250 m: nearest = sottopixel centrale); il resto resta a 100 m
            crop_raster_VWC, pix_VWC = crop_raster_to_grid(crop_raster_path, df_VWC['filepath'].iloc[0])
            pix_VWC.to_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx", index=False)
            VWC_stack_Val = load_stack_from_df(df_VWC_Val, "VWC_Val")
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster_VWC, VWC_stack, out_dir_VWC, f"VWC_{bpp}_{TYPE}", ANNO, ORBITA, TRACK)
            # CWC S2 alla stessa risoluzione del VWC SAR (250 m: media 3x3 come per il SAR)
            val_c, val_agg = stack_to_vwc_grid(VWC_stack_Val, df_VWC['filepath'].iloc[0])
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster_VWC if val_agg else crop_raster,
                                               val_c, out_dir_VWC, f"VWC_Val_{TYPE}", ANNO, ORBITA, TRACK)

        if flag_field_scale == 1:
            vh_stack = load_stack_from_df(df_vh, "VH")
            vv_stack = load_stack_from_df(df_vv, "VV")
            vhvv_stack = vh_stack / vv_stack
            ssm_stack = load_stack_from_df(df_SSM, "SSM")

            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vhvv_stack, out_dir, "VHVV", ANNO, ORBITA, TRACK)
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vv_stack, out_dir, "VV", ANNO, ORBITA, TRACK)
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, ssm_stack, out_dir, "SSM", ANNO, ORBITA, TRACK)

        # Analisi separata per gruppo di colture (2019: cereali, mais, barbabietola).
        # Le estrazioni sopra contengono tutti i campi: qui cambia solo la selezione.
        for gruppo, sel_g in GRUPPI.items():
            gtag = '' if gruppo == GRUPPO_BASE else f'_{gruppo}'   # cereali: nomi file invariati
            out_fig_g = out_fig if not gtag else f'{out_fig}/{gruppo}'
            os.makedirs(out_fig_g, exist_ok=True)
            print(f'===== {RON} bpp {bpp} - gruppo: {gruppo} ({sel_g}) =====')

            ############################################
            # ----------- RESULTS ANALYSIS -------------
            ############################################
            sfx = f"fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx"
            df_mean_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_mean_{sfx}")
            df_stds_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_stds_{sfx}")
            df_nan_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_nan_{sfx}")
            df_invalid_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_invalid_{sfx}")

            df_mean_VWC_Val = pd.read_excel(f"{out_dir_VWC}/VWC_Val_{TYPE}_mean_{sfx}")

            df_mean_VV = pd.read_excel(f"{out_dir}/VV_mean_{sfx}")
            df_mean_VHVV = pd.read_excel(f"{out_dir}/VHVV_mean_{sfx}")
            df_mean_SSM = pd.read_excel(f"{out_dir}/SSM_mean_{sfx}")

            sns.set_theme(style="whitegrid")
            df_pixels = df_mean_VV[['RASTER_ID', 'n_pixels']].copy()

            dataframes = {
                "VWC_mean": df_mean_VWC,
                "VWC_std": df_stds_VWC,
                "VV": df_mean_VV,
                "VHVV": df_mean_VHVV,
                "SSM": df_mean_SSM,
                "VWC_inv": df_invalid_VWC,
                "VWC_nan": df_nan_VWC
            }

            # 1. Intersezione temporale (solo le date presenti in tutti i dataframe)
            date_sets = []
            for df in dataframes.values():
                dates = {str(c) for c in df.columns if str(c).isdigit() and len(str(c)) == 8}
                date_sets.append(dates)
            sorted_common_dates = sorted(set.intersection(*date_sets))
            print(f"Date comuni S1/VWC/SSM: {len(sorted_common_dates)}")

            # Date S2 (ottico) e colonne temporali in stringa
            df_mean_VWC_Val.columns = [str(c) if str(c).isdigit() and len(str(c)) == 8 else c for c in df_mean_VWC_Val.columns]
            df_mean_VWC_Val = df_mean_VWC_Val.loc[:, ~df_mean_VWC_Val.columns.astype(str).str.contains('^Unnamed')]
            val_date_cols_all = [c for c in df_mean_VWC_Val.columns if str(c).isdigit() and len(str(c)) == 8]

            new_order = ['RASTER_ID', 'CROP', 'Field_ID'] + sorted_common_dates + ['n_pixels']

            # 2. Allineamento strutturale + coltura dell'anno analizzato
            final_dfs = {}
            for name, df in dataframes.items():
                df = df.loc[:, ~df.columns.astype(str).str.contains('^Unnamed')]
                if 'n_pixels' not in df.columns:
                    df = df.merge(df_pixels, on='RASTER_ID', how='left')
                df.columns = [str(c) if str(c).isdigit() and len(str(c)) == 8 else c for c in df.columns]
                final_dfs[name] = apply_crop(df[new_order], crop_by_field)

            # 3. Selezione dei campi: stessa maschera per TUTTI i dataframe (righe allineate)
            mask_crop = select_fields(final_dfs["VWC_mean"], crop_by_field, sel_g)
            print(final_dfs["VWC_mean"][['RASTER_ID', 'Field_ID', 'CROP']].assign(selezionato=mask_crop))
            if not mask_crop.any():
                print(f"ATTENZIONE: nessun campo selezionato per {RON} / bpp {bpp}, salto.")
                continue

            df_mean_VWC, df_stds_VWC, df_nan_VWC, df_invalid_VWC, df_mean_VV, df_mean_VHVV, df_mean_SSM = [
                final_dfs[k][mask_crop].reset_index(drop=True)
                for k in ("VWC_mean", "VWC_std", "VWC_nan", "VWC_inv", "VV", "VHVV", "SSM")
            ]

            # Date nel periodo di interesse
            date_cols_filtered = [d for d in sorted_common_dates if mese_inizio <= int(d[4:6]) <= mese_fine]
            val_date_cols_filtered = [d for d in val_date_cols_all if mese_inizio <= int(d[4:6]) <= mese_fine]
            date_cols_array = np.array(date_cols_filtered)
            if not date_cols_filtered:
                print(f"ATTENZIONE: nessuna data tra mese {mese_inizio} e {mese_fine} per {RON} / bpp {bpp}, salto.")
                continue

            ############################################
            # -------- CORRELAZIONI VWC / VHVV / SSM ---
            ############################################
            risultati_ssm = []
            risultati_avanzati = []

            for i in range(df_mean_VWC.shape[0]):
                id_ = df_mean_VWC['RASTER_ID'].iloc[i]
                n_pix = df_mean_VWC['n_pixels'].iloc[i]

                vwc = pd.to_numeric(df_mean_VWC[date_cols_filtered].iloc[i], errors='coerce').values
                vhvv = pd.to_numeric(df_mean_VHVV[date_cols_filtered].iloc[i], errors='coerce').values
                ssm = pd.to_numeric(df_mean_SSM[date_cols_filtered].iloc[i], errors='coerce').values

                mask = ~np.isnan(vwc) & ~np.isnan(vhvv) & ~np.isinf(vhvv) & ~np.isnan(ssm)
                vwc_f, vhvv_f, ssm_f = vwc[mask], vhvv[mask], ssm[mask]
                date_f = date_cols_array[mask]

                if len(vwc_f) > 3:
                    r_vwc_vhvv, p_vwc_vhvv = pearsonr(vwc_f, vhvv_f)
                    r_vwc_ssm, p_vwc_ssm = pearsonr(vwc_f, ssm_f)
                    r_vhvv_ssm, p_vhvv_ssm = pearsonr(vhvv_f, ssm_f)

                    numeratore = r_vwc_vhvv - (r_vwc_ssm * r_vhvv_ssm)
                    denominatore = np.sqrt((1 - r_vwc_ssm**2) * (1 - r_vhvv_ssm**2))

                    if denominatore == 0:
                        corr_parziale = np.nan
                        p_parziale = np.nan
                    else:
                        corr_parziale = numeratore / denominatore
                        df_stats = len(vwc_f) - 2 - 1
                        if df_stats > 0 and not np.isnan(corr_parziale) and abs(corr_parziale) < 1.0:
                            t_stat = corr_parziale * np.sqrt(df_stats / (1 - corr_parziale**2))
                            p_parziale = 2 * t.sf(np.abs(t_stat), df_stats)
                        else:
                            p_parziale = np.nan

                    if r_vwc_vhvv < 0.2:
                        risultato = analizza_dinamiche_complesse(vwc_f, vhvv_f, date_f, id_, visualizza_isteresi=False)
                        if risultato is not None:
                            risultati_avanzati.append(risultato)

                    risultati_ssm.append({
                        'RASTER_ID': id_,
                        'n_dates': len(vwc_f),
                        'corr_standard': r_vwc_vhvv,
                        'p_standard': p_vwc_vhvv,
                        'corr_parziale': corr_parziale,
                        'p_parziale': p_parziale,
                        'corr_suolo': r_vhvv_ssm,
                        'p_suolo': p_vhvv_ssm,
                        'n_pixels': n_pix
                    })

            pd.DataFrame(risultati_avanzati).to_excel(f'{out_dir}/VWC_VHVV_avanzato_correlation_results_{ANNO}_{ORBITA}{TRACK}_{TYPE}{gtag}.xlsx', index=False)
            pd.DataFrame(risultati_ssm).to_excel(f'{out_dir}/VWC_VHVV_correlation_results_{ANNO}_{ORBITA}{TRACK}_{TYPE}{gtag}.xlsx', index=False)

            # Asse temporale ordinato
            date_cols_datetime = pd.to_datetime(date_cols_filtered, format='%Y%m%d')
            sort_idx = np.argsort(date_cols_datetime)
            date_axis_datetime = date_cols_datetime[sort_idx]
            date_cols_filtered_sorted = [date_cols_filtered[idx] for idx in sort_idx]

            ############################################
            # ---- REGRESSIONE VWC SAR vs IN SITU ------
            ############################################
            tolleranza_giorni = pd.Timedelta(t_days)
            lista_risultati = []
            lista_vhvv = []

            for j in range(df_mean_VWC.shape[0]):
                search_term = str(df_mean_VWC['Field_ID'].iloc[j]).strip().lower()

                df_biom = biom_series_for_field(biom, search_term)
                if df_biom.empty:
                    print(f"Nessuna misura in situ per il campo {search_term}")
                    continue

                # VH/VV vs in situ: match indipendente dalla validità del VWC stimato
                lista_vhvv.append(match_sar_insitu(df_mean_VHVV.iloc[j][date_cols_filtered_sorted], df_biom,
                                                   tolleranza_giorni, 'VHVV', search_term))

                s_vwc = pd.to_numeric(df_mean_VWC.iloc[j][date_cols_filtered_sorted], errors='coerce')
                df_vwc = s_vwc.dropna().to_frame(name='VWC')
                df_vwc.index = pd.to_datetime(df_vwc.index, format='%Y%m%d', errors='coerce')
                df_vwc = df_vwc.reset_index().rename(columns={'index': 'date'})
                df_vwc = df_vwc.dropna(subset=['date']).sort_values('date')
                df_vwc['date'] = df_vwc['date'].astype('datetime64[ns]')
                if df_vwc.empty:
                    continue

                merged_df = pd.merge_asof(df_vwc, df_biom, on='date', direction='nearest', tolerance=tolleranza_giorni)
                merged_df = merged_df.dropna(subset=['biom_value'])

                if not merged_df.empty:
                    merged_df = merged_df.rename(columns={'date': 'date_vwc'})
                    merged_df['days_difference'] = (merged_df['date_vwc'] - merged_df['date_biom']).dt.days.abs()
                    merged_df['Field_ID'] = search_term
                    lista_risultati.append(merged_df)

            if lista_risultati:
                df_finale = pd.concat(lista_risultati, ignore_index=True)
                altre_colonne = [c for c in df_finale.columns if c not in COLS_REGR]
                df_finale = dedup_matches(df_finale[COLS_REGR + altre_colonne], 'date_vwc')
                print("--- DataFrame Finale con Doppia Data ---")
                print(df_finale)
            else:
                print(f"Nessuna corrispondenza SAR-in situ entro {t_days} ({RON}, bpp {bpp}).")
                df_finale = pd.DataFrame(columns=COLS_REGR)

            # Purezza dei pixel del campo sulla griglia del VWC (solo informativa)
            _pix = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") if os.path.exists(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") else None
            df_finale = add_purity(df_finale, 'Field_ID', _pix, dict(zip(crop_shape['Field_ID'], crop_shape['RASTER_ID'])))
            df_finale.to_excel(f'{out_dir}/data_for_regression_{TYPE}{gtag}.xlsx')
            # Copia nella cartella con la versione (letta da explore_multicampaign_VWC):
            # quella senza versione viene sovrascritta a ogni run
            df_finale.to_excel(f'{out_dir_VWC}/data_for_regression_{TYPE}{gtag}.xlsx')
            save_vhvv_regression(lista_vhvv, f'{out_dir}/data_for_regression_VHVV{gtag}.xlsx')
            all_regr[(gruppo, bpp, RON)] = df_finale.copy()

            if len(df_finale) > 2:
                df_finale['VWC'] = pd.to_numeric(df_finale['VWC'], errors='coerce')
                df_finale['biom_value'] = pd.to_numeric(df_finale['biom_value'], errors='coerce')
                VWC_retr = df_finale['VWC'].values
                VWC_inter = df_finale['biom_value'].values

                fig_lin, ax_lin = plt.subplots(1, 1, figsize=[8, 8])
                x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(VWC_inter, VWC_retr)
                ax_lin.scatter(VWC_inter, VWC_retr)
                ax_lin.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
                ax_lin.set_xlabel('in situ VWC (nearest)', fontsize=FS, fontweight=FW)
                ax_lin.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
                fig_lin.suptitle(f'{gruppo} - bpp: {bpp}- {ORBITA}{TRACK} - {t_days}', fontsize=FS, fontweight=FW, y=0.96)
                if len(x_out) > 0:
                    ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                ax_lin.text(0.05, 0.95, stats_text, transform=ax_lin.transAxes, fontsize=FS-6,
                            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                global_max = max(np.nanmax(VWC_inter), np.nanmax(VWC_retr))
                ax_lin.set_xlim([-0.2, global_max + 0.5])
                ax_lin.set_ylim([-0.2, global_max + 0.5])
                ax_lin.tick_params(axis='both', labelsize=FS)
                plt.setp(ax_lin.get_xticklabels(), fontweight=FW)
                plt.setp(ax_lin.get_yticklabels(), fontweight=FW)
                if ax_lin.get_legend_handles_labels()[0]:
                    ax_lin.legend(fontsize=FS, prop={'weight': FW})
                fig_lin.savefig(f'{out_fig_g}/regress_pixels_field_bpp_{bpp}_{ORBITA}{TRACK}_{t_days}_{TYPE}.png')
                plt.close(fig_lin)
            else:
                print(f"Punti insufficienti per la regressione SAR-in situ ({len(df_finale)}).")

            ############################################
            # -- REGRESSIONE VWC_Val (S2 interp) vs IN SITU --
            ############################################
            df_mean_VWC_Val_interp = interpolate_val_to_target(
                df_mean_VWC_Val, val_date_cols_all, date_axis_datetime,
                date_cols_filtered_sorted, max_gap_days=max_gap_days_val)
            df_mean_VWC_Val_interp = apply_crop(df_mean_VWC_Val_interp, crop_by_field)
            print(f"Copertura interpolazione VWC_Val: {df_mean_VWC_Val_interp[date_cols_filtered_sorted].notna().sum().sum()} "
                  f"valori non-NaN su {df_mean_VWC_Val_interp.shape[0] * len(date_cols_filtered_sorted)}")

            mask_val = select_fields(df_mean_VWC_Val_interp, crop_by_field, sel_g)
            df_mean_VWC_Val_interp_sel = df_mean_VWC_Val_interp[mask_val].reset_index(drop=True)

            tolleranza_giorni_val = pd.Timedelta(t_days_val)
            lista_risultati_val = []

            for j in range(df_mean_VWC_Val_interp_sel.shape[0]):
                search_term = str(df_mean_VWC_Val_interp_sel['Field_ID'].iloc[j]).strip().lower()

                df_biom = biom_series_for_field(biom, search_term)
                if df_biom.empty:
                    continue

                s_val = pd.to_numeric(df_mean_VWC_Val_interp_sel.iloc[j][date_cols_filtered_sorted], errors='coerce')
                df_val = s_val.dropna().to_frame(name='VWC_Val')
                df_val.index = pd.to_datetime(df_val.index, format='%Y%m%d', errors='coerce')
                df_val = df_val.reset_index().rename(columns={'index': 'date'}).dropna(subset=['date']).sort_values('date')
                if df_val.empty:
                    continue
                df_val['date'] = df_val['date'].astype('datetime64[ns]')

                merged_df_val = pd.merge_asof(df_val, df_biom, on='date', direction='nearest', tolerance=tolleranza_giorni_val)
                merged_df_val = merged_df_val.dropna(subset=['biom_value'])

                if not merged_df_val.empty:
                    merged_df_val = merged_df_val.rename(columns={'date': 'date_val'})
                    merged_df_val['days_difference'] = (merged_df_val['date_val'] - merged_df_val['date_biom']).dt.days.abs()
                    merged_df_val['Field_ID'] = search_term
                    lista_risultati_val.append(merged_df_val)

            if lista_risultati_val:
                df_finale_val = pd.concat(lista_risultati_val, ignore_index=True)
                altre_colonne_val = [c for c in df_finale_val.columns if c not in COLS_REGR_VAL]
                df_finale_val = dedup_matches(df_finale_val[COLS_REGR_VAL + altre_colonne_val], 'date_val')
                print(f"Numero di match trovati (VWC_Val interpolato): {len(df_finale_val)}")
            else:
                df_finale_val = pd.DataFrame(columns=COLS_REGR_VAL)
                print("Nessuna corrispondenza trovata per VWC_Val interpolato.")

            df_finale_val.to_excel(f'{out_dir}/data_for_regression_VWC_Val_interp_{TYPE}{gtag}.xlsx')

            if len(df_finale_val) > 2:
                xv = pd.to_numeric(df_finale_val['biom_value'], errors='coerce').values
                yv = pd.to_numeric(df_finale_val['VWC_Val'], errors='coerce').values

                fig_lin_val, ax_lin_val = plt.subplots(1, 1, figsize=[8, 8])
                x_val, y_val, x_out_val, y_out_val, x_line_val, y_line_val, stats_text_val = calc_stats_std(xv, yv)
                ax_lin_val.scatter(xv, yv)
                ax_lin_val.plot(x_line_val, y_line_val, color='orange', linestyle='--', alpha=0.7, lw=2)
                ax_lin_val.set_xlabel('in situ VWC (nearest)', fontsize=FS, fontweight=FW)
                ax_lin_val.set_ylabel('CWC ottico (S2 interpolato - Valencia)', fontsize=FS, fontweight=FW)
                fig_lin_val.suptitle(f'CWC S2 (Valencia, interp.) vs VWC in situ - {t_days_val}', fontsize=FS, fontweight=FW, y=0.96)
                if len(x_out_val) > 0:
                    ax_lin_val.scatter(x_out_val, y_out_val, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                ax_lin_val.text(0.05, 0.95, stats_text_val, transform=ax_lin_val.transAxes, fontsize=FS-6,
                                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                global_max_val = max(np.nanmax(xv), np.nanmax(yv))
                ax_lin_val.set_xlim([-0.2, global_max_val + 0.5])
                ax_lin_val.set_ylim([-0.2, global_max_val + 0.5])
                ax_lin_val.tick_params(axis='both', labelsize=FS)
                plt.setp(ax_lin_val.get_xticklabels(), fontweight=FW)
                plt.setp(ax_lin_val.get_yticklabels(), fontweight=FW)
                if ax_lin_val.get_legend_handles_labels()[0]:
                    ax_lin_val.legend(fontsize=FS, prop={'weight': FW})
                fig_lin_val.savefig(f'{out_fig_g}/regress_VWC_Val_interp_vs_insitu_bpp_{bpp}_{ORBITA}{TRACK}_{t_days_val}_{TYPE}.png')
                plt.close(fig_lin_val)
                print(f"Salvato: regress_VWC_Val_interp_vs_insitu_bpp_{bpp}_{ORBITA}{TRACK}_{t_days_val}.png ({len(df_finale_val)} punti)")
            else:
                print(f"Dati insufficienti per la regressione VWC_Val vs in situ ({len(df_finale_val)} match).")

            ############################################
            # --- REGRESSIONE VWC OTTICO vs VWC SAR ----
            ############################################
            df_vwc_s1_melt = df_mean_VWC.melt(
                id_vars=['RASTER_ID'], value_vars=date_cols_filtered_sorted,
                var_name='date_str', value_name='VWC_S1')
            df_vwc_opt_melt = df_mean_VWC_Val_interp_sel.melt(
                id_vars=['RASTER_ID'], value_vars=date_cols_filtered_sorted,
                var_name='date_str', value_name='VWC_opt')
            merged_opt_s1 = pd.merge(df_vwc_s1_melt, df_vwc_opt_melt, on=['RASTER_ID', 'date_str'])
            merged_opt_s1['VWC_S1'] = pd.to_numeric(merged_opt_s1['VWC_S1'], errors='coerce')
            merged_opt_s1['VWC_opt'] = pd.to_numeric(merged_opt_s1['VWC_opt'], errors='coerce')
            merged_opt_s1 = merged_opt_s1.dropna(subset=['VWC_S1', 'VWC_opt'])

            if len(merged_opt_s1) > 2:
                density_plot_regression(
                    merged_opt_s1['VWC_opt'], merged_opt_s1['VWC_S1'],
                    xlabel='CWC from S2 (interpolated)',
                    ylabel='VWC SAR (S1)',
                    title=f'CWC from S2 vs VWC SAR - bpp {bpp} - {ORBITA}{TRACK}',
                    out_path=f'{out_fig_g}/regress_VWC_opt_vs_S1_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png'
                )
            else:
                print(f"ATTENZIONE: sovrapposizione VWC_opt/VWC_S1 insufficiente per bpp={bpp}/{ORBITA}{TRACK}.")

            ts_store[(gruppo, bpp, RON)] = dict(
                df_mean=df_mean_VWC.copy(),
                dates=date_axis_datetime,
                cols=list(date_cols_filtered_sorted),
            )

            ############################################
            # -------- PLOT DELLA SERIE TEMPORALE ------
            ############################################
            for i in range(df_mean_VWC.shape[0]):
                id_current = df_mean_VWC['RASTER_ID'].iloc[i]
                crop_current = df_mean_VWC['CROP'].iloc[i]
                n_pix = df_mean_VWC['n_pixels'].iloc[i]

                # VWC ottico (date S2 originali)
                row_val = df_mean_VWC_Val[df_mean_VWC_Val['RASTER_ID'] == id_current]
                if not row_val.empty and val_date_cols_filtered:
                    s_val = pd.to_numeric(row_val.iloc[0][val_date_cols_filtered], errors='coerce').dropna()
                    val_dates = pd.to_datetime(s_val.index, format='%Y%m%d')
                    val_values = s_val.values
                else:
                    val_dates = pd.DatetimeIndex([])
                    val_values = np.array([])

                # In situ per questo campo, limitato al periodo analizzato
                search_term_i = str(df_mean_VWC['Field_ID'].iloc[i]).strip().lower()
                df_biom_i = biom_series_for_field(biom, search_term_i)
                if not df_biom_i.empty:
                    df_biom_i = df_biom_i[df_biom_i['date'].dt.month.between(mese_inizio, mese_fine)]

                # --- Barplot pixel NaN e negativi (salvataggio disattivato) ---
                fig_bar, (ax_bar1, ax_bar2) = plt.subplots(2, 1, figsize=[12, 10], sharex=True)
                ax_bar1.bar(date_axis_datetime, df_nan_VWC[date_cols_filtered_sorted].iloc[i], width=5)
                ax_bar1.set_ylabel('N° pixels', fontsize=FS, fontweight=FW)
                ax_bar1.set_title('NaN pixels per date', fontsize=FS, fontweight=FW)
                ax_bar2.bar(date_axis_datetime, df_invalid_VWC[date_cols_filtered_sorted].iloc[i], width=5)
                ax_bar2.set_ylabel('N° pixels', fontsize=FS, fontweight=FW)
                ax_bar2.set_xlabel('Date', fontsize=FS, fontweight=FW)
                ax_bar2.set_title('Negative pixels per date', fontsize=FS, fontweight=FW)
                ax_bar2.set_xticks(date_axis_datetime)
                ax_bar2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                fig_bar.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK} \n n° field pixels: {n_pix}',
                                 fontsize=FS, fontweight=FW, y=0.99)
                fig_bar.subplots_adjust(top=0.82, right=0.75, left=0.1, bottom=0.18)
                plt.setp(ax_bar2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax_bar1.get_yticklabels(), fontsize=FS, fontweight=FW)
                plt.setp(ax_bar2.get_yticklabels(), fontsize=FS, fontweight=FW)
                #fig_bar.savefig(f'{out_fig_g}/invalid_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}.png')
                plt.close(fig_bar)

                # --- Doppio pannello: VH/VV + VWC, VV + SSM ---
                fig, (axr1, axr2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
                ax1_twin = axr1.twinx()
                ax2_twin = axr2.twinx()

                l1, = axr1.plot(date_axis_datetime, df_mean_VHVV[date_cols_filtered_sorted].iloc[i],
                                color='red', marker='^', linestyle='-', linewidth=3, label='VH/VV')
                l2 = ax1_twin.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                                       yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o',
                                       linestyle='--', capsize=3, label='estim VWC', elinewidth=2, linewidth=3, alpha=0.8)
                lines_1 = [l1, l2]

                if val_values.size > 0:
                    l_val, = ax1_twin.plot(val_dates, val_values, color='orange', marker='^', linestyle='-',
                                           linewidth=3, label='CWC from S2 (Valencia)')
                    lines_1.append(l_val)

                if not df_biom_i.empty:
                    l_biom, = ax1_twin.plot(df_biom_i['date'].values, df_biom_i['biom_value'].values,
                                            color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                    lines_1.append(l_biom)

                axr1.set_ylabel('VH/VV [ratio]', color='red', fontsize=FS, fontweight=FW)
                ax1_twin.set_ylabel('VWC/CWC [kg/m²]', color='green', fontsize=FS, fontweight=FW)

                l3, = axr2.plot(date_axis_datetime, df_mean_VV[date_cols_filtered_sorted].iloc[i],
                                color='blue', marker='s', linestyle='-', linewidth=3, label='VV')
                l4, = ax2_twin.plot(date_axis_datetime, df_mean_SSM[date_cols_filtered_sorted].iloc[i],
                                    color='orange', marker='x', linestyle='--', linewidth=3, label='SSM')
                axr2.set_ylabel('VV', color='blue', fontsize=FS, fontweight=FW)
                ax2_twin.set_ylabel('SSM [m³/m³]', color='orange', fontsize=FS, fontweight=FW)

                axr2.set_xlabel('Data', fontsize=FS, fontweight=FW)
                axr2.set_xticks(date_axis_datetime)
                axr2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                plt.setp(axr2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(axr1.get_yticklabels(), fontsize=FS, fontweight=FW)
                plt.setp(axr2.get_yticklabels(), fontsize=FS, fontweight=FW)
                plt.setp(ax1_twin.get_yticklabels(), fontsize=FS, fontweight=FW)
                plt.setp(ax2_twin.get_yticklabels(), fontsize=FS, fontweight=FW)
                axr1.grid(True, linestyle='--', alpha=0.4)
                axr2.grid(True, linestyle='--', alpha=0.4)

                lines = lines_1 + [l3, l4]
                fig.legend(lines, [ln.get_label() for ln in lines], loc='center left', bbox_to_anchor=(0.7, 0.5),
                           prop={'weight': FW, 'size': FS})
                fig.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK}', fontsize=FS, fontweight=FW)
                fig.subplots_adjust(top=0.92, right=0.65, left=0.1, bottom=0.15)
                fig.savefig(f'{out_fig_g}/time_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png')
                plt.close(fig)

                # --- Grafico semplice: VWC SAR, ottico, in situ ---
                fig_vwc, ax_vwc = plt.subplots(1, 1, figsize=[9, 7])
                l2s, = ax_vwc.plot(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o',
                                   linestyle='--', label='estim VWC (SAR)', linewidth=3, alpha=0.8)
                lines_simple = [l2s]

                if val_values.size > 0:
                    l_opt_s, = ax_vwc.plot(val_dates, val_values, color='darkorange', marker='^', linestyle='-',
                                           linewidth=3, label='CWC from S2')
                    lines_simple.append(l_opt_s)

                if not df_biom_i.empty:
                    l_biom_s, = ax_vwc.plot(df_biom_i['date'].values, df_biom_i['biom_value'].values,
                                            color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                    lines_simple.append(l_biom_s)

                ax_vwc.set_ylabel('VWC/CWC [kg/m²]', fontsize=FS, fontweight=FW, labelpad=15)
                ax_vwc.set_xlabel('Data', fontsize=18, fontweight=FW)
                ax_vwc.set_xticks(date_axis_datetime)
                ax_vwc.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                plt.setp(ax_vwc.get_xticklabels(), rotation=45, ha='right', fontsize=18, fontweight=FW)
                plt.setp(ax_vwc.get_yticklabels(), fontsize=18, fontweight=FW)
                ax_vwc.grid(True, linestyle='--', alpha=0.4)
                ax_vwc.legend(lines_simple, [ln.get_label() for ln in lines_simple], loc='upper left',
                              framealpha=0.9, prop={'weight': FW, 'size': FS})
                fig_vwc.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp} - {ORBITA}{TRACK}',
                                 fontsize=FS, fontweight=FW, y=0.97)
                fig_vwc.subplots_adjust(top=0.88, bottom=0.22, left=0.1, right=0.97)
                fig_vwc.savefig(f'{out_fig_g}/vwc_sar_opt_insitu_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png',
                                dpi=200, bbox_inches='tight')
                plt.close(fig_vwc)

############################################
# --- REGRESSIONE COMBINATA TUTTE LE ORBITE --
############################################
for gruppo in GRUPPI:
    out_fig_g = out_fig if gruppo == GRUPPO_BASE else f'{out_fig}/{gruppo}'
    for bpp in bpp_list:
        pooled = []
        fig_c, ax_c = plt.subplots(1, 1, figsize=[8, 8])

        for RON in RONs:
            d = all_regr.get((gruppo, bpp, RON))
            if d is None or d.empty:
                continue
            xb = pd.to_numeric(d['biom_value'], errors='coerce')
            yv = pd.to_numeric(d['VWC'], errors='coerce')
            m = xb.notna() & yv.notna()
            ax_c.scatter(xb[m], yv[m], s=80, color=COLORS[RON], marker=MARKERS[RON],
                         alpha=0.8, label=RON, edgecolor='k', linewidth=0.8)
            pooled.append(pd.DataFrame({'x': xb[m].values, 'y': yv[m].values}))

        P = pd.concat(pooled, ignore_index=True) if pooled else pd.DataFrame(columns=['x', 'y'])
        if len(P) <= 2:
            print(f"Punti insufficienti per la regressione combinata ({gruppo}, bpp {bpp}): {len(P)}")
            plt.close(fig_c)
            continue

        x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(P['x'].values, P['y'].values)
        ax_c.plot(x_line, y_line, 'k--', lw=3, alpha=0.7, label='Regression (all)')
        if len(x_out) > 0:
            ax_c.scatter(x_out, y_out, color='red', marker='x', s=120, linewidths=3,
                         label='Outliers (>2s)', zorder=10)
        ax_c.text(0.05, 0.95, stats_text, transform=ax_c.transAxes, fontsize=FS-2,
                  fontweight=FW, verticalalignment='top',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        gmax = max(P['x'].max(), P['y'].max())
        ax_c.set_xlim([-0.2, gmax + 0.5])
        ax_c.set_ylim([-0.1, gmax + 0.5])
        ax_c.set_xlabel('in situ VWC (nearest)', fontsize=FS, fontweight=FW)
        ax_c.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
        ax_c.tick_params(axis='both', labelsize=FS)
        plt.setp(ax_c.get_xticklabels(), fontweight=FW)
        plt.setp(ax_c.get_yticklabels(), fontweight=FW)
        ax_c.legend(loc='lower right', prop={'weight': FW, 'size': FS})
        fig_c.suptitle(f'{gruppo} - bpp: {bpp} - {"+".join(RONs)} - {t_days} - {ANNO}',
                       fontsize=FS, fontweight=FW, y=0.96)
        fig_c.savefig(f'{out_fig_g}/regress_pixels_field_bpp_{bpp}_{"_".join(RONs)}_{t_days}_{TYPE}.png',
                      dpi=200, bbox_inches='tight')
        plt.close(fig_c)
