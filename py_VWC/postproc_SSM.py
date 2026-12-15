import os
import re
import sys
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
import sqlite3
import geopandas as gpd
from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *
from collections import defaultdict

def get_stats(df_mean_VWC, filename):
    col_to_excl = ['RASTER_ID', 'CROP', 'n_pixels']
    col_VWC = df_mean_VWC.columns.drop(col_to_excl)
    if not df_mean_VWC.empty:
        # Calcolo delle statistiche
        stats = df_mean_VWC[col_VWC].agg(['mean', 'std', 'min', 'max'], axis=1)

        col_escluse = df_mean_VWC.columns.drop(col_VWC)
        df_completo = df_mean_VWC[col_escluse].join(stats)
        df_completo.to_excel(f'/home/rossi/VWC/{SITO}/stats_{filename}')
        return df_completo
    else:
        # Gestione del DataFrame vuoto
        print("Avviso: il DataFrame 'df_mean_VWC' è vuoto in questa fase dell'esecuzione.")


############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"

M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'

ROOT_SSM = "/home/rossi/mnt/ocean/SMOSAR_v3/SMOSAR_v3_0_sites/Output_P_SSM_maps/"

if SITO == 'ApulianTav':
    RONs = [ 'A146', 'D124', 'A44']
    ANNI = [ 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    SSM_PATH_DICT = {'A146': f"{ROOT_SSM}Apulia_S1_A146_S1_GTC_MN02_RL4200/STCD_run_v3_0_20260611/",
                 'D124': f"{ROOT_SSM}Apulia_S1_D124_S1_GTC_MN03_RL4200/STCD_run_v3_0_20260611/",
                 'A44': f"{ROOT_SSM}Apulia_S1_A044_S1_GTC_MN02_RL4200/STCD_run_v3_0_20260611/"}

if SITO == 'Cologne':
    RONs = [ 'D37', 'A88', 'D139', 'A15']
    ANNI = [ 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    SSM_PATH_DICT = {'D37': f"{ROOT_SSM}Cologne_S1_D037_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                     'A88': f"{ROOT_SSM}Cologne_S1_A088_S1_GTC_MN02_RL5090/STCD_run_v3_0_20260611/",
                     'D139': f"{ROOT_SSM}Cologne_S1_D139_S1_GTC_MN02_RL5110/STCD_run_v3_0_20260611/",
                     'A15': f"{ROOT_SSM}Cologne_S1_A015_S1_GTC_MN02_RL5100/STCD_run_v3_0_20260611/"
                     }


if SITO == 'JDS':
    RONs = [ 'D95', 'A117']
    ANNI = [ 2021, 2022, 2023, 2024, 2025]



# Griglia di riferimento del sito: ogni stack viene portato su questa griglia prima del
# ricampionamento a 250 m, così i blocchi 3x3 coincidono per tutte le orbite (e con il CWC).
# None = nessun allineamento (le orbite del sito hanno già la stessa griglia).
REF_GRID = {
    'Cologne': '/home/rossi/mnt/hav/soil/work/data_SR/VWC/output_VWC_V18/Cologne/'
               'output_VWC_S1_D37_0.12_2019_merged/VWC_merged_20190103.tif',   # D37
}.get(SITO)

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

# Le mappe SSM sono int16: valore = SSM [m3/m3] * 10000 (es. 50% -> 0.5 -> 5000); 0 = nodata.
# Le medie restano nella stessa scala (x10000), senza conversione.

dir_ssm_avg_glob = f'/home/rossi/output_ssm_avg_250m_2015-2025/{SITO}'
os.makedirs(dir_ssm_avg_glob, exist_ok = True)


def ssm_df_from_pathlist(pathlist):
    """DataFrame filepath/date per le mappe SSM. La data si legge dal nome del file
    (SSM_P_YYYYMMDD_...), non dal percorso: la cartella STCD_run_v3_0_YYYYMMDD contiene
    la data del run, che load_df_from_pathlist prenderebbe al posto di quella di acquisizione."""
    df = pd.DataFrame({'filepath': pathlist})
    nomi = df['filepath'].map(os.path.basename)
    df['date'] = pd.to_datetime(nomi.str.extract(r'^SSM_P_(\d{8})_')[0], format='%Y%m%d', errors='coerce')
    n_nat = int(df['date'].isna().sum())
    if n_nat:
        print(f"ATTENZIONE: {n_nat} file SSM senza data riconoscibile nel nome, scartati")
        df = df.dropna(subset=['date'])
    return df


def load_ssm_stack(df, name):
    """Stack temporale delle mappe SSM a 250 m (ENVI int16) di una sola orbita.
    - 0 = nodata -> NaN (non entra nelle medie); valori lasciati in scala x10000.
    - Le slice della stessa data (frame consecutivi della stessa acquisizione) vengono
      unite in un'unica mappa: dove si sovrappongono vale la prima slice in ordine di nome.
    Restituisce None se il dataframe è vuoto."""
    if df is None or df.empty:
        return None
    arrays, dates = [], []
    for date, grp in df.sort_values('filepath').groupby('date'):
        merged = None
        for p in grp['filepath']:
            a = xr.open_dataset(p, engine="rasterio", chunks="auto", mask_and_scale=False) \
                  .band_data.isel(band=0, drop=True)
            a = a.where(a > 0).astype("float32")
            merged = a if merged is None else merged.combine_first(a)
        if len(grp) > 1:
            print(f"{name} {date.date()}: unite {len(grp)} slice")
        arrays.append(merged)
        dates.append(date)
    stack = xr.concat(arrays, dim=pd.Index(dates, name='time'), join="exact")
    stack.name = name
    return stack


############################################
# ----------------- LOOP -------------------
############################################
seasons = ['winter', 'spring', 'summer', 'autumn']

# chiave: (RON, periodo, stat) -> lista di raster, uno per anno
medie_per_anno = defaultdict(list)
ref_paths = {}   # raster di riferimento per save_raster, per ogni RON

def accumula(arr, RON, periodo, stat, anno):
    # expand_dims aggiunge la dimensione 'year'; compute() evita di accumulare grafi dask
    medie_per_anno[(RON, periodo, stat)].append(
        arr.expand_dims(year=[anno]).compute()
    )


for RON in RONs:
    match = re.match(r"([a-zA-Z])(\d+)", RON)
    ORBITA = match.group(1)
    TRACK = match.group(2)
    print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
    dir_ssm_avg = f'/home/rossi//output_SSM_avg_250m/{SITO}'
    os.makedirs(dir_ssm_avg, exist_ok = True)

    RON_PATH = SSM_PATH_DICT[f'{RON}']
    pathlist_mean = [os.path.join(RON_PATH, f) for f in os.listdir(RON_PATH) if f.endswith("MAP.img_STmean250")]
    pathlist_std  = [os.path.join(RON_PATH, f) for f in os.listdir(RON_PATH) if f.endswith("MAP.img_STstddev250")]

    # niente deduplica sulla data: le slice della stessa data si uniscono in load_ssm_stack
    df_SSM_mean = ssm_df_from_pathlist(pathlist_mean)
    df_SSM_std = ssm_df_from_pathlist(pathlist_std)
    print(f"{RON}: {len(df_SSM_mean)} mappe mean, {len(df_SSM_std)} mappe std, "
          f"anni {sorted(df_SSM_mean['date'].dt.year.unique())}")

    for ANNO in ANNI:
        df_SSM_mean_ANNO = df_SSM_mean[df_SSM_mean['date'].dt.year == ANNO]
        df_SSM_std_ANNO = df_SSM_std[df_SSM_std['date'].dt.year == ANNO]
        if df_SSM_mean_ANNO.empty or df_SSM_std_ANNO.empty:
            print(f"[SKIP] Nessuna mappa SSM 250 m per {SITO} {RON} {ANNO}")
            continue
        SSM_stack_mean = load_ssm_stack(df_SSM_mean_ANNO, "SSM_mean")
        SSM_stack_std = load_ssm_stack(df_SSM_std_ANNO, "SSM_std")
        ref_path = df_SSM_mean_ANNO['filepath'].iloc[0]
        ref_paths[RON] = ref_path

        SSM_avg_media = SSM_stack_mean.mean(dim="time", skipna=True)
        save_raster(SSM_avg_media, ref_path, f'{dir_ssm_avg}/SSM_avg_{SENS}_{ORBITA}{TRACK}_{ANNO}_250m.tif')
        SSM_std_media = SSM_stack_std.mean(dim="time", skipna=True)
        save_raster(SSM_std_media, ref_path, f'{dir_ssm_avg}/SSM_std_{SENS}_{ORBITA}{TRACK}_{ANNO}_250m.tif')
        accumula(SSM_avg_media, RON, 'annual', 'avg', ANNO)
        accumula(SSM_std_media, RON, 'annual', 'std', ANNO)

        # Medie stagionali della media
        SSM_stack_wint_avg = SSM_stack_mean.sel(time=slice(f"{ANNO}-01-01", f"{ANNO}-03-20"))
        SSM_stack_spring_avg = SSM_stack_mean.sel(time=slice(f"{ANNO}-03-21", f"{ANNO}-06-20"))
        SSM_stack_summer_avg = SSM_stack_mean.sel(time=slice(f"{ANNO}-06-21", f"{ANNO}-09-22"))
        SSM_stack_aut_avg = SSM_stack_mean.sel(time=slice(f"{ANNO}-09-23", f"{ANNO}-12-31"))

        # Medie stagionali della std
        SSM_stack_wint_std = SSM_stack_std.sel(time=slice(f"{ANNO}-01-01", f"{ANNO}-03-20"))
        SSM_stack_spring_std = SSM_stack_std.sel(time=slice(f"{ANNO}-03-21", f"{ANNO}-06-20"))
        SSM_stack_summer_std = SSM_stack_std.sel(time=slice(f"{ANNO}-06-21", f"{ANNO}-09-22"))
        SSM_stack_aut_std = SSM_stack_std.sel(time=slice(f"{ANNO}-09-23", f"{ANNO}-12-31"))

        list_stak_avg = [SSM_stack_wint_avg, SSM_stack_spring_avg, SSM_stack_summer_avg, SSM_stack_aut_avg]
        list_stak_std = [SSM_stack_wint_std, SSM_stack_spring_std, SSM_stack_summer_std, SSM_stack_aut_std]

        for stack_avg, stack_std, season in zip(list_stak_avg, list_stak_std, seasons):
            # stagione senza acquisizioni (es. anno parziale): nessuna mappa
            if stack_avg.sizes['time'] == 0 or stack_std.sizes['time'] == 0:
                print(f"[SKIP] {RON} {ANNO} {season}: nessuna data")
                continue
            print(stack_avg.time.values)
            SSM_stack_avg_media = stack_avg.mean(dim="time", skipna=True)
            save_raster(SSM_stack_avg_media, ref_path, f'{dir_ssm_avg}/SSM_avg_{SENS}_{ORBITA}{TRACK}_{ANNO}_{season}_250m.tif')
            SSM_stack_std_media = stack_std.mean(dim="time", skipna=True)
            save_raster(SSM_stack_std_media, ref_path, f'{dir_ssm_avg}/SSM_std_{SENS}_{ORBITA}{TRACK}_{ANNO}_{season}_250m.tif')
            accumula(SSM_stack_avg_media, RON, season, 'avg', ANNO)
            accumula(SSM_stack_std_media, RON, season, 'std', ANNO)


ANNO_INI, ANNO_FIN = 2015, 2025

for (RON, periodo, stat), lista in medie_per_anno.items():

    stack_anni = xr.concat(lista, dim="year").sel(year=slice(ANNO_INI, ANNO_FIN))
    print(RON, periodo, stat, stack_anni.year.values)

    media_tot = stack_anni.mean(dim="year", skipna=True)

    suffisso = "" if periodo == "annual" else f"_{periodo}"
    out = f'{dir_ssm_avg_glob}/SSM_{stat}_{SENS}_{RON}_{ANNO_INI}_{ANNO_FIN}{suffisso}_250m.tif'
    save_raster(media_tot, ref_paths[RON], out)
