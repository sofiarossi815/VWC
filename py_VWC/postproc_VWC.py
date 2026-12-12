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

if SITO == 'ApulianTav':
    RONs = [ 'A146', 'D124']
    RONs = ['A44']
    ANNI = [ 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

    bpp_list = [0.1]
if SITO == 'Cologne':
    RONs = [ 'D37', 'A88', 'D139']
    RONs = ['A15']
    ANNI = [ 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    bpp_list = [0.12]
if SITO == 'JDS':
    RONs = [ 'D95', 'A117']
    ANNI = [ 2021, 2022, 2023, 2024, 2025]
    bpp_list = [ 0.1]


# Griglia di riferimento del sito: ogni stack viene portato su questa griglia prima del
# ricampionamento a 250 m, così i blocchi 3x3 coincidono per tutte le orbite (e con il CWC).
# None = nessun allineamento (le orbite del sito hanno già la stessa griglia).
REF_GRID = {
    'Cologne': '/home/rossi/mnt/hav/soil/work/data_SR/VWC/output_VWC_V18/Cologne/'
               'output_VWC_S1_D37_0.12_2019_merged/VWC_merged_20190103.tif',   # D37
}.get(SITO)

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
V = 18
version = f'_V{V}'
TYPE = 'merged'

dir_vwc_avg_glob = f'/home/rossi/output_VWC{version}_avg_250m_2016-2025/{SITO}'
os.makedirs(dir_vwc_avg_glob, exist_ok = True)

############################################
# ----------------- LOOP -------------------
############################################
seasons = ['winter', 'spring', 'summer', 'autumn']
from collections import defaultdict

# chiave: (RON, bpp, periodo, stat) -> lista di raster, uno per anno
medie_per_anno = defaultdict(list)
ref_paths = {}   # raster di riferimento per save_raster, per ogni (RON, bpp)

def accumula(arr, RON, bpp, periodo, stat, anno):
    # expand_dims aggiunge la dimensione 'year'; compute() evita di accumulare grafi dask
    medie_per_anno[(RON, bpp, periodo, stat)].append(
        arr.expand_dims(year=[anno]).compute()
    )

for ANNO in ANNI:
    print(ANNO)

    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        dir_vwc = f'/home/rossi/mnt/hav/soil/work/data_SR/VWC/output_VWC{version}/{SITO}'
        os.makedirs(dir_vwc, exist_ok = True)
        dir_vwc_avg = f'/home/rossi//output_VWC{version}_avg_250m/{SITO}'
        os.makedirs(dir_vwc_avg, exist_ok = True)
        plot_dir = f'/home/rossi/VWC/{SITO}/plots_{ANNO}_{ORBITA}{TRACK}{version}'
        os.makedirs(plot_dir, exist_ok = True)
        dir_rough = f'/home/rossi//mnt/hav/soil/work/data_SR/VWC/roughness{version}/{SITO}/bare_roughness_{ANNO}_{SENS}_{RON}/output_roughness_{SENS}_{RON}_{ANNO}_cycle1'
        #list_rough = [os.path.join(dir_rough, f) for f in os.listdir(dir_rough) if not re.search(r'_250m_', f)]
        #rough_stack = load_stack_from_pathlist(list_rough, name="rough", chunks="auto")
        #downsamp_rough_stack_mean, downsamp_rough_stack_std  = downsampling_stack(rough_stack, down_fact = 3, valist_th = 3)
        #save_stack_as_geotiffs(downsamp_rough_stack_mean, output_folder=f"{dir_rough}", param="roughness_preveg_250m_avg")
        #save_stack_as_geotiffs(downsamp_rough_stack_std, output_folder=f"{dir_rough}", param="roughness_preveg_250m_std")

        for bpp in bpp_list:
            dir_vwc_fieldscale = f'/home/rossi/VWC/output_VWC{version}/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}'
            os.makedirs(dir_vwc_fieldscale, exist_ok = True)


            print(bpp)
            df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, TYPE)
            print(df_VWC)
            # Anno/traccia senza mappe registrate nel DB per questa versione: si salta
            if df_VWC.empty:
                print(f"[SKIP] Nessuna mappa VWC {TYPE} V{V} per {SITO} {RON} bpp={bpp} {ANNO}")
                continue
            VWC_stack = load_stack_from_df(df_VWC, "VWC")
            if REF_GRID is not None:
                VWC_stack = align_to_ref_grid(VWC_stack, REF_GRID)

            # Rimuovo i valori non fisici
            VWC_stack_filtered = filter_negative_vals(VWC_stack)

            # Filtro i valori che eccedono lo zscore impostato
            #VWC_stack_filtered_zscore = filter_outliers_zscore(VWC_stack_filtered, z_threshold = 2.0)

            # Applico lo smoothing temporale
            smoothed_VWC_stack= rolling_average_stack(VWC_stack_filtered, time_wind = 3)                            # Valori negativi filtrati
            save_stack_as_geotiffs(smoothed_VWC_stack, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_merged", param="VWC_sm")

            #smoothed_VWC_stack_zscore = rolling_average_stack(VWC_stack_filtered_zscore, time_wind = 3)              # Filtro in base allo z-score
            #save_stack_as_geotiffs(smoothed_VWC_stack_zscore, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_merged", param="VWC_sm_zscore")

            # Downsampling spaziale delle mappe con lo smoothing temporale
            downsamp_VWC_stack_mean, downsamp_VWC_stack_std  = downsampling_stack(smoothed_VWC_stack, down_fact = 3, valist_th = 3)                      # Valori negativi filtrati

            print(downsamp_VWC_stack_mean.time)

            VWC_avg_media = downsamp_VWC_stack_mean.mean(dim="time", skipna=True)
            save_raster(VWC_avg_media, df_VWC['filepath'].iloc[0] ,f'{dir_vwc_avg}/VWC_avg_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_250m_smooth.tif')
            VWC_std_media = downsamp_VWC_stack_std.mean(dim="time", skipna=True)
            save_raster(VWC_std_media, df_VWC['filepath'].iloc[0], f'{dir_vwc_avg}/VWC_std_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_250m_smooth.tif')
            ref_paths[(RON, bpp)] = df_VWC['filepath'].iloc[0]
            accumula(VWC_avg_media, RON, bpp, 'annual', 'avg', ANNO)
            accumula(VWC_std_media, RON, bpp, 'annual', 'std', ANNO)
            # Medie stagionali della media
            VWC_stack_wint_avg = downsamp_VWC_stack_mean.sel(time=slice(f"{ANNO}-01-01", f"{ANNO}-03-20"))
            VWC_stack_spring_avg = downsamp_VWC_stack_mean.sel(time=slice(f"{ANNO}-03-21", f"{ANNO}-06-20"))
            VWC_stack_summer_avg = downsamp_VWC_stack_mean.sel(time=slice(f"{ANNO}-06-21", f"{ANNO}-09-22"))
            VWC_stack_aut_avg = downsamp_VWC_stack_mean.sel(time=slice(f"{ANNO}-09-23", f"{ANNO}-12-31"))

            # Medie stagionali della std
            VWC_stack_wint_std = downsamp_VWC_stack_std.sel(time=slice(f"{ANNO}-01-01", f"{ANNO}-03-20"))
            VWC_stack_spring_std = downsamp_VWC_stack_std.sel(time=slice(f"{ANNO}-03-21", f"{ANNO}-06-20"))
            VWC_stack_summer_std = downsamp_VWC_stack_std.sel(time=slice(f"{ANNO}-06-21", f"{ANNO}-09-22"))
            VWC_stack_aut_std = downsamp_VWC_stack_std.sel(time=slice(f"{ANNO}-09-23", f"{ANNO}-12-31"))

            list_stak_avg = [VWC_stack_wint_avg, VWC_stack_spring_avg, VWC_stack_summer_avg, VWC_stack_aut_avg]
            list_stak_std = [VWC_stack_wint_std, VWC_stack_spring_std, VWC_stack_summer_std, VWC_stack_aut_std]

            for stack_avg, stack_std, season in zip(list_stak_avg, list_stak_std, seasons):
                print(stack_avg.time)
                print(stack_std.time)
                VWC_stack_avg_media =  stack_avg.mean(dim="time", skipna=True)
                save_raster(VWC_stack_avg_media, df_VWC['filepath'].iloc[0], f'{dir_vwc_avg}/VWC_avg_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_{season}_250m_smooth.tif')
                VWC_stack_std_media =  stack_std.mean(dim="time", skipna=True)
                save_raster(VWC_stack_std_media, df_VWC['filepath'].iloc[0], f'{dir_vwc_avg}/VWC_std_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_{season}_250m_smooth.tif')
                accumula(VWC_stack_avg_media, RON, bpp, season, 'avg', ANNO)
                accumula(VWC_stack_std_media, RON, bpp, season, 'std', ANNO)



            save_stack_as_geotiffs(downsamp_VWC_stack_mean, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_merged", param="VWC_250m_sm_avg")
            save_stack_as_geotiffs(downsamp_VWC_stack_std, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO}_merged", param="VWC_250m_sm_std")



ANNO_INI, ANNO_FIN = 2016, 2025

for (RON, bpp, periodo, stat), lista in medie_per_anno.items():

    stack_anni = xr.concat(lista, dim="year").sel(year=slice(ANNO_INI, ANNO_FIN))
    print(RON, bpp, periodo, stat, stack_anni.year.values)

    media_tot = stack_anni.mean(dim="year", skipna=True)

    suffisso = "" if periodo == "annual" else f"_{periodo}"
    out = f'{dir_vwc_avg_glob}/VWC_{stat}_{SENS}_{RON}_{bpp}_{ANNO_INI}_{ANNO_FIN}{suffisso}_250m_smooth.tif'
    save_raster(media_tot, ref_paths[(RON, bpp)], out)







