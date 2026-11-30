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
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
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
from utils import *
from dateutil.relativedelta import relativedelta
import datetime

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "JDS"
ANNO_INIZIO = 2025
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'

if SENS == 'S1':
    if SITO == 'ApulianTav':
        RONs = [ 'A146', 'D124']
        bpp_list = [0.12, 0.1]
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020,2021, 2022, 2023, 2024, 2025, 2026]
        ANNI = [2022]
    if SITO == 'Cologne':
        RONs = [ 'D37', 'A88', 'D139']
        bpp_list = [ 0.1,0.12, 0.14]
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020,2021, 2022, 2023, 2024, 2025, 2026]
    if SITO == 'JDS':
        RONs = [ 'D95', 'A117']
        bpp_list = [ 0.1,0.12, 0.14]
        ANNI = [ 2021, 2022, 2023, 2024, 2025, 2026]
if SENS == 'SAO1':
    if SITO == 'ApulianTav':
        RON_S1 = 'D124'
        RONs = ['AS4', 'AS3', 'DS4']
        bpp_list = [ 0.12, 0.1]
        ANNI = [2025]
    if SITO == 'Cologne':
        RON_S1 = 'D37'
        RONs = ['AS4', 'AS3', 'DS4', 'DS3']
        bpp_list = [ 0.1,0.12, 0.14, 0.2]
        ANNI = [2025]


MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

version = '_V11'



############################################
# ----------------- LOOP -------------------
############################################

for ANNO_INIZIO in ANNI:
    for RON in RONs:
        # --- DIRECTORY ---
        if SENS == 'S1':
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            dir_vwc   = f'/home/rossi/mnt/hav/soil/work/data_SR//VWC/output_VWC{version}/{SITO}'
        elif SENS == 'SAO1':
            dir_vwc   = f'/home/rossi/mnt/hav/soil/work/data_SR//VWC/output_VWC_SAO1{version}/{SITO}'
            match = re.match(r"([AD])(\D\d)", RON)

        ORBITA = match.group(1)
        TRACK  = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")


        df_vhvv = get_VHVV_data(
                    DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)

        for bpp in bpp_list:

            dir_VWC_cycle_1 = [os.path.join(f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_cycle1",f) for f in os.listdir(f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_cycle1")]
            print(dir_VWC_cycle_1)
            dir_VWC_cycle_2 = [os.path.join(f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_cycle2", f) for f in os.listdir(f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_cycle2")]
            print(dir_VWC_cycle_2)
            dir_vwc_m = f'{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_merged/'
            os.makedirs(dir_vwc_m, exist_ok=True)

            # Load degli stack per ogni ciclo
            VWC_df_cycle1 = load_df_from_pathlist(dir_VWC_cycle_1)
            VWC_df_cycle2 = load_df_from_pathlist(dir_VWC_cycle_2)
            print(VWC_df_cycle1)
            print(VWC_df_cycle2)
            reference_path = VWC_df_cycle1.iloc[0]['filepath']
            dates = np.unique(np.concatenate([VWC_df_cycle1['date'].dropna().dt.date.values,
            VWC_df_cycle2['date'].dropna().dt.date.values]))
            dates = np.array([d for d in dates if d.year == ANNO_INIZIO])
            print(dates)
            for date in dates:

                merged_VWC_filepath = f'{dir_vwc_m}/VWC_merged_{date.strftime("%Y%m%d")}.tif'
                VWC_date_cycle1 = None
                VWC_date_cycle2 = None

                # --- Cycle 1 ---
                match1 = VWC_df_cycle1[VWC_df_cycle1['date'].dt.date == date]
                if not match1.empty:
                    dir_VWC_cycle1 = match1['filepath'].iloc[0]
                    print
                    if os.path.exists(dir_VWC_cycle1):
                        VWC_date_cycle1 = open_raster(dir_VWC_cycle1)
                    else:
                        print(f"[WARNING] File non trovato per cycle1 in data {date}: {dir_VWC_cycle1}")
                else:
                    print(f"[INFO] Nessun dato cycle1 per la data {date}")

                # --- Cycle 2 ---
                match2 = VWC_df_cycle2[VWC_df_cycle2['date'].dt.date == date]
                if not match2.empty:
                    dir_VWC_cycle2 = match2['filepath'].iloc[0]
                    if os.path.exists(dir_VWC_cycle2):
                        VWC_date_cycle2 = open_raster(dir_VWC_cycle2)
                    else:
                        print(f"[WARNING] File non trovato per cycle2 in data {date}: {dir_VWC_cycle2}")
                else:
                    print(f"[INFO] Nessun dato cycle2 per la data {date}")

                # --- Gestione a valle: cosa fare se uno dei due manca ---
                if VWC_date_cycle1 is None and VWC_date_cycle2 is None:
                    print(f"[SKIP] Nessun raster disponibile per la data {date}, salto.")
                    continue
                elif VWC_date_cycle1 is None:
                    VWC_merged = VWC_date_cycle2   # solo cycle2 disponibile
                elif VWC_date_cycle2 is None:
                    VWC_merged = VWC_date_cycle1   # solo cycle1 disponibile
                else:
                    # entrambi disponibili: qui la tua logica di merge/mosaico originale
                    print(f"Data: {date}")
                    print(f"  File cycle1: {dir_VWC_cycle1 if 'dir_VWC_cycle1' in locals() else 'N/A'}")
                    print(f"  File cycle2: {dir_VWC_cycle2 if 'dir_VWC_cycle2' in locals() else 'N/A'}")
                    stacked = np.stack([VWC_date_cycle1, VWC_date_cycle2])
                    VWC_merged = np.nansum(stacked, axis=0)
                    #both_nan = np.isnan(VWC_date_cycle1) & np.isnan(VWC_date_cycle2)
                    #VWC_merged[both_nan] = np.nan


                # Salviamo il raster ottenuto dal merge dei diversi cicli
                if isinstance(VWC_merged, np.ndarray):
                    ref_ds = rioxarray.open_rasterio(reference_path)
                    if 'band' in ref_ds.dims and ref_ds.sizes['band'] == 1:
                        ref_ds = ref_ds.squeeze('band', drop=True)

                    VWC_merged = xr.DataArray(
                        VWC_merged,
                        dims=ref_ds.dims,
                        coords=ref_ds.coords,
                    )
                    VWC_merged = VWC_merged.rio.write_crs(ref_ds.rio.crs)
                    VWC_merged = VWC_merged.rio.write_transform(ref_ds.rio.transform())

                save_raster(VWC_merged, reference_path, merged_VWC_filepath)









