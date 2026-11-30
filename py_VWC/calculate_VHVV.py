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
from py_VWC.utils.utils import *

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"



SITO = "Cologne"


M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'
if SENS == 'S1':
    if SITO == 'ApulianTav':
        RONs = ['A146', 'D124', 'A44']
        bpp_list = [0.12, 0.1]
        ANNI = [2014, 2015, 2016, 2017, 2018, 2019, 2020,2021, 2022, 2023, 2024, 2025, 2026]#
    elif SITO == 'Cologne':
        RONs = [ 'A15']#'D37', 'A88', 'D139',
        bpp_list = [ 0.1,0.12, 0.14, 0.2]
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020,2021, 202, 2023, 2024, 2025, 2026]
    elif SITO == 'JDS':
        RONs = [ 'D95', 'A117']
        bpp_list = [ 0.1,0.12, 0.14, 0.2]
        ANNI = [2021, 2022, 2023, 2024, 2025, 2026]
        ANNI = [2020]
elif SENS == 'SAO1':
    if SITO == 'ApulianTav':
            RONs = ['AS4', 'AS3', 'DS4']
            bpp_list = [0.12, 0.1]
            ANNI = [2015, 2016, 2017, 2018, 2019, 2020,2021, 202, 2023, 2024, 2025, 2026]
    elif SITO == 'Cologne':
        RONs = ['AS4', 'AS3', 'DS4', 'DS3']
        RONs = [ 'DS3']
        bpp_list = [ 0.1,0.12, 0.14, 0.2]
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020,2021, 202, 2023, 2024, 2025, 2026]

# selezionare 0 se si vuole usare il VV NON maskerato sia dinamicamente che staticamente
# selezionare 1 se si vuole usare il VV maskerato sia dinamicamente che staticamente
MASKED = 1      # 0 per file GTC originali, 1 per file già mascherati


rough_flag = 1
############################################
# ----------------- LOOP -------------------
############################################


for ANNO in ANNI:
    print(ANNO)
    for RON in RONs:
        if SENS == 'S1':
            match = re.match(r"([a-zA-Z])(\d+)", RON)
        elif SENS == 'SAO1':
            match = re.match(r"([AD])(\D\d)", RON)

        ORBITA = match.group(1)
        TRACK = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

        # =============================================================
        # -------- IMPORT DEI RASTER NECESSARI PER IL CALCOLO  --------
        # =============================================================
        dir_vhvv_fieldscale = f'/home/rossi/mnt/hav/soil/work/data_SR/{SITO}/{SENS}_clipped_{RON}/'
        os.makedirs(dir_vhvv_fieldscale, exist_ok = True)
        dir_vhvv_fieldscale_f = f'/home/rossi/{SITO}/{SENS}_clipped_{RON}/'
        os.makedirs(dir_vhvv_fieldscale_f, exist_ok = True)
        # Leggi il database per ogni anno e ogni orbita
        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text= get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
        df_vv = df_vv.drop_duplicates(subset=['date'], keep='first')
        df_vh = df_vh.drop_duplicates(subset=['date'], keep='first')
        print('VV masking')
        print(df_vv['masked'])
        print('VH masking')
        print(df_vh['masked'])

        stack_vv = load_stack_from_df(df_vv, "VV")
        stack_vh = load_stack_from_df(df_vh, "VH")
        try:
            stack_vhvv = stack_vh/stack_vv
            if MASKED == 0:
                save_stack_as_geotiffs(stack_vhvv, output_folder=dir_vhvv_fieldscale, folder_fallback = dir_vhvv_fieldscale_f, param = "clipped_VHVV")
            elif MASKED == 1:
                save_stack_as_geotiffs(stack_vhvv, output_folder=dir_vhvv_fieldscale, folder_fallback = dir_vhvv_fieldscale_f, param = "clipped_VHVV_masked")
        except:
            print(f"Date assenti")
            continue


