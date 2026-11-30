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
from utils_original import *

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
ANNI = [2022]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
#ORBITA = 'D'    # 'A' per Ascending, 'D' per Descending
#TRACK = 124     # Il numero della track
RONs = ['D124','A146']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.1]

############################################
# ----------------- LOOP -------------------
############################################


for ANNO in ANNI:
    print(ANNO)
    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

        # Leggi il database per ogni anno e ogni orbita
        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text= get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
        df_vh_masked = get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, 1, SENS)
        df_vv = df_vv.drop_duplicates(subset=['date'], keep='first')
        df_vh = df_vh.drop_duplicates(subset=['date'], keep='first')
        df_SSM = df_SSM.drop_duplicates(subset=['date'], keep='first')
        df_vh_masked = df_vh_masked.drop_duplicates(subset=['date'], keep='first')
        print(df_SSM['filepath'])
        # Inizializza i path legati alla roughess
        dir_rough = f'/ocean/work/data_SR/VWC/roughness/{SITO}/mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough, exist_ok = True)
        dir_rough_time = f'/ocean/work/data_SR/VWC/roughness/{SITO}/mappe_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough_time, exist_ok = True)
        dir_rough_fieldscale = f'/home/rossi/VWC/roughness/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough_fieldscale, exist_ok = True)
        dir_vwc = f'/ocean/work/data_SR/VWC/output_VWC/{SITO}'
        os.makedirs(dir_vwc, exist_ok = True)

        # Calcolo della roughness

        result_back, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, soglia_bare=10**(-8/10))
        mean_roughness_2d = (roughness_map1 + roughness_map2) / 2
        mean_roughness_3d = (roughness_map1 + roughness_map2 + roughness_map3) / 3

        path_riferimento = df_vv.iloc[0]['filepath']
        save_raster(result_dataarray = result_back, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_back_{SITO}_{str(M_FINE)}.tif"))
        save_raster(result_dataarray = roughness_map1, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t1_back_{SITO}_{str(M_FINE)}.tif"))
        save_raster(result_dataarray = roughness_map2, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t2_back_{SITO}_{str(M_FINE)}.tif"))
        save_raster(result_dataarray = roughness_map3, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t3_back_{SITO}_{str(M_FINE)}.tif"))
        save_raster(result_dataarray = mean_roughness_2d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_2d_back_{SITO}_{str(M_FINE)}.tif"))
        save_raster(result_dataarray = mean_roughness_3d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_3d_back_{SITO}_{str(M_FINE)}.tif"))
        rough_stack = run_pre_vegetation_roughness(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, result_back)
        save_stack_as_geotiffs(rough_stack, output_folder=dir_rough_time, param = "rough")
        '''if df_shape.shape[0] > 0:
            get_field_scale_info_fast(df_vh, df_shape, df_raster, rough_stack, dir_rough_fieldscale, 'rough', ANNO, ORBITA, TRACK)'''

        for bpp in bpp_list:
            print(bpp)
            dir_vwc_fieldscale = f'/home/rossi/VWC/output_VWC/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}'
            os.makedirs(dir_vwc_fieldscale, exist_ok = True)
            # Blocco VWC
            vwc_stack = run_dynamic_VWC(df_vv, df_SSM, df_text, df_inc, result_back, mean_roughness_2d, bpp, SENS, POL)
            vwc_stack_masked = run_dynamic_masking(vwc_stack, df_vh_masked)
            save_stack_as_geotiffs(vwc_stack_masked, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC")
            '''if df_shape.shape[0] > 0:
                get_field_scale_info_fast(df_vh, df_shape, df_raster, vwc_stack_masked, dir_vwc_fieldscale, 'VWC', ANNO, ORBITA, TRACK)'''
