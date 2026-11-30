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
from utils import *

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
ANNI = [2024,2025]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
#ORBITA = 'D'    # 'A' per Ascending, 'D' per Descending
#TRACK = 124     # Il numero della track
RONs = ['D124','A146']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

############################################
# ---------------- OUTPUTS -----------------
############################################

dir_vv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vv'
os.makedirs(dir_vv_fieldscale, exist_ok = True)
dir_vhvv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vhvv'
os.makedirs(dir_vhvv_fieldscale, exist_ok = True)
dir_ssm_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ssm'
os.makedirs(dir_ssm_fieldscale, exist_ok = True)
dir_mask_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_mask'
os.makedirs(dir_mask_fieldscale, exist_ok = True)




for ANNO in ANNI:
    print(ANNO)
    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")


        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text= get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
        df_vh_masked = get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, 1, SENS)

        df_vv = df_vv.drop_duplicates(subset=['date'], keep='first')
        df_vh = df_vh.drop_duplicates(subset=['date'], keep='first')
        df_SSM = df_SSM.drop_duplicates(subset=['date'], keep='first')
        df_vh_masked = df_vh_masked.drop_duplicates(subset=['date'], keep='first')

        # Creo le stack
        stack_vv = load_stack_from_df(df_vv, "VV")
        stack_vh = load_stack_from_df(df_vh, "VH")
        stack_ssm = load_stack_from_df(df_SSM, "SSM")
        stack_mask = load_stack_from_df(df_vh_masked, "mask")
        stack_ssm = stack_ssm.reindex_like(stack_vv, method="nearest")
        stack_vh_vv = stack_vh/stack_vv
        get_field_scale_info_fast(df_vh, df_shape, df_raster, stack_vv, dir_vv_fieldscale, 'VV', ANNO, ORBITA, TRACK)
        get_field_scale_info_fast(df_vh, df_shape, df_raster, stack_vh_vv, dir_vhvv_fieldscale, 'VHVV', ANNO, ORBITA, TRACK)
        get_field_scale_info_fast(df_vh, df_shape, df_raster, stack_ssm, dir_ssm_fieldscale, 'SSM', ANNO, ORBITA, TRACK)
        get_field_scale_info_fast(df_vh, df_shape, df_raster, stack_mask, dir_mask_fieldscale, 'mask', ANNO, ORBITA, TRACK)


