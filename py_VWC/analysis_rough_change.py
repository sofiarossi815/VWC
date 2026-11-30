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
from utils_analysis import *
from datetime import datetime
from scipy.stats import pearsonr
import seaborn as sns
import statistics

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SITO = "ApulianTav"
ANNO = 2022
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
ORBITA = 'D'    # 'A' per Ascending, 'D' per Descending
TRACK = 124     # Il numero della track
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

flag_field_scale = 0
flag_analysis = 1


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
bpp_list = [0.05, 0.08, 0.1]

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

        # Leggi path della roughess
        dir_rough = f'/ocean/work/data_SR/VWC/roughness/{SITO}/mappe_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_fieldscale = f'/home/rossi/VWC/roughness/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        pathlist_rough = [os.path.join(dir_rough, f) for f in os.listdir(dir_rough)]
        print(pathlist_rough)

        # Output directories
        out_dir = f'/ocean/work/data_SR/VWC/roughness/{SITO}/mappe_change_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(out_dir, exist_ok = True)

        # Creazione dello stack dai filepaths
        rough_stack = load_stack_from_pathlist(pathlist_rough, name="Stack", chunks={'x': 500, 'y': 500})
        change_rough_stack = run_roughness_change(rough_stack)
        save_stack_as_geotiffs(rough_stack, output_folder=out_dir, param="change_rough")


