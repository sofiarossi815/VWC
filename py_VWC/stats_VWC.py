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

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SITO = "Cologne"
ANNI = [2021]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
RONs = ['D37', 'A88', 'D139','A15']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.12, 0.14]
V = 5
version = '_5'
TYPE = 'joinsen'


crops =['Spring soft wheat', 'Winter soft wheat']#, 'Potatoes', 'Silage maize (as main fodder)','Sugar beet', 'Winter turnip rape','Winter barley']
############################################
# ----------------- INPUTS -----------------
############################################
for ANNO in ANNI:
    print(ANNO)

    for crop in crops:
        crop_for_filenames = crop.replace(" ", "_")
        for RON in RONs:
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            ORBITA = match.group(1)
            TRACK = match.group(2)
            print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

            for bpp in bpp_list:
                print(bpp)

                df_stats_VWC = pd.read_excel(f'/home/rossi/VWC/{SITO}/VWC_stats_{crop_for_filenames}_{TYPE}_{bpp}_{ANNO}_{ORBITA}{TRACK}.xlsx')
                print(df_stats_VWC)

                fig, axs = plt.subplots(2,2,figsize=[12,12])
                ax1, ax2, ax3, ax4 = axs.flatten()
                ax1.hist(df_stats_VWC['mean'].values, 20)
                ax1.set_title('Mean VWC')
                ax2.hist(df_stats_VWC['std'].values, 20)
                ax2.set_title('Std VWC')
                ax3.hist(df_stats_VWC['max'].values, 20)
                ax3.set_title('Max VWC')
                ax4.hist(df_stats_VWC['min'].values, 20)
                ax4.set_title('Min VWC')
                fig.suptitle(f'VWC {crop} bpp={bpp} {ANNO} {ORBITA}{TRACK}')
                plt.show()





