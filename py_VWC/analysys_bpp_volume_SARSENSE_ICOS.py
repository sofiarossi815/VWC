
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
from .utils import *
from .utils_analysis import *
from scipy.stats import pearsonr
import seaborn as sns
import matplotlib.dates as mdates

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
ANNO = 2017
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'
RONs = ['D37', 'D139', 'A88', 'A15']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.1, 0.12, 0.14]
TYPE = 'att'
flag_field_scale = 1
flag_field_scale_VWC = 1
version = '_V9'
V = 9

############################################
# ----------------- INPUTS -----------------
############################################

#biom_shape = gpd.read_file('')
biom = pd.read_excel('/home/rossi/VWC/SARSense/SARSENSE_VWC_org.xlsx')
crop_shape = gpd.read_file('/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp')

crop_raster_path = f'/home/rossi/VWC/SARSense/rasters/landuse_upd_SARSense_2019.tif'
# Output figure
out_fig = f"/home/rossi/VWC/SARSense/figures{version}"
os.makedirs(out_fig, exist_ok = True)

for RON in RONs:
    match = re.match(r"([a-zA-Z])(\d+)", RON)
    ORBITA = match.group(1)
    TRACK = match.group(2)
    track_str = str(TRACK)
    orbit_str = str(ORBITA)
    print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

    ############################################
    # ----------------- OUTPUTS -----------------
    ############################################

    out_dir = f"/home/rossi/VWC/SARSense/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}"
    os.makedirs(out_dir, exist_ok = True)

    ############################################
    # -------------- PROCESSING ----------------
    ############################################

    crop_raster = open_raster(crop_raster_path)
    df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO,   ANNO, M_INIZIO,M_FINE, orbit_str, track_str, MASKED, SENS)



    if flag_field_scale == 1:
        vh_stack = load_stack_from_df(df_vh, "VH")
        vv_stack = load_stack_from_df(df_vv, "VV")
        vhvv_stack = vh_stack/vv_stack
        ssm_stack = load_stack_from_df(df_SSM, "SSM")

        SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vhvv_stack, out_dir, f"VHVV", ANNO, ORBITA, TRACK)
        SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vv_stack, out_dir, f"VV", ANNO, ORBITA, TRACK)
        SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, ssm_stack, out_dir, f"SSM", ANNO, ORBITA, TRACK)


    ############################################
    # ----------- RESULTS ANALYSIS -------------
    ############################################


    df_mean_VV = pd.read_excel(f"{out_dir}/VV_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_stds_VV = pd.read_excel(f"{out_dir}/VV_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_nan_VV = pd.read_excel(f"{out_dir}/VV_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_invalid_VV = pd.read_excel(f"{out_dir}/VV_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

    df_mean_VHVV = pd.read_excel(f"{out_dir}/VHVV_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_stds_VHVV = pd.read_excel(f"{out_dir}/VHVV_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_nan_VHVV = pd.read_excel(f"{out_dir}/VHVV_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_invalid_VHVV = pd.read_excel(f"{out_dir}/VHVV_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

    df_mean_SSM = pd.read_excel(f"{out_dir}/SSM_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_stds_SSM = pd.read_excel(f"{out_dir}/SSM_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_nan_SSM = pd.read_excel(f"{out_dir}/SSM_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_invalid_SSM = pd.read_excel(f"{out_dir}/SSM_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

    sns.set_theme(style="whitegrid")
    df_pixels = df_mean_VV[['RASTER_ID', 'n_pixels']].copy()

    dataframes = {

        "VV": df_mean_VV,
        "VHVV": df_mean_VHVV,
        "SSM": df_mean_SSM
    }

    # 1. Calcolo dell'intersezione temporale (solo le date presenti in tutti i dataframe)
    date_sets = []
    for df in dataframes.values():
        # Estrazione delle date convertendole esplicitamente in formato stringa
        dates = {str(c) for c in df.columns if str(c).isdigit() and len(str(c)) == 8}
        date_sets.append(dates)

    # Estrazione delle sole date comuni e successivo ordinamento
    common_dates = set.intersection(*date_sets)
    sorted_common_dates = sorted(list(common_dates))

    new_order = ['RASTER_ID', 'CROP', 'Field_ID'] + sorted_common_dates + ['n_pixels']

    # 2. Allineamento strutturale dei DataFrame
    final_dfs = {}
    for name, df in dataframes.items():
        # Rimozione colonne artefatto
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

        # Integrazione dei dati spaziali
        if 'n_pixels' not in df.columns:
            df = df.merge(df_pixels, on='RASTER_ID', how='left')

        # Uniformazione dei nomi delle colonne temporali in formato stringa
        df.columns = [str(c) if str(c).isdigit() and len(str(c)) == 8 else c for c in df.columns]

        # Estrazione mirata delle sole colonne comuni
        final_dfs[name] = df[new_order]

    df_mean_VV = final_dfs["VV"]
    df_mean_VHVV = final_dfs["VHVV"]
    df_mean_SSM = final_dfs["SSM"]

    risultati_ssm = []
    risultati_avanzati = []
    mese_inizio = 3
    mese_fine = 9

    date_cols = sorted_common_dates
    # Mantiene l'ordine originale dei file Excel per le elaborazioni numeriche
    date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
    date_cols_array = np.array(date_cols_filtered)

    nuovi_nomi = {}
    date_cols_datetime = pd.to_datetime(date_cols_filtered, format='%Y%m%d')
    sort_idx = np.argsort(date_cols_datetime)

    # Array ordinato cronologicamente per Matplotlib
    date_axis_datetime = date_cols_datetime[sort_idx]
    # Lista ordinata di stringhe per estrarre i dati dai DataFrame mantenendo intatte le chiavi Excel
    date_cols_filtered_sorted = [date_cols_filtered[idx] for idx in sort_idx]



    ## ---------------- PLOT DELLA SERIE TEMPORALE ----------------

    for i in range(df_mean_VV.shape[0]):
        id_current = df_mean_VV['RASTER_ID'].iloc[i]
        crop_current = df_mean_VV['CROP'].iloc[i]
        n_pix = df_mean_VV['n_pixels'].iloc[i]

        fig, (axr1, axr2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

        ax1_twin = axr1.twinx()
        ax2_twin = axr2.twinx()


        # --- PLOT 1: VH/VV ---
        l1, = axr1.plot(date_axis_datetime, df_mean_VHVV[date_cols_filtered_sorted].iloc[i],
                        color='red', marker='^', linestyle='-', linewidth = 3, label='VH/VV')



        lines_1 = [l1]
        axr1.set_ylabel('VH/VV [ratio]', color='red', fontsize=18)
        ax1_twin.set_ylabel('VWC [kg/m²]', color='green', fontsize=18)

        # --- PLOT 2: VV e SSM (SATELLITE) ---
        l3, = axr2.plot(date_axis_datetime, df_mean_VV[date_cols_filtered_sorted].iloc[i],
                        color='blue', marker='s', linestyle='-', linewidth = 3, label='VV')
        l4, = ax2_twin.plot(date_axis_datetime, df_mean_SSM[date_cols_filtered_sorted].iloc[i],
                            color='orange', marker='x', linestyle='--', linewidth = 3, label='SSM')

        axr2.set_ylabel('VV', color='blue',fontsize=18)
        ax2_twin.set_ylabel('SSM [m³/m³]', color='orange',fontsize=18 )

        # --- GESTIONE GRAFICA DELL'ASSE TIMELINE ---
        axr2.set_xlabel('Data',fontsize=18)
        axr2.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=14, fontweight='bold')
        axr2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(axr2.get_xticklabels(), rotation=45, ha='right', fontsize=14, fontweight='bold')
        plt.setp(axr1.get_yticklabels(), ha='right', fontsize=14, fontweight='bold')
        plt.setp(axr2.get_yticklabels(), ha='right', fontsize=14, fontweight='bold')
        plt.setp(ax1_twin.get_yticklabels(), ha='left', fontsize=14, fontweight='bold')
        plt.setp(ax2_twin.get_yticklabels(), ha='left', fontsize=14, fontweight='bold')

        axr1.grid(True, linestyle='--', alpha=0.4)
        axr2.grid(True, linestyle='--', alpha=0.4)

        lines = lines_1 + [l3, l4]
        labels = [line.get_label() for line in lines]
        fig.legend(lines, labels, loc='center left', bbox_to_anchor=(0.7, 0.5), fontsize=16)

        fig.suptitle(f'Field: {id_current} - Crop: {crop_current} {ANNO} {ORBITA}{TRACK}', fontsize=18, fontweight = 'bold')
        fig.subplots_adjust(top=0.92, right=0.65, left=0.1, bottom=0.15)
        #plt.show()
        fig.savefig(f'{out_fig}/time_pixels_field_{id_current}_{crop_current}_{ANNO}_{ORBITA}{TRACK}.png')

