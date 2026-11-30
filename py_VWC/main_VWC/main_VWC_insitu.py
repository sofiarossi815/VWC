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
from utils_SQLite_quaries import *
from utils_VWC_calc import *
from utils_phentracking import *
from utils_postprocess import *
from utils_VWC_insitu import *
from dateutil.relativedelta import relativedelta
import xvec


############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
ANNO_INIZIO = 2016
M_INIZIO = 1
M_FINE = 10
SENS = 'S1'
POL = 'VV'
flag = 'smth+down'

if SITO == 'ApulianTav':
    RONs = ['A146', 'D124']
    bpp_list = [0.12, 0.1]
    dir_insitu = "/home/rossi/mnt/ocean/data/insitu_data/calibration/AT_calibration_c/"
    stat_coord = f"{dir_insitu}AT_coords/AT_coords.shp"

if SITO == 'Cologne':
    RONs = ['D37', 'A88', 'D139']
    bpp_list = [0.1, 0.12, 0.14]
    dir_insitu = "/home/rossi/mnt/ocean/data/insitu_data/calibration/rur_calibration/"
    stat_coord = f"{dir_insitu}rur_coords/rur_coords.shp"

dict_acq_time = {'A146': pd.Timedelta(hours=17, minutes=0),
                 'D124': pd.Timedelta(hours=5, minutes=0),
                 'D37':  pd.Timedelta(hours=5, minutes=0),
                 'A88':  pd.Timedelta(hours=17, minutes=30),
                 'D139': pd.Timedelta(hours=5, minutes=40)
                 }

plt.rcParams.update({
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
smooth_wind = "12D"

version_out = '_insitu_downsamp'
V = 11
version_in = f'_V{V}'

# --- PARAMETRI CICLI COLTURALI ---
max_cycles      = 1
months_extend   = 6  # mesi da aggiungere ad ogni ciclo

# --- FINESTRE DI ESTRAZIONE (pixel per lato) ---
N_LIST = [1, 3, 5]

NODATA_FEN = -9999   # nodata delle mappe fenologiche

# --- CORRELAZIONI ---
# nome coppia -> (grandezza x, grandezza y); i nomi sono le chiavi di `grand` nel loop
CORR_PAIRS = {
    "vh_vv":         ("vh_dB",     "vv_dB"),
    "vhvv_1/vv":    ("vhvv_dB",   "inv_vv_dB"),
    "VWC_ins_S1":    ("VWC",       "VWC_S1"),
}
CORR_PHASES = ["bare", "att"]    # fasi su cui calcolarle

PANEL_CORR = {
    "vv":        ["vh_vv"],
    "vhvv":      ["vhvv_1/vv"],
    "VWC":       ["VWC_ins_S1"],
}

mancanti = [c for v in PANEL_CORR.values() for c in v if c not in CORR_PAIRS]
assert not mancanti, f"PANEL_CORR contiene coppie non definite in CORR_PAIRS: {mancanti}"

############################################
# ----------------- LOOP -------------------
############################################
stations = gpd.read_file(stat_coord)
print(stations.head())

palette_file = f'{SITO}_palette.json'
color_map = get_color_map(stations["station"], palette_file)

for RON in RONs:
    match = re.match(r"([a-zA-Z])(\d+)", RON)
    ORBITA = match.group(1)
    TRACK  = match.group(2)
    print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

    # --- DIRECTORY ---
    dir_rough = f'/hav/soil/work/data_SR//VWC/roughness{version_out}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
    dir_rough_in = f'/hav/soil/work/data_SR//VWC/roughness{version_in}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
    dir_vwc   = f'/hav/soil/work/data_SR//VWC/output_VWC{version_out}/{SITO}'


    for d in [dir_rough, dir_vwc]:
        os.makedirs(d, exist_ok=True)

    # --- PARAMETRI CICLI ---
    prev_veg2bare = None
    df_vv_curr = df_vh_curr = df_SSM_curr = df_alpha2_curr = df_vhvv_curr = df_vh_masked_curr = None

    for cycle_count in range(1, max_cycles + 1):


        print(f"\n{'='*60}")
        print(f"CICLO COLTURALE {cycle_count}/{max_cycles}")
        print(f"{'='*60}")
        cycle_suffix = f"cycle{cycle_count}"
        date_run_path = os.path.join(dir_rough_in, f"date_run_{SITO}_{ANNO_INIZIO}_{ORBITA}{TRACK}_{cycle_suffix}.txt")
        df_dates_cycle = pd.read_csv(
                                    date_run_path,
                                    skiprows=5,              # salta le 5 righe iniziali
                                    sep=r"\s+",              # uno o più spazi
                                    header=None,
                                    names=["stack_idx", "date"],
                                    parse_dates=["date"])
        print(df_dates_cycle)

        # =============================================================
        # STEP 1: CARICAMENTO / ESTENSIONE DATI
        # =============================================================
        if cycle_count == 1:
            # Caricamento iniziale: anno corrente + nov-dic anno precedente
            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
                DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
            df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
            df_vh_masked = get_masking_data(
                DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, 1, SENS)
            df_vhvv = get_VHVV_data(
                DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)

            df_vv_prec, df_vh_prec, _, _, df_SSM_prec, _, _ = get_filtered_data(
                DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, MASKED, SENS)
            df_alpha2_prec = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, SENS)
            df_vh_masked_prec = get_masking_data(
                DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, 1, SENS)
            df_vhvv_prec = get_VHVV_data(
                DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, 0, SENS)

            df_vv_curr        = concat_and_dedup(df_vv_prec,        df_vv)
            df_vh_curr        = concat_and_dedup(df_vh_prec,        df_vh)
            df_SSM_curr       = concat_and_dedup(df_SSM_prec,       df_SSM)
            df_alpha2_curr    = concat_and_dedup(df_alpha2_prec,    df_alpha2)
            df_vh_masked_curr = concat_and_dedup(df_vh_masked_prec, df_vh_masked)
            df_vhvv_curr      = concat_and_dedup(df_vhvv_prec,      df_vhvv)

        else:
            # Estensione: aggiungi i prossimi months_extend mesi
            last_date       = pd.Timestamp(df_vv_curr['date'].max())
            new_start       = last_date + pd.DateOffset(days=1)
            new_end         = last_date + pd.DateOffset(months=months_extend)
            new_year_start  = new_start.year
            new_month_start = new_start.month
            new_year_end    = new_end.year
            new_month_end   = new_end.month

            print(f"Estensione: {new_start.strftime('%Y-%m')} -> {new_end.strftime('%Y-%m')}")

            if new_year_start == new_year_end:
                df_vv_new, df_vh_new, _, _, df_SSM_new, _, _ = get_filtered_data(
                    DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                    ORBITA, TRACK, MASKED, SENS)
                df_alpha2_new = get_alpha2_decorr_data(
                    DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                    ORBITA, TRACK, SENS)
                df_vh_masked_new = get_masking_data(
                    DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                    ORBITA, TRACK, 1, SENS)
                df_vhvv_new = get_VHVV_data(
                    DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                    ORBITA, TRACK, 0, SENS)
            else:
                df_vv_a, df_vh_a, _, _, df_SSM_a, _, _ = get_filtered_data(
                    DB_NAME, SITO, new_year_start, new_month_start, 12,
                    ORBITA, TRACK, MASKED, SENS)
                df_alpha2_a = get_alpha2_decorr_data(
                    DB_NAME, SITO, new_year_start, new_month_start, 12,
                    ORBITA, TRACK, SENS)
                df_vh_masked_a = get_masking_data(
                    DB_NAME, SITO, new_year_start, new_month_start, 12,
                    ORBITA, TRACK, 1, SENS)
                df_vhvv_a = get_VHVV_data(
                    DB_NAME, SITO, new_year_start, new_month_start, 12,
                    ORBITA, TRACK, 0, SENS)

                df_vv_b, df_vh_b, _, _, df_SSM_b, _, _ = get_filtered_data(
                    DB_NAME, SITO, new_year_end, 1, new_month_end,
                    ORBITA, TRACK, MASKED, SENS)
                df_alpha2_b = get_alpha2_decorr_data(
                    DB_NAME, SITO, new_year_end, 1, new_month_end,
                    ORBITA, TRACK, SENS)
                df_vh_masked_b = get_masking_data(
                    DB_NAME, SITO, new_year_end, 1, new_month_end,
                    ORBITA, TRACK, 1, SENS)
                df_vhvv_b = get_VHVV_data(
                    DB_NAME, SITO, new_year_end, 1, new_month_end,
                    ORBITA, TRACK, 0, SENS)

                df_vv_new        = concat_and_dedup(df_vv_a,        df_vv_b)
                df_vh_new        = concat_and_dedup(df_vh_a,        df_vh_b)
                df_SSM_new       = concat_and_dedup(df_SSM_a,       df_SSM_b)
                df_alpha2_new    = concat_and_dedup(df_alpha2_a,    df_alpha2_b)
                df_vh_masked_new = concat_and_dedup(df_vh_masked_a, df_vh_masked_b)
                df_vhvv_new      = concat_and_dedup(df_vhvv_a,      df_vhvv_b)

            df_vv_curr        = concat_and_dedup(df_vv_curr,        df_vv_new)
            df_vh_curr        = concat_and_dedup(df_vh_curr,        df_vh_new)
            df_SSM_curr       = concat_and_dedup(df_SSM_curr,       df_SSM_new)
            df_alpha2_curr    = concat_and_dedup(df_alpha2_curr,    df_alpha2_new)
            df_vh_masked_curr = concat_and_dedup(df_vh_masked_curr, df_vh_masked_new)
            df_vhvv_curr      = concat_and_dedup(df_vhvv_curr,      df_vhvv_new)


        # Carica gli stack dai dataframe aggiornati
        stack_vv_curr        = load_stack_from_df(df_vv_curr,        "VV")
        stack_vh_curr        = load_stack_from_df(df_vh_curr,        "VH")
        stack_ssm_curr       = load_stack_from_df(df_SSM_curr,       "SSM")
        stack_alpha2_curr    = load_stack_from_df(df_alpha2_curr,    "alpha2")
        stack_vhvv_curr      = load_stack_from_df(df_vhvv_curr,      "VHVV")
        stack_vh_masked_curr = load_stack_from_df(df_vh_masked_curr, "VH_m")

        # Allineamento alle date dello stack VV
        stack_vh_curr        = stack_vh_curr.reindex_like(stack_vv_curr,        method="nearest")
        stack_ssm_curr       = stack_ssm_curr.reindex_like(stack_vv_curr,       method="nearest")
        stack_alpha2_curr    = stack_alpha2_curr.reindex_like(stack_vv_curr,    method="nearest")
        stack_vhvv_curr      = stack_vhvv_curr.reindex_like(stack_vv_curr,      method="nearest")
        stack_vh_masked_curr = stack_vh_masked_curr.reindex_like(stack_vv_curr, method="nearest")

        # Smoothing temporale DOPO l'allineamento (stesse date dello stack VV)
        stack_vv_sm_curr     = smooth_time_linear(stack_vv_curr,     window=3, center=True)
        stack_alpha2_sm_curr = smooth_time_linear(stack_alpha2_curr, window=3, center=True)
        stack_vh_sm_curr     = smooth_time_linear(stack_vh_curr,     window=3, center=True)
        stack_vhvv_sm_curr   = smooth_time_linear(stack_vhvv_curr,   window=3, center=True)

        stack_vv_curr        = crop_to_stations(stack_vv_curr,        stations, n_max)
		stack_vh_curr        = crop_to_stations(stack_vh_curr,        stations, n_max)
		stack_ssm_curr       = crop_to_stations(stack_ssm_curr,       stations, n_max)
		stack_alpha2_curr    = crop_to_stations(stack_alpha2_curr,    stations, n_max)
		stack_vhvv_curr      = crop_to_stations(stack_vhvv_curr,      stations, n_max)
		stack_vh_masked_curr = crop_to_stations(stack_vh_masked_curr, stations, n_max)

        # Importo le mappe statiche (nodata -> NaN)
        map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0],
                                   engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)
        map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0],
                                   engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)
        map_inc = xr.open_dataset(df_inc['filepath'].iloc[0],
                                  engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)

        # Importo le mappe per il tracking fenologico
        bare2veg = open_raster(os.path.join(dir_rough_in, f"mappa_bare2veg_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
        veg2bare = open_raster(os.path.join(dir_rough_in, f"mappa_veg2bare_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
        att2vol = open_raster(os.path.join(dir_rough_in, f"mappa_att2vol_filtered_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
        vol2att = open_raster(os.path.join(dir_rough_in, f"mappa_vol2att_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))

        # Le trasformo in DataArray (coordinate di map_sand) e maschero il nodata -9999,
        # altrimenti con finestre n > 1 verrebbe mediato con gli indici validi
        da_bare2veg = map_sand.copy(data=bare2veg).where(lambda a: a != NODATA_FEN)
        da_veg2bare = map_sand.copy(data=veg2bare).where(lambda a: a != NODATA_FEN)
        da_att2vol  = map_sand.copy(data=att2vol).where(lambda a: a != NODATA_FEN)
        da_vol2att  = map_sand.copy(data=vol2att).where(lambda a: a != NODATA_FEN)

        print(f"Stack: {len(stack_vv_curr.time)} frame")
        print(f"  Da: {str(stack_vv_curr.time.values[0])[:10]}")
        print(f"  A:  {str(stack_vv_curr.time.values[-1])[:10]}")


        stacks = {"vv": stack_vv_curr, "vv_sm": stack_vv_sm_curr, "vhvv": stack_vhvv_curr,
          "vhvv_sm": stack_vhvv_sm_curr, "vh": stack_vh_curr, "vh_sm": stack_vh_sm_curr,
          "vh_mask": stack_vh_masked_curr, "alpha2": stack_alpha2_curr,
          "alpha2_sm": stack_alpha2_sm_curr, "SSM_S1": stack_ssm_curr,
          "sand": map_sand, "clay": map_clay, "inc": map_inc,
          "bare2veg": da_bare2veg, "veg2bare": da_veg2bare,
          "att2vol": da_att2vol, "vol2att": da_vol2att}

        extr = {}   # extr[n][nome] -> DataFrame/Series
		for n in N_LIST:
    		extr[n] = {nome: extract_windows_from_raster(da, stations, id_col="station", n=n)[0]
               		for nome, da in stacks.items()}
    		extr[n]["vh_mask"] = extr[n]["vh_mask"].round().clip(1, 2)

		# VWC S1: dipende solo da bpp e n -> caricato una volta per bpp
		extr_VWC = {}
		for bpp in bpp_list:
    		df_VWC = get_VWC_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, 'merged')
    		stack_VWC = crop_to_stations(load_stack_from_df(df_VWC, "VWC"), stations, n_max)
    		for n in N_LIST:
        		extr_VWC[(n, bpp)] = extract_windows_from_raster(stack_VWC, stations, id_col="station", n=n)[0]

        # =============================================================
        # SSM IN SITU processata con smoothing e downsampling
        # =============================================================

        for downsamp_wind in ["12h", "24h", "36h", "48h"]:
            plot_dir = f'/home/rossi/VWC/VWC_from_insitu_data/VWC_from_insitu_data_{flag}_downsamp_{downsamp_wind}_smooth_{smooth_wind}/{SITO}/VWC_{RON}_{ANNO_INIZIO}/plots_cycle{cycle_count}/'
            table_dir = os.path.join(plot_dir, "diagnostica_xlsx")
            for d in [plot_dir, table_dir]:
                os.makedirs(d, exist_ok=True)

            if flag == 'down+smth':
                df_insitu_mean = downsamp_smooth_SSM_for_RON(stack_vv_curr, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = downsamp_wind, smooth_wind = smooth_wind, path_plot = plot_dir)
            elif flag == 'smth+down':
                df_insitu_mean = smooth_downsamp_SSM_for_RON(stack_vv_curr, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = downsamp_wind, smooth_wind = smooth_wind, path_plot= plot_dir)
            print(df_insitu_mean.columns)
            salva_plot_tabella(df_insitu_mean, "mean SSM in situ",
                           f"{plot_dir}/plot_SSM_insitu_stations_{cycle_suffix}.png", color_map)

            # =============================================================
            # LOOP SULLE FINESTRE DI ESTRAZIONE
            # =============================================================
            for n in N_LIST:
                case_tag = f"{SITO}_{ANNO_INIZIO}_{RON}_{cycle_suffix}_{n}px"
                print(f"\n----- Finestra {n}x{n} pixel -----")

                # Estrazione dagli stack
                df_extr_vv_curr, win_gdf_extr, stations_extr = extract_windows_from_raster(stack_vv_curr, stations, id_col="station", n=n)
                df_extr_vv_sm_curr, _, _     = extract_windows_from_raster(stack_vv_sm_curr,     stations, id_col="station", n=n)
                df_extr_vhvv_curr, _, _      = extract_windows_from_raster(stack_vhvv_curr,      stations, id_col="station", n=n)
                df_extr_vhvv_sm_curr, _, _   = extract_windows_from_raster(stack_vhvv_sm_curr,   stations, id_col="station", n=n)
                df_extr_vh_curr, _, _        = extract_windows_from_raster(stack_vh_curr,        stations, id_col="station", n=n)
                df_extr_vh_sm_curr, _, _     = extract_windows_from_raster(stack_vh_sm_curr,     stations, id_col="station", n=n)
                df_extr_vh_masked_curr, _, _ = extract_windows_from_raster(stack_vh_masked_curr, stations, id_col="station", n=n)
                df_extr_vh_masked_curr       = df_extr_vh_masked_curr.round().clip(1, 2)   # classe a maggioranza (1 att, 2 vol)
                df_extr_alpha2_curr, _, _    = extract_windows_from_raster(stack_alpha2_curr,    stations, id_col="station", n=n)
                df_extr_alpha2_sm_curr, _, _ = extract_windows_from_raster(stack_alpha2_sm_curr, stations, id_col="station", n=n)
                df_extr_ssm_curr, _, _       = extract_windows_from_raster(stack_ssm_curr,       stations, id_col="station", n=n)


                # Estrazione dai raster statici
                df_extr_sand, _, _ = extract_windows_from_raster(map_sand, stations, id_col="station", n=n)
                df_extr_clay, _, _ = extract_windows_from_raster(map_clay, stations, id_col="station", n=n)
                df_extr_inc, _, _  = extract_windows_from_raster(map_inc,  stations, id_col="station", n=n)
                # NB: per le mappe di indici, con n > 1 si ottiene la media degli indici della finestra
                df_extr_bare2veg, _, _ = extract_windows_from_raster(da_bare2veg, stations, id_col="station", n=n)
                df_extr_veg2bare, _, _ = extract_windows_from_raster(da_veg2bare, stations, id_col="station", n=n)
                df_extr_att2vol, _, _  = extract_windows_from_raster(da_att2vol,  stations, id_col="station", n=n)
                df_extr_vol2att, _, _  = extract_windows_from_raster(da_vol2att,  stations, id_col="station", n=n)

                # Plot dei valori estratti dagli stack (colori legati all'ID della stazione)
                plot_extr_stack(df_extr_vv_curr,        colori_per(df_extr_vv_curr, color_map),        ylabel=stack_vv_curr.name,     path=f"{plot_dir}/plot_VV_stations_{n}_pixel.png")
                plot_extr_stack(df_extr_vv_sm_curr,     colori_per(df_extr_vv_sm_curr, color_map),     ylabel='VV smoothed',          path=f"{plot_dir}/plot_VV_sm_stations_{n}_pixel.png")
                plot_extr_stack(df_extr_vhvv_curr,      colori_per(df_extr_vhvv_curr, color_map),      ylabel=stack_vhvv_curr.name,   path=f"{plot_dir}/plot_VHVV_stations_{n}_pixel.png")
                plot_extr_stack(df_extr_alpha2_curr,    colori_per(df_extr_alpha2_curr, color_map),    ylabel=stack_alpha2_curr.name, path=f"{plot_dir}/plot_alpha2_stations_{n}_pixel.png")
                plot_extr_stack(df_extr_alpha2_sm_curr, colori_per(df_extr_alpha2_sm_curr, color_map), ylabel='alpha2 smoothed',      path=f"{plot_dir}/plot_alpha2_sm_stations_{n}_pixel.png")
                plot_extr_stack(df_extr_vh_masked_curr, colori_per(df_extr_vh_masked_curr, color_map), ylabel='att/volume mask',      path=f"{plot_dir}/plot_vh_masked_stations_{n}_pixel.png")

                plt.close("all")

                #plot_insieme(stack_vv_curr, stations, win_gdf_extr, id_col="station", t=0, margin=0.01, n=n)

                for bpp in bpp_list:
                    # Import dello stack di VWC merged (stime da satellite)
                    df_VWC = get_VWC_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, 'merged')
                    stack_VWC = load_stack_from_df(df_VWC, "VWC")
                    df_extr_VWC_S1, _, _ = extract_windows_from_raster(stack_VWC, stations, id_col="station", n=n)
                    plot_extr_stack(df_extr_VWC_S1, colori_per(df_extr_VWC_S1, color_map), ylabel='VWC from S1', path=f"{plot_dir}/plot_VWC_S1_stations_{n}_pixel_{bpp}.png")


                    dfs = [df_extr_sand, df_extr_clay, df_extr_inc,
                        df_extr_bare2veg, df_extr_veg2bare, df_extr_att2vol, df_extr_vol2att,
                        df_extr_vv_curr, df_extr_vv_sm_curr, df_insitu_mean, df_extr_vhvv_curr, df_extr_vhvv_sm_curr,
                        df_extr_alpha2_curr, df_extr_alpha2_sm_curr, df_extr_vh_masked_curr, df_extr_VWC_S1, df_extr_ssm_curr, df_extr_vh_curr, df_extr_vh_sm_curr]
                    names = ['sand', 'clay', 'inc',
                            'bare2veg', 'veg2bare', 'att2vol', 'vol2att',
                            'vv', 'vv_sm', 'sm_insitu', 'vhvv', 'vhvv_sm',
                            'alpha2', 'alpha2_sm', 'vh_mask', 'VWC_S1', 'SSM_S1', 'vh', 'vh_sm']

                    VWC_res = {}
                    tau_res = {}
                    flag_hi = {}
                    alpha2_veg = {}
                    alpha2_insitu_all = {}
                    esclusioni = {}
                    rough_all = {}
                    corr_res = {}
                    diag_rows = []
                    # tipo di VV: può essere smoothed o no
                    vv_choice = 'vv_sm'
                    # suffisso coerente per VV, VH e VH/VV usati nelle correlazioni
                    sfx = "_sm" if vv_choice.endswith("_sm") else ""

                    for station in stations['station']:
                        print(f"------{station}------")

                        # Stazione assente da qualche tabella (es. fuori raster): saltata
                        mancanti = [nm for df, nm in zip(dfs, names) if station not in df.index]
                        if mancanti:
                            print(f"{station}: assente in {mancanti}, saltata")
                            esclusioni[station] = f"assente in {mancanti}"

                            continue
                        stat_dict = {name: df.loc[station] for df, name in zip(dfs, names)}

                        date_bare2veg = idx_to_date(stat_dict["bare2veg"], df_dates_cycle)
                        date_veg2bare = idx_to_date(stat_dict["veg2bare"], df_dates_cycle)
                        date_att2vol  = idx_to_date(stat_dict["att2vol"],  df_dates_cycle)
                        date_vol2att  = idx_to_date(stat_dict["vol2att"],  df_dates_cycle)

                        # Controlliamo che ci siano i passaggi suolo nudo <-> vegetato
                        if pd.isna(date_bare2veg) or pd.isna(date_veg2bare):
                            print(f"{station}: bare2veg/veg2bare mancanti, saltata")
                            esclusioni[station] = "bare2veg/veg2bare mancante"

                            continue

                        dates = stat_dict['vv'].index
                        # alpha2 da SSM in situ
                        df_alpha2 = ssm2alpha2_MIR(stat_dict['sm_insitu'], SENS, POL, stat_dict['clay'] / 100, stat_dict['inc'])
                        df_alpha2 = pd.Series(np.asarray(df_alpha2), index=dates)
                        alpha2_insitu_all[station] = df_alpha2

                        # Maschera suolo nudo.
                        # Le mappe salvano t-1 = ULTIMA data di suolo nudo, quindi va inclusa (<=)
                        bare = (dates <= date_bare2veg) | (dates > date_veg2bare)

                        # Maschera volume: esiste solo se entrambe le date sono presenti.
                        # att2vol salva t-1 = ultima data NON in volume, quindi il volume inizia dopo (>).
                        # Verificare la convenzione di vol2att: se salva l'ultima data in volume, usare <=
                        if pd.isna(date_att2vol) or pd.isna(date_vol2att):
                            volume = np.zeros(len(dates), dtype=bool)      # nessuna fase a volume
                        else:
                            volume = (dates > date_att2vol) & (dates < date_vol2att)

                        # Maschera vegetato attenuato
                        att = ~bare & ~volume

                        # Filtri sulla fase attenuata
                        df_alpha_veg_att = df_alpha2.where(att)
                        df_vv_veg_att    = stat_dict[vv_choice].where(att)

                        # Roughness su tutte le date e filtrata sul suolo nudo
                        df_rough = calc_roughness_alpha2(stat_dict[vv_choice], df_alpha2)
                        df_rough_bare = df_rough.where(bare)

                        # Roughness di riferimento: ultime 2 date di suolo nudo fino a bare2veg incluso
                        rough_bare2veg = df_rough_bare.loc[df_rough_bare.index <= date_bare2veg].tail(2).mean()
                        if pd.isna(rough_bare2veg):
                            print(f"{station}: roughness di riferimento non disponibile, saltata")
                            esclusioni[station] = "roughness di riferimento NaN"

                            continue
                        n_bare_valid = df_rough_bare.loc[df_rough_bare.index <= date_bare2veg].notna().sum()
                        esclusioni[station] = f"ok (date bare valide: {n_bare_valid})"

                        # tau e VWC
                        tau = compute_tau_alpha2(df_vv_veg_att, df_alpha_veg_att, rough_bare2veg)
                        df_tau = pd.Series(np.asarray(tau), index=dates)
                        VWC = compute_VWC_alpha2(df_vv_veg_att, df_alpha_veg_att, stat_dict['inc'], rough_bare2veg, bpp)
                        df_VWC_st = pd.Series(np.asarray(VWC), index=dates, name=station)

                        # Correlazioni per fase (VV, VH e VH/VV tutti smoothed o tutti grezzi, secondo vv_choice)
                        grand = {
                            "vv_dB":     10 * np.log10(stat_dict[f"vv{sfx}"]),
                            "vh_dB":     10 * np.log10(stat_dict[f"vh{sfx}"]),
                            "vhvv_dB":   10 * np.log10(stat_dict[f"vhvv{sfx}"]),
                            "inv_vv_dB": -10 * np.log10(stat_dict[f"vv{sfx}"]),
                            "sm_insitu": stat_dict["sm_insitu"],
                            "SSM_S1":    stat_dict["SSM_S1"].reindex(dates) / 10000,
                            "alpha2":    df_alpha2,
                            "alpha2_S1": stat_dict["alpha2"],
                            "VWC":       df_VWC_st,
                            "VWC_S1":    stat_dict["VWC_S1"].reindex(dates),
                        }
                        maschere = {"bare":   pd.Series(bare,   index=dates),
                                    "att":    pd.Series(att,    index=dates),
                                    "volume": pd.Series(volume, index=dates)}

                        corr_res[station] = {
                            fase: {nome: corr_att(grand[x].where(maschere[fase]), grand[y].where(maschere[fase]))
                                   for nome, (x, y) in CORR_PAIRS.items()}
                            for fase in CORR_PHASES
                        }

                        VWC_res[station] = df_VWC_st
                        tau_res[station] = df_tau
                        flag_hi[station] = df_tau > 1
                        alpha2_veg[station] = df_alpha_veg_att
                        rough_all[station] = df_rough

                        # Scatter per singola stazione (opzionale: genera molti file)
                        # scatter_compare(df_VWC_st, stat_dict['VWC_S1'], 'VWC in situ', 'VWC S1',
                        #                 f'VWC in situ vs S1 - {station} - {n}x{n} px',
                        #                 out_path=f"{plot_dir}/scatter_VWC_{station}_{n}px.png",
                        #                 color_map=color_map)

                        # Diagnostica delle stime non fisiche
                        df_diag = pd.DataFrame({
                            "vv": stat_dict[vv_choice],
                            "vhvv": stat_dict[f"vhvv{sfx}"],
                            "sm_insitu": stat_dict["sm_insitu"],
                            "vh" : stat_dict[f"vh{sfx}"],
                            "alpha2": df_alpha2,
                            "rough_implied": df_rough,      # roughness che otterresti trattando la data come suolo nudo
                            "tau": df_tau,
                            "VWC": df_VWC_st,
                            "VWC_S1": stat_dict["VWC_S1"].reindex(dates),
                            "SSM_S1": stat_dict["SSM_S1"].reindex(dates)
                        })
                        df_diag["station"] = station
                        df_diag["phase"] = np.select([bare, volume, att], ["bare", "volume", "att"], default="?")
                        df_diag["rough_bare2veg"] = rough_bare2veg
                        df_diag["clay"] = stat_dict["clay"]
                        df_diag["inc"] = stat_dict["inc"]
                        df_diag["days_from_bare2veg"] = (dates - date_bare2veg).days
                        diag_rows.append(df_diag)

                    if not VWC_res:
                        print(f"Nessuna stazione valida per n={n}, bpp={bpp}, saltata")
                        continue

                    # =============================================================
                    # TABELLE E GRAFICI
                    # =============================================================
                    df_escl = pd.Series(esclusioni, name="motivo").rename_axis("station").to_frame()
                    print(df_escl)
                    df_flag_hi      = pd.DataFrame(flag_hi).T.fillna(False).astype(bool)
                    df_VWC_table    = tabella(VWC_res)
                    df_tau_table    = tabella(tau_res)
                    df_alpha2_table = tabella(alpha2_veg)
                    df_rough_table  = tabella(rough_all)
                    df_alpha2_insitu_table = tabella(alpha2_insitu_all)
                    salva_plot_tabella(df_VWC_table,    "VWC",                 f"{plot_dir}/plot_VWC_stations_{n}_pixel_{bpp}.png", color_map, hline=0)
                    salva_plot_tabella(df_tau_table,    "tau",                 f"{plot_dir}/plot_tau_stations_{n}_pixel_{bpp}.png", color_map, hline=1)
                    salva_plot_tabella(df_alpha2_table, "alpha2 (attenuato)",  f"{plot_dir}/plot_alpha2_att_stations_{n}_pixel.png", color_map)
                    salva_plot_tabella(df_rough_table,  "Roughness implicita", f"{plot_dir}/plot_rough_stations_{n}_pixel.png", color_map)

                    # Punti non fisici (tau > 1) evidenziati
                    plot_with_flags(df_extr_vv_curr, "VV",     color_map, df_flag_hi, out_path=f"{plot_dir}/flags_VV_{n}px_{bpp}.png")
                    plot_with_flags(df_alpha2_table, "alpha2", color_map, df_flag_hi, out_path=f"{plot_dir}/flags_alpha2_{n}px_{bpp}.png")
                    plot_with_flags(df_tau_table,    "tau",    color_map, df_flag_hi, hline=1, out_path=f"{plot_dir}/flags_tau_{n}px_{bpp}.png")
                    plot_with_flags(df_VWC_table,    "VWC",    color_map, df_flag_hi, hline=0, out_path=f"{plot_dir}/flags_VWC_{n}px_{bpp}.png")

                    # Confronti complessivi (tutte le stazioni, colori per stazione)
                    m_a2, metr_a2 = scatter_compare(
                        df_alpha2_insitu_table, df_extr_alpha2_curr,
                        "alpha2 da SSM in situ", "alpha2 da Sentinel-1",
                        f"alpha2 in situ vs S1 - {RON} - {n}x{n} px",
                        out_path=f"{plot_dir}/scatter_alpha2_insitu_vs_S1_{n}px.png",
                        color_map=color_map)

                    m_a2s, metr_a2s = scatter_compare(
                        df_alpha2_insitu_table, df_extr_alpha2_sm_curr,
                        "alpha2 da SSM in situ", "alpha2 da Sentinel-1 (smoothed)",
                        f"alpha2 in situ vs S1 smoothed - {RON} - {n}x{n} px",
                        out_path=f"{plot_dir}/scatter_alpha2_insitu_vs_S1sm_{n}px.png",
                        color_map=color_map)
                    df_VWC_table_filt = df_VWC_table.where(df_VWC_table >= 0)
                    df_extr_VWC_S1_filt = df_extr_VWC_S1.where(df_extr_VWC_S1 >= 0)
                    m_vwc, metr_vwc = scatter_compare(
                        df_VWC_table_filt, df_extr_VWC_S1_filt, "VWC da in situ", "VWC da S1",
                        f"VWC in situ vs S1 - {RON} - {n}x{n} px - bpp {bpp}",
                        out_path=f"{plot_dir}/scatter_VWC_insitu_vs_S1_{n}px_{bpp}.png",
                        color_map=color_map)

                    m_vv, metr_vv = scatter_compare(
                        df_extr_vv_curr, df_extr_vv_sm_curr, "VV", "VV smoothed",
                        f"VV vs VV smoothed - {RON} - {n}x{n} px",
                        out_path=f"{plot_dir}/scatter_VV_vs_VVsm_{n}px.png",
                        color_map=color_map)
                    if metr_vwc is not None:
                        print("Metriche VWC in situ vs S1:\n", metr_vwc.round(3))

                    # =============================================================
                    # DIAGNOSTICA DEI VALORI NON FISICI
                    # =============================================================
                    diag = pd.concat(diag_rows).rename_axis("time").reset_index()
                    diag["nonfis"] = diag["tau"] > 1
                    diag["rough_ratio"] = diag["rough_implied"] / diag["rough_bare2veg"]

                    att_diag = diag[diag["phase"] == "att"].copy()
                    att_diag["giorni_bin"] = pd.cut(att_diag["days_from_bare2veg"], bins=range(0, 400, 30))

                    # Analisi per data e per stazione
                    per_data = att_diag.groupby("time")["nonfis"].agg(n_nonfis="sum", n_tot="count")
                    per_staz = att_diag.groupby("station")["nonfis"].agg(n_nonfis="sum", n_tot="count")
                    per_staz["perc"] = (100 * per_staz["n_nonfis"] / per_staz["n_tot"]).round(1)
                    print(per_data[per_data.n_nonfis > 0])
                    print(per_staz)

                    # Analisi per fase del ciclo colturale
                    per_giorni = att_diag.groupby("giorni_bin", observed=True)["nonfis"].agg(["mean", "count"]).round(2)
                    print(per_giorni)

                    # Caratterizzazione dei punti spuri
                    cols = ["vv", "sm_insitu", "alpha2", "rough_ratio", "days_from_bare2veg"]
                    mediane = att_diag.groupby("nonfis")[cols].median().T
                    print(mediane)

                    # Riepilogo per stazione
                    staz = diag.groupby("station").agg(
                        rough_bare2veg=("rough_bare2veg", "first"),
                        clay=("clay", "first"),
                        inc=("inc", "first"),
                        n_att=("phase", lambda s: (s == "att").sum()),
                        n_vol=("phase", lambda s: (s == "volume").sum()),
                    )
                    staz["rough_bare_med"] = (diag[diag["phase"] == "bare"]
                                            .groupby("station")["rough_implied"].median())
                    staz["rif/mediana_bare"] = staz["rough_bare2veg"] / staz["rough_bare_med"]
                    staz["perc_nonfis"] = 100 * per_staz["n_nonfis"] / per_staz["n_tot"]
                    staz["gruppo"] = staz.index.str[:2]

                    # Salvataggio tabelle: un file Excel per tabella, con il caso nel nome
                    tables = {
                        "esclusioni":            df_escl,
                        "nonfis_per_data":       per_data[per_data.n_nonfis > 0],
                        "nonfis_per_stazione":   per_staz,
                        "nonfis_per_giorni":     per_giorni,
                        "mediane_fis_vs_nonfis": mediane,
                        "riepilogo_stazioni":    staz.sort_values("perc_nonfis", ascending=False).round(3),
                        "diagnostica_att":       att_diag,
                        "VWC_insitu":            df_VWC_table,
                        "tau_insitu":            df_tau_table,
                    }
                    if metr_vwc is not None:
                        tables["metriche_VWC_insitu_vs_S1"] = metr_vwc.to_frame("valore")
                        tables["coppie_VWC_insitu_vs_S1"] = m_vwc
                    if metr_a2 is not None:
                        tables["metriche_alpha2_insitu_vs_S1"] = metr_a2.to_frame("valore")
                    if metr_a2s is not None:
                        tables["metriche_alpha2_insitu_vs_S1sm"] = metr_a2s.to_frame("valore")

                    # Tabella delle correlazioni (formato lungo: stazione x fase x coppia)
                    df_corr = pd.DataFrame([
                        {"station": st, "fase": fase, "coppia": nome, **c}
                        for st, per_fase in corr_res.items()
                        for fase, coppie in per_fase.items()
                        for nome, c in coppie.items()
                    ]).set_index(["station", "fase", "coppia"]).round(3)
                    tables["correlazioni"] = df_corr

                    case_tag_bpp = f"{case_tag}_bpp{bpp}"
                    for nome, tab in tables.items():
                        save_table_excel(tab, table_dir, nome, case_tag_bpp)

                    # Grafici diagnostici
                    plot_tau_vs_rough(att_diag, out_path=f"{plot_dir}/diagnostic_tau_vs_rough_{n}px_{bpp}.png")
                    for station in diag["station"].unique():
                        plot_diag_station(diag, station, corr=corr_res.get(station), panel_corr=PANEL_CORR, out_path=f"{plot_dir}/diagnostic_station_{station}_{n}px_{bpp}.png")

                    fase = diag.pivot(index="station", columns="time", values="phase")

                    for nome_fase in ["bare", "att"]:
                        maschera = (fase == nome_fase).reindex(index=df_alpha2_insitu_table.index,
                                                            columns=df_alpha2_insitu_table.columns,
                                                            fill_value=False)
                        a_ins = df_alpha2_insitu_table.where(maschera)
                        for df_sat, etichetta, suff in [(df_extr_alpha2_curr, "S1", "S1"),
                                                        (df_extr_alpha2_sm_curr, "S1 smoothed", "S1sm")]:
                            _, metr = scatter_compare(
                                a_ins, df_sat,
                                "alpha2 da SSM in situ", f"alpha2 da {etichetta}",
                                f"alpha2 in situ vs {etichetta} - {nome_fase} - {RON} - {n}x{n} px",
                                out_path=f"{plot_dir}/scatter_alpha2_insitu_vs_{suff}_{nome_fase}_{n}px.png",
                                color_map=color_map)
                            if metr is not None:
                                save_table_excel(metr.to_frame("valore"), table_dir,
                                                f"metriche_alpha2_insitu_vs_{suff}_{nome_fase}", case_tag)

                    plt.close("all")
