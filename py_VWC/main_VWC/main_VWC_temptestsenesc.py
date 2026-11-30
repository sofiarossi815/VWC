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

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
ANNI = [2019]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
#ORBITA = 'D'    # 'A' per Ascending, 'D' per Descending
#TRACK = 124     # Il numero della track
RONs = ['A88']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.12]
version = '_V6'

rough_flag = 1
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

        # leggi lo stack di mappe mascherate per suolo attenuato/volume
        df_vh_masked = get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, 1, SENS)
        # Elimina le eventuali date duplicate dai dataframe df_vv-df_vh-df_SSM-df_vh_masked
        df_vv = df_vv.drop_duplicates(subset=['date'], keep='first')
        df_vh = df_vh.drop_duplicates(subset=['date'], keep='first')
        df_SSM = df_SSM.drop_duplicates(subset=['date'], keep='first')
        df_vh_masked = df_vh_masked.drop_duplicates(subset=['date'], keep='first')
        print(df_SSM['date'])

        # -------------- ROUGHNESS e BARE/VEGETATED soil ----------------
        # Inizializza i path legati alla roughess
        dir_rough = f'/ocean/work/data_SR/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough, exist_ok = True)
        dir_rough_time = f'/ocean/work/data_SR/VWC/roughness{version}/{SITO}/mappe_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough_time, exist_ok = True)
        dir_rough_fieldscale = f'/home/rossi/VWC/roughness{version}/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough_fieldscale, exist_ok = True)


        # Calcolo della roughness e della data di passaggio da suolo nudo a vegetato
        if rough_flag == 1:
            result_back, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness_V3(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, soglia_bare=10**(-8/10))
            mean_roughness_2d = (roughness_map1 + roughness_map2) / 2
            mean_roughness_3d = (roughness_map1 + roughness_map2 + roughness_map3) / 3

            # Individuo data di passaggio a suolo nudo dopo la fine della fase di vegetazione
            bare_map_after_senescence, _, _, _ = run_dynamic_roughness_post_harvest_V2(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, calib_start_map = result_back, soglia_bare=10**(-8/10))

            # Salva mappe di output
            path_riferimento = df_vv.iloc[0]['filepath']
            save_raster(result_dataarray = bare_map_after_senescence, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_after_senescence_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = result_back, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map1, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t1_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map2, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t2_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map3, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t3_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_2d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_2d_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_3d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_3d_back_{SITO}_{str(M_FINE)}.tif"))

            # Salva lo stack delle mappe di roughness prima della fase vegetata
            rough_stack = run_pre_vegetation_roughness(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, result_back)
            save_stack_as_geotiffs(rough_stack, output_folder=dir_rough_time, param = "rough")

            # Estrae i valori a scala di campo delle mappe di roughness
            '''if df_shape.shape[0] > 0:
                get_field_scale_info_fast(df_vh, df_shape, df_raster, rough_stack, dir_rough_fieldscale, 'rough', ANNO, ORBITA, TRACK)'''


        # -------------- VEGETATION WATER CONTENT ----------------
        # Inizializza il path per gli output di VWC
        dir_vwc = f'/ocean/work/data_SR/VWC/output_VWC{version}/{SITO}'
        os.makedirs(dir_vwc, exist_ok = True)


        for bpp in bpp_list:
            print(bpp)
            # Inizializza il path delle tabelle a scala di campo
            dir_vwc_fieldscale = f'/home/rossi/VWC/output_VWC{version}/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}'
            os.makedirs(dir_vwc_fieldscale, exist_ok = True)

            # Calcolo del VWC nel caso di suolo attenuato
            vwc_stack_soil_att = run_dynamic_VWC_soil_att(df_vv, df_SSM, df_text, df_inc, result_back, mean_roughness_2d, bpp, SENS, POL)
            vwc_stack_soil_att_masked = run_dynamic_masking(vwc_stack_soil_att, df_vh_masked)
            save_stack_as_geotiffs(vwc_stack_soil_att_masked, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC")

            # Individuo dinamicamente la data di passaggio da suolo attenuato a volume e individuare l'ultimo valore di VWC disponibile calcolato dallo stack
            calib_att2vol_map, vwc_start_t1, vwc_start_t2, vwc_start_t3, vwc_t1_source, vwc_t2_source, vwc_t3_source = run_dynamic_atten_volume_V3(df_vh_masked, vwc_stack_soil_att_masked)
            mean_VWC_2d = (vwc_start_t1 + vwc_start_t2) / 2
            mean_VWC_3d = (vwc_start_t1 + vwc_start_t2 + vwc_start_t3) / 3
            # Salva mappe di output
            path_riferimento = df_vv.iloc[0]['filepath']
            save_raster(result_dataarray = calib_att2vol_map, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_att2volume_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_start_t1, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t1_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_start_t2, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t2_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_start_t3, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t3_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_t1_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t1_back_source_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_t2_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t2_back_source_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_t3_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t3_back_source_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_VWC_2d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_VWC_2d_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_VWC_3d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_VWC_3d_back_{SITO}_{str(M_FINE)}.tif"))

            # Applicare la formula di change detection a VH
            vwc_stack_volume = run_dynamic_VWC_volume(df_vv, df_vh, calib_att2vol_map, mean_VWC_2d, 'VH')
            # Mascheramento delle aree caatterizzate da backscatter di suolo attenuato
            vwc_stack_volume_masked = run_dynamic_masking_atten(vwc_stack_volume, df_vh_masked)
            #save_stack_as_geotiffs(vwc_stack_volume, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_vol")
            # Unione delle mappe ottenute con i due metodi
            # complete mapsof VWC
            vwc_stack_joined = vwc_stack_soil_att_masked.combine_first(vwc_stack_volume_masked)
            save_stack_as_geotiffs(vwc_stack_joined, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_joined")
            vwc_stack_joined_sen_mask = run_dynamic_masking_after_senescence(df_vv, vwc_stack_joined, bare_map_after_senescence)
            save_stack_as_geotiffs(vwc_stack_joined_sen_mask, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_joined_sen")

            # Estrae i valori a scala di campo delle mappe di VWC
            '''if df_shape.shape[0] > 0:
                get_field_scale_info_fast(df_vh, df_shape, df_raster, vwc_stack_soil_att_masked, dir_vwc_fieldscale, 'VWC', ANNO, ORBITA, TRACK)'''






