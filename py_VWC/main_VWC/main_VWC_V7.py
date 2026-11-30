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

SITO = "ApulianTav"
ANNI = [2023]
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'
if SITO == 'ApulianTav':
    RONs = [ 'A146', 'D124']
if SITO == 'Cologne':
    RONs = [ 'D37', 'A88']

bpp_list = [ 0.1,0.12, 0.14]

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

version = '_V9'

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

        # =============================================================
        # -------- IMPORT DEI RASTER NECESSARI PER IL CALCOLO  --------
        # =============================================================

        # Leggi il database per ogni anno e ogni orbita
        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)

        # Database delle mappe mascherate per suolo attenuato/volume
        df_vh_masked = get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, 1, SENS)
        # Database delle mappe VHVV
        df_vhvv = get_VHVV_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)

        # Leggi gli stessi dati per i mesi precedenti (ANNO-1)
        df_vv_prec, df_vh_prec, df_shape_prec, df_raster_prec, df_SSM_prec, df_inc_prec,df_text_prec = get_filtered_data( DB_NAME, SITO, ANNO-1, 11, 12, ORBITA, TRACK, MASKED, SENS)
        df_vh_masked_prec = get_masking_data( DB_NAME, SITO, ANNO-1, 11, 12, ORBITA, TRACK, 1, SENS)
        df_vhvv_prec = get_VHVV_data( DB_NAME, SITO, ANNO-1, 11, 12, ORBITA, TRACK, 0, SENS)

        # --- Join e deduplicazione di ANNO e ANNO-1 ---
        df_vv       = concat_and_dedup(df_vv_prec, df_vv)
        df_vh       = concat_and_dedup(df_vh_prec, df_vh)
        df_SSM      = concat_and_dedup(df_SSM_prec, df_SSM)
        df_vh_masked = concat_and_dedup(df_vh_masked_prec, df_vh_masked)
        df_vhvv = concat_and_dedup(df_vhvv_prec, df_vhvv)
        stack_vv = load_stack_from_df(df_vv, "VV")
        stack_vh = load_stack_from_df(df_vh, "VH")
        stack_ssm = load_stack_from_df(df_SSM, "SSM")
        stack_ssm = stack_ssm.reindex_like(stack_vv, method="nearest")
        stack_vhvv = load_stack_from_df(df_vhvv, "VHVV")
        stack_vh_masked = load_stack_from_df(df_vh_masked, "VH_m")
        print('VV')
        print(df_vv[['date','filepath']].head())
        print('VH')
        print(df_vh[['date','filepath']].head())
        print('SSM')
        print(df_SSM[['date','filepath']].head())
        print('VHVV')
        print(df_vhvv[['date','filepath']].head())
        print('VH masked')
        print(df_vh_masked[['date','filepath']].head())
        # --- Allineamento alla griglia di stack_vv (riferimento) ---
        stack_vh        = stack_vh.reindex_like(stack_vv,       method="nearest")
        stack_ssm       = stack_ssm.reindex_like(stack_vv,      method="nearest")
        stack_vhvv      = stack_vhvv.reindex_like(stack_vv,     method="nearest")
        stack_vh_masked = stack_vh_masked.reindex_like(stack_vv, method="nearest")
        print(df_vv.shape[0])
        print(df_vh.shape[0])
        print(df_SSM.shape[0])
        print(df_vhvv.shape[0])
        print(df_vhvv)
        print(df_vh_masked.shape[0])
        print(df_vh_masked)
        print(df_vv['date'])

        # =============================================================
        # ----- IDENTIFICAZIONE TEMPORALE DEI SEGUENTI PASSAGGI -------
        # 1. BARE -> VEG (soil att)
        # 2. VEG -> BARE (soil att)
        # 3. ATT -> VOL
        # 4. VOL -> ATT
        # =============================================================

        # Inizializza i path per salvare i raster della roughess
        # Path delle mappe di roughness utili per il calcolo del VWC
        dir_rough = f'/kai/soil/work/data_SR/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_f = f'/home/rossi/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough, exist_ok = True)
        # Path per il salvataggio della serie temporale di mappe di roughness prima del passaggio BARE -> VEG
        dir_rough_time = f'/kai/soil/work/data_SR//VWC/roughness{version}/{SITO}/mappe_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough_time, exist_ok = True)
        # Path per il salvataggio della serie temporale di mappe di roughness prima del passaggio BARE -> VEG
        dir_rough_fieldscale = f'/home/rossi/VWC/roughness{version}/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_rough_fieldscale, exist_ok = True)

        # Salvataggio in un file di testo della lista di date usate per il run
        date_run_path = os.path.join(dir_rough, f"date_run_{SITO}_{ANNO}_{ORBITA}{TRACK}.txt")
        with open(date_run_path, 'w') as f:
            f.write(f"Date Sentinel utilizzate - {SITO} {ANNO} {ORBITA}{TRACK}\n")
            f.write(f"{'='*40}\n")
            f.write(f"{'Indice':>8} {'Data':>12}\n")
            f.write(f"{'-'*22}\n")
            for idx, date in enumerate(df_vv['date']):
                f.write(f"{idx:>8} {date.strftime('%Y-%m-%d'):>12}\n")
        print(f"Date salvate in: {date_run_path}")


        if rough_flag == 1:

            # Individuo la data di passaggio da nudo a vegetato BARE -> VEG (soil att)
            bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, SENS, POL, soglia_bare=10**(-8/10))

            # Calcolo dei valori di roughness medi prima del passaggio
            mean_roughness_2d = (roughness_map1 + roughness_map2) / 2
            mean_roughness_3d = (roughness_map1 + roughness_map2 + roughness_map3) / 3

            # Passaggio ATT -> VOL
            #att2vol = run_dynamic_att2vol(stack_vh_masked, min_frames_before=3, min_frames_after=3)
            att2vol, att2vol_2, att2vol_3 = run_dynamic_att2vol_V2(stack_vh_masked, bare2veg=bare2veg, min_frames_before=3, min_frames_after=3)


            # Data di passaggio a suolo nudo dopo la fine della fase di vegetazione VEG -> BARE (soil att)
            veg2bare_map_after_senescence = run_dynamic_roughness_post_harvest_V2(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, SENS, POL, calib_start_map = bare2veg, soglia_bare=10**(-7/10))

            # Individuo la data di passaggio da nudo a vegetato per i crop autunnali (dopo la prima fase di senescenza)
            bare2veg_second_crop, roughness_map1_second_crop, roughness_map2_second_crop, roughness_map3_second_crop = run_dynamic_roughness_second_crop(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, SENS, POL, soglia_bare=10**(-8/10), calib_t_harvest = veg2bare_map_after_senescence)
            mean_roughness_2d_second_crop = (roughness_map1_second_crop + roughness_map2_second_crop) / 2
            mean_roughness_3d_second_crop = (roughness_map1_second_crop + roughness_map2_second_crop + roughness_map3_second_crop) / 3

            # Individuo data di passaggio a suolo nudo dopo la fine della seconda fase di vegetazione
            veg2bare_map_after_senescence_second_crop = run_dynamic_roughness_post_harvest_V2(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, SENS, POL, calib_start_map = bare2veg_second_crop, soglia_bare=10**(-8/10))

            # Salva mappe di output
            path_riferimento = df_vv.iloc[0]['filepath']
            # Mappe per il calcolo di VWC nel primo passaggio da nudo a vegetato
            save_raster(result_dataarray = bare2veg, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_bare2veg_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f,  f"mappa_indici_bare2veg_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map1, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t1_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_roughness_t1_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map2, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t2_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_roughness_t2_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map3, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t3_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_roughness_t3_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_2d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_2d_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, ))
            save_raster(result_dataarray = mean_roughness_3d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_3d_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_mean_roughness_2d_{SITO}_{str(M_FINE)}.tif"))

            # Mappa delle date del primo passaggio da vegetato a nudo
            save_raster(result_dataarray = veg2bare_map_after_senescence, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_veg2bare_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_indici_veg2bare_{SITO}_{str(M_FINE)}.tif"))

            # Mappe per il calcolo di VWC nel secondo passaggio da nudo a vegetato
            save_raster(result_dataarray = bare2veg_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_bare2veg_second_crop_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_bare2veg_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map1_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t1_second_crop_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_roughness_t1_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map2_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t2_second_crop_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_roughness_t2_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map3_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t3_second_crop_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_roughness_t3_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_2d_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_2d_second_crop_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_mean_roughness_2d_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_3d_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_3d_second_crop_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_mean_roughness_3d_second_crop_{SITO}_{str(M_FINE)}.tif"))

            # Mappa delle date del secondo passaggio da vegetato a nudo
            save_raster(result_dataarray = veg2bare_map_after_senescence_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_veg2bare_second_crop_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_veg2bare_second_crop_{SITO}_{str(M_FINE)}.tif"))

            # Salva lo stack delle mappe di roughness prima della fase vegetata
            #rough_stack = run_pre_vegetation_roughness(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, bare2veg)
            #save_stack_as_geotiffs(rough_stack, output_folder=dir_rough_time, param = "rough")


        ##########################################################
        # -------------- VEGETATION WATER CONTENT ----------------
        ##########################################################

        # Inizializza il path per i raster output di VWC
        dir_vwc = f'/kai/soil/work/data_SR//VWC/output_VWC{version}/{SITO}'
        os.makedirs(dir_vwc, exist_ok = True)
        dir_vwc_f = f'/home/rossi/VWC/output_VWC{version}/{SITO}'
        os.makedirs(dir_vwc_f, exist_ok = True)

        # Itera per diversi valori del parametro bpp
        for bpp in bpp_list:
            print(bpp)
            bpp_map = build_bpp_map(att2vol, bpp, bpp/2)
            save_raster(result_dataarray = bpp_map, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_bpp_{bpp}_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_bpp_{bpp}_{SITO}_{str(M_FINE)}.tif"))
            ##########################################################
            # -------------- VWC su SUOLO ATTENUATO ----------------
            ##########################################################
            # Stack di VWC
            vwc_stack_soil_att = run_dynamic_VWC_soil_att(stack_vv, stack_ssm, df_text, df_inc, bare2veg, mean_roughness_2d, bpp_map, SENS, POL)
            # Mascheramento dinamico dello stack dove il backscatter è di volume
            vwc_stack_soil_att_masked = run_dynamic_masking(vwc_stack_soil_att, stack_vh_masked)
            #save_stack_as_geotiffs(vwc_stack_soil_att_masked, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC")

            # Data di passaggio da suolo attenuato a volume ATT -> VOL
            # Caclolo delle mappe di VWC nelle date precedenti al passaggio per inizio del calcolo ricorsivo
            vwc_start_t1, vwc_start_t2, vwc_start_t3, vwc_t1_source, vwc_t2_source, vwc_t3_source = get_vwc_att2vol(stack_vh_masked, vwc_stack_soil_att, att2vol, att2vol_2, att2vol_3)
            #att2vol, vwc_start_t1, vwc_start_t2, vwc_start_t3, vwc_t1_source, vwc_t2_source, vwc_t3_source = run_dynamic_atten_volume_V3(stack_vh_masked, vwc_stack_soil_att)
            mean_VWC_2d = (vwc_start_t1 + vwc_start_t2) / 2
            mean_VWC_3d = (vwc_start_t1 + vwc_start_t2 + vwc_start_t3) / 3

            # Salva mappe di output
            path_riferimento = df_vv.iloc[0]['filepath']
            save_raster(result_dataarray = att2vol, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_att2volume_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_att2volume_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_t1_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_source_VWC_t1_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_source_VWC_t1_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_t2_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_source_VWC_t2_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_source_VWC_t2_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_t3_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_source_VWC_t3_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_source_VWC_t3_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = vwc_start_t1, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_start_VWC_t1_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_start_VWC_t1_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_start_t2, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_start_VWC_t2_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_start_VWC_t2_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_start_t3, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_start_VWC_t3_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_start_VWC_t3_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = mean_VWC_2d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_start_VWC_2d_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_mean_start_VWC_2d_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = mean_VWC_3d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_start_VWC_3d_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_mean_start_VWC_3d_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))

            ##########################################################################
            # --- CHECK della COERENZA tra BARE -> VEG -> VOLUME  att2vol_filtered ---
            ##########################################################################

            # Se l'incoerenza temporale è compresa entro DELTA_T_SOGLIA -> il passaggio tra BARE e VEG è tanto veloce da portare subito al volume
            DELTA_T_SOGLIA = -3 # Al momento è inutile perchè imponiamo di cercare dopo

            has_bare2veg = np.isfinite(bare2veg.values) & (bare2veg.values != -9999)
            has_att2vol  = np.isfinite(att2vol.values) & (att2vol.values     != -9999)
            t_bare2veg = bare2veg.values
            t_att2vol  = att2vol.values

            # Controllo che il passaggio sia stato registrato per entrambi
            both = has_bare2veg & has_att2vol
            delta_t_all = t_att2vol - t_bare2veg

            # Incoerente MA plausibile: delta t negativo ma entro la soglia
            # (att->vol poco prima di bare->veg: crescita rapida)
            incoherent_plausible = (
                both &
                (delta_t_all < 0) &
                (delta_t_all >= DELTA_T_SOGLIA))

            # Incoerente E impossibile: delta t molto negativo
            incoherent_impossible = (
                both &
                (delta_t_all < DELTA_T_SOGLIA))

            # Coerenti
            temporally_coherent = (
                both &
                (delta_t_all >= 0))

            # Conteggio dei pixel ORFANI (solo passaggio ATT-> VOL)
            only_att2vol = has_att2vol & ~has_bare2veg
            n_att2vol = np.sum(has_att2vol)



            # Escludi solo gli incoerenti impossibili
            att2vol_filtered = att2vol.copy()
            att2vol_filtered.values[incoherent_impossible] = -9999
            print(f"\nEsclusi: {np.sum(incoherent_impossible)} pixel ({100*np.sum(incoherent_impossible)/n_att2vol:.1f}%)")
            print(f"Mantenuti come plausibili: {np.sum(incoherent_plausible)} pixel")
            print(f"Pixel incoerenti esclusi: {np.sum(incoherent_impossible)} ({100*np.sum(incoherent_impossible)/np.sum(has_att2vol):.1f}%)")

            calib_vals = att2vol.values.ravel()
            calib_vals = calib_vals[np.isfinite(calib_vals) & (calib_vals != -9999)]

            # --- MAPPA DEL DELTA T (coerenti + incoerenti) ---
            delta_t_map = np.full_like(t_att2vol, np.nan, dtype=np.float32)

            # Pixel coerenti: delta t positivo (att->vol avviene dopo bare->veg)
            delta_t_map[temporally_coherent] = (t_att2vol[temporally_coherent] - t_bare2veg[temporally_coherent])

            # Pixel incoerenti: delta t negativo (att->vol avviene PRIMA di bare->veg)
            temporally_incoherent = incoherent_plausible | incoherent_impossible
            delta_t_map[temporally_incoherent] = (t_att2vol[temporally_incoherent] - t_bare2veg[temporally_incoherent])

            # Statistiche separate per le due categorie
            delta_pos = delta_t_map[temporally_coherent]
            delta_neg = delta_t_map[temporally_incoherent]

            print(f"\nDelta t pixel INCOERENTI (negativo):")
            if len(delta_neg) > 0:
                print(f"  min: {delta_neg.min():.0f}, median: {np.median(delta_neg):.0f}, max: {delta_neg.max():.0f}")
            else:
                print(f"  Nessun pixel incoerente rilevato")

            print(f"\nDelta t pixel COERENTI (positivo):")
            if len(delta_pos) > 0:
                print(f"  min: {delta_pos.min():.0f}, median: {np.median(delta_pos):.0f}, max: {delta_pos.max():.0f}")
            else:
                print(f"  Nessun pixel coerente rilevato")

            delta_t_da = xr.DataArray(delta_t_map, coords=att2vol.coords, dims=att2vol.dims, name="delta_t_transizioni")

            save_raster(result_dataarray=delta_t_da, reference_path=path_riferimento, output_filename=os.path.join(dir_rough, f"mappa_delta_t_transizioni_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_delta_t_transizioni_{SITO}_{str(M_FINE)}.tif"))
            print(f"\nMappa delta t salvata:")
            print(f"  valori positivi = pixel coerenti (bare->veg prima di att->vol)")
            print(f"  valori negativi = pixel incoerenti (att->vol prima di bare->veg)")
            print(f"  NaN = pixel orfani o senza transizioni")

            # Mappa di classificazione a 4 classi
            classification = np.zeros_like(t_att2vol, dtype=np.int16)
            classification[temporally_coherent] = 1  # COERENTI
            classification[incoherent_impossible] = 2  # ERRORE TEMPORALE (IMPOSSIBILE)
            classification[incoherent_plausible] = 3  # ERRORE TEMPORALE (PLAUSIBILE)
            classification[only_att2vol] = 4  # SOLO PASSAGGIO A VOLUME

            classification_da = xr.DataArray(classification, coords=att2vol.coords, dims=att2vol.dims, name="transition_class")
            save_raster( result_dataarray=classification_da, reference_path=path_riferimento, output_filename=os.path.join(dir_rough, f"mappa_classificazione_transizioni_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_classificazione_transizioni_{SITO}_{str(M_FINE)}.tif"))
            print(f"\nMappa salvata: 1=coerente, 2=incoerente, 3=orfano, 0=nessuna transizione")

            ###########################################################
            # ------------------ FINE CHECK COERENZA  -----------------
            ###########################################################

            # Data di passaggio da suolo volume a suolo attenuato VOL -> ATT
            vol2att = run_dynamic_volume_atten(stack_vh_masked, calib_att2vol_map=att2vol_filtered, min_frames_before=2, min_frames_after=2, min_volume_window=3)
            save_raster(result_dataarray=vol2att,reference_path=path_riferimento, output_filename=os.path.join(dir_rough, f"mappa_vol2atten_{SITO}_{str(M_FINE)}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_vol2atten_{SITO}_{str(M_FINE)}.tif"))

            ##########################################################################
            # ------ PREPARAZIONE AL CALCOLO DEL VWC per il caso VOL (ricorsivo) -----
            ##########################################################################

            # --- COSTRUZIONE VWC INIZIALE CON MEDIANA COME FALLBACK ---
            VWC_MIN_PLAUSIBILE = 0.3
            vals_start_VWC    = vwc_start_t1.values # Test con l'ultimo valore di VWC calcolato
            mask_valid = np.isfinite(vals_start_VWC) & (vals_start_VWC >= VWC_MIN_PLAUSIBILE)
            mask_calib = np.isfinite(att2vol_filtered.values) & (att2vol_filtered.values != -9999)

            # Mediana calcolata solo sui pixel validi
            if np.sum(mask_valid) > 0:
                fallback_value = float(np.median(vals_start_VWC[mask_valid]))
            else:
                fallback_value = 1.0
                print("ATTENZIONE: nessun VWC iniziale valido, uso fallback fisso 1.0")

            print(f"\n--- COSTRUZIONE VWC INIZIALE ---")
            print(f"Pixel con calib_att2vol valido: {np.sum(mask_calib)}")
            print(f"Fallback (mediana dei validi):  {fallback_value:.3f}")

            vwc_init = np.full_like(vals_start_VWC, np.nan, dtype=np.float32)
            vwc_init[mask_valid] = vals_start_VWC[mask_valid]
            vwc_init[mask_calib & ~mask_valid] = fallback_value

            print(f"  -> dal modello:  {np.sum(mask_valid & mask_calib)} px ({100*np.sum(mask_valid & mask_calib)/np.sum(mask_calib):.1f}%)")
            print(f"  -> da mediana:   {np.sum(mask_calib & ~mask_valid)} px ({100*np.sum(mask_calib & ~mask_valid)/np.sum(mask_calib):.1f}%)")

            vwc_start_combined = xr.DataArray(vwc_init, coords = mean_VWC_2d.coords, dims = mean_VWC_2d.dims, name="VWC_start")
            # Salvo la mappa di VWC da usare per l'inizo dell'analisi iterativa
            save_raster(result_dataarray=vwc_start_combined, reference_path=path_riferimento, output_filename=os.path.join(dir_rough, f"mappa_VWC_start_combined_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"), local_fallback_dir=os.path.join(dir_rough_f, f"mappa_VWC_start_combined_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))

            ###############################################
            # -------------- VWC su VOLUME ----------------
            ###############################################

            #vwc_stack_volume = run_dynamic_VWC_volume(df_vv, df_vh, att2vol, vwc_start_combined, 'VH')
            vwc_stack_volume = run_dynamic_VWC_volume_smoothing(stack_vv, stack_vh, att2vol_filtered, vwc_start_combined, 'VH', smooth_window=3)

            # Mascheramento delle aree caratterizzate da backscatter di suolo attenuato
            #vwc_stack_volume_masked = run_dynamic_masking_atten(vwc_stack_volume, df_vh_masked)
            #save_stack_as_geotiffs(vwc_stack_volume, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_vol")
            # Unione delle mappe ottenute con i due metodi
            # complete maps of VWC

            ##########################################################################
            # -------------------- CHECK della durata della fase volume --------------
            ##########################################################################

            vol2atten_vals = vol2att.values
            valid_v2a = np.isfinite(vol2atten_vals)
            print(f"\n--- TRANSIZIONE VOL->ATTEN ---")
            print(f"Pixel con transizione vol->atten rilevata: {np.sum(valid_v2a)}")
            print(f"Frame mediano: {np.nanmedian(vol2atten_vals):.0f}")

            # --- UNIONE CON SEPARATORE TEMPORALE ESPLICITO ---
            time_idx = xr.DataArray(np.arange(len(vwc_stack_soil_att_masked.time)), dims=["time"], coords={"time": vwc_stack_soil_att_masked.time}).broadcast_like(vwc_stack_soil_att_masked)

            #
            vol_start = att2vol.reindex_like(vwc_stack_soil_att_masked, method="nearest")
            vol_end = vol2att.reindex_like(vwc_stack_soil_att_masked, method="nearest")

            window_duration_map = vol2att - att2vol_filtered
            window_duration_b = window_duration_map.reindex_like(vwc_stack_soil_att_masked, method="nearest")

            # Entra nella fase volume solo se:
            # 1. Siamo dopo calib_att2vol (già presente)
            # 2. Siamo prima di vol2atten o vol2atten non esiste
            # 3. La finestra di volume è abbastanza lunga
            in_volume_phase = (
                (time_idx > vol_start) &
                vol_start.notnull() &
                (vol_start != -9999) &
                ((time_idx < vol_end) | vol_end.isnull()) &
                ((window_duration_b >= 3) | vol_end.isnull()) )

            vwc_stack_joined = xr.where(
                in_volume_phase,
                vwc_stack_volume,          # fase volume
                vwc_stack_soil_att_masked  # fuori fase volume
            ).assign_coords(vwc_stack_soil_att_masked.coords).rename("VWC")

            #vwc_stack_joined = vwc_stack_soil_att_masked.combine_first(vwc_stack_volume_masked)
            #save_stack_as_geotiffs(vwc_stack_joined, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_joined")
            vwc_stack_joined_sen_mask = run_dynamic_masking_after_senescence(stack_vv, vwc_stack_joined, veg2bare_map_after_senescence)
            vwc_stack_joined_sen_mask = vwc_stack_joined_sen_mask.fillna(0)
            save_stack_as_geotiffs(vwc_stack_joined_sen_mask, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}",folder_fallback = f"{dir_vwc_f}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}" ,param = "VWC_joinsen")


            # =============================================================
            # --- DIAGNOSTICA COMPLETA COERENZA TRANSIZIONI ---
            # =============================================================
            diagnostica_path = os.path.join(dir_rough, f"diagnostica_coerenza_{SITO}_{ANNO}_{ORBITA}{TRACK}.txt")

            class TeeOutput:
                """Redirige l'output sia su stdout che su file simultaneamente."""
                def __init__(self, stdout, file):
                    self.stdout = stdout
                    self.file = file
                def write(self, data):
                    self.stdout.write(data)
                    self.file.write(data)
                def flush(self):
                    self.stdout.flush()
                    self.file.flush()

            original_stdout = sys.stdout  # salva stdout PRIMA di tutto

            try:
                f = open(diagnostica_path, 'w')
                sys.stdout = TeeOutput(original_stdout, f)
                print(f"\n{'='*60}")
                print(f"DIAGNOSTICA COERENZA PIPELINE - {SITO} {ANNO} {ORBITA}{TRACK}")
                print(f"{'='*60}")

                t_bare2veg   = bare2veg.values
                t_att2vol    = att2vol.values
                t_att2vol_f  = att2vol_filtered.values
                t_vol2atten  = vol2att.values
                t_senesc     = veg2bare_map_after_senescence.values

                # Maschere di validità
                has_bare2veg  = np.isfinite(t_bare2veg)  & (t_bare2veg  != -9999)
                has_att2vol   = np.isfinite(t_att2vol)   & (t_att2vol   != -9999)
                has_att2vol_f = np.isfinite(t_att2vol_f) & (t_att2vol_f != -9999)
                has_vol2atten = np.isfinite(t_vol2atten)
                has_senesc    = np.isfinite(t_senesc)    & (t_senesc    != -9999)

                n_pixels_tot = t_bare2veg.size

                # --- CHECK 1: copertura ---
                print(f"\n--- 1. COPERTURA DELLE TRANSIZIONI ---")
                print(f"Totale pixel:                    {n_pixels_tot}")
                print(f"Con bare->veg:                   {np.sum(has_bare2veg):>10} ({100*np.sum(has_bare2veg)/n_pixels_tot:.1f}%)")
                print(f"Con att->vol (originale):        {np.sum(has_att2vol):>10} ({100*np.sum(has_att2vol)/n_pixels_tot:.1f}%)")
                print(f"Con att->vol (filtrato):         {np.sum(has_att2vol_f):>10} ({100*np.sum(has_att2vol_f)/n_pixels_tot:.1f}%)")
                print(f"Con vol->atten:                  {np.sum(has_vol2atten):>10} ({100*np.sum(has_vol2atten)/n_pixels_tot:.1f}%)")
                print(f"Con senescenza:                  {np.sum(has_senesc):>10} ({100*np.sum(has_senesc)/n_pixels_tot:.1f}%)")

                # --- CHECK 2: att->vol dopo bare->veg ---
                print(f"\n--- 2. CHECK: att->vol DOPO bare->veg ---")
                both_bv_av = has_bare2veg & has_att2vol_f
                if np.sum(both_bv_av) > 0:
                    coherent_bv_av   = both_bv_av & (t_att2vol_f > t_bare2veg)
                    incoherent_bv_av = both_bv_av & (t_att2vol_f <= t_bare2veg)
                    print(f"Pixel con entrambe: {np.sum(both_bv_av)}")
                    print(f"  -> COERENTI:    {np.sum(coherent_bv_av):>8} ({100*np.sum(coherent_bv_av)/np.sum(both_bv_av):.1f}%)")
                    print(f"  -> INCOERENTI:  {np.sum(incoherent_bv_av):>8} ({100*np.sum(incoherent_bv_av)/np.sum(both_bv_av):.1f}%)")
                    if np.sum(incoherent_bv_av) > 0:
                        print(f"  ATTENZIONE: pixel incoerenti presenti!")
                else:
                    print(f"  Nessun pixel con entrambe le transizioni.")

                # --- CHECK 3: vol->atten dopo att->vol ---
                print(f"\n--- 3. CHECK: vol->atten DOPO att->vol ---")
                both_av_va = has_att2vol_f & has_vol2atten
                if np.sum(both_av_va) > 0:
                    coherent_av_va   = both_av_va & (t_vol2atten > t_att2vol_f)
                    incoherent_av_va = both_av_va & (t_vol2atten <= t_att2vol_f)
                    print(f"Pixel con entrambe: {np.sum(both_av_va)}")
                    print(f"  -> COERENTI:    {np.sum(coherent_av_va):>8} ({100*np.sum(coherent_av_va)/np.sum(both_av_va):.1f}%)")
                    print(f"  -> INCOERENTI:  {np.sum(incoherent_av_va):>8} ({100*np.sum(incoherent_av_va)/np.sum(both_av_va):.1f}%)")
                    if np.sum(incoherent_av_va) > 0:
                        print(f"  ATTENZIONE: pixel incoerenti presenti!")
                else:
                    print(f"  Nessun pixel con entrambe le transizioni.")

                # --- CHECK 4: ordine completo bare->veg < att->vol < vol->atten ---
                print(f"\n--- 4. CHECK: ordine bare->veg < att->vol < vol->atten ---")
                all_three = has_bare2veg & has_att2vol_f & has_vol2atten
                if np.sum(all_three) > 0:
                    fully_coherent_3 = (
                        all_three &
                        (t_bare2veg  < t_att2vol_f) &
                        (t_att2vol_f < t_vol2atten)
                    )
                    print(f"Pixel con tutte e tre: {np.sum(all_three)}")
                    print(f"  -> ordine corretto: {np.sum(fully_coherent_3):>8} ({100*np.sum(fully_coherent_3)/np.sum(all_three):.1f}%)")
                    print(f"  -> ordine errato:   {np.sum(~fully_coherent_3 & all_three):>8} ({100*np.sum(~fully_coherent_3 & all_three)/np.sum(all_three):.1f}%)")
                else:
                    print(f"  Nessun pixel con tutte e tre le transizioni.")

                # --- CHECK 5: durata finestre temporali ---
                print(f"\n--- 5. DURATA DELLE FINESTRE TEMPORALI ---")
                if np.sum(both_bv_av & coherent_bv_av) > 0:
                    window_att = t_att2vol_f[coherent_bv_av] - t_bare2veg[coherent_bv_av]
                    print(f"Finestra suolo att (bare->veg a att->vol):")
                    print(f"  min:{window_att.min():.0f}  median:{np.median(window_att):.0f}  max:{window_att.max():.0f} frame (~{np.median(window_att)*6:.0f} giorni mediani)")

                if np.sum(both_av_va & coherent_av_va) > 0:
                    window_vol = t_vol2atten[coherent_av_va] - t_att2vol_f[coherent_av_va]
                    print(f"Finestra volume (att->vol a vol->atten):")
                    print(f"  min:{window_vol.min():.0f}  median:{np.median(window_vol):.0f}  max:{window_vol.max():.0f} frame (~{np.median(window_vol)*6:.0f} giorni mediani)")

                # --- CHECK 6: VWC iniziale ---
                print(f"\n--- 6. CHECK VWC INIZIALE ---")
                vwc_init_vals = vwc_start_combined.values
                n_dal_modello = np.sum(mask_valid & mask_calib)
                n_da_fallback = np.sum(mask_calib & ~mask_valid)
                n_nan_calib   = np.sum(mask_calib & ~np.isfinite(vwc_init_vals))
                print(f"Pixel con calib_att2vol filtrato valido: {np.sum(mask_calib)}")
                print(f"  -> dal modello:  {n_dal_modello:>8} ({100*n_dal_modello/np.sum(mask_calib):.1f}%)")
                print(f"  -> da fallback:  {n_da_fallback:>8} ({100*n_da_fallback/np.sum(mask_calib):.1f}%)")
                print(f"  -> NaN residui:  {n_nan_calib:>8} ({100*n_nan_calib/np.sum(mask_calib):.1f}%) <- deve essere 0!")
                vwc_init_valid = vwc_init_vals[np.isfinite(vwc_init_vals) & mask_calib]
                if len(vwc_init_valid) > 0:
                    print(f"Distribuzione VWC iniziale:")
                    print(f"  min:{vwc_init_valid.min():.3f}  p5:{np.percentile(vwc_init_valid,5):.3f}  "
                          f"median:{np.median(vwc_init_valid):.3f}  "
                          f"p95:{np.percentile(vwc_init_valid,95):.3f}  max:{vwc_init_valid.max():.3f}")

                # --- CHECK 7: separatore temporale ---
                print(f"\n--- 7. CHECK SEPARATORE TEMPORALE ---")
                n_in_volume = np.sum(in_volume_phase.values)
                n_in_soil   = np.sum(~in_volume_phase.values)
                print(f"Pixel-frame in fase volume:    {n_in_volume:>10} ({100*n_in_volume/(n_in_volume+n_in_soil):.1f}%)")
                print(f"Pixel-frame in fase suolo att: {n_in_soil:>10} ({100*n_in_soil/(n_in_volume+n_in_soil):.1f}%)")
                vwc_vol_in_phase = vwc_stack_volume.values[in_volume_phase.values]
                n_nan_in_phase = np.sum(np.isnan(vwc_vol_in_phase))
                print(f"Pixel-frame in fase volume con VWC NaN: {n_nan_in_phase} "
                      f"({100*n_nan_in_phase/max(n_in_volume,1):.1f}%) <- idealmente basso")

                # --- CHECK 8: senescenza dopo bare->veg ---
                print(f"\n--- 8. CHECK: senescenza DOPO bare->veg ---")
                both_bv_sen = has_bare2veg & has_senesc
                if np.sum(both_bv_sen) > 0:
                    coherent_bv_sen   = both_bv_sen & (t_senesc > t_bare2veg)
                    incoherent_bv_sen = both_bv_sen & (t_senesc <= t_bare2veg)
                    print(f"Pixel con bare->veg e senescenza: {np.sum(both_bv_sen)}")
                    print(f"  -> COERENTI:    {np.sum(coherent_bv_sen):>8} ({100*np.sum(coherent_bv_sen)/np.sum(both_bv_sen):.1f}%)")
                    print(f"  -> INCOERENTI:  {np.sum(incoherent_bv_sen):>8} ({100*np.sum(incoherent_bv_sen)/np.sum(both_bv_sen):.1f}%)")
                    if np.sum(incoherent_bv_sen) > 0:
                        print(f"  ATTENZIONE: pixel incoerenti presenti!")
                else:
                    print(f"  Nessun pixel con entrambe.")

                # --- CHECK 9: senescenza dopo att->vol ---
                print(f"\n--- 9. CHECK: senescenza DOPO att->vol ---")
                both_av_sen = has_att2vol_f & has_senesc
                if np.sum(both_av_sen) > 0:
                    coherent_av_sen   = both_av_sen & (t_senesc > t_att2vol_f)
                    incoherent_av_sen = both_av_sen & (t_senesc <= t_att2vol_f)
                    print(f"Pixel con att->vol e senescenza: {np.sum(both_av_sen)}")
                    print(f"  -> COERENTI:    {np.sum(coherent_av_sen):>8} ({100*np.sum(coherent_av_sen)/np.sum(both_av_sen):.1f}%)")
                    print(f"  -> INCOERENTI:  {np.sum(incoherent_av_sen):>8} ({100*np.sum(incoherent_av_sen)/np.sum(both_av_sen):.1f}%)")
                    if np.sum(incoherent_av_sen) > 0:
                        print(f"  ATTENZIONE: pixel incoerenti presenti!")
                else:
                    print(f"  Nessun pixel con entrambe.")

                # --- CHECK 10: senescenza dopo vol->atten ---
                print(f"\n--- 10. CHECK: senescenza DOPO vol->atten ---")
                both_va_sen = has_vol2atten & has_senesc
                if np.sum(both_va_sen) > 0:
                    coherent_va_sen   = both_va_sen & (t_senesc > t_vol2atten)
                    incoherent_va_sen = both_va_sen & (t_senesc <= t_vol2atten)
                    print(f"Pixel con vol->atten e senescenza: {np.sum(both_va_sen)}")
                    print(f"  -> COERENTI:    {np.sum(coherent_va_sen):>8} ({100*np.sum(coherent_va_sen)/np.sum(both_va_sen):.1f}%)")
                    print(f"  -> INCOERENTI:  {np.sum(incoherent_va_sen):>8} ({100*np.sum(incoherent_va_sen)/np.sum(both_va_sen):.1f}%)")
                    if np.sum(incoherent_va_sen) > 0:
                        print(f"  ATTENZIONE: pixel incoerenti presenti!")
                else:
                    print(f"  Nessun pixel con entrambe.")

                # --- CHECK 11: ordine completo con senescenza ---
                print(f"\n--- 11. CHECK: ordine completo con senescenza ---")

                # Caso A: bare->veg < senescenza (crop solo suolo att)
                print(f"\n  Caso A  Crop solo suolo att (bare->veg < sen):")
                only_soil_att = has_bare2veg & has_senesc & ~has_att2vol_f
                if np.sum(only_soil_att) > 0:
                    order_ok_A = only_soil_att & (t_bare2veg < t_senesc)
                    print(f"  Pixel: {np.sum(only_soil_att)}")
                    print(f"    -> ordine corretto: {np.sum(order_ok_A):>8} ({100*np.sum(order_ok_A)/np.sum(only_soil_att):.1f}%)")
                    print(f"    -> ordine errato:   {np.sum(~order_ok_A & only_soil_att):>8} ({100*np.sum(~order_ok_A & only_soil_att)/np.sum(only_soil_att):.1f}%)")
                else:
                    print(f"    Nessun pixel in questo scenario.")

                # Caso B: bare->veg < att->vol < senescenza (con volume ma senza vol->atten)
                print(f"\n  Caso B  Con att->vol ma senza vol->atten (bare < att < sen):")
                with_av_no_va = has_bare2veg & has_att2vol_f & ~has_vol2atten & has_senesc
                if np.sum(with_av_no_va) > 0:
                    order_ok_B = (
                        with_av_no_va &
                        (t_bare2veg  < t_att2vol_f) &
                        (t_att2vol_f < t_senesc))
                    print(f"  Pixel: {np.sum(with_av_no_va)}")
                    print(f"    -> ordine corretto: {np.sum(order_ok_B):>8} ({100*np.sum(order_ok_B)/np.sum(with_av_no_va):.1f}%)")
                    print(f"    -> ordine errato:   {np.sum(~order_ok_B & with_av_no_va):>8} ({100*np.sum(~order_ok_B & with_av_no_va)/np.sum(with_av_no_va):.1f}%)")
                else:
                    print(f"    Nessun pixel in questo scenario.")

                # Caso C: bare->veg < att->vol < vol->atten < senescenza (ciclo completo)
                print(f"\n  Caso C  Ciclo completo (bare < att < vol2att < sen):")
                all_four = has_bare2veg & has_att2vol_f & has_vol2atten & has_senesc
                if np.sum(all_four) > 0:
                    order_ok_C = (
                        all_four &
                        (t_bare2veg  < t_att2vol_f) &
                        (t_att2vol_f < t_vol2atten) &
                        (t_vol2atten < t_senesc)
                    )
                    print(f"  Pixel: {np.sum(all_four)}")
                    print(f"    -> ordine corretto: {np.sum(order_ok_C):>8} ({100*np.sum(order_ok_C)/np.sum(all_four):.1f}%)")
                    print(f"    -> ordine errato:   {np.sum(~order_ok_C & all_four):>8} ({100*np.sum(~order_ok_C & all_four)/np.sum(all_four):.1f}%)")
                    if np.sum(~order_ok_C & all_four) > 0:
                        errati = ~order_ok_C & all_four
                        print(f"    Dettaglio errori:")
                        print(f"      bare >= att:    {np.sum(errati & (t_bare2veg >= t_att2vol_f))}")
                        print(f"      att >= vol2att: {np.sum(errati & (t_att2vol_f >= t_vol2atten))}")
                        print(f"      vol2att >= sen: {np.sum(errati & (t_vol2atten >= t_senesc))}")
                else:
                    print(f"    Nessun pixel in questo scenario.")

                # Caso D: att->vol < vol->atten < senescenza (orfani con ciclo volume completo)
                print(f"\n  Caso D  Orfani con ciclo volume completo (att < vol2att < sen):")
                orphan_full = ~has_bare2veg & has_att2vol_f & has_vol2atten & has_senesc
                if np.sum(orphan_full) > 0:
                    order_ok_D = (
                        orphan_full &
                        (t_att2vol_f < t_vol2atten) &
                        (t_vol2atten < t_senesc)
                    )
                    print(f"  Pixel: {np.sum(orphan_full)}")
                    print(f"    -> ordine corretto: {np.sum(order_ok_D):>8} ({100*np.sum(order_ok_D)/np.sum(orphan_full):.1f}%)")
                    print(f"    -> ordine errato:   {np.sum(~order_ok_D & orphan_full):>8} ({100*np.sum(~order_ok_D & orphan_full)/np.sum(orphan_full):.1f}%)")
                else:
                    print(f"    Nessun pixel in questo scenario.")

                # --- CHECK 12: durata stagione vegetativa ---
                print(f"\n--- 12. DURATA STAGIONE VEGETATIVA ---")
                valid_dur_A = has_bare2veg & has_senesc & ~has_att2vol_f & (t_senesc > t_bare2veg)
                if np.sum(valid_dur_A) > 0:
                    dur_A = t_senesc[valid_dur_A] - t_bare2veg[valid_dur_A]
                    print(f"Caso A (solo suolo att): median {np.median(dur_A):.0f} frame (~{np.median(dur_A)*6:.0f} giorni)")

                valid_dur_C = all_four & (t_senesc > t_bare2veg) if np.sum(all_four) > 0 else np.zeros_like(has_bare2veg)
                if np.sum(valid_dur_C) > 0:
                    dur_C = t_senesc[valid_dur_C] - t_bare2veg[valid_dur_C]
                    print(f"Caso C (ciclo completo): median {np.median(dur_C):.0f} frame (~{np.median(dur_C)*6:.0f} giorni)")

                print(f"\n{'='*60}")
                print(f"FINE DIAGNOSTICA")
                print(f"{'='*60}\n")
            finally:
                # Ripristina sempre stdout originale, anche in caso di errore
                sys.stdout = original_stdout
                f.close()

            print(f"Diagnostica salvata in: {diagnostica_path}")







