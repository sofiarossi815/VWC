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
from dateutil.relativedelta import relativedelta
import datetime
import traceback, gc

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"

SENS = 'SAO1'
POL = 'VV'

SOGLIA_BARE_DB = -7.7
SOGLIA_BARE = 10**(SOGLIA_BARE_DB/10)

if SITO == 'ApulianTav':
    RONs = ['AS4', 'AS3', 'DS4']
    bpp_list = [0.08, 0.12, 0.1]
    ANNI = [2025]              # SAOCOM disponibile solo dal 2019 in poi
if SITO == 'Cologne':
    RONs = ['AS4', 'AS3', 'DS4', 'DS3']
    ANNI = [ 2023, 2024, 2025]
    bpp_list = [ 0.1,0.12, ]

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

version = '_V12'
M_INIZIO = 1
M_FINE = 10

# --- PARAMETRI CICLI COLTURALI ---
max_cycles      = 2
months_extend   = 6  # mesi da aggiungere ad ogni ciclo

############################################
# ----------------- LOOP -------------------
############################################

for ANNO_INIZIO in ANNI:
    print(f"\n{'#'*60}\nANNO {ANNO_INIZIO}\n{'#'*60}")
    for RON in RONs:
        try:
            # SAOCOM: 'AS4' -> ('A', 'S4')  (funziona anche con RON S1 tipo 'D37')
            match = re.match(r"([AD])(\D?\d+)", RON)
            ORBITA = match.group(1)
            TRACK  = match.group(2)
            print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

            # --- DIRECTORY ---
            dir_rough = f'/hav/soil/work/data_SR//VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
            dir_rough_preveg = f'/hav/soil/work/data_SR//VWC/roughness{version}/{SITO}/bare_roughness_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
            dir_rough_f = f'/home/rossi/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
            dir_vwc   = f'/hav/soil/work/data_SR//VWC/output_VWC_{SENS}{version}/{SITO}'
            dir_vwc_f = f'/home/rossi/VWC/output_VWC_{SENS}{version}/{SITO}'
            for d in [dir_rough, dir_rough_f, dir_rough_preveg, dir_vwc, dir_vwc_f]:
                os.makedirs(d, exist_ok=True)

            # --- PARAMETRI CICLI ---
            prev_veg2bare = None
            df_vv_curr = df_SSM_curr = df_alpha2_curr = df_vhvv_curr = None

            for cycle_count in range(1, max_cycles + 1):
                print(f"\n{'='*60}")
                print(f"CICLO COLTURALE {cycle_count}/{max_cycles}")
                print(f"{'='*60}")
                cycle_suffix = f"cycle{cycle_count}"

                # =============================================================
                # STEP 1: CARICAMENTO / ESTENSIONE DATI
                # =============================================================
                if cycle_count == 1:
                    # Caricamento iniziale: anno corrente + nov-dic anno precedente
                    df_vv, _, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
                        DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
                    df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
                    df_vhvv = get_VHVV_data(
                        DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)

                    df_vv_prec, _, _, _, df_SSM_prec, _, _ = get_filtered_data(
                        DB_NAME, SITO, ANNO_INIZIO-1, 8, 12, ORBITA, TRACK, MASKED, SENS)
                    df_alpha2_prec = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, SENS)
                    df_vhvv_prec = get_VHVV_data(
                        DB_NAME, SITO, ANNO_INIZIO-1, 8, 12, ORBITA, TRACK, 0, SENS)

                    df_vv_curr        = concat_and_dedup(df_vv_prec,     df_vv)
                    df_SSM_curr       = concat_and_dedup(df_SSM_prec,    df_SSM)
                    df_alpha2_curr    = concat_and_dedup(df_alpha2_prec, df_alpha2)
                    df_vhvv_curr      = concat_and_dedup(df_vhvv_prec,   df_vhvv)

                else:
                    # Estensione: aggiungi i prossimi months_extend mesi
                    last_date       = pd.Timestamp(df_vv_curr['date'].max())
                    new_start       = last_date + pd.DateOffset(days=1)
                    new_end         = last_date + pd.DateOffset(months=months_extend)
                    new_year_start  = new_start.year
                    new_month_start = new_start.month
                    new_year_end    = new_end.year
                    new_month_end   = new_end.month

                    print(f"Estensione: {new_start.strftime('%Y-%m')} ? {new_end.strftime('%Y-%m')}")

                    if new_year_start == new_year_end:
                        df_vv_new, _, _, _, df_SSM_new, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_new = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, SENS)
                        df_vhvv_new = get_VHVV_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, 0, SENS)
                    else:
                        df_vv_a, _, _, _, df_SSM_a, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_a = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, SENS)
                        df_vhvv_a = get_VHVV_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, 0, SENS)

                        df_vv_b, _, _, _, df_SSM_b, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_b = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, SENS)
                        df_vhvv_b = get_VHVV_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, 0, SENS)

                        df_vv_new        = concat_and_dedup(df_vv_a,     df_vv_b)
                        df_SSM_new       = concat_and_dedup(df_SSM_a,    df_SSM_b)
                        df_alpha2_new    = concat_and_dedup(df_alpha2_a, df_alpha2_b)
                        df_vhvv_new      = concat_and_dedup(df_vhvv_a,   df_vhvv_b)

                    df_vv_curr        = concat_and_dedup(df_vv_curr,     df_vv_new)
                    df_SSM_curr       = concat_and_dedup(df_SSM_curr,    df_SSM_new)
                    df_alpha2_curr    = concat_and_dedup(df_alpha2_curr, df_alpha2_new)
                    df_vhvv_curr      = concat_and_dedup(df_vhvv_curr,   df_vhvv_new)

                # Carica gli stack dai dataframe aggiornati
                stack_vv_curr        = load_stack_from_df(df_vv_curr,        "VV")
                # Smoothing sullo stack di sigma0
                stack_vv_curr        = smooth_time_linear(stack_vv_curr, window = 3, center=True)
                stack_ssm_curr       = load_stack_from_df(df_SSM_curr,       "SSM")
                stack_alpha2_curr    = load_stack_from_df(df_alpha2_curr,    "alpha2")
                # Smoothing sullo stack di alpha2
                stack_alpha2_curr = smooth_time_linear(stack_alpha2_curr, window = 3, center = True)
                stack_vhvv_curr      = load_stack_from_df(df_vhvv_curr,      "VHVV")

                # Allineamento (gli stack mancanti restano None)
                def align_to(stack, ref, tol=pd.Timedelta("1D")):
                    if stack is None:
                        return None
                    out = stack.reindex(time=ref.time, method="nearest", tolerance=tol)
                    spatial = {d: ref[d] for d in ref.dims if d != "time"}
                    return out.reindex(spatial, method="nearest")
                stack_ssm_curr       = align_to(stack_ssm_curr,       stack_vv_curr)
                stack_alpha2_curr    = align_to(stack_alpha2_curr,    stack_vv_curr)
                stack_vhvv_curr      = align_to(stack_vhvv_curr,      stack_vv_curr)

                print(f"Stack: {len(stack_vv_curr.time)} frame")
                print(f"  Da: {str(stack_vv_curr.time.values[0])[:10]}")
                print(f"  A:  {str(stack_vv_curr.time.values[-1])[:10]}")

                # =============================================================
                # STEP 2: BARE -> VEG
                # =============================================================
                if cycle_count == 1:
                    bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness_alpha2(
                        stack_vv_curr, stack_vhvv_curr, stack_alpha2_curr, df_inc,
                        SENS, POL, soglia_bare=SOGLIA_BARE)
                    pre_veg_rough_stack = run_pre_vegetation_roughness_alpha2(stack_vv_curr, stack_alpha2_curr, bare2veg)
                else:
                    bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness_second_crop_alpha2(
                        stack_vv_curr, stack_vhvv_curr, stack_alpha2_curr, df_inc,
                        SENS, POL, soglia_bare=SOGLIA_BARE,
                        calib_t_harvest=prev_veg2bare)
                    pre_veg_rough_stack = run_pre_vegetation_roughness_second_crop_alpha2(stack_vv_curr, stack_alpha2_curr, bare2veg, prev_veg2bare)

                save_stack_as_geotiffs(pre_veg_rough_stack, output_folder=f"{dir_rough_preveg}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
                    folder_fallback=f"{dir_rough_preveg}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
                    param="roughness_preveg")


                n_valid = np.sum(np.isfinite(bare2veg.values) & (bare2veg.values != -9999))
                print(f"\nPixel con bare->veg: {n_valid}")
                if n_valid == 0:
                    print(f"Nessun pixel valido, stop.")
                    break

                mean_roughness_2d = (roughness_map1 + roughness_map2) / 2

                # =============================================================
                # STEP 3: TAGLIO STACK + SALVATAGGIO DATE
                # =============================================================
                bare2veg_vals = bare2veg.values
                valid_b2v     = bare2veg_vals[np.isfinite(bare2veg_vals) & (bare2veg_vals != -9999)]
                t_min_next    = int(valid_b2v.min())
                t_cut_date    = pd.Timestamp(stack_vv_curr.time.values[t_min_next])

                print(f"\nTaglio stack: t={t_min_next} ({t_cut_date.strftime('%Y-%m-%d')})")

                # Taglia dataframe
                df_vv_curr        = df_vv_curr[df_vv_curr['date']         >= t_cut_date].reset_index(drop=True)
                df_SSM_curr       = df_SSM_curr[df_SSM_curr['date']       >= t_cut_date].reset_index(drop=True)
                df_alpha2_curr    = df_alpha2_curr[df_alpha2_curr['date'] >= t_cut_date].reset_index(drop=True)
                df_vhvv_curr      = df_vhvv_curr[df_vhvv_curr['date']     >= t_cut_date].reset_index(drop=True)

                # Taglia stack (gli stack mancanti restano None)
                def cut_stack(st):
                    return None if st is None else st.sel(time=st.time >= t_cut_date)
                stack_vv_curr        = cut_stack(stack_vv_curr)
                stack_alpha2_curr    = cut_stack(stack_alpha2_curr)
                stack_ssm_curr       = cut_stack(stack_ssm_curr)
                stack_vhvv_curr      = cut_stack(stack_vhvv_curr)

                # Shift degli indici di bare2veg sul nuovo stack tagliato
                def shift_map(m, offset):
                    m_new = m.copy()
                    valid = np.isfinite(m_new.values) & (m_new.values != -9999)
                    m_new.values[valid] = m_new.values[valid] - offset
                    m_new.values[valid & (m_new.values < 0)] = -9999
                    return m_new

                bare2veg = shift_map(bare2veg, t_min_next)

                print(f"  Stack tagliato: {len(stack_vv_curr.time)} frame rimanenti")

                # Salvataggio date del ciclo corrente
                date_run_path = os.path.join(dir_rough, f"date_run_{SITO}_{ANNO_INIZIO}_{ORBITA}{TRACK}_{cycle_suffix}.txt")
                with open(date_run_path, 'w') as f_date:
                    f_date.write(f"Date {SENS} - {SITO} {ANNO_INIZIO} {ORBITA}{TRACK} - {cycle_suffix}\n")
                    f_date.write(f"Stack: {str(stack_vv_curr.time.values[0])[:10]} ? {str(stack_vv_curr.time.values[-1])[:10]}\n")
                    f_date.write(f"{'='*40}\n")
                    f_date.write(f"{'Indice':>8} {'Data':>12}\n")
                    f_date.write(f"{'-'*22}\n")
                    for idx, t in enumerate(stack_vv_curr.time.values):
                        f_date.write(f"{idx:>8} {str(t)[:10]:>12}\n")
                print(f"Date salvate in: {date_run_path}")

                # =============================================================
                # STEP 4: VEG -> BARE
                # =============================================================
                veg2bare = run_dynamic_roughness_post_harvest_V2(
                    stack_vv_curr, stack_vhvv_curr, stack_ssm_curr, df_text, df_inc,
                    SENS, POL, calib_start_map=bare2veg, soglia_bare=SOGLIA_BARE)

                # =============================================================
                # SALVATAGGIO MAPPE DI TRANSIZIONE
                # =============================================================
                path_riferimento = df_vv_curr.iloc[0]['filepath']

                save_raster(bare2veg,         path_riferimento, os.path.join(dir_rough, f"mappa_bare2veg_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"),         local_fallback_dir=dir_rough_f)
                save_raster(roughness_map1,   path_riferimento, os.path.join(dir_rough, f"mappa_roughness_t1_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"),      local_fallback_dir=dir_rough_f)
                save_raster(roughness_map2,   path_riferimento, os.path.join(dir_rough, f"mappa_roughness_t2_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"),      local_fallback_dir=dir_rough_f)
                save_raster(roughness_map3,   path_riferimento, os.path.join(dir_rough, f"mappa_roughness_t3_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"),      local_fallback_dir=dir_rough_f)
                save_raster(mean_roughness_2d,path_riferimento, os.path.join(dir_rough, f"mappa_mean_roughness_2d_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"), local_fallback_dir=dir_rough_f)
                save_raster(veg2bare,         path_riferimento, os.path.join(dir_rough, f"mappa_veg2bare_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"),          local_fallback_dir=dir_rough_f)

                # =============================================================
                # STEP 5: VWC PER OGNI BPP (solo modello del suolo attenuato)
                # =============================================================
                for bpp in bpp_list:
                    # bpp costante su tutta la mappa
                    bpp_map = xr.full_like(mean_roughness_2d, bpp, dtype=np.float32)

                    # VWC dal suolo attenuato per tutti i frame successivi a bare2veg
                    vwc_stack_soil_att = run_dynamic_VWC_soil_att_alpha2(
                        stack_vv_curr, stack_alpha2_curr, df_inc,
                        bare2veg, mean_roughness_2d, bpp_map, SENS, POL)

                    # Mascheramento dei frame successivi a veg2bare
                    vwc_stack_sen_mask = run_dynamic_masking_after_senescence(
                        stack_vv_curr, vwc_stack_soil_att, veg2bare)
                    vwc_stack_sen_mask = vwc_stack_sen_mask.fillna(0)

                    save_stack_as_geotiffs(
                        vwc_stack_sen_mask,
                        output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_{cycle_suffix}",
                        folder_fallback=f"{dir_vwc_f}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_{cycle_suffix}",
                        param="VWC_joinsen")

                # =============================================================
                # STEP 6: PREPARA prev_veg2bare PER IL CICLO SUCCESSIVO
                # =============================================================
                if cycle_count == max_cycles:
                    print(f"\nRaggiunto max_cycles={max_cycles}, stop.")
                    break

                prev_veg2bare = veg2bare
                print(f"\nprev_veg2bare aggiornato per il ciclo {cycle_count + 1}")
        except Exception as e:
            print(f"[ERRORE] {ANNO_INIZIO} {RON}: {e}")
            traceback.print_exc()
            with open(f"errori_{SITO}_{SENS}{version}.log", "a") as flog:
                flog.write(f"{ANNO_INIZIO} {RON}: {e}\n")
            continue
        finally:
            gc.collect()
