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
from utils_L_band import *
from dateutil.relativedelta import relativedelta
import datetime

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
ANNO_INIZIO = 2025
M_INIZIO = 1
M_FINE = 10
SENS = 'SAO1'
POL = 'VV'

if SENS == 'SAO1':
    if SITO == 'ApulianTav':
        RON_S1 = 'A146'
        RONs = ['AS4', 'AS3', 'DS4']
        bpp_list = [0.1, 0.12, 0.02,0.04]
    if SITO == 'Cologne':
        RON_S1 = 'D37'
        RONs = ['AS4', 'AS3', 'DS4', 'DS3']
        bpp_list = [0.02,0.04]

# RON Sentinel-1 da cui leggere le mappe di transizione (es. 'D124' -> 'D', '124')
match_S1 = re.match(r"([AD])(\d+)", RON_S1)
ORBITA_S1 = match_S1.group(1)
TRACK_S1 = match_S1.group(2)

# --- PARAMETRI MAPPE DI TRANSIZIONE DA BANDA C ---
M_FINE_S1     = M_FINE   # M_FINE usato nel run S1 (compare nel nome delle mappe)
MAX_GAP_DAYS  = None     # distanza massima (giorni) data S1 -> data L; None = nessun limite

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

version = '_V11'


# --- PARAMETRI CICLI COLTURALI ---
max_cycles      = 2
months_extend   = 6  # mesi da aggiungere ad ogni ciclo

############################################
# ----------------- LOOP -------------------
############################################


for RON in RONs:
    match = re.match(r"([AD])(\D\d)", RON)
    ORBITA = match.group(1)
    TRACK  = match.group(2)
    print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
    for anno, m1, m2 in [(2024, 9, 12), (2025, 1, 2)]:
        d = get_alpha2_decorr_data(DB_NAME, SITO, anno, m1, m2, ORBITA, TRACK, SENS)
        v = get_filtered_data(DB_NAME, SITO, anno, m1, m2, ORBITA, TRACK, MASKED, SENS)[0]
        print(f"{anno} {m1}-{m2}")
        print("  VV :", sorted(pd.to_datetime(v['date']).dt.strftime('%Y-%m-%d').unique()))
        print("  a2 :", sorted(pd.to_datetime(d['date']).dt.strftime('%Y-%m-%d').unique()) if len(d) else "nessuna")
    # --- DIRECTORY ---
    dir_rough = f'/hav/soil/work/data_SR//VWC/roughness_{SENS}{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{ORBITA}{TRACK}'
    dir_rough_preveg = f'/hav/soil/work/data_SR//VWC/roughness_{SENS}{version}/{SITO}/bare_roughness_{ANNO_INIZIO}_{ORBITA}{TRACK}'
    dir_rough_f = f'/home/rossi/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{ORBITA}{TRACK}'

    dir_cycle_dates = f'/hav/soil/work/data_SR//VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_S1_{ORBITA_S1}{TRACK_S1}'

    dir_vwc   = f'/hav/soil/work/data_SR//VWC/output_VWC_{SENS}{version}/{SITO}'
    dir_vwc_f = f'/home/rossi/VWC/output_VWC_{SENS}{version}/{SITO}'

    for d in [dir_rough, dir_rough_f, dir_rough_preveg, dir_vwc, dir_vwc_f]:
        os.makedirs(d, exist_ok=True)

    # --- PARAMETRI CICLI ---
    prev_veg2bare = None
    df_vv_curr = df_vh_curr = df_SSM_curr = df_alpha2_curr = df_vhvv_curr =  None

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
            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
                DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
            df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
            df_vhvv = get_VHVV_data(
                DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)

            df_vv_prec, df_vh_prec, _, _, df_SSM_prec, _, _ = get_filtered_data(
                DB_NAME, SITO, ANNO_INIZIO-1, 9, 12, ORBITA, TRACK, MASKED, SENS)
            df_alpha2_prec = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, SENS)
            df_vhvv_prec = get_VHVV_data(
                DB_NAME, SITO, ANNO_INIZIO-1, 9, 12, ORBITA, TRACK, 0, SENS)

            df_vv_curr        = concat_and_dedup(df_vv_prec,        df_vv)
            df_vh_curr        = concat_and_dedup(df_vh_prec,        df_vh)
            df_SSM_curr       = concat_and_dedup(df_SSM_prec,       df_SSM)
            df_alpha2_curr    = concat_and_dedup(df_alpha2_prec, df_alpha2)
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

            print(f"Estensione: {new_start.strftime('%Y-%m')} ? {new_end.strftime('%Y-%m')}")

            if new_year_start == new_year_end:
                df_vv_new, df_vh_new, _, _, df_SSM_new, _, _ = get_filtered_data(
                    DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                    ORBITA, TRACK, MASKED, SENS)
                df_alpha2_new = get_alpha2_decorr_data(
                    DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                    ORBITA, TRACK, SENS)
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
                df_vhvv_a = get_VHVV_data(
                    DB_NAME, SITO, new_year_start, new_month_start, 12,
                    ORBITA, TRACK, 0, SENS)

                df_vv_b, df_vh_b, _, _, df_SSM_b, _, _ = get_filtered_data(
                    DB_NAME, SITO, new_year_end, 1, new_month_end,
                    ORBITA, TRACK, MASKED, SENS)
                df_alpha2_b = get_alpha2_decorr_data(
                    DB_NAME, SITO, new_year_end, 1, new_month_end,
                    ORBITA, TRACK, SENS)
                df_vhvv_b = get_VHVV_data(
                    DB_NAME, SITO, new_year_end, 1, new_month_end,
                    ORBITA, TRACK, 0, SENS)

                df_vv_new        = concat_and_dedup(df_vv_a,        df_vv_b)
                df_vh_new        = concat_and_dedup(df_vh_a,        df_vh_b)
                df_SSM_new       = concat_and_dedup(df_SSM_a,       df_SSM_b)
                df_alpha2_new    = concat_and_dedup(df_alpha2_a, df_alpha2_b)
                df_vhvv_new      = concat_and_dedup(df_vhvv_a,      df_vhvv_b)

            df_vv_curr        = concat_and_dedup(df_vv_curr,        df_vv_new)
            df_vh_curr        = concat_and_dedup(df_vh_curr,        df_vh_new)
            df_SSM_curr       = concat_and_dedup(df_SSM_curr,       df_SSM_new)
            df_alpha2_curr    = concat_and_dedup(df_alpha2_curr,    df_alpha2_new)

            df_vhvv_curr      = concat_and_dedup(df_vhvv_curr,      df_vhvv_new)

        # Carica gli stack dai dataframe aggiornati
        stack_vv_curr        = load_stack_from_df(df_vv_curr,        "VV")
        # Smoothing sullo stack di sigma0
        stack_vv_curr        = smooth_time_linear(stack_vv_curr, window = 3, center=True)
        stack_vh_curr        = load_stack_from_df(df_vh_curr,        "VH")
        stack_ssm_curr       = load_stack_from_df(df_SSM_curr,       "SSM")
        stack_alpha2_curr    = load_stack_from_df(df_alpha2_curr,    "alpha2")
        # Smoothing sullo stack di alpha2
        stack_alpha2_curr = smooth_time_linear(stack_alpha2_curr, window = 3, center = True)
        stack_vhvv_curr      = load_stack_from_df(df_vhvv_curr,      "VHVV")

        # Allineamento
        def align_to(stack, ref, tol=pd.Timedelta("1D")):
            out = stack.reindex(time=ref.time, method="nearest", tolerance=tol)
            spatial = {d: ref[d] for d in ref.dims if d != "time"}
            return out.reindex(spatial, method="nearest")
        stack_vh_curr        = align_to(stack_vh_curr,        stack_vv_curr)
        stack_ssm_curr       = align_to(stack_ssm_curr,       stack_vv_curr)
        stack_alpha2_curr    = align_to(stack_alpha2_curr,    stack_vv_curr)



        print(f"Stack: {len(stack_vv_curr.time)} frame")
        print(f"  Da: {str(stack_vv_curr.time.values[0])[:10]}")
        print(f"  A:  {str(stack_vv_curr.time.values[-1])[:10]}")

        # =============================================================
        # STEP 2: BARE -> VEG (letta dalla banda C e rimappata sulle date L)
        # =============================================================
        # File indice -> data dello stack S1 del ciclo corrente (gli indici delle mappe S1 si riferiscono a questo)
        path_dates_cycle_S1 = os.path.join(dir_cycle_dates, f"date_run_{SITO}_{ANNO_INIZIO}_{ORBITA_S1}{TRACK_S1}_{cycle_suffix}.txt")
        df_idx_dates_S1 = parse_dates_file(path_dates_cycle_S1)

        # Griglia di riferimento in banda L (primo file dello stack)
        path_ref_L = df_vv_curr.iloc[0]['filepath']

        # bare2veg = ultima data di suolo nudo -> ultima data L <= data S1
        lut_b2v = build_index_lut_S1_to_target(
            df_idx_dates_S1, stack_vv_curr.time.values, mode="before", max_gap_days=MAX_GAP_DAYS)
        bare2veg_S1 = load_transition_map_on_grid(
            os.path.join(dir_cycle_dates, f"mappa_bare2veg_{SITO}_{str(M_FINE_S1)}_{cycle_suffix}.tif"), path_ref_L)
        bare2veg = remap_transition_map(bare2veg_S1, lut_b2v, name="bare2veg")

        # Roughness alle date L di calibrazione (t1 = bare2veg, t2 = bare2veg-1, t3 = bare2veg-2)
        roughness_map1, roughness_map2, roughness_map3 = roughness_from_calib_map_alpha2(
            stack_vv_curr, stack_alpha2_curr, bare2veg)

        if cycle_count == 1:
            pre_veg_rough_stack = run_pre_vegetation_roughness_alpha2(stack_vv_curr, stack_alpha2_curr, bare2veg)
        else:
            pre_veg_rough_stack = run_pre_vegetation_roughness_second_crop_alpha2(stack_vv_curr, stack_alpha2_curr, bare2veg, prev_veg2bare)

        save_stack_as_geotiffs(pre_veg_rough_stack, output_folder=f"{dir_rough_preveg}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
            folder_fallback=f"{dir_rough_preveg}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
            param="roughness_preveg")


        mean_roughness_2d = (roughness_map1 + roughness_map2) / 2

        def mesi(map_idx, idx2date):
            v = map_idx.values
            v = v[np.isfinite(v) & (v != -9999)].astype(int)
            return pd.to_datetime(pd.Series(v).map(idx2date)).dt.to_period('M').value_counts().sort_index()

        L_dates = {i: str(t)[:10] for i, t in enumerate(stack_vv_curr.time.values)}
        assert pd.DatetimeIndex(stack_vv_curr.time.values).is_monotonic_increasing

        print("Stack L:", L_dates[0], "->", L_dates[len(L_dates)-1], f"({len(L_dates)} frame)")
        print("File date S1:", min(df_idx_dates_S1.items()), max(df_idx_dates_S1.items()))
        print("Max indice mappa S1:", np.nanmax(bare2veg_S1.values))
        print("\nbare2veg S1 per mese:\n", mesi(bare2veg_S1, df_idx_dates_S1))
        print("\nbare2veg L per mese:\n",  mesi(bare2veg, L_dates))
        print("\nNaN in mean_roughness su pixel con bare2veg valido:",
            int((np.isfinite(bare2veg.values) & ~np.isfinite(mean_roughness_2d.values)).sum()))
        print("y stack crescente?", bool(stack_vv_curr.y[1] > stack_vv_curr.y[0]),
            "| y mappa crescente?", bool(bare2veg.y[1] > bare2veg.y[0]),
            "| coord identiche?", np.array_equal(stack_vv_curr.x, bare2veg.x) and np.array_equal(stack_vv_curr.y, bare2veg.y))

        n_valid = np.sum(np.isfinite(bare2veg.values) & (bare2veg.values != -9999))
        print(f"\nPixel con bare->veg: {n_valid}")
        if n_valid == 0:
            print(f"Nessun pixel valido, stop.")
            break


        b = bare2veg.values
        valid = np.isfinite(b)
        d = pd.DataFrame({
            't1':     b[valid].astype(int),
            'r1_nan': ~np.isfinite(roughness_map1.values[valid]),
            'r2_nan': ~np.isfinite(roughness_map2.values[valid]),
        })
        d['data'] = d['t1'].map(L_dates)
        print(d.groupby(['t1', 'data']).agg(n=('r1_nan', 'size'),
                                            r1_nan=('r1_nan', 'mean'),
                                            r2_nan=('r2_nan', 'mean')).round(2))

        print("\nNaN per frame (dopo smoothing/allineamento):")
        for t in range(len(stack_vv_curr.time)):
            vv = stack_vv_curr.isel(time=t).values
            a2 = stack_alpha2_curr.isel(time=t).values
            both = np.isfinite(vv) & np.isfinite(a2)
            r = calc_roughness_alpha2(vv[both], a2[both]) if both.any() else np.array([])
            print(f"{t:>2} {L_dates[t]}  VV NaN {np.isnan(vv).mean():5.0%}  "
                f"a2 NaN {np.isnan(a2).mean():5.0%}  "
                f"rough NaN (con input validi) {np.isnan(r).mean() if r.size else float('nan'):5.0%}")

        print("\nDate VV  :", sorted(pd.to_datetime(df_vv_curr['date']).dt.strftime('%Y-%m-%d').unique()))
        print("Date a2  :", sorted(pd.to_datetime(df_alpha2_curr['date']).dt.strftime('%Y-%m-%d').unique()))
        # =============================================================
        # STEP 3: TAGLIO STACK + SALVATAGGIO DATE
        # =============================================================
        bare2veg_vals = bare2veg.values
        valid_b2v     = bare2veg_vals[np.isfinite(bare2veg_vals) & (bare2veg_vals != -9999)]
        t_min_next    = int(valid_b2v.min())
        t_cut_date    = pd.Timestamp(stack_vv_curr.time.values[t_min_next])

        print(f"\nTaglio stack: t={t_min_next} ({t_cut_date.strftime('%Y-%m-%d')})")

        # Taglia dataframe
        df_vv_curr        = df_vv_curr[df_vv_curr['date']               >= t_cut_date].reset_index(drop=True)
        df_vh_curr        = df_vh_curr[df_vh_curr['date']               >= t_cut_date].reset_index(drop=True)
        df_SSM_curr       = df_SSM_curr[df_SSM_curr['date']             >= t_cut_date].reset_index(drop=True)
        df_alpha2_curr    = df_alpha2_curr[df_alpha2_curr['date']       >= t_cut_date].reset_index(drop=True)


        # Taglia stack
        stack_vv_curr        = stack_vv_curr.sel(        time=stack_vv_curr.time        >= t_cut_date)
        stack_vh_curr        = stack_vh_curr.sel(        time=stack_vh_curr.time        >= t_cut_date)
        stack_alpha2_curr    = stack_alpha2_curr.sel(    time=stack_alpha2_curr.time    >= t_cut_date)
        stack_ssm_curr       = stack_ssm_curr.sel(       time=stack_ssm_curr.time       >= t_cut_date)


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
            f_date.write(f"Date Sentinel - {SITO} {ANNO_INIZIO} {ORBITA}{TRACK} - {cycle_suffix}\n")
            f_date.write(f"Stack: {str(stack_vv_curr.time.values[0])[:10]} ? {str(stack_vv_curr.time.values[-1])[:10]}\n")
            f_date.write(f"{'='*40}\n")
            f_date.write(f"{'Indice':>8} {'Data':>12}\n")
            f_date.write(f"{'-'*22}\n")
            for idx, t in enumerate(stack_vv_curr.time.values):
                f_date.write(f"{idx:>8} {str(t)[:10]:>12}\n")
        print(f"Date salvate in: {date_run_path}")



        # =============================================================
        # STEP 4: VEG -> BARE (letta dalla banda C e rimappata sulle date L dello stack tagliato)
        # =============================================================
        # veg2bare = prima data di suolo nudo dopo la senescenza -> prima data L >= data S1
        lut_v2b = build_index_lut_S1_to_target(
            df_idx_dates_S1, stack_vv_curr.time.values, mode="after", max_gap_days=MAX_GAP_DAYS)
        veg2bare_S1 = load_transition_map_on_grid(
            os.path.join(dir_cycle_dates, f"mappa_veg2bare_{SITO}_{str(M_FINE_S1)}_{cycle_suffix}.tif"), path_ref_L)
        veg2bare = remap_transition_map(veg2bare_S1, lut_v2b, name="veg2bare")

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
        # STEP 5: VWC PER OGNI BPP
        # =============================================================
        for bpp in bpp_list:
            bpp_map = xr.full_like(mean_roughness_2d, bpp, dtype=float)


            # Modificato rispetto a V8 per leggere direttamente alpha 2
            vwc_stack_soil_att = run_dynamic_VWC_soil_att_alpha2(
                 stack_vv_curr, stack_alpha2_curr, df_inc,
                 bare2veg, mean_roughness_2d, bpp_map, SENS, POL)

            vwc_stack_joined_sen_mask = run_dynamic_masking_after_senescence(
                stack_vv_curr, vwc_stack_soil_att, veg2bare)

            vwc_stack_joined_sen_mask = vwc_stack_joined_sen_mask.fillna(0)

            save_stack_as_geotiffs(
                vwc_stack_joined_sen_mask,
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
