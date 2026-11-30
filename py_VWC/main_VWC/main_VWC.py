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
ANNI = [2022]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
#ORBITA = 'D'    # 'A' per Ascending, 'D' per Descending
#TRACK = 124     # Il numero della track
RONs = ['A146', 'D124']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.08, 0.1]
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

            # Individuo la data di passaggio da nudo a vegetato per i crop invernali/primaverili
            result_back, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, soglia_bare=10**(-8/10))
            mean_roughness_2d = (roughness_map1 + roughness_map2) / 2
            mean_roughness_3d = (roughness_map1 + roughness_map2 + roughness_map3) / 3

            # Individuo data di passaggio a suolo nudo dopo la fine della fase di vegetazione
            bare_map_after_senescence = run_dynamic_roughness_post_harvest_V2(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, calib_start_map = result_back, soglia_bare=10**(-8/10))

            # Individuo la data di passaggio da nudo a vegetato per i crop autunnali (dopo la prima fase di senescenza)
            result_back_second_crop, roughness_map1_second_crop, roughness_map2_second_crop, roughness_map3_second_crop = run_dynamic_roughness_second_crop(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, soglia_bare=0.5, calib_t_harvest = bare_map_after_senescence)
            mean_roughness_2d_second_crop = (roughness_map1_second_crop + roughness_map2_second_crop) / 2
            mean_roughness_3d_second_crop = (roughness_map1_second_crop + roughness_map2_second_crop + roughness_map3_second_crop) / 3

            # Individuo data di passaggio a suolo nudo dopo la fine della seconda fase di vegetazione
            bare_map_after_senescence_second_crop = run_dynamic_roughness_post_harvest_V2(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, calib_start_map = result_back_second_crop, soglia_bare=10**(-8/10))

            # Salva mappe di output
            path_riferimento = df_vv.iloc[0]['filepath']
            # Mappe per il calcolo di VWC nel primo passaggio da nudo a vegetato
            save_raster(result_dataarray = result_back, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map1, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t1_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map2, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t2_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map3, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t3_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_2d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_2d_back_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_3d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_3d_back_{SITO}_{str(M_FINE)}.tif"))

            # Mappa delle date del primo passaggio da vegetato a nudo
            save_raster(result_dataarray = bare_map_after_senescence, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_after_senescence_{SITO}_{str(M_FINE)}.tif"))

            # Mappe per il calcolo di VWC nel secondo passaggio da nudo a vegetato
            save_raster(result_dataarray = result_back_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_back_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map1_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t1_back_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map2_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t2_back_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = roughness_map3_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_roughness_t3_back_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_2d_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_2d_back_second_crop_{SITO}_{str(M_FINE)}.tif"))
            save_raster(result_dataarray = mean_roughness_3d_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_roughness_3d_back_second_crop_{SITO}_{str(M_FINE)}.tif"))

            # Mappa delle date del secondo passaggio da vegetato a nudo
            save_raster(result_dataarray = bare_map_after_senescence_second_crop, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_after_senescence_second_crop_{SITO}_{str(M_FINE)}.tif"))

            # Salva lo stack delle mappe di roughness prima della fase vegetata
            #rough_stack = run_pre_vegetation_roughness(df_vv, df_vh, df_SSM, df_text, df_inc, SENS, POL, result_back)
            #save_stack_as_geotiffs(rough_stack, output_folder=dir_rough_time, param = "rough")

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

            # Individuo dinamicamente la data di passaggio da suolo attenuato a volume e individuare l'ultimo valore di VWC disponibile calcolato dallo stack e poi allo stesso modo il passaggio indietro da volume a soil att

            calib_att2vol_map, vwc_start_t1, vwc_start_t2, vwc_start_t3, vwc_t1_source, vwc_t2_source, vwc_t3_source = run_dynamic_atten_volume_V4(df_vh_masked, vwc_stack_soil_att)
            vol2atten_map = run_dynamic_volume_atten(df_vh_masked, calib_att2vol_map=calib_att2vol_map,min_frames_before=3,min_frames_after=3)

            calib_vals = calib_att2vol_map.values.ravel()
            calib_vals = calib_vals[np.isfinite(calib_vals) & (calib_vals != -9999)]

            # --- DIAGNOSTICA TRANSIZIONI CON CHECK TEMPORALE ---
            has_bare2veg = np.isfinite(result_back.values) & (result_back.values != -9999)
            has_att2vol  = np.isfinite(calib_att2vol_map.values) & (calib_att2vol_map.values != -9999)

            # Pixel con entrambe le transizioni
            both_transitions = has_bare2veg & has_att2vol

            # Check temporale: att->vol deve avvenire DOPO bare->veg
            t_bare2veg = result_back.values          # frame del passaggio bare->veg
            t_att2vol  = calib_att2vol_map.values    # frame del passaggio att->vol

            # Coerente temporalmente: att->vol > bare->veg
            temporally_coherent = both_transitions & (t_att2vol > t_bare2veg)

            # Incoerente: att->vol <= bare->veg (impossibile fisicamente)
            temporally_incoherent = both_transitions & (t_att2vol <= t_bare2veg)

            # Orfani: hanno att->vol ma non bare->veg
            only_att2vol = has_att2vol & ~has_bare2veg

            n_total      = has_att2vol.size
            n_coherent   = np.sum(temporally_coherent)
            n_incoherent = np.sum(temporally_incoherent)
            n_orphan     = np.sum(only_att2vol)
            n_att2vol    = np.sum(has_att2vol)

            print(f"\n--- DIAGNOSTICA TRANSIZIONI CON CHECK TEMPORALE ---")
            print(f"Pixel con transizione att->vol:         {n_att2vol}")
            print(f"  -> coerenti (bare->veg prima):        {n_coherent}  ({100*n_coherent/n_att2vol:.1f}%)")
            print(f"  -> incoerenti (att->vol prima):       {n_incoherent}  ({100*n_incoherent/n_att2vol:.1f}%)")
            print(f"  -> orfani (no bare->veg):             {n_orphan}  ({100*n_orphan/n_att2vol:.1f}%)")

            # Delta temporale per i coerenti
            delta_t = t_att2vol[temporally_coherent] - t_bare2veg[temporally_coherent]
            print(f"\nDelta t (att->vol - bare->veg) per pixel coerenti:")
            print(f"  min:    {delta_t.min():.0f} frame")
            print(f"  median: {np.median(delta_t):.0f} frame")
            print(f"  max:    {delta_t.max():.0f} frame")
            print(f"  p5:     {np.percentile(delta_t, 5):.0f} frame")
            print(f"  p95:    {np.percentile(delta_t, 95):.0f} frame")

            # --- MAPPA DEL DELTA T (coerenti + incoerenti) ---
            delta_t_map = np.full_like(t_att2vol, np.nan, dtype=np.float32)

            # Pixel coerenti: delta t positivo (att->vol avviene dopo bare->veg)
            delta_t_map[temporally_coherent] = (
                t_att2vol[temporally_coherent] - t_bare2veg[temporally_coherent]
            )

            # Pixel incoerenti: delta t negativo (att->vol avviene PRIMA di bare->veg)
            delta_t_map[temporally_incoherent] = (
                t_att2vol[temporally_incoherent] - t_bare2veg[temporally_incoherent]
            )

            # Statistiche separate per le due categorie
            delta_pos = delta_t_map[temporally_coherent]
            delta_neg = delta_t_map[temporally_incoherent]

            print(f"\nDelta t pixel COERENTI (positivo):")
            print(f"  min: {delta_pos.min():.0f}, median: {np.median(delta_pos):.0f}, max: {delta_pos.max():.0f}")

            print(f"\nDelta t pixel INCOERENTI (negativo):")
            print(f"  min: {delta_neg.min():.0f}, median: {np.median(delta_neg):.0f}, max: {delta_neg.max():.0f}")

            delta_t_da = xr.DataArray(
                delta_t_map,
                coords=calib_att2vol_map.coords,
                dims=calib_att2vol_map.dims,
                name="delta_t_transizioni")

            save_raster(
                result_dataarray=delta_t_da,
                reference_path=path_riferimento,
                output_filename=os.path.join(dir_rough, f"mappa_delta_t_transizioni_{SITO}_{str(M_FINE)}.tif"))
            print(f"\nMappa delta t salvata:")
            print(f"  valori positivi = pixel coerenti (bare->veg prima di att->vol)")
            print(f"  valori negativi = pixel incoerenti (att->vol prima di bare->veg)")
            print(f"  NaN = pixel orfani o senza transizioni")

            # Mappa di classificazione a 4 classi
            classification = np.zeros_like(t_att2vol, dtype=np.int16)
            classification[temporally_coherent]   = 1  # COERENTI
            classification[temporally_incoherent] = 2  # ERRORE TEMPORALE
            classification[only_att2vol]          = 3  # SOLO PASSAGGIO A VOLUME

            classification_da = xr.DataArray(
                classification,
                coords=calib_att2vol_map.coords,
                dims=calib_att2vol_map.dims,
                name="transition_class")
            save_raster(
                result_dataarray=classification_da,
                reference_path=path_riferimento,
                output_filename=os.path.join(dir_rough, f"mappa_classificazione_transizioni_{SITO}_{str(M_FINE)}.tif"))
            print(f"\nMappa salvata: 1=coerente, 2=incoerente, 3=orfano, 0=nessuna transizione")

            mean_VWC_2d = (vwc_start_t1 + vwc_start_t2) / 2
            mean_VWC_3d = (vwc_start_t1 + vwc_start_t2 + vwc_start_t3) / 3

            # --- COSTRUZIONE VWC INIZIALE CON MEDIANA COME FALLBACK ---
            VWC_MIN_PLAUSIBILE = 0.9
            vals_2d    = vwc_start_t1.values
            mask_valid = np.isfinite(vals_2d) & (vals_2d >= VWC_MIN_PLAUSIBILE)
            mask_calib = np.isfinite(calib_att2vol_map.values) & (calib_att2vol_map.values != -9999)

            # Mediana calcolata solo sui pixel validi
            if np.sum(mask_valid) > 0:
                fallback_value = float(np.median(vals_2d[mask_valid]))
            else:
                fallback_value = 1.0
                print("ATTENZIONE: nessun VWC iniziale valido, uso fallback fisso 1.0")

            print(f"\n--- COSTRUZIONE VWC INIZIALE ---")
            print(f"Pixel con calib_att2vol valido: {np.sum(mask_calib)}")
            print(f"Fallback (mediana dei validi):  {fallback_value:.3f}")

            vwc_init = np.full_like(vals_2d, np.nan, dtype=np.float32)
            vwc_init[mask_valid]               = vals_2d[mask_valid]
            vwc_init[mask_calib & ~mask_valid] = fallback_value

            print(f"  -> dal modello:  {np.sum(mask_valid & mask_calib)} px ({100*np.sum(mask_valid & mask_calib)/np.sum(mask_calib):.1f}%)")
            print(f"  -> da mediana:   {np.sum(mask_calib & ~mask_valid)} px ({100*np.sum(mask_calib & ~mask_valid)/np.sum(mask_calib):.1f}%)")

            vwc_start_combined = xr.DataArray(
                vwc_init, coords=mean_VWC_2d.coords, dims=mean_VWC_2d.dims, name="VWC_start"
            )
            save_raster(
                result_dataarray=vwc_start_combined,
                reference_path=path_riferimento,
                output_filename=os.path.join(dir_rough, f"mappa_VWC_start_combined_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))

            # Applicare la formula di change detection a VH usando il nuovo VWC iniziale
            vwc_stack_volume = run_dynamic_VWC_volume(df_vv, df_vh, calib_att2vol_map, vwc_start_combined, 'VH')
            #vwc_stack_volume = run_dynamic_VWC_volume_smoothing(df_vv, df_vh, calib_att2vol_map, vwc_start_combined, 'VH',    smooth_window=3)
            # Salva mappe di output
            path_riferimento = df_vv.iloc[0]['filepath']
            save_raster(result_dataarray = calib_att2vol_map, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_att2volume_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_t1_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_source_1_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_t2_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_source_2_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_t3_source, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_indici_calibrazione_t_source_3_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_start_t1, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t1_back_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_start_t2, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t2_back_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = vwc_start_t3, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_VWC_t3_back_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = mean_VWC_2d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_VWC_2d_back_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray = mean_VWC_3d, reference_path = path_riferimento, output_filename = os.path.join(dir_rough, f"mappa_mean_VWC_3d_back_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))
            save_raster(result_dataarray=vol2atten_map,reference_path=path_riferimento,   output_filename=os.path.join(dir_rough, f"mappa_vol2atten_{SITO}_{str(M_FINE)}_bpp_{bpp}.tif"))



            # Mascheramento delle aree caatterizzate da backscatter di suolo attenuato
            vwc_stack_volume_masked = run_dynamic_masking_atten(vwc_stack_volume, df_vh_masked)
            #save_stack_as_geotiffs(vwc_stack_volume, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_vol")
            # Unione delle mappe ottenute con i due metodi
            # complete maps of VWC

            # Diagnostica
            '''vol2atten_vals = vol2atten_map.values
            valid_v2a = np.isfinite(vol2atten_vals)
            print(f"\n--- TRANSIZIONE VOL->ATTEN ---")
            print(f"Pixel con transizione vol->atten rilevata: {np.sum(valid_v2a)}")
            print(f"Frame mediano: {np.nanmedian(vol2atten_vals):.0f}")

            # --- UNIONE CON SEPARATORE TEMPORALE ESPLICITO ---
            time_idx = xr.DataArray(
                np.arange(len(vwc_stack_soil_att_masked.time)),
                dims=["time"],
                coords={"time": vwc_stack_soil_att_masked.time}
            ).broadcast_like(vwc_stack_soil_att_masked)

            calib_start = calib_att2vol_map.reindex_like(
                vwc_stack_soil_att_masked, method="nearest")
            calib_end = vol2atten_map.reindex_like(
                vwc_stack_soil_att_masked, method="nearest")

            # Tre zone temporali per ogni pixel:
            # 1. Prima di calib_att2vol  -> soil att
            # 2. Tra calib_att2vol e vol2atten -> volume
            # 3. Dopo vol2atten -> soil att (post-harvest)
            in_volume_phase = (
                (time_idx > calib_start) &
                (calib_start.notnull()) &
                ((time_idx < calib_end) | calib_end.isnull()))

            vwc_stack_joined = xr.where(
                in_volume_phase,
                vwc_stack_volume,          # fase volume: usa change detection non mascherata
                vwc_stack_soil_att_masked  # fuori fase volume: usa soil att
            ).assign_coords(vwc_stack_soil_att_masked.coords).rename("VWC")'''

            vwc_stack_joined = vwc_stack_soil_att_masked.combine_first(vwc_stack_volume_masked)





            save_stack_as_geotiffs(vwc_stack_joined, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_joined")
            vwc_stack_joined_sen_mask = run_dynamic_masking_after_senescence(df_vv, vwc_stack_joined, bare_map_after_senescence)
            save_stack_as_geotiffs(vwc_stack_joined_sen_mask, output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}", param = "VWC_joinsen")


            # Estrae i valori a scala di campo delle mappe di VWC
            '''if df_shape.shape[0] > 0:
                get_field_scale_info_fast(df_vh, df_shape, df_raster, vwc_stack_soil_att_masked, dir_vwc_fieldscale, 'VWC', ANNO, ORBITA, TRACK)'''






