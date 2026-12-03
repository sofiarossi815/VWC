import os
import re
import sys
import time
import logging
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import rioxarray
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
from scripts_VWC_2D.Mironov import mv2alpha_Mir
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
import sqlite3
import geopandas as gpd
import statistics
from affine import Affine
from utils import *
from utils_SQLite_quaries import *
from utils_VWC_calc import *
from utils_postprocess import *

'''
Stati per i rilevatori di transizione (logica originale V10/V11):
NaN in VH/VV = vegetato (NaN < soglia è False), NaN nella maschera VH = non volume.
'''
def _bare_veg_states(stack_vhvv, soglia_bare):
    """Restituisce (is_bare, is_veg)."""
    is_bare = stack_vhvv < soglia_bare
    return is_bare, ~is_bare


def _vol_states(stack_vh_masked):
    """Restituisce (is_vol, not_vol)."""
    is_vol = stack_vh_masked == 2
    return is_vol, ~is_vol


def _window_ok(t, window):
    """AND degli stati richiesti: window = [(offset, stato_booleano), ...]."""
    cond = None
    for off, state in window:
        c = state.isel(time=t + off)
        cond = c if cond is None else (cond & c)
    return cond


'''
Funzione per individuare dinamicamente (a scala di pixel) il passaggio da suolo nudo a vegetato per:
- individuare la data precedente al cambiamento
- in corrispondenza della data precedente trovare il valore della roughness
'''

def run_dynamic_roughness(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, sens, pol, soglia_bare=0.5):
    # Caricamento delle mappe di texture e angolo di incidenza
    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)

    # Maschera binaria: True se Nudo, False se Vegetato
    # Usiamo il ratio VH/VV che è un ottimo proxy per la biomassa
    is_bare = stack_vhvv < soglia_bare

    # Mappa finale degli indici temporali
    calib_t_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t2_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t3_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')

    logging.info("Analisi a ritroso: individuazione emergenza vegetativa...")

    # Cicliamo dal secondo frame fino al penultimo
    for t in range(3, len(stack_vv.time) - 2):
        # CONDIZIONE DI EMERGENZA:
        # Ieri era nudo (t-1) E oggi è vegetato (t) E dopodomani è ancora vegetato (t+1)
        # Questo conferma che non è un errore ma una crescita reale
        yesterday_bare = is_bare.isel(time=t-1) == True
        today_veg = is_bare.isel(time=t) == False
        tomorrow_veg = is_bare.isel(time=t+1) == False
        tomorrow_veg_plus_1 = is_bare.isel(time=t+2) == False


        emergence = yesterday_bare & today_veg & tomorrow_veg & tomorrow_veg_plus_1
        # Applichiamo solo dove non abbiamo ancora trovato una data
        mask_today = emergence & (np.isnan(calib_t_map))
        if mask_today.any():
            # Salviamo l'indice t-1: l'ultimo momento di suolo nudo stabile
            calib_t_map = calib_t_map.where(~mask_today, t-1)
            calib_t2_map = calib_t2_map.where(~mask_today, t-2)
            calib_t3_map = calib_t3_map.where(~mask_today, t-3)

    # Creo le mappe di SSM e backscatter date dall'unioned dei pixel prelevati dalle mappe
    # corrispondenti a t-1 ovvero ottenute nel giorno precedente alla 'emergence' della
    # vegetazione

    vv_t1, ssm_t1 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t2, ssm_t2 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t3, ssm_t3 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)

    for t in range(len(stack_vv.time)):
        # Per ogni data t, controlliamo se qualche pixel l'ha segnata come t1, t2 o t3
        mask1 = (calib_t_map == t)
        mask2 = (calib_t2_map == t)
        mask3 = (calib_t3_map == t)

        if mask1.any():
            vv_t1 = vv_t1.where(~mask1, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t1 = ssm_t1.where(~mask1, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask2.any():
            vv_t2 = vv_t2.where(~mask2, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t2 = ssm_t2.where(~mask2, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask3.any():
            vv_t3 = vv_t3.where(~mask3, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t3 = ssm_t3.where(~mask3, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))

    # 3. Calcolo delle 3 roughness distinte
    roughness1 = calc_roughness(vv_t1, ssm_t1, map_clay, map_sand, map_inc, sens, pol)
    roughness2 = calc_roughness(vv_t2, ssm_t2, map_clay, map_sand, map_inc, sens, pol)
    roughness3 = calc_roughness(vv_t3, ssm_t3, map_clay, map_sand, map_inc, sens, pol)

    return calib_t_map.compute(), roughness1, roughness2, roughness3

def run_dynamic_roughness_second_crop(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, sens, pol, soglia_bare=0.5, calib_t_harvest = None):
    # Caricamento delle mappe di texture e angolo di incidenza
    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)


    # Maschera binaria: True se Nudo, False se Vegetato
    # Usiamo il ratio VH/VV che è un ottimo proxy per la biomassa
    is_bare = stack_vhvv < soglia_bare

    # Mappa finale degli indici temporali
    calib_t_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t2_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t3_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')

    logging.info("Analisi a ritroso: individuazione emergenza vegetativa...")

    # Cicliamo dal secondo frame fino al penultimo
    for t in range(3, len(stack_vv.time) - 2):
        # CONDIZIONE DI EMERGENZA:
        # Ieri era nudo (t-1) E oggi è vegetato (t) E dopodomani è ancora vegetato (t+1)
        # Questo conferma che non è un errore ma una crescita reale
        yesterday_bare = is_bare.isel(time=t-1) == True
        today_veg = is_bare.isel(time=t) == False
        tomorrow_veg = is_bare.isel(time=t+1) == False
        tomorrow_veg_plus_1 = is_bare.isel(time=t+2) == False
        emergence = yesterday_bare & today_veg & tomorrow_veg & tomorrow_veg_plus_1
        # Applichiamo solo dove non abbiamo ancora trovato una data
        mask_today = emergence & (np.isnan(calib_t_map))

        # Poichè per avere un nuovo passaggio da nudo a vegetato dobbiamo trovarci dopo la senescenza imponiamo la condizione
        if calib_t_harvest is not None:
            valid_timing = ((t > calib_t_harvest) &
                            np.isfinite(calib_t_harvest) &
                            (calib_t_harvest != -9999))
            mask_today = mask_today & valid_timing


        if mask_today.any():
            # Salviamo l'indice t-1: l'ultimo momento di suolo nudo stabile
            calib_t_map = calib_t_map.where(~mask_today, t-1)
            calib_t2_map = calib_t2_map.where(~mask_today, t-2)
            calib_t3_map = calib_t3_map.where(~mask_today, t-3)

    # Creo le mappe di SSM e backscatter date dall'unioned dei pixel prelevati dalle mappe
    # corrispondenti a t-1 ovvero ottenute nel giorno precedente alla 'emergence' della
    # vegetazione

    vv_t1, ssm_t1 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t2, ssm_t2 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t3, ssm_t3 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)

    for t in range(len(stack_vv.time)):
        # Per ogni data t, controlliamo se qualche pixel l'ha segnata come t1, t2 o t3
        mask1 = (calib_t_map == t)
        mask2 = (calib_t2_map == t)
        mask3 = (calib_t3_map == t)

        if mask1.any():
            vv_t1 = vv_t1.where(~mask1, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t1 = ssm_t1.where(~mask1, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask2.any():
            vv_t2 = vv_t2.where(~mask2, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t2 = ssm_t2.where(~mask2, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask3.any():
            vv_t3 = vv_t3.where(~mask3, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t3 = ssm_t3.where(~mask3, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))

    # 3. Calcolo delle 3 roughness distinte
    roughness1 = calc_roughness(vv_t1, ssm_t1, map_clay, map_sand, map_inc, sens, pol)
    roughness2 = calc_roughness(vv_t2, ssm_t2, map_clay, map_sand, map_inc, sens, pol)
    roughness3 = calc_roughness(vv_t3, ssm_t3, map_clay, map_sand, map_inc, sens, pol)

    return calib_t_map.compute(), roughness1, roughness2, roughness3

'''
Funzioni per il calcolo della roughness al primo e al secondo ciclo colturale a partire da alpha2 decorrelato
'''

def run_dynamic_roughness_alpha2(stack_vv, stack_vhvv, stack_alpha2, df_inc, sens, pol, soglia_bare=0.5):
    # Caricamento delle mappe di texture e angolo di incidenza
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)

    # Maschere: nudo / vegetato (NaN = vegetato)
    # Usiamo il ratio VH/VV che è un ottimo proxy per la biomassa
    is_bare, is_veg = _bare_veg_states(stack_vhvv, soglia_bare)

    # Mappa finale degli indici temporali
    calib_t_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t2_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t3_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')

    logging.info("Analisi a ritroso: individuazione emergenza vegetativa...")

    # Cicliamo dal secondo frame fino al penultimo
    for t in range(3, len(stack_vv.time) - 2):
        # CONDIZIONE DI EMERGENZA:
        # Ieri era nudo (t-1) E oggi è vegetato (t) E i due frame successivi sono ancora vegetati
        # Questo conferma che non è un errore ma una crescita reale
        window = [(-1, is_bare), (0, is_veg), (1, is_veg), (2, is_veg)]
        emergence = _window_ok(t, window)
        # Applichiamo solo dove non abbiamo ancora trovato una data
        mask_today = emergence & (np.isnan(calib_t_map))
        if mask_today.any():
            # Salviamo l'indice t-1: l'ultimo momento di suolo nudo stabile
            calib_t_map = calib_t_map.where(~mask_today, t-1)
            calib_t2_map = calib_t2_map.where(~mask_today, t-2)
            calib_t3_map = calib_t3_map.where(~mask_today, t-3)


    # Creo le mappe di SSM e backscatter date dall'unioned dei pixel prelevati dalle mappe
    # corrispondenti a t-1 ovvero ottenute nel giorno precedente alla 'emergence' della
    # vegetazione

    vv_t1, alpha2_t1 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t2, alpha2_t2 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t3, alpha2_t3 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)

    for t in range(len(stack_vv.time)):
        # Per ogni data t, controlliamo se qualche pixel l'ha segnata come t1, t2 o t3
        mask1 = (calib_t_map == t)
        mask2 = (calib_t2_map == t)
        mask3 = (calib_t3_map == t)

        if mask1.any():
            vv_t1 = vv_t1.where(~mask1, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            alpha2_t1 = alpha2_t1.where(~mask1, stack_alpha2.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask2.any():
            vv_t2 = vv_t2.where(~mask2, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            alpha2_t2 = alpha2_t2.where(~mask2, stack_alpha2.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask3.any():
            vv_t3 = vv_t3.where(~mask3, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            alpha2_t3 = alpha2_t3.where(~mask3, stack_alpha2.isel(time=t).reindex_like(calib_t_map, method="nearest"))

    # 3. Calcolo delle 3 roughness distinte
    roughness1 = calc_roughness_alpha2(vv_t1, alpha2_t1)
    roughness2 = calc_roughness_alpha2(vv_t2, alpha2_t2)
    roughness3 = calc_roughness_alpha2(vv_t3, alpha2_t3)

    return calib_t_map.compute(), roughness1, roughness2, roughness3

def run_dynamic_roughness_second_crop_alpha2(stack_vv, stack_vhvv, stack_alpha2, df_inc, sens, pol, soglia_bare=0.5, calib_t_harvest = None, calib_t_prev_start = None):
    # calib_t_prev_start: mappa bare2veg del ciclo precedente (indici sullo stesso stack).
    # Se fornita, la transizione e' ammessa anche nei pixel in cui il ciclo precedente
    # non e' stato rilevato (bare2veg precedente NaN/-9999). I pixel con un ciclo
    # precedente rilevato ma senza veg2bare restano esclusi (coltura ancora in campo).
    # Se None, il comportamento e' identico alla versione precedente.

    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)


    # Maschere: nudo / vegetato (NaN = vegetato)
    # Usiamo il ratio VH/VV che è un ottimo proxy per la biomassa
    is_bare, is_veg = _bare_veg_states(stack_vhvv, soglia_bare)

    # Mappa finale degli indici temporali
    calib_t_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t2_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t3_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')

    logging.info("Analisi a ritroso: individuazione emergenza vegetativa...")

    # Cicliamo dal secondo frame fino al penultimo
    for t in range(3, len(stack_vv.time) - 2):
        # CONDIZIONE DI EMERGENZA:
        # Ieri era nudo (t-1) E oggi è vegetato (t) E i due frame successivi sono ancora vegetati
        # Questo conferma che non è un errore ma una crescita reale
        window = [(-1, is_bare), (0, is_veg), (1, is_veg), (2, is_veg)]
        emergence = _window_ok(t, window)
        # Applichiamo solo dove non abbiamo ancora trovato una data
        mask_today = emergence & (np.isnan(calib_t_map))

        # Poichè per avere un nuovo passaggio da nudo a vegetato dobbiamo trovarci dopo la senescenza imponiamo la condizione
        valid_timing = None
        if calib_t_harvest is not None:
            valid_timing = ((t > calib_t_harvest) &
                            np.isfinite(calib_t_harvest) &
                            (calib_t_harvest != -9999))
            if calib_t_prev_start is not None:
                no_prev_cycle = ~(np.isfinite(calib_t_prev_start) & (calib_t_prev_start != -9999))
                valid_timing = valid_timing | no_prev_cycle
            mask_today = mask_today & valid_timing

        if mask_today.any():
            # Salviamo l'indice t-1: l'ultimo momento di suolo nudo stabile
            calib_t_map = calib_t_map.where(~mask_today, t-1)
            calib_t2_map = calib_t2_map.where(~mask_today, t-2)
            calib_t3_map = calib_t3_map.where(~mask_today, t-3)


    # Creo le mappe di SSM e backscatter date dall'unioned dei pixel prelevati dalle mappe
    # corrispondenti a t-1 ovvero ottenute nel giorno precedente alla 'emergence' della
    # vegetazione

    vv_t1, alpha2_t1 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t2, alpha2_t2 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t3, alpha2_t3 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)

    for t in range(len(stack_vv.time)):
        # Per ogni data t, controlliamo se qualche pixel l'ha segnata come t1, t2 o t3
        mask1 = (calib_t_map == t)
        mask2 = (calib_t2_map == t)
        mask3 = (calib_t3_map == t)

        if mask1.any():
            vv_t1 = vv_t1.where(~mask1, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            alpha2_t1 = alpha2_t1.where(~mask1, stack_alpha2.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask2.any():
            vv_t2 = vv_t2.where(~mask2, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            alpha2_t2 = alpha2_t2.where(~mask2, stack_alpha2.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask3.any():
            vv_t3 = vv_t3.where(~mask3, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            alpha2_t3 = alpha2_t3.where(~mask3, stack_alpha2.isel(time=t).reindex_like(calib_t_map, method="nearest"))

    # 3. Calcolo delle 3 roughness distinte
    roughness1 = calc_roughness_alpha2(vv_t1, alpha2_t1)
    roughness2 = calc_roughness_alpha2(vv_t2, alpha2_t2)
    roughness3 = calc_roughness_alpha2(vv_t3, alpha2_t3)

    return calib_t_map.compute(), roughness1, roughness2, roughness3



'''
Funzione per individuare le condizioni di suolo nudo dopo la fine della crescita della vegetazione versione con il check sulla data di inizio della crescita della coltura
'''

def run_dynamic_roughness_post_harvest_V2(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, sens, pol, calib_start_map = None, soglia_bare=0.5):

    # ---  Caricamento delle mappe e degli stack ---
    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)

    # Maschere: nudo / vegetato (NaN = vegetato)
    is_bare, is_veg = _bare_veg_states(stack_vhvv, soglia_bare)

    # Mappe finali per gli indici temporali dei 3 giorni di suolo nudo
    calib_t_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    logging.info("Analisi: individuazione del termine del ciclo vegetativo...")


    # Il ciclo parte dal terzo frame (t=2) e arriva al penultimo: la condizione usa solo
    # t-2, t-1, t, t+1 (prima si fermava a len-4 escludendo inutilmente gli ultimi frame)
    for t in range(2, len(stack_vv.time) - 1):
        # CONDIZIONE DI FINE CRESCITA:
        # 2 frame consecutivi vegetati PRIMA (t-2, t-1), 2 frame di suolo nudo DOPO (t, t+1)
        window = [(-2, is_veg), (-1, is_veg), (0, is_bare), (1, is_bare)]
        post_harvest = _window_ok(t, window)

        # Aggiornamento della mappa solo per i pixel non ancora assegnati
        mask_today = post_harvest & (np.isnan(calib_t_map))

        # VINCOLO: Il pixel non può iniziare la senescenza prima dell'inizio della fase vegetativa
        valid_timing = None
        if calib_start_map is not None:
            valid_timing = ((t > calib_start_map) & np.isfinite(calib_start_map) & (calib_start_map != -9999))
            mask_today = mask_today & valid_timing

        if mask_today.any():
            # Registriamo l'istante t (primo giorno di suolo nudo) e i due successivi
            calib_t_map = calib_t_map.where(~mask_today, t)

    return calib_t_map.compute()



'''
Funzione per effettuare il mascheramento dinamico dei pixel dopo il passaggio da suolo vegetato a nudo (ovvero do po la senescenza)
'''
def run_dynamic_masking_after_senescence(stack_vv, stack_vwc, calib_t_senesc_map):

    t_mask_ref = calib_t_senesc_map.reindex_like(stack_vv, method="nearest")

    # Inizializzazione dello stack VWC (stessa struttura di VV)
    stack_vwc = stack_vwc.reindex(time=stack_vv.time)

    time_indices = xr.DataArray(
        np.arange(len(stack_vv.time)),
        dims=["time"],
        coords={"time": stack_vv.time}
    )

    # Generazione della maschera dinamica 3D (time, y, x) tramite broadcasting automatico
    # veg2bare è il PRIMO frame di suolo nudo dopo la raccolta (run_dynamic_roughness_post_harvest_V2):
    # va mascherato anch'esso (>=), altrimenti riceve un VWC di suolo attenuato calcolato su suolo nudo
    dynamic_mask = (time_indices >= t_mask_ref) & (~np.isnan(t_mask_ref))

    # Applicazione della maschera: dove dynamic_mask è True applica il calcolo,
    # altrimenti conserva i valori originali di stack_vwc_allineato

    stack_vwc_final = stack_vwc.where(~dynamic_mask)
    return stack_vwc_final

'''
Funzione per la codifica finale dello stack VWC:
- 0   dove non c'e' vegetazione: t <= bare2veg (suolo nudo) e t >= veg2bare (dalla raccolta in poi)
- NaN dove il VWC non e' stato valutato: pixel senza bare2veg, dati mancanti, frame mascherati
- valore calcolato altrove
Sostituisce il fillna(0) finale, che rendeva indistinguibili "assenza di vegetazione" e "non valutato".
'''
def apply_vegetation_period_mask(stack_vwc, bare2veg, veg2bare):
    stack_vwc = stack_vwc.transpose("time", ...)
    vals = np.array(stack_vwc.values, dtype=np.float32, copy=True)
    n_time = vals.shape[0]

    b2v = np.asarray(bare2veg.values, dtype=np.float64)
    v2b = np.asarray(veg2bare.values, dtype=np.float64)
    if b2v.shape != vals.shape[1:] or v2b.shape != vals.shape[1:]:
        raise ValueError(f"apply_vegetation_period_mask: griglie diverse "
                         f"(VWC {vals.shape[1:]}, bare2veg {b2v.shape}, veg2bare {v2b.shape})")

    b2v_ok = np.isfinite(b2v) & (b2v != -9999)
    v2b_ok = np.isfinite(v2b) & (v2b != -9999)
    tt = np.arange(n_time)[:, None, None]

    before_veg = b2v_ok[None] & (tt <= b2v[None])
    # veg2bare = primo frame di suolo nudo -> 0 anche quel frame (>=), stessa convenzione del
    # mascheramento post-senescenza; simmetrico a bare2veg = ultimo frame nudo (t <= bare2veg -> 0)
    after_veg  = b2v_ok[None] & v2b_ok[None] & (tt >= v2b[None])

    vals[:, ~b2v_ok] = np.nan                 # pixel mai vegetati/rilevati -> non valutati
    vals[before_veg | after_veg] = 0.0        # assenza di vegetazione

    logging.info(f"Codifica VWC: {int(b2v_ok.sum())} pixel con bare2veg; "
                 f"frame a 0 (no veg): {int((before_veg | after_veg).sum())}; "
                 f"valori NaN (non valutati): {int(np.isnan(vals).sum())}")

    return xr.DataArray(vals, coords=stack_vwc.coords, dims=stack_vwc.dims, name="VWC")



def interpolate_vwc_gaps(stack_vwc, gap_mask):
    """
    Frame senza VV misurato (gap_mask True) e VWC NaN: il valore diventa la media dei VWC del frame
    precedente e del successivo (valori finali, dopo apply_vegetation_period_mask), solo se entrambi
    sono finiti. Si usano i vicini originali (nessuna catena di interpolazioni). Gli altri NaN non
    vengono toccati. Restituisce (stack, n_interpolati per pixel (2D int16), n per frame (1D)).
    """
    stack_vwc = stack_vwc.transpose("time", ...)
    vals = np.array(stack_vwc.values, dtype=np.float32, copy=True)
    orig = vals.copy()
    gap = np.asarray(gap_mask.reindex_like(stack_vwc, fill_value=False).transpose("time", ...).values, dtype=bool)
    n_pix = np.zeros(vals.shape[1:], dtype=np.int16)
    n_frame = np.zeros(vals.shape[0], dtype=np.int64)
    for t in range(1, vals.shape[0] - 1):
        m = gap[t] & np.isnan(orig[t]) & np.isfinite(orig[t-1]) & np.isfinite(orig[t+1])
        if m.any():
            vals[t][m] = (orig[t-1][m] + orig[t+1][m]) / 2
            n_pix[m] += 1
            n_frame[t] = int(m.sum())
    out = xr.DataArray(vals, coords=stack_vwc.coords, dims=stack_vwc.dims, name=stack_vwc.name)
    return out, n_pix, n_frame


def count_soil_att_gaps(stack_class, stack_alpha2, vv_nodata, in_volume_phase, bare2veg, veg2bare):
    """
    (V18, flag) Solo segnalazione: nessun valore viene modificato.
    Conta, per pixel, i frame del periodo vegetativo (bare2veg < t < veg2bare, stessa convenzione di
    apply_vegetation_period_mask) fuori dalla fase di volume e con VV misurato in cui il VWC di suolo
    attenuato resta NaN:
      - n_vol: classe VH = 2 (volume) -> frame mascherato da run_dynamic_masking. Nei pixel senza
               att2vol (es. frumento tra spigatura e maturazione, att2vol scartato dalla regola V18)
               il periodo resta senza VWC.
      - n_a2:  alpha2 (smoothato) NaN, cioè SSM nodata -> suolo attenuato non calcolabile.
    Le due condizioni sono contate in modo indipendente (un frame può contare in entrambe).
    Tutti gli stack devono avere lo stesso asse temporale (quello di stack_vv_curr).
    Restituisce (n_vol, n_a2) come array 2D int16 e i conteggi per frame (n_vol_frame, n_a2_frame).
    """
    cls = np.asarray(stack_class.transpose("time", ...).values)
    a2 = np.asarray(stack_alpha2.transpose("time", ...).values)
    vv_ok = ~np.asarray(vv_nodata.transpose("time", ...).values, dtype=bool)
    in_vol = np.asarray(in_volume_phase.transpose("time", ...).values, dtype=bool)
    b2v = np.asarray(bare2veg.values, dtype=np.float64)
    v2b = np.asarray(veg2bare.values, dtype=np.float64)
    b2v_ok = np.isfinite(b2v) & (b2v != -9999)
    v2b_ok = np.isfinite(v2b) & (v2b != -9999)
    tt = np.arange(cls.shape[0])[:, None, None]
    veg = b2v_ok[None] & (tt > b2v[None]) & ~(v2b_ok[None] & (tt >= v2b[None]))
    base = veg & ~in_vol & vv_ok
    vol = base & (cls == 2)
    a2_nan = base & ~np.isfinite(a2)
    return (vol.sum(axis=0).astype(np.int16), a2_nan.sum(axis=0).astype(np.int16),
            vol.sum(axis=(1, 2)), a2_nan.sum(axis=(1, 2)))

'''
Funzione per effettuare il mascheramento dinamico dei pixel prima di veg2bare e dopo  att
'''
def run_dynamic_masking_test_bpp(stack_vv, stack2mask, bare2veg_map, att2vol_map):
    if not isinstance(bare2veg_map, xr.DataArray):
        bare2veg_map = xr.DataArray(
            bare2veg_map,
            dims=["y", "x"],
            coords={"y": stack_vv.y, "x": stack_vv.x})
    if not isinstance(att2vol_map, xr.DataArray):
        att2vol_map = xr.DataArray(
            att2vol_map,
            dims=["y", "x"],
            coords={"y": stack_vv.y, "x": stack_vv.x})
    bare2veg_ref = bare2veg_map#.reindex_like(stack_vv, method="nearest")
    att2vol_ref = att2vol_map#.reindex_like(stack_vv, method="nearest")

    # Inizializzazione dello stack VWC (stessa struttura di VV)
    stack2mask = stack2mask.reindex(time=stack_vv.time)

    time_indices = xr.DataArray(
        np.arange(len(stack_vv.time)),
        dims=["time"],
        coords={"time": stack_vv.time}
    )

    # Generazione della maschera dinamica 3D (time, y, x) tramite broadcasting automatico
    dynamic_mask = ((time_indices > bare2veg_ref) & (~np.isnan(bare2veg_ref)) &
    (time_indices < att2vol_ref) & (~np.isnan(att2vol_ref)))

    # Applicazione della maschera: dove dynamic_mask è True applica il calcolo,
    # altrimenti conserva i valori originali di stack_vwc_allineato

    stack_final = stack2mask.where(dynamic_mask)
    return stack_final




'''
Funzione ottenuta spacchettando run_dynamic_atten_volume_V3() per ottenere solo la data del passaggio ATT -> VOL
imponendo anche un limite sulla fase di crescita iniziale
'''
def _vh_jump_ok(stack_vh, jump_max_db):
    """Generatore (V18): per t = 0..T-1 restituisce la maschera 2D True dove il salto
    VH(t) - ultimo VH valido prima di t <= jump_max_db (in dB). NaN (VH mancante a t o nessun VH
    precedente) -> True, cioè il frame non viene scartato. Memoria: un frame alla volta."""
    last = None
    for t in range(len(stack_vh.time)):
        v = stack_vh.isel(time=t).values.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            v_db = np.where(v > 0, 10 * np.log10(v), np.nan).astype(np.float32)
        if last is None:
            ok = np.ones(v_db.shape, dtype=bool)
            last = np.full(v_db.shape, np.nan, dtype=np.float32)
        else:
            ok = ~((v_db - last) > jump_max_db)
        yield ok
        last = np.where(np.isfinite(v_db), v_db, last)


def run_dynamic_att2vol_V2(stack_vh_masked, bare2veg=None, min_frames_before=3, min_frames_after=3,
                           fallback_min_nonvol=None, return_source=False,
                           stack_vh=None, jump_max_db=None, nodata_not_nonvol=False):
    """
    att->vol: min_frames_before frame NON volume seguiti da min_frames_after frame di volume, dopo bare2veg.
    fallback_min_nonvol (es. 2): seconda passata SOLO sui pixel rimasti senza att->vol, in cui basta che
        almeno fallback_min_nonvol dei min_frames_before frame precedenti siano non volume (tollera un
        frame isolato classificato come volume poco prima dell'inizio vero). Gli att->vol trovati dalla
        regola standard non vengono modificati. None = nessun ripiego (comportamento precedente).
    return_source=True: restituisce anche la mappa della regola usata (0 standard, 1 ripiego, -9999 nessuno).
    (V18) stack_vh + jump_max_db: la finestra con primo frame di volume t è scartata se
        VH(t) - ultimo VH valido prima di t > jump_max_db dB (VH lineare, non smoothato; NaN non scarta).
        La ricerca prosegue sulle date successive. Nel frumento l'ingresso in volume è un salto di
        +7/+10 dB in una data (spigatura e/o pioggia), nel pomodoro e nella barbabietola una salita graduale.
    (V18) nodata_not_nonvol=True: i frame con classe diversa da 1 (0 nodata o NaN) non contano come
        "non volume" nella finestra prima di t (prima contava tutto ciò che non era classe 2).
        Lo stato "volume" resta classe == 2.
    """

    is_vol, not_vol = _vol_states(stack_vh_masked)
    if nodata_not_nonvol:
        not_vol = stack_vh_masked == 1
    use_jump = stack_vh is not None and jump_max_db is not None
    if use_jump:
        if len(stack_vh.time) != len(stack_vh_masked.time) or \
                not np.array_equal(stack_vh.time.values, stack_vh_masked.time.values):
            stack_vh = stack_vh.reindex(time=stack_vh_masked.time)
        logging.info(f"att->vol: finestre scartate se il salto di VH supera {jump_max_db} dB")
    calib_t_map = xr.full_like(stack_vh_masked.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t2_map  = xr.full_like(stack_vh_masked.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t3_map  = xr.full_like(stack_vh_masked.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')

    # Prepara il vincolo bare2veg se fornito
    if bare2veg is not None:
        bare2veg_ref = bare2veg.reindex_like(stack_vh_masked.isel(time=0), method="nearest")
        # Sostituisce -9999 con NaN per il confronto
        bare2veg_vals = bare2veg_ref.values.copy().astype(np.float32)
        bare2veg_vals[bare2veg_vals == -9999] = np.nan
        bare2veg_da = xr.DataArray(
            bare2veg_vals,
            coords=calib_t_map.coords,
            dims=calib_t_map.dims
        )

    logging.info("Individuazione transizione att->vol...")

    def _jump_masks():
        """(V18) maschere del salto di VH allineate a t, a partire da t = min_frames_before."""
        gen = _vh_jump_ok(stack_vh, jump_max_db)
        for _ in range(min_frames_before):
            next(gen)
        return gen

    def _as_da(arr):
        return xr.DataArray(arr, coords=calib_t_map.coords, dims=calib_t_map.dims)

    n_jump_rejected = np.zeros(calib_t_map.shape, dtype=bool)
    jumps = _jump_masks() if use_jump else None
    for t in range(min_frames_before, len(stack_vh_masked.time) - min_frames_after + 1):

        # min_frames_before frame NON volume (t-min_frames_before ... t-1)
        # seguiti da min_frames_after frame di volume (t ... t+min_frames_after-1).
        # Con i valori di default (3, 3) la condizione e' identica alla versione precedente.
        window = ([(-k, not_vol) for k in range(1, min_frames_before + 1)] +
                  [(k, is_vol) for k in range(0, min_frames_after)])
        att2vol = _window_ok(t, window)

        mask_today = att2vol & calib_t_map.isnull()

        # Vincolo: la transizione att->vol deve avvenire DOPO bare->veg
        valid_timing = None
        if bare2veg is not None:
            valid_timing = (
                (t > bare2veg_da) &
                bare2veg_da.notnull()
            )
            mask_today = mask_today & valid_timing

        if use_jump:
            jump_ok = _as_da(next(jumps))
            n_jump_rejected |= (mask_today & ~jump_ok).values
            mask_today = mask_today & jump_ok

        if mask_today.any():
            calib_t_map = calib_t_map.where(~mask_today, t-1)
            calib_t2_map  = calib_t2_map.where(~mask_today, t-2)
            calib_t3_map  = calib_t3_map.where(~mask_today, t-3)


    n_standard = int(np.sum(np.isfinite(calib_t_map.values)))
    source = np.where(np.isfinite(calib_t_map.values), 0, -9999).astype(np.int16)

    # Ripiego: seconda passata solo sui pixel senza att->vol dalla regola standard
    if fallback_min_nonvol is not None:
        logging.info(f"Ripiego att->vol: almeno {fallback_min_nonvol} su {min_frames_before} frame non volume prima...")
        jumps = _jump_masks() if use_jump else None
        for t in range(min_frames_before, len(stack_vh_masked.time) - min_frames_after + 1):
            n_nonvol = sum(not_vol.isel(time=t - k).astype(np.int8) for k in range(1, min_frames_before + 1))
            after_ok = _window_ok(t, [(k, is_vol) for k in range(0, min_frames_after)])
            mask_today = (n_nonvol >= fallback_min_nonvol) & after_ok & calib_t_map.isnull()
            if bare2veg is not None:
                mask_today = mask_today & (t > bare2veg_da) & bare2veg_da.notnull()
            if use_jump:
                jump_ok = _as_da(next(jumps))
                n_jump_rejected |= (mask_today & ~jump_ok).values
                mask_today = mask_today & jump_ok
            if mask_today.any():
                calib_t_map = calib_t_map.where(~mask_today, t-1)
                calib_t2_map  = calib_t2_map.where(~mask_today, t-2)
                calib_t3_map  = calib_t3_map.where(~mask_today, t-3)
        source[np.isfinite(calib_t_map.values) & (source == -9999)] = 1
        logging.info(f"att->vol: {n_standard} pixel con la regola standard, "
                     f"{int((source == 1).sum())} aggiunti dal ripiego")

    # Diagnostica
    if use_jump:
        logging.info(f"att->vol: {int(n_jump_rejected.sum())} pixel con almeno una finestra scartata per salto "
                     f"di VH > {jump_max_db} dB, di cui {int((n_jump_rejected & np.isfinite(calib_t_map.values)).sum())} "
                     f"con att->vol trovato in una data successiva")
    n_detected = np.sum(np.isfinite(calib_t_map.values))
    logging.info(f"att->vol: {n_detected} pixel rilevati.")
    if n_detected > 0:
        vals = calib_t_map.values[np.isfinite(calib_t_map.values)]
        logging.info(f"  Frame  min:{vals.min():.0f}, median:{np.median(vals):.0f}, max:{vals.max():.0f}")


    nodata_val = -9999
    calib_t_map  = calib_t_map.fillna(nodata_val)
    calib_t2_map  = calib_t2_map.fillna(nodata_val)
    calib_t3_map  = calib_t3_map.fillna(nodata_val)

    if return_source:
        return calib_t_map.compute(), calib_t2_map.compute(), calib_t3_map.compute(), source
    return calib_t_map.compute(), calib_t2_map.compute(), calib_t3_map.compute()



'''
Funzione ottenuta spacchettando run_dynamic_atten_volume_V3() per il valore del VWC al passaggio ATT -> VOL
'''
def get_vwc_att2vol(stack_vh_masked, stack_vwc, calib_t_map, calib_t2_map, calib_t3_map):

    full_dates   = stack_vh_masked.time.to_index()
    common_dates = full_dates.intersection(stack_vwc.time.to_index())
    stack_vwc_common = stack_vwc.sel(time=common_dates)
    common_idx   = pd.DatetimeIndex(common_dates)

    # --- Mappatura indici common_dates -> indici stack_vh_masked_full ---
    # Per ogni data in common_dates, trova il suo indice nello stack completo
    common_to_full_idx = np.array([full_dates.get_loc(d) for d in common_dates])
    # Esempio: se common_dates[3] corrisponde a full_dates[5], allora
    # common_to_full_idx[3] = 5
    # Questo permette di tracciare l'origine del VWC nello stack completo

    # Tracciamento indici: ora gli indici fanno riferimento a stack_vh_masked
    idx_stack = xr.DataArray(
        common_to_full_idx,   # indici nello stack completo, non in common_dates
        dims=["time"],
        coords={"time": stack_vwc_common.time}
    ).broadcast_like(stack_vwc_common)

    # Pulizia VWC e forward fill
    valid_vwc_mask       = stack_vwc_common > 0
    stack_vwc_clean      = stack_vwc_common.where(valid_vwc_mask).ffill(dim="time", limit=2)
    vwc_source_idx_clean = idx_stack.where(valid_vwc_mask).ffill(dim="time")

    # Inizializzazione mappe output
    ref_map = calib_t_map.where(calib_t_map != -9999)

    vwc_t1        = xr.full_like(ref_map, np.nan, dtype=np.float32)
    vwc_t2        = xr.full_like(ref_map, np.nan, dtype=np.float32)
    vwc_t3        = xr.full_like(ref_map, np.nan, dtype=np.float32)
    vwc_t1_source = xr.full_like(ref_map, np.nan, dtype=np.float32)
    vwc_t2_source = xr.full_like(ref_map, np.nan, dtype=np.float32)
    vwc_t3_source = xr.full_like(ref_map, np.nan, dtype=np.float32)

    logging.info("Estrazione VWC alle date di calibrazione...")

    for t in range(len(stack_vh_masked.time)):
        mask1 = (calib_t_map  == t) & (calib_t_map  != -9999)
        mask2 = (calib_t2_map == t) & (calib_t2_map != -9999)
        mask3 = (calib_t3_map == t) & (calib_t3_map != -9999)

        if not (mask1.any() or mask2.any() or mask3.any()):
            continue

        target_date = full_dates[t]

        if target_date in common_idx:
            vwc_frame        = stack_vwc_clean.sel(time=target_date)
            source_idx_frame = vwc_source_idx_clean.sel(time=target_date)
        else:
            dates_before = common_idx[common_idx <= target_date]
            if len(dates_before) == 0:
                logging.warning(f"t={t} ({target_date}): nessun VWC disponibile, skip.")
                continue
            nearest_date     = dates_before[-1]
            vwc_frame        = stack_vwc_clean.sel(time=nearest_date)
            source_idx_frame = vwc_source_idx_clean.sel(time=nearest_date)

        vwc_frame        = vwc_frame.reindex_like(ref_map, method="nearest")
        source_idx_frame = source_idx_frame.reindex_like(ref_map, method="nearest")

        if mask1.any():
            vwc_t1        = vwc_t1.where(~mask1, vwc_frame)
            vwc_t1_source = vwc_t1_source.where(~mask1, source_idx_frame)
        if mask2.any():
            vwc_t2        = vwc_t2.where(~mask2, vwc_frame)
            vwc_t2_source = vwc_t2_source.where(~mask2, source_idx_frame)
        if mask3.any():
            vwc_t3        = vwc_t3.where(~mask3, vwc_frame)
            vwc_t3_source = vwc_t3_source.where(~mask3, source_idx_frame)

    vwc_t1_source = vwc_t1_source.fillna(-9999)
    vwc_t2_source = vwc_t2_source.fillna(-9999)
    vwc_t3_source = vwc_t3_source.fillna(-9999)

    return vwc_t1, vwc_t2, vwc_t3, vwc_t1_source, vwc_t2_source, vwc_t3_source
'''
Funzione per individuare il passaggio da backscatter di volume a suolo attenuato
'''

def run_dynamic_volume_atten(stack_vh_masked, calib_att2vol_map, min_frames_before=2, min_frames_after=2, min_volume_window=3):

    is_vol, not_vol = _vol_states(stack_vh_masked)

    vol2atten_map = xr.full_like(
        stack_vh_masked.isel(time=0), np.nan, dtype=np.float32
    ).drop_vars('time')

    calib_att2vol_ref = calib_att2vol_map.reindex_like(
        stack_vh_masked.isel(time=0), method="nearest"
    )

    logging.info("Individuazione transizione volume -> suolo attenuato...")

    # min_frames_before frame di VOLUME (t-min_frames_before ... t-1) seguiti da
    # min_frames_after frame NON volume (t ... t+min_frames_after-1), t = primo frame non volume.
    # Con i valori di default (2, 2) la condizione e' identica alla versione precedente;
    # ora min_frames_before e' rispettato e il ciclo arriva fino all'ultimo t ammissibile.
    for t in range(min_frames_before, len(stack_vh_masked.time) - min_frames_after + 1):

        window = ([(-k, is_vol) for k in range(1, min_frames_before + 1)] +
                  [(k, not_vol) for k in range(0, min_frames_after)])
        vol2atten = _window_ok(t, window)

        mask_today = vol2atten & vol2atten_map.isnull()

        # Vincolo temporale: vol2atten deve avvenire dopo att2vol
        valid_timing = (
            (t > calib_att2vol_ref) &
            np.isfinite(calib_att2vol_ref) &
            (calib_att2vol_ref != -9999)
        )

        # Modifica 1  Vincolo sulla durata minima della finestra di volume
        # La finestra è: t - calib_att2vol_ref
        # Se è troppo breve (< min_volume_window), il pixel viene scartato
        # Questo esclude i cereali che hanno una fase di volume breve o spuria
        window_duration = t - calib_att2vol_ref
        valid_window = window_duration >= min_volume_window

        mask_today = mask_today & valid_timing & valid_window

        if mask_today.any():
            vol2atten_map = vol2atten_map.where(~mask_today, t)

    return vol2atten_map.compute()



'''
Funzione per il masking dinamico dove si registra una risposta di backscatter di volume
'''
def run_dynamic_masking(stack_vwc, stack_vh_masked):

    # Inizializzazione dello stack VWC masked
    vwc_stack_masked = xr.full_like(stack_vwc, np.nan, dtype=np.float32)
    # Inizializzazione dell'array numpy in cui salvare i raster maskerati
    vwc_data_masked = np.full(stack_vwc.shape, np.nan, dtype=np.float32)
    for t in range(len(stack_vh_masked.time)):
        vh_t_np = stack_vh_masked.isel(time=t).values
        vwc_t_np = stack_vwc.isel(time=t).values
        # eliminiamo solo i pixel classificati come volume (= 2). Classe mancante (NaN: data senza
        # copertura o nodata della mappa) = non volume, come nei rilevatori: il valore resta (con VV e
        # alpha2 smoothati è interpolato dai frame vicini). Prima (vh < 2) NaN < 2 = False annullava
        # l'intero frame (es. A146 2022-04-12, campi SARAGRI: VWC 0 nel merged).
        mask_vh = ~(vh_t_np == 2)
        vwc_data_masked[t, :, :] = np.where(mask_vh, vwc_t_np, np.nan)

    vwc_stack_masked = xr.DataArray(vwc_data_masked, coords=stack_vwc.coords, dims=stack_vwc.dims, name="VWC")
    return vwc_stack_masked


'''
Funzione per l'estrazione delle mappe di roughness prima dell'inizio della crescita della vegetazione a partire da alpha2 decorrelato
'''
def run_pre_vegetation_roughness_alpha2(stack_vv, stack_alpha2, calib_t_map):

    logging.info("Inizio analisi periodo pre-vegetazione (Soil Roughness Monitoring)...")

    mask_np = calib_t_map.reindex_like(stack_vv, method="nearest").values
    roughness_dynamic_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)

    for t in range(len(stack_vv.time)):
        # MASCHERA INVERSA: il pixel è valido solo se siamo PRIMA o AL MOMENTO della calibrazione
        is_bare_soil_t = (t <= mask_np) & (~np.isnan(mask_np))

        num_pixels = np.sum(is_bare_soil_t)
        vv_t = stack_vv.isel(time=t).values
        alpha2_t = stack_alpha2.isel(time=t).values


        if num_pixels > 0:
            # In questo periodo, la roughness è quella statica calibrata
            # La assegnamo solo ai pixel che risultano ancora "nudi" al tempo t
            r_map_np = calc_roughness_alpha2(vv_t, alpha2_t)
            roughness_dynamic_data[t, :, :] = np.where(is_bare_soil_t, r_map_np, np.nan)

            logging.info(f"Frame {t}: {num_pixels} pixel ancora in fase di suolo nudo.")
        else:
            logging.info(f"Frame {t}: Tutta l'area è ora considerata vegetata.")

    # Ricostruzione dello stack Xarray
    roughness_stack = xr.DataArray(
        roughness_dynamic_data,
        coords=stack_vv.coords,
        dims=stack_vv.dims,
        name="roughness"
    )

    roughness_stack = roughness_stack.ffill(dim = 'time', limit = None)

    return roughness_stack

'''
Funzione per l'estrazione delle mappe di roughness prima dell'inizio della crescita della vegetazione e dopo la fine del primo ciclo colturale a partire da alpha2 decorrelato
'''
def run_pre_vegetation_roughness_second_crop_alpha2(stack_vv, stack_alpha2, calib_map_bare2veg, calib_map_prev_veg2bare, allow_no_prev=False):
    # allow_no_prev=True: per i pixel senza veg2bare precedente il periodo di suolo nudo
    # parte dall'inizio dello stack (coerente con run_dynamic_roughness_second_crop_alpha2
    # usata con calib_t_prev_start). Default False = comportamento precedente.
    logging.info("Inizio analisi periodo pre-vegetazione (Soil Roughness Monitoring)...")

    mask_bare2veg_np = calib_map_bare2veg.reindex_like(stack_vv, method="nearest").values
    mask_veg2bare_prev_np = calib_map_prev_veg2bare.reindex_like(stack_vv, method="nearest").values
    if allow_no_prev:
        prev_valid = np.isfinite(mask_veg2bare_prev_np) & (mask_veg2bare_prev_np != -9999)
        mask_veg2bare_prev_np = np.where(prev_valid, mask_veg2bare_prev_np, -1)
    roughness_dynamic_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)

    for t in range(len(stack_vv.time)):
        # MASCHERA INVERSA: il pixel è valido solo se siamo PRIMA o AL MOMENTO della calibrazione
        is_bare_soil_t = (mask_veg2bare_prev_np <= t) & (t <= mask_bare2veg_np) & (~np.isnan(mask_bare2veg_np)) & (~np.isnan(mask_veg2bare_prev_np))

        num_pixels = np.sum(is_bare_soil_t)
        vv_t = stack_vv.isel(time=t).values
        alpha2_t = stack_alpha2.isel(time=t).values


        if num_pixels > 0:
            r_map_np = calc_roughness_alpha2(vv_t, alpha2_t)
            # In questo periodo, la roughness è quella statica calibrata
            # La assegnamo solo ai pixel che risultano ancora "nudi" al tempo t
            roughness_dynamic_data[t, :, :] = np.where(is_bare_soil_t, r_map_np, np.nan)

            logging.info(f"Frame {t}: {num_pixels} pixel ancora in fase di suolo nudo.")
        else:
            logging.info(f"Frame {t}: Tutta l'area è ora considerata vegetata.")

    # Ricostruzione dello stack Xarray
    roughness_stack = xr.DataArray(
        roughness_dynamic_data,
        coords=stack_vv.coords,
        dims=stack_vv.dims,
        name="roughness"
    )

    roughness_stack = roughness_stack.ffill(dim = "time", limit = None)

    return roughness_stack





def run_pre_vegetation_roughness(stack_vv, stack_vh, stack_ssm, df_text, df_inc, sens, pol, calib_t_map):

    logging.info("Inizio analisi periodo pre-vegetazione (Soil Roughness Monitoring)...")

    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    sand_np = map_sand.values
    clay_np = map_clay.values
    inc_np = map_inc.values


    mask_np = calib_t_map.reindex_like(stack_vv, method="nearest").values
    roughness_dynamic_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)

    for t in range(len(stack_vv.time)):
        # MASCHERA INVERSA: il pixel è valido solo se siamo PRIMA o AL MOMENTO della calibrazione
        is_bare_soil_t = (t <= mask_np) & (~np.isnan(mask_np))

        num_pixels = np.sum(is_bare_soil_t)
        vv_t = stack_vv.isel(time=t).values
        ssm_t = stack_ssm.isel(time=t).values
        r_map_np = calc_roughness(vv_t, ssm_t, clay_np, sand_np, inc_np, sens, pol)

        if num_pixels > 0:
            # In questo periodo, la roughness è quella statica calibrata
            # La assegnamo solo ai pixel che risultano ancora "nudi" al tempo t
            roughness_dynamic_data[t, :, :] = np.where(is_bare_soil_t, r_map_np, np.nan)

            logging.info(f"Frame {t}: {num_pixels} pixel ancora in fase di suolo nudo.")
        else:
            logging.info(f"Frame {t}: Tutta l'area è ora considerata vegetata.")

    # Ricostruzione dello stack Xarray
    roughness_stack = xr.DataArray(
        roughness_dynamic_data,
        coords=stack_vv.coords,
        dims=stack_vv.dims,
        name="roughness"
    )

    return roughness_stack


'''
Funzione per il calcolo del change della roughness tra due date consecutive
'''
def run_roughness_change(rough_stack):
    logging.info("Inizio analisi change detection della roughness...")

    change_rough_stack = np.full(rough_stack.shape, np.nan, dtype=np.float32)

    for t in range(0,len(rough_stack.time)-1):
        rough_i_1 = rough_stack.isel(time=t+1).values # t = i+1
        rough_i = rough_stack.isel(time=t).values # t = i
        change_rough_stack[t+1, :, :] = rough_i_1/rough_i
    return change_rough_stack
