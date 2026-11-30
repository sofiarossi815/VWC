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
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
from scripts_VWC_2D.Mironov import mv2alpha_Mir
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
import statistics

############################################
# -------------- FUNCTIONS -----------------
############################################


'''
Funzione per l'apertura di un raster a partire dal suo path assoluto
'''
def open_raster(raster_path):
    with rasterio.open(raster_path) as src:
        raster = src.read(1).astype('float32')
    return raster

'''
Funzione per eseguire una quari sul database conteneti i dati ordinati nelle seguenti tabelle
- S1_clipped
- S1_inc_clipped
- SSM_clipped
- raster_crop
'''

def get_filtered_data(DB_NAME, site, year, month_start, month_end, orbit, track, masked_flag, sens):
    conn = sqlite3.connect(DB_NAME)

    # Parametri comuni per le query S1
    # Ordine: site, pol, orbit, track, year, month_start, month_end, masked_flag
    s1_params = [site, orbit, track, year, month_start, month_end, masked_flag, sens]

    # --- 1. DATAFRAME SENTINEL-1 VV ---
    query_vv = '''
        SELECT date, track, orbit, filepath, pol, year, month, masked, sens
        FROM S1_clipped
        WHERE site = ?
          AND pol = 'vv'
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND masked = ?
          AND sens = ?
        ORDER BY date ASC
    '''
    df_vv = pd.read_sql_query(query_vv, conn, params=s1_params)

    # --- 2. DATAFRAME SENTINEL-1 VH ---
    query_vh = '''
        SELECT date, track, orbit, filepath, pol, year, month, masked, sens
        FROM S1_clipped
        WHERE site = ?
          AND pol = 'vh'
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND masked = ?
          AND sens = ?
        ORDER BY date ASC
    '''
    df_vh = pd.read_sql_query(query_vh, conn, params=s1_params)


    # --- 3. DATAFRAME SHAPEFILE CROP (Filtro su Sito e Anno) ---
    query_shape = '''
        SELECT year, filepath, site
        FROM shape_crop
        WHERE site = ? AND year = ?
    '''
    df_shape = pd.read_sql_query(query_shape, conn, params=[site, year])

    # --- 4. DATAFRAME RASTER CROP (Filtro su Sito e Anno) ---
    query_raster = '''
        SELECT year, filepath, site
        FROM raster_crop
        WHERE site = ? AND year = ?
    '''

    df_raster = pd.read_sql_query(query_raster, conn, params=[site, year])

    # --- 5. DATAFRAME SSM ---
    query_ssm = '''
        SELECT date, track, orbit, filepath, year, month
        FROM SSM_clipped
        WHERE site = ?
        AND orbit = ?
        AND track = ?
        AND year = ?
        AND month BETWEEN ? AND ?
        AND sens = ?
        ORDER BY date ASC
    '''

    df_SSM = pd.read_sql_query(query_ssm, conn, params=[site,orbit,track,year, month_start, month_end, sens])

    # --- 6. DATAFRAME incidence angle ---
    query_inc = '''
        SELECT orbit, track, filepath
        FROM S1_inc_clipped
        WHERE site = ?
        AND orbit = ?
        AND track = ?

    '''

    df_inc = pd.read_sql_query(query_inc, conn, params=[site,orbit,track])

    # --- 7. DATAFRAME texture ---
    query_text = '''
        SELECT orbit, track, filepath, texture_class
        FROM texture_clipped
        WHERE site = ?
        AND orbit = ?
        AND track = ?
    '''

    df_text = pd.read_sql_query(query_text, conn, params=[site,orbit,track])

    conn.close()

    # Formattazione date
    for df in [df_vv, df_vh, df_SSM]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text

'''
Funzione per fare una quary dei dati per il masking soil attenuated/volume
'''

def get_masking_data(DB_NAME, site, year, month_start, month_end, orbit, track, masked_flag, sens):
    conn = sqlite3.connect(DB_NAME)

    # Parametri comuni per le query S1
    # Ordine: site, pol, orbit, track, year, month_start, month_end, masked_flag
    s1_params = [site, orbit, track, year, month_start, month_end, masked_flag, sens]

    # --- 1. DATAFRAME SENTINEL-1 VH masked ---
    query_vh = '''
        SELECT date, track, orbit, filepath, pol, year, month, masked, sens
        FROM S1_clipped
        WHERE site = ?
          AND pol = 'vh'
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND masked = ?
          AND sens = ?
        ORDER BY date ASC
    '''
    df_vh = pd.read_sql_query(query_vh, conn, params=s1_params)
    for df in [df_vh]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_vh

'''
Funzione per fare una quary delle mappe di VWC calcolate
'''
def get_VWC_data(DB_NAME, site, year, month_start, month_end, orbit, track, bpp, sens):
    conn = sqlite3.connect(DB_NAME)

    vwc_params = [site, orbit, track, year, month_start, month_end, bpp, sens]

    # --- 1. DATAFRAME SENTINEL-1 VH masked ---
    query_vwc = '''
        SELECT date, track, orbit, filepath, year, month, sens, bpp
        FROM VWC_clipped
        WHERE site = ?
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND bpp = ?
          AND sens = ?
        ORDER BY date ASC
    '''
    df_vwc = pd.read_sql_query(query_vwc, conn, params=vwc_params)
    for df in [df_vwc]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_vwc

'''
Funzione per la creazione di uno stack temporale della stessa dimensione del datafreme ottenuto con la quary du DB
'''

def load_stack_from_df(df, name="Stack", chunks={'x': 500, 'y': 500}):
    """Carica i GeoTIFF dal DataFrame e valida i metadati."""
    if df.empty:
        logging.warning(f"{name} è vuoto! Controlla la query SQL.")
        return None

    paths = df['filepath'].tolist()
    dates = df['date'].tolist()

    # DEBUG: Controllo duplicati temporali
    if len(dates) != len(set(dates)):
        logging.error(f"ATTENZIONE: Trovate date duplicate in {name}. Il rolling darà errore.")
        # Rimuovi i duplicati se necessario: df = df.drop_duplicates('date')

    logging.info(f"Caricamento {name}: {len(paths)} file individuati.")

    stack = xr.concat(
        [xr.open_dataset(p, engine="rasterio", chunks='auto').band_data.isel(band=0) for p in paths],
        dim=pd.Index(dates, name='time')
    )
    return stack

'''
Funzione per il calcolo di alpha2 a partire da:
- ssm
- sand
- clay
- pol
- sensore
- incidence angle
'''
def ssm2alpha2(ssm_map, sens, pol, sand_map, clay_map, theta_map):
    # Converts SSM to alpha^2
    # Depending on the band selects a model
    # - C -> Hallikainen
    # - L -> Dobson
    if sens == 'S1':
        freq = 5.3e9
        if pol == 'VV':
            alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[3]
        elif pol == 'HH':
            alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[2]
    elif band == 'SAO':
        freq = 1.3e9
        if pol == 'VV':
            alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[3]
        elif pol == 'HH':
            alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map


'''
Funzione per calcolare alpha2 usando Mironov
'''
def ssm2alpha2_MIR(ssm_map, sens, pol, clay_map, theta_map):
    if sens == 'S1':
        freq = 5.3e9
        if pol == 'VV':
            alpha = mv2alpha_Mir(ssm_map, freq, clay_map, theta_map)[1]
        if pol == 'HH':
            alpha = mv2alpha_Mir(ssm_map, freq, clay_map, theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

'''
Funzione per il calcolo della roughness
'''
def calc_roughness(vv, ssm, clay, sand, inc, sens, pol):
    ssm_norm = ssm/10000
    sand_norm = sand/100
    clay_norm = clay/100
    #alpha2 = ssm2alpha2(ssm_norm, sens, pol, sand_norm, clay_norm, inc)
    alpha2 = ssm2alpha2_MIR(ssm_norm, sens, pol, clay_norm, inc)
    roughness = vv/alpha2
    return roughness


'''
Funzione per implementare il calcolo del VWC a partire dalla stima di SSM
'''
def compute_VWC(vv, ssm, clay, sand, inc, roughness, bpp, sens, pol):
    ssm_norm = ssm/10000
    sand_norm = sand/100
    clay_norm = clay/100
    #alpha2 = ssm2alpha2(ssm_norm, sens, pol, sand_norm, clay_norm, inc)
    alpha2 = ssm2alpha2_MIR(ssm_norm, sens, pol, clay_norm, inc)
    tau = np.sqrt(vv/(alpha2*roughness))
    vwc = np.log(1/tau)/(bpp * 1/np.cos(inc))

    return vwc

'''
Funzione per individuare dinamicamente (a scala di pixel) il passaggio da suolo nudo a vegetato per:
- individuare la data precedente al cambiamento
- in corrispondenza della data precedente trovare il valore della roughness
'''
def run_dynamic_roughness(df_vv, df_vh, df_ssm, df_text, df_inc, sens, pol, soglia_bare=0.5):
    # Caricamento delle mappe di texture e angolo di incidenza
    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)

    # Caricamento stack
    stack_vv = load_stack_from_df(df_vv, "VV")
    stack_vh = load_stack_from_df(df_vh, "VH")
    stack_ssm = load_stack_from_df(df_ssm, "SSM")
    stack_ssm = stack_ssm.reindex_like(stack_vv, method="nearest")

    # Maschera binaria: True se Nudo, False se Vegetato
    # Usiamo il ratio VH/VV che è un ottimo proxy per la biomassa
    is_bare = (stack_vh / stack_vv) < soglia_bare

    # Mappa finale degli indici temporali
    calib_t_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t2_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')
    calib_t3_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')

    logging.info("Analisi a ritroso: individuazione emergenza vegetativa...")

    # Cicliamo dal secondo frame fino al penultimo
    for t in range(1, len(stack_vv.time) - 1):
        # CONDIZIONE DI EMERGENZA:
        # Ieri era nudo (t-1) E oggi è vegetato (t) E dopodomani è ancora vegetato (t+1)
        # Questo conferma che non è un errore ma una crescita reale
        yesterday_bare = is_bare.isel(time=t-1) == True
        today_veg = is_bare.isel(time=t) == False
        tomorrow_veg = is_bare.isel(time=t+1) == False
        emergence = yesterday_bare & today_veg & tomorrow_veg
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

'''
Funzione per individuare le condizioni di suolo nudo dopo la fine della crescita della vegetazione
'''

def run_dynamic_roughness_post_harvest(df_vv, df_vh, df_ssm, df_text, df_inc, sens, pol, soglia_bare=0.5):


    # ---  Caricamento delle mappe e degli stack ---
    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)

    stack_vv = load_stack_from_df(df_vv, "VV")
    stack_vh = load_stack_from_df(df_vh, "VH")
    stack_ssm = load_stack_from_df(df_ssm, "SSM")
    stack_ssm = stack_ssm.reindex_like(stack_vv, method="nearest")

    # Maschera binaria: True se Nudo, False se Vegetato
    is_bare = (stack_vh / stack_vv) < soglia_bare

    # Mappe finali per gli indici temporali dei 3 giorni di suolo nudo
    calib_t_map = xr.full_like(stack_vv.isel(time=0), np.nan, dtype=np.float32).drop_vars('time')

    logging.info("Analisi: individuazione del termine del ciclo vegetativo...")


    # Il ciclo parte dal terzo frame (t=2) e si ferma al terzultimo
    for t in range(2, len(stack_vv.time) - 2):
        # CONDIZIONE DI FINE CRESCITA:
        # t-2 e t-1: Vegetato
        veg_t_minus_2 = is_bare.isel(time=t-2) == False
        veg_t_minus_1 = is_bare.isel(time=t-1) == False

        # t, t+1, t+2: Suolo Nudo
        bare_t = is_bare.isel(time=t) == True
        bare_t_1 = is_bare.isel(time=t+1) == True
        bare_t_2 = is_bare.isel(time=t+2) == True

        # Intersezione logica delle condizioni
        post_harvest = veg_t_minus_2 & veg_t_minus_1 & bare_t & bare_t_1 & bare_t_2

        # Aggiornamento della mappa solo per i pixel non ancora assegnati
        mask_today = post_harvest & (np.isnan(calib_t_map))

        if mask_today.any():
            # Registriamo l'istante t (primo giorno di suolo nudo) e i due successivi
            calib_t_map = calib_t_map.where(~mask_today, t)


    # --- 3. Estrazione dei valori radar e SSM ---
    vv_t1, ssm_t1 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t2, ssm_t2 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)
    vv_t3, ssm_t3 = xr.full_like(calib_t_map, np.nan), xr.full_like(calib_t_map, np.nan)

    for t in range(len(stack_vv.time)):
        mask1 = (calib_t_map == t)
        mask2 = (calib_t_plus1_map == t)
        mask3 = (calib_t_plus2_map == t)

        if mask1.any():
            vv_t1 = vv_t1.where(~mask1, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t1 = ssm_t1.where(~mask1, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask2.any():
            vv_t2 = vv_t2.where(~mask2, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t2 = ssm_t2.where(~mask2, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))
        if mask3.any():
            vv_t3 = vv_t3.where(~mask3, stack_vv.isel(time=t).reindex_like(calib_t_map, method="nearest"))
            ssm_t3 = ssm_t3.where(~mask3, stack_ssm.isel(time=t).reindex_like(calib_t_map, method="nearest"))

    # --- Calcolo della rugosità ---
    roughness1 = calc_roughness(vv_t1, ssm_t1, map_clay, map_sand, map_inc, sens, pol)
    roughness2 = calc_roughness(vv_t2, ssm_t2, map_clay, map_sand, map_inc, sens, pol)
    roughness3 = calc_roughness(vv_t3, ssm_t3, map_clay, map_sand, map_inc, sens, pol)

    return calib_t_map.compute(), roughness1, roughness2, roughness3

'''
Funzione per il calcolo dinamico del VWC
'''

def run_dynamic_VWC(df_vv, df_ssm, df_text, df_inc, calib_t_map, roughness_map, bpp_value, sens, pol):
    # --- 1. CARICAMENTO E PREPARAZIONE DATI STATICI ---
    logging.info("Caricamento mappe statiche e allineamento...")

    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)

    # Caricamento stack temporali
    stack_vv = load_stack_from_df(df_vv, "VV")
    stack_ssm = load_stack_from_df(df_ssm, "SSM").reindex_like(stack_vv, method="nearest")

    # Allineamento mappe di riferimento (Roughness e Maschera Temporale)
    r_map = roughness_map.reindex_like(stack_vv, method="nearest")
    t_mask_ref = calib_t_map.reindex_like(stack_vv, method="nearest")

    # Inizializzazione dello stack VWC (stessa struttura di VV)
    vwc_stack = xr.full_like(stack_vv, np.nan, dtype=np.float32)

    # --- 2. CONVERSIONE IN NUMPY PER IL CALCOLO VELOCE ---
    # Portiamo tutto in memoria come array per evitare problemi di "Alignment" di Xarray
    mask_np = t_mask_ref.values


    # Test manuale per t=18 (o l'ultimo frame disponibile)
    t_test = len(stack_vv.time) - 1
    test_bool = (mask_np < t_test) & (~np.isnan(mask_np))
    print(f"DEBUG: Se t={t_test}, quanti pixel dovrebbero essere True? {np.sum(test_bool)}")
    r_map_np = r_map.values
    sand_np = map_sand.values
    clay_np = map_clay.values
    inc_np = map_inc.values

    logging.info("Inizio ciclo temporale per il calcolo del VWC...")
    vwc_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)
    # --- 3. CICLO TEMPORALE ---
    for t in range(len(stack_vv.time)):
        # Maschera booleana: Pixel attivi solo se la data corrente t è successiva
        # alla data di calibrazione salvata (t_mask_ref < t)
        is_vegetated_t = (mask_np < t) & (~np.isnan(mask_np))


        num_pixels = np.sum(is_vegetated_t)

        if num_pixels > 0:
            logging.info(f"Frame {t}: {num_pixels} pixel in fase vegetativa rilevati.")

            # Estrazione valori radar e ssm per il tempo t (come numpy array)
            vv_t_np = stack_vv.isel(time=t).values
            ssm_t_np = stack_ssm.isel(time=t).values

            # Chiamata alla funzione di calcolo (opera su matrici intere)
            vwc_map_t = compute_VWC(
                vv_t_np, ssm_t_np, clay_np, sand_np, inc_np,
                r_map_np, bpp_value, sens, pol
            )

            # Assegnazione del risultato solo dove la maschera è True
            # Usiamo il setter di Xarray .values per mantenere le coordinate dello stack
            vwc_data[t, :, :] = np.where(is_vegetated_t, vwc_map_t, np.nan)

            # Test di debug nel loop
            valid_count = np.count_nonzero(~np.isnan(vwc_data[t]))
            print(f"Frame {t}: Inseriti {valid_count} pixel nello stack.")

    # 2. Ricostruisci lo stack Xarray alla fine del loop
    vwc_stack = xr.DataArray(vwc_data, coords=stack_vv.coords, dims=stack_vv.dims, name="VWC")
    return vwc_stack



'''
Funzione per il masking dinamico dove si registra una risposta di backscatter di volume
'''
def run_dynamic_masking(stack_vwc, df_vh_mask):

    stack_vh = load_stack_from_df(df_vh_mask, "VH")

    # Inizializzazione dello stack VWC masked
    vwc_stack_masked = xr.full_like(stack_vwc, np.nan, dtype=np.float32)
    # Inizializzazione dell'array numpy in cui salvare i raster maskerati
    vwc_data_masked = np.full(stack_vwc.shape, np.nan, dtype=np.float32)
    for t in range(len(stack_vh.time)):
        vh_t_np = stack_vh.isel(time=t).values
        vwc_t_np = stack_vwc.isel(time=t).values
        mask_vh = vh_t_np < 2 # eliminiamo i pixel = 2 (crop di volume)
        vwc_data_masked[t, :, :] = np.where(mask_vh, vwc_t_np, np.nan)

    vwc_stack_masked = xr.DataArray(vwc_data_masked, coords=stack_vwc.coords, dims=stack_vwc.dims, name="VWC")
    return vwc_stack_masked



'''
Funzione per l'estrazione delle mappe di roughness prima dell'inizio della crescita della vegetazione
'''
def run_pre_vegetation_roughness(df_vv, df_vh, df_ssm, df_text, df_inc, sens, pol, calib_t_map):

    logging.info("Inizio analisi periodo pre-vegetazione (Soil Roughness Monitoring)...")

    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    sand_np = map_sand.values
    clay_np = map_clay.values
    inc_np = map_inc.values

    # Caricamento stack temporali
    stack_vv = load_stack_from_df(df_vv, "VV")
    stack_ssm = load_stack_from_df(df_ssm, "SSM").reindex_like(stack_vv, method="nearest")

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
Funzione per estrarre medie e standard deviation a scala di campo
'''
def get_field_scale_info(df_vh, df_shape, df_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):
    crop_shape = gpd.read_file(df_shape['filepath'].iloc[0])
    crop_raster = open_raster(df_raster['filepath'].iloc[0])

    # Assicuriamoci che il CRS coincida (fondamentale per il masking)
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    try_cols = ['FIELD_NAME', 'RASTER_ID', 'CROP']

    # Individuazione delle colonne che sono effettivamente presenti nel DataFrame
    cols_read = crop_shape.columns.intersection(try_cols)
    means_df = crop_shape[cols_read].copy()
    stds_df = crop_shape[cols_read].copy()
    nan_count_df = crop_shape[cols_read].copy()
    invalid_count_df = crop_shape[cols_read].copy()
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        # medie per data
        date_means = []
        date_stds = []
        total_pixels = []
        date_nan = []
        date_invalid = []
        for id_ in crop_shape['RASTER_ID']:
            coords = np.where(crop_raster == id_)
            field_vals = curr_raster[coords]
            pos_field_vals = field_vals[np.isfinite(field_vals) & (field_vals > 0)]
            nan_only = np.isnan(field_vals) # isolo i NaN
            invalid_only = np.isinf(field_vals) | (field_vals < 0)
            date_means.append(np.mean(pos_field_vals))
            date_stds.append(np.std(pos_field_vals))
            total_pixels.append(len(field_vals))
            date_nan.append(np.sum(nan_only))
            date_invalid.append(np.sum(invalid_only))

        current_date = pd.to_datetime(stack.time.values[t])
        col_name = current_date.strftime('%Y%m%d')
        means_df[col_name] = date_means
        stds_df[col_name] = date_stds
        nan_count_df[col_name] = date_nan
        invalid_count_df[col_name] = date_invalid

    # Aggiungo la colonna con il conteggio totale dei pixel per campo
    means_df['n_pixels'] = total_pixels
    stds_df['n_pixels'] = total_pixels
    nan_count_df['n_pixels'] = total_pixels
    invalid_count_df['n_pixels'] = total_pixels

    means_df.to_excel(f'{out_dir}/{param}_mean_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx')
    stds_df.to_excel(f'{out_dir}/{param}_stds_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx')
    nan_count_df.to_excel(f'{out_dir}/{param}_nan_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx')
    invalid_count_df.to_excel(f'{out_dir}/{param}_invalid_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx')

'''
Funzione di estrazione dei valori a scala di campo (ottimizzata)
'''
def get_field_scale_info_fast(df_vh, df_shape, df_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):
    crop_shape = gpd.read_file(df_shape['filepath'].iloc[0])
    crop_raster = open_raster(df_raster['filepath'].iloc[0])

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]


    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            # Salviamo qui il conteggio totale una volta per tutte
            pixel_counts_dict[id_] = len(idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': [], 'mode':[]}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv, d_modes = [], [], [], [], []

        for id_ in crop_shape['RASTER_ID']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv, d_modes]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
                d_modes.append(statistics.mode(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)
                d_modes.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)
        results['mode'].append(d_modes)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['FIELD_NAME', 'RASTER_ID', 'CROP'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series),
        'mode': finalize_df(results['mode'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)

'''
Funzione per l'estrazione delle medie a scala di campo per un singolo raster (ottimizzata)
'''
def get_field_scale_info_fast_raster(df_shape, df_raster, raster_in, out_dir, param, ANNO, ORBITA, TRACK):
    crop_shape = gpd.read_file(df_shape['filepath'].iloc[0])
    crop_raster = open_raster(df_raster['filepath'].iloc[0])

    # Sincronizzazione CRS
    with rasterio.open(df_raster['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]

    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            pixel_counts_dict[id_] = len(idx[0])

    # Inizializzazione liste per le metriche (scalari)
    d_means, d_stds, d_nan, d_inv, d_modes = [], [], [], [], []

    # 2. Calcolo metriche per ogni campo
    for id_ in crop_shape['RASTER_ID']:
        idx = field_indices.get(id_)

        if idx is None:
            d_means.append(np.nan); d_stds.append(np.nan)
            d_nan.append(0); d_inv.append(0); d_modes.append(np.nan)
            continue

        field_vals = raster_in[idx]
        is_nan = np.isnan(field_vals)
        is_invalid = np.isinf(field_vals) | (field_vals < 0)
        valid_mask = ~(is_nan | is_invalid)

        pos_field_vals = field_vals[valid_mask]

        if pos_field_vals.size > 0:
            d_means.append(np.mean(pos_field_vals))
            d_stds.append(np.std(pos_field_vals))

            d_modes.append(statistics.mode(pos_field_vals))
        else:
            d_means.append(np.nan)
            d_stds.append(np.nan)
            d_modes.append(np.nan)

        d_nan.append(np.sum(is_nan))
        d_inv.append(np.sum(is_invalid))

    # 3. Finalizzazione DataFrame
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(metric_data, name_cols, n_pixels, col_name):
        df_res = name_cols.copy()
        df_res['n_pixels'] = n_pixels.values
        df_res[col_name] = metric_data
        return df_res

    cols_read = crop_shape.columns.intersection(['FIELD_NAME', 'RASTER_ID', 'CROP'])
    base_info = crop_shape[cols_read]

    metrics = {
        'mean': d_means,
        'stds': d_stds,
        'nan': d_nan,
        'invalid': d_inv,
        'mode': d_modes
    }

    # Generazione file
    for key, data in metrics.items():
        df = finalize_df(data, base_info, total_pixels_series, key)
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)



'''
Funzione di estrazione dei valori a scala di campo nel caso del dataset di SENSAGRI
'''

def SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]


    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            # Salviamo qui il conteggio totale una volta per tutte
            pixel_counts_dict[id_] = len(idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': []}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv = [], [], [], []

        for id_ in crop_shape['id']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['id'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['id', 'Ref', 'CROP'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)

'''
Test dell'ottimizzazione della funzione di estrazione dei valori a scala di campo
'''
'''def get_pixels_by_crop_fast(df_vh, df_shape, df_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):
    crop_shape = gpd.read_file(df_shape['filepath'].iloc[0])
    crop_raster = open_raster(df_raster['filepath'].iloc[0])

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    crop_indices = {}
    pixel_counts_dict = {}
    unique_crops = crop_shape['CROP'].unique()

    for n_c in range(len(unique_crops):
        crop = unique_crops[n_c]
        crop_ids = crop_shape[crop_shape['CROP'] == crop]['RASTER_ID'].values
        crop_idx = np.where(crop_raster == crop_ids)
        if crop_idx[0].size > 0:
            crop_indices[crop] = crop_idx
            # Salviamo il conteggio totale dei pixels per crop
            pixel_counts_dict[crop] = len(crop_idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': [], 'mode':[]}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv, d_modes = [], [], [], []

        for crop in unique_crops:
            idx = crop_indices.get(crop)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
                d_modes.append()
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['FIELD_NAME', 'RASTER_ID', 'CROP'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)'''

'''
Funzione di estrazione dei valori a scala di campo nel caso del dataset di SARAGRI
'''
def SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]


    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            # Salviamo qui il conteggio totale una volta per tutte
            pixel_counts_dict[id_] = len(idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': []}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv = [], [], [], []

        for id_ in crop_shape['id']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['id'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['id'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)

'''
Funzione di estrazione dei valori a scala di campo nel caso del dataset di SARSense
'''
def SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]


    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            # Salviamo qui il conteggio totale una volta per tutte
            pixel_counts_dict[id_] = len(idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': []}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv = [], [], [], []

        for id_ in crop_shape['RASTER_ID']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['RASTER_ID', 'Field_ID', 'CROP'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)


'''
Funzione per convertire uno stack di raster in geotiff
'''

def save_stack_as_geotiffs(vwc_stack, output_folder="folder", param="VWC"):
    import os
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for t in range(len(vwc_stack.time)):
        date_str = str(vwc_stack.time.values[t])[:10] # Prende YYYY-MM-DD
        print(date_str)
        date_clean = date_str.replace("-", "")
        frame = vwc_stack.isel(time=t)

        # Salva solo se il frame non è completamente vuoto (NaN)
        #if frame.notnull().any():
        print(f"{output_folder}/{param}_{date_clean}.tif")
        frame.rio.to_raster(f"{output_folder}/{param}_{date_clean}.tif")

'''
Funzione per salvare un raster sulla base di un raster di riferimento
'''
def save_raster(result_dataarray, reference_path, output_filename):
    """
    Salva il risultato come GeoTIFF copiando i metadati da un file di riferimento.
    """
    import rioxarray

    # 1. Carichiamo i metadati dal file originale (senza caricare i dati dei pixel)
    with xr.open_dataset(reference_path, engine="rasterio") as ref_ds:
        # Copiamo il sistema di riferimento (CRS) e le coordinate
        result_dataarray.rio.write_crs(ref_ds.rio.crs, inplace=True)
        result_dataarray.rio.set_spatial_dims(x_dim='x', y_dim='y', inplace=True)

        # Gestione del valore NoData (fondamentale per i NaN)
        # Impostiamo un valore standard come -9999 per i pixel non calibrati
        result_dataarray = result_dataarray.rio.write_nodata(-9999, inplace=True)

    # 2. Esportazione in GeoTIFF
    result_dataarray.rio.to_raster(output_filename)
    print(f"? Raster salvato correttamente: {output_filename}")


'''
Funzione per la regressione lineare
'''
def calc_stats_std(x, y):
    """
    Calculates regression stats filtering outliers > 2 Standard Deviations.
    Includes Bias and ubRMSE.
    """
    x = np.array(x).flatten()
    y = np.array(y).flatten()
    maschera_valida = ~np.isnan(x) & ~np.isnan(y)

    x = x[maschera_valida]
    y = y[maschera_valida]
    empty_arr = np.array([])
    if len(x) < 2:
        return empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, ""

    # 1. First pass: Simple Linear Regression to identify outliers
    slope, intercept, _, _, _ = linregress(x, y)

    # Calculate residuals relative to the regression line for outlier filtering
    # (Note: This is different from the retrieval error)
    reg_residuals = y - (slope * x + intercept)
    std_resid = np.std(reg_residuals)
    mean_resid = np.mean(reg_residuals)

    # 2. Filter data (Keep points within +/- 3 std devs of the regression line)
    # You had 3*std_resid in your code despite the comment saying 2. Keeping it consistent.
    mask = np.abs(reg_residuals - mean_resid) <= (3 * std_resid)

    if np.sum(mask) < 2:
        return empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, "Not enough data"

    x_clean = x[mask]
    y_clean = y[mask]
    x_outliers = x[~mask]
    y_outliers = y[~mask]

    # 3. Second pass: Calculate Metrics on clean data

    # A. Linear Regression (Trend)
    slope, intercept, r_value, p_value, std_err = linregress(x_clean, y_clean)
    r2 = r_value**2

    # B. Error Metrics (Retrieval Accuracy)
    # Error = Retrieved (y) - Measured (x)
    error = y_clean - x_clean
    y_mean = np.mean(y_clean)
    x_mean = np.mean(x_clean)
    bias = y_mean - x_mean

    rmse = np.sqrt(np.mean((y_clean-x_clean)**2))


    ubrmse = np.sqrt(np.mean(((y_clean-y_mean)-(x_clean-x_mean))**2))

    abs_bias = np.sqrt(rmse**2-ubrmse**2)
    # 4. Generate Plotting Data
    x_range = np.linspace(min(x), max(x), 100)
    y_pred = slope * x_range + intercept

    sign = "+" if intercept >= 0 else "-"
    slope_val = float(slope)
    intercept_val = float(intercept)
    r2_val = float(r2)
    rmse_val = float(rmse)
    ubrmse_val = float(ubrmse)
    bias_val = float(bias)
    # Updated Text Box
    stats_text = (f"y = {slope:.2f}x {sign} {abs(intercept):.2f}\n"
                  #f"R² = {r2:.2f}\n"
                  f"R = {np.sqrt(r2):.1f}\n"
                  f"RMSE = {rmse:.2f}\n"
                  f"ubRMSE = {ubrmse:.2f}\n"
                  f"Bias abs = {abs_bias:.2f}\n"
                  f"n = {len(x_clean)}\n"
                  f"<y> = {y_mean:.2f}\n"
                  f"<x> = {x_mean:.2f}\n"
                  )

    return x_clean, y_clean, x_outliers, y_outliers, x_range, y_pred, stats_text
