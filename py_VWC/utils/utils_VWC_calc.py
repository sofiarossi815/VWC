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
from affine import Affine
import rioxarray



'''
Funzioni per il calcolo del VWC:
- implementazione delle formule matematiche
- retrieval dinamico
'''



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
    # Fix: in precedenza la condizione usava la variabile non definita 'band' (NameError)
    if sens == 'S1':
        freq = 5.3e9
        model = mv2alpha_Halli
    elif sens in ('SAO', 'SAO1'):
        freq = 1.3e9
        model = mv2alpha_Dobs
    else:
        raise ValueError(f"ssm2alpha2: sensore non supportato: {sens}")

    # mv2alpha_* restituisce (eps_re, eps_im, alpha_HH, alpha_VV)
    if pol == 'VV':
        alpha = model(ssm_map, freq, sand_map, clay_map, theta_map)[3]
    elif pol == 'HH':
        alpha = model(ssm_map, freq, sand_map, clay_map, theta_map)[2]
    else:
        raise ValueError(f"ssm2alpha2: polarizzazione non supportata: {pol}")

    alpha2_map = alpha**2
    return alpha2_map


'''
Funzione per calcolare alpha2 usando Mironov
'''
def ssm2alpha2_MIR(ssm_map, sens, pol, clay_map, theta_map):
    if sens == 'S1':
        freq = 5.3e9
    elif sens == 'SAO1':
        freq = 1.4e9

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
Funzione per il calcolo della roughness a partire da alpha2 decorrelato
'''
def calc_roughness_alpha2(vv, alpha2):
    roughness = vv/alpha2
    return roughness

'''
Funzione per il calcolo di tau a partire da alpha2
'''
def compute_tau_alpha2(vv, alpha2, roughness):
    tau = np.sqrt(vv/(alpha2*roughness))
    return tau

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
    vwc = np.log(1/tau)/(2 * bpp * 1/np.cos(inc))

    return vwc

'''
Funzione per implementare il calcolo del VWC a partire dalla stima di alpha2
'''
def compute_VWC_alpha2(vv, alpha2, inc, roughness, bpp):

    tau = np.sqrt(vv/(alpha2*roughness))
    vwc = np.log(1/tau)/(2 * bpp * 1/np.cos(inc))

    return vwc

'''
Funzione per implementare il calcolo del VOD a partire dalla stima di SSM
'''
def compute_VOD(vv, ssm, clay, sand, inc, roughness, sens, pol):
    ssm_norm = ssm/10000
    sand_norm = sand/100
    clay_norm = clay/100
    #alpha2 = ssm2alpha2(ssm_norm, sens, pol, sand_norm, clay_norm, inc)
    alpha2 = ssm2alpha2_MIR(ssm_norm, sens, pol, clay_norm, inc)
    tau = np.sqrt(vv/(alpha2*roughness))
    vod = np.log(1/tau)/(1/np.cos(inc))

    return vod

'''
Funzione per il calcolo dell'esponente della two-way vegetation attenuation per il check sul volume
'''
def compute_exp_tau(bpp, vwc, inc):
    exp_tau = 2*bpp*vwc*np.sec(inc)
    return exp_tau

'''
Funzione per il calcolo dinamico del VWC con la formula del suolo attenuato
'''

def run_dynamic_VWC_soil_att(stack_vv, stack_ssm, df_text, df_inc, calib_t_map, roughness_map, bpp_map, sens, pol):
    # --- 1. CARICAMENTO E PREPARAZIONE DATI STATICI ---
    logging.info("Caricamento mappe statiche e allineamento...")

    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)


    # Allineamento mappe di riferimento (Roughness e Maschera Temporale)
    r_map = roughness_map.reindex_like(stack_vv, method="nearest")
    bpp_map = bpp_map.reindex_like(stack_vv, method="nearest")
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
    bpp_np = bpp_map.values

    logging.info("Inizio ciclo temporale per il calcolo del VWC...")
    vwc_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)
    # --- 3. CICLO TEMPORALE ---
    for t in range(len(stack_vv.time)):
        # Maschera booleana: Pixel attivi solo se la data corrente t è successiva
        # alla data di calibrazione salvata (t_mask_ref < t)
        is_vegetated_t = (mask_np < t) & (~np.isnan(mask_np)) & (mask_np != -9999)


        num_pixels = np.sum(is_vegetated_t)

        if num_pixels > 0:
            logging.info(f"Frame {t}: {num_pixels} pixel in fase vegetativa rilevati.")

            # Estrazione valori radar e ssm per il tempo t (come numpy array)
            vv_t_np = stack_vv.isel(time=t).values
            ssm_t_np = stack_ssm.isel(time=t).values

            # Chiamata alla funzione di calcolo (opera su matrici intere)
            vwc_map_t = compute_VWC(
                vv_t_np, ssm_t_np, clay_np, sand_np, inc_np,
                r_map_np, bpp_np, sens, pol
            )

            # Assegnazione del risultato solo dove la maschera è True
            # Usiamo il setter di Xarray .values per mantenere le coordinate dello stack
            vwc_data[t, :, :] = np.where(is_vegetated_t, vwc_map_t, 0)

            # Test di debug nel loop
            valid_count = np.count_nonzero(vwc_data[t] != 0)
            print(f"Frame {t}: Inseriti {valid_count} pixel nello stack.")

    # 2. Ricostruisci lo stack Xarray alla fine del loop
    vwc_stack = xr.DataArray(vwc_data, coords=stack_vv.coords, dims=stack_vv.dims, name="VWC")
    return vwc_stack

'''
Funzione per il calcolo del VWC usando le mappe di alpha2 decorrelato
'''

def run_dynamic_VWC_soil_att_alpha2(stack_vv, stack_alpha2, df_inc, calib_t_map, roughness_map, bpp_map, sens, pol):
    # --- 1. CARICAMENTO E PREPARAZIONE DATI STATICI ---
    logging.info("Caricamento mappe statiche e allineamento...")
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)


    # Allineamento mappe di riferimento (Roughness e Maschera Temporale)
    r_map = roughness_map.reindex_like(stack_vv, method="nearest")
    bpp_map = bpp_map.reindex_like(stack_vv, method="nearest")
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
    inc_np = map_inc.values
    bpp_np = bpp_map.values

    logging.info("Inizio ciclo temporale per il calcolo del VWC...")
    vwc_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)
    # --- 3. CICLO TEMPORALE ---
    for t in range(len(stack_vv.time)):
        # Maschera booleana: Pixel attivi solo se la data corrente t è successiva
        # alla data di calibrazione salvata (t_mask_ref < t)
        is_vegetated_t = (mask_np < t) & (~np.isnan(mask_np)) & (mask_np != -9999)


        num_pixels = np.sum(is_vegetated_t)

        if num_pixels > 0:
            logging.info(f"Frame {t}: {num_pixels} pixel in fase vegetativa rilevati.")

            # Estrazione valori radar e ssm per il tempo t (come numpy array)
            vv_t_np = stack_vv.isel(time=t).values
            alpha2_t_np = stack_alpha2.isel(time=t).values

            # Chiamata alla funzione di calcolo (opera su matrici intere)
            vwc_map_t = compute_VWC_alpha2(vv_t_np, alpha2_t_np, inc_np, r_map_np, bpp_np)

            # Assegnazione del risultato solo dove la maschera è True
            # Usiamo il setter di Xarray .values per mantenere le coordinate dello stack
            vwc_data[t, :, :] = np.where(is_vegetated_t, vwc_map_t, 0)

            # Test di debug nel loop
            valid_count = np.count_nonzero(vwc_data[t] != 0)
            print(f"Frame {t}: Inseriti {valid_count} pixel nello stack.")

    # 2. Ricostruisci lo stack Xarray alla fine del loop
    vwc_stack = xr.DataArray(vwc_data, coords=stack_vv.coords, dims=stack_vv.dims, name="VWC")
    return vwc_stack

'''
Funzione per il calcolo del VWC usando le mappe di alpha2 decorrelato e sigma0 smoothato nel tempo
'''

def run_dynamic_VWC_soil_att_alpha2_sigma_smooth(stack_vv, stack_alpha2, df_inc, calib_t_map, roughness_map, bpp_map, sens, pol, window_size = 3):
    # --- 1. CARICAMENTO E PREPARAZIONE DATI STATICI ---
    logging.info("Caricamento mappe statiche e allineamento...")
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    # Fix: in precedenza usava 'smooth_window', non definita: il parametro si chiama window_size
    if window_size > 1:
        stack_vv = stack_vv.rolling(time=window_size, center=True, min_periods=1).mean()


    # Allineamento mappe di riferimento (Roughness e Maschera Temporale)
    r_map = roughness_map.reindex_like(stack_vv, method="nearest")
    bpp_map = bpp_map.reindex_like(stack_vv, method="nearest")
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
    inc_np = map_inc.values
    bpp_np = bpp_map.values

    logging.info("Inizio ciclo temporale per il calcolo del VWC...")
    vwc_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)
    # --- 3. CICLO TEMPORALE ---
    for t in range(len(stack_vv.time)):
        # Maschera booleana: Pixel attivi solo se la data corrente t è successiva
        # alla data di calibrazione salvata (t_mask_ref < t)
        is_vegetated_t = (mask_np < t) & (~np.isnan(mask_np)) & (mask_np != -9999)


        num_pixels = np.sum(is_vegetated_t)

        if num_pixels > 0:
            logging.info(f"Frame {t}: {num_pixels} pixel in fase vegetativa rilevati.")

            # Estrazione valori radar e ssm per il tempo t (come numpy array)
            vv_t_np = stack_vv.isel(time=t).values
            alpha2_t_np = stack_alpha2.isel(time=t).values

            # Chiamata alla funzione di calcolo (opera su matrici intere)
            vwc_map_t = compute_VWC_alpha2(vv_t_np, alpha2_t_np, inc_np, r_map_np, bpp_np)

            # Assegnazione del risultato solo dove la maschera è True
            # Usiamo il setter di Xarray .values per mantenere le coordinate dello stack
            vwc_data[t, :, :] = np.where(is_vegetated_t, vwc_map_t, 0)

            # Test di debug nel loop
            valid_count = np.count_nonzero(vwc_data[t] != 0)
            print(f"Frame {t}: Inseriti {valid_count} pixel nello stack.")

    # 2. Ricostruisci lo stack Xarray alla fine del loop
    vwc_stack = xr.DataArray(vwc_data, coords=stack_vv.coords, dims=stack_vv.dims, name="VWC")
    return vwc_stack

'''
Funzione per il calcolo dinamico del VOD con la formula del suolo attenuato
'''

def run_dynamic_VOD_soil_att(stack_vv, stack_ssm, df_text, df_inc, calib_t_map, roughness_map, sens, pol):
    # --- 1. CARICAMENTO E PREPARAZIONE DATI STATICI ---
    logging.info("Caricamento mappe statiche e allineamento...")

    map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)


    # Allineamento mappe di riferimento (Roughness e Maschera Temporale)
    # Fix: rimosso il reindex di 'bpp_map', non definita e non usata nel calcolo del VOD
    r_map = roughness_map.reindex_like(stack_vv, method="nearest")
    t_mask_ref = calib_t_map.reindex_like(stack_vv, method="nearest")

    # Inizializzazione dello stack VOD (stessa struttura di VV)
    vod_stack = xr.full_like(stack_vv, np.nan, dtype=np.float32)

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


    logging.info("Inizio ciclo temporale per il calcolo del VOD...")
    vod_data = np.full(stack_vv.shape, np.nan, dtype=np.float32)
    # --- 3. CICLO TEMPORALE ---
    for t in range(len(stack_vv.time)):
        # Fix: 'is_vegetated_t' non era definita; stessa maschera usata per il VWC
        is_vegetated_t = (mask_np < t) & (~np.isnan(mask_np)) & (mask_np != -9999)

        # Estrazione valori radar e ssm per il tempo t (come numpy array)
        vv_t_np = stack_vv.isel(time=t).values
        ssm_t_np = stack_ssm.isel(time=t).values

        # Chiamata alla funzione di calcolo (opera su matrici intere)
        vod_map_t = compute_VOD(
            vv_t_np, ssm_t_np, clay_np, sand_np, inc_np,
            r_map_np, sens, pol)

        # Assegnazione del risultato solo dove la maschera è True
        # Usiamo il setter di Xarray .values per mantenere le coordinate dello stack
        vod_data[t, :, :] = np.where(is_vegetated_t, vod_map_t, np.nan)

        # Test di debug nel loop
        valid_count = np.count_nonzero(~np.isnan(vod_data[t]))
        print(f"Frame {t}: Inseriti {valid_count} pixel nello stack.")

    # 2. Ricostruisci lo stack Xarray alla fine del loop
    vod_stack = xr.DataArray(vod_data, coords=stack_vv.coords, dims=stack_vv.dims, name="VOD")
    return vod_stack

'''
Funzione per la creazione di una mappa di bpp basata sulla mappa att2vol
'''
def build_bpp_map(att2vol, bpp, bpp_vol):
    """
    Crea una mappa 2D del parametro bpp:
    - bpp_vol dove att2vol è valido (il pixel ha avuto una transizione a volume)
    - bpp altrove (il pixel rimane in fase di suolo attenuato)
    """
    # Maschera: True dove att2vol è valido (non NaN e non -9999)
    mask_transition = (
        np.isfinite(att2vol.values) &
        (att2vol.values != -9999)
    )

    bpp_map = np.where(mask_transition, bpp_vol, bpp).astype(np.float32)

    bpp_map_da = xr.DataArray(
        bpp_map,
        coords=att2vol.coords,
        dims=att2vol.dims,
        name="bpp_map"
    )

    print(f"\n--- MAPPA BPP ---")
    print(f"Pixel con bpp_vol ({bpp_vol}): {np.sum(mask_transition)}")
    print(f"Pixel con bpp ({bpp}):         {np.sum(~mask_transition)}")

    return bpp_map_da.compute()



'''
Funzione per il calcolo dinamico del VWC con la formula del volume
'''

def run_dynamic_VWC_volume(stack_vv, stack_vh, calib_t_map, start_VWC_map, pol):

    start_VWC_map = start_VWC_map.reindex_like(stack_vv, method="nearest")
    t_mask_ref    = calib_t_map.reindex_like(stack_vv, method="nearest")
    mask_np       = t_mask_ref.values
    start_VWC_map_np = start_VWC_map.values

    # Fix #2: maschera che esclude NaN e -9999
    valid_calib = ~np.isnan(mask_np) & (mask_np != -9999)

    if pol.upper() == "VV":
        stack_pol = stack_vv
    elif pol.upper() == "VH":
        stack_pol = stack_vh
    else:
        raise ValueError(f"Polarizzazione non supportata: {pol}")

    logging.info("Inizio ciclo temporale per il calcolo del VWC...")

    vwc_data   = np.full(stack_pol.shape, np.nan, dtype=np.float32)
    prev_vwc   = np.full(mask_np.shape,   np.nan, dtype=np.float32)
    prev_sigma = np.full(mask_np.shape,   np.nan, dtype=np.float32)

    for t in range(len(stack_pol.time)):

        # Fix #2: usa valid_calib in entrambi i predicati
        is_start_t = (mask_np == t) & valid_calib
        is_vol_t   = (mask_np < t)  & valid_calib

        num_pixels_start = np.sum(is_start_t)
        num_pixels_vol   = np.sum(is_vol_t)

        if num_pixels_vol > 0 or num_pixels_start > 0:
            sigma_t_np = stack_pol.isel(time=t).values

            # A. Inizializzazione
            if num_pixels_start > 0:
                prev_vwc[is_start_t]    = start_VWC_map_np[is_start_t]
                prev_sigma[is_start_t]  = sigma_t_np[is_start_t]
                vwc_data[t, is_start_t] = start_VWC_map_np[is_start_t]

            # B. Propagazione ricorsiva
            if num_pixels_vol > 0:
                vwc_i          = prev_vwc[is_vol_t]
                sigma_i        = prev_sigma[is_vol_t]
                sigma_i_plus_1 = sigma_t_np[is_vol_t]

                valid = (
                    (sigma_i != 0) &
                    (~np.isnan(sigma_i)) &
                    (~np.isnan(sigma_i_plus_1))
                )

                rapporto_sigma = np.divide(
                    sigma_i_plus_1, sigma_i,
                    out=np.zeros_like(sigma_i_plus_1),
                    where=valid
                )

                nuovo_vwc = np.sqrt(np.maximum(rapporto_sigma, 0)) * vwc_i

                prev_sigma[is_vol_t] = np.where(valid, sigma_i_plus_1, prev_sigma[is_vol_t])
                prev_vwc[is_vol_t]   = np.where(valid, nuovo_vwc,      prev_vwc[is_vol_t])

                # Fix #1: scrivi NaN dove il dato non è valido
                vwc_data[t, is_vol_t] = np.where(valid, nuovo_vwc, np.nan)

    vwc_stack = xr.DataArray(
        vwc_data,
        coords=stack_vv.coords,
        dims=stack_vv.dims,
        name="VWC"
    )
    return vwc_stack

def run_dynamic_VWC_volume_smoothing(stack_vv, stack_vh, calib_t_map, start_VWC_map, pol, smooth_window=3):
    logging.info("Caricamento mappe statiche e allineamento...")

    if smooth_window > 1:
        stack_vv = stack_vv.rolling(time=smooth_window, center=True, min_periods=1).mean()
        stack_vh = stack_vh.rolling(time=smooth_window, center=True, min_periods=1).mean()
        logging.info(f"Smoothing temporale applicato: finestra={smooth_window} frame (~{smooth_window*6} giorni)")

    # Allineamento mappe di riferimento
    start_VWC_map    = start_VWC_map.reindex_like(stack_vv, method="nearest")
    t_mask_ref       = calib_t_map.reindex_like(stack_vv, method="nearest")
    mask_np          = t_mask_ref.values
    start_VWC_map_np = start_VWC_map.values

    # Maschera che esclude NaN e -9999
    valid_calib = ~np.isnan(mask_np) & (mask_np != -9999)

    if pol.upper() == "VV":
        stack_pol = stack_vv
    elif pol.upper() == "VH":
        stack_pol = stack_vh
    else:
        raise ValueError(f"Polarizzazione non supportata: {pol}")

    logging.info("Inizio ciclo temporale per il calcolo del VWC...")

    vwc_data   = np.full(stack_pol.shape, np.nan, dtype=np.float32)
    prev_vwc   = np.full(mask_np.shape,   np.nan, dtype=np.float32)
    prev_sigma = np.full(mask_np.shape,   np.nan, dtype=np.float32)

    for t in range(len(stack_pol.time)):

        is_start_t = (mask_np == t) & valid_calib
        is_vol_t   = (mask_np < t)  & valid_calib

        num_pixels_start = np.sum(is_start_t)
        num_pixels_vol   = np.sum(is_vol_t)

        if num_pixels_vol > 0 or num_pixels_start > 0:
            sigma_t_np = stack_pol.isel(time=t).values

            # A. Inizializzazione
            if num_pixels_start > 0:
                prev_vwc[is_start_t]    = start_VWC_map_np[is_start_t]
                prev_sigma[is_start_t]  = sigma_t_np[is_start_t]
                vwc_data[t, is_start_t] = start_VWC_map_np[is_start_t]

            # B. Propagazione ricorsiva
            if num_pixels_vol > 0:
                vwc_i          = prev_vwc[is_vol_t]
                sigma_i        = prev_sigma[is_vol_t]
                sigma_i_plus_1 = sigma_t_np[is_vol_t]

                valid = (
                    (sigma_i != 0) &
                    (~np.isnan(sigma_i)) &
                    (~np.isnan(sigma_i_plus_1))
                )

                rapporto_sigma = np.divide(
                    sigma_i_plus_1, sigma_i,
                    out=np.zeros_like(sigma_i_plus_1),
                    where=valid
                )

                nuovo_vwc = np.sqrt(np.maximum(rapporto_sigma, 0)) * vwc_i

                prev_sigma[is_vol_t] = np.where(valid, sigma_i_plus_1, prev_sigma[is_vol_t])
                prev_vwc[is_vol_t]   = np.where(valid, nuovo_vwc,      prev_vwc[is_vol_t])
                vwc_data[t, is_vol_t] = np.where(valid, nuovo_vwc, np.nan)

    vwc_stack = xr.DataArray(
        vwc_data,
        coords=stack_vv.coords,
        dims=stack_vv.dims,
        name="VWC"
    )
    return vwc_stack

'''
Funzione per il calcolo del VWC nel caso di crop di volume con lo sviluppo in serie di Taylor centrata sul VWC della data precedente
'''

def run_dynamic_VWC_volume_smoothing_Taylor(stack_vv, stack_vh, df_inc, calib_t_map, start_VWC_map, b, pol, smooth_window=3):
    logging.info("Caricamento mappe statiche e allineamento...")

    map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)

    if smooth_window > 1:
        stack_vv = stack_vv.rolling(time=smooth_window, center=True, min_periods=1).mean()
        stack_vh = stack_vh.rolling(time=smooth_window, center=True, min_periods=1).mean()
        logging.info(f"Smoothing temporale applicato: finestra={smooth_window} frame (~{smooth_window*6} giorni)")

    # Allineamento mappe di riferimento
    start_VWC_map    = start_VWC_map.reindex_like(stack_vv, method="nearest")
    t_mask_ref       = calib_t_map.reindex_like(stack_vv, method="nearest")
    map_inc          = map_inc.reindex_like(stack_vv, method="nearest")

    inc_np           = map_inc.values
    start_VWC_map_np = start_VWC_map.values
    mask_np          = t_mask_ref.values
    # Maschera che esclude NaN e -9999
    valid_calib = ~np.isnan(mask_np) & (mask_np != -9999)

    if pol.upper() == "VV":
        stack_pol = stack_vv
    elif pol.upper() == "VH":
        stack_pol = stack_vh
    else:
        raise ValueError(f"Polarizzazione non supportata: {pol}")

    logging.info("Inizio ciclo temporale per il calcolo del VWC...")

    vwc_data   = np.full(stack_pol.shape, np.nan, dtype=np.float64)
    prev_vwc   = np.full(mask_np.shape,   np.nan, dtype=np.float64)
    prev_sigma = np.full(mask_np.shape,   np.nan, dtype=np.float64)

    for t in range(len(stack_pol.time)):

        is_start_t = (mask_np == t) & valid_calib
        is_vol_t   = (mask_np < t)  & valid_calib

        num_pixels_start = np.sum(is_start_t)
        num_pixels_vol   = np.sum(is_vol_t)

        if num_pixels_vol > 0 or num_pixels_start > 0:
            sigma_t_np = stack_pol.isel(time=t).values

            # A. Inizializzazione
            if num_pixels_start > 0:
                prev_vwc[is_start_t]    = start_VWC_map_np[is_start_t]
                prev_sigma[is_start_t]  = sigma_t_np[is_start_t]
                vwc_data[t, is_start_t] = start_VWC_map_np[is_start_t]

            # B. Propagazione ricorsiva
            if num_pixels_vol > 0:
                vwc_i          = prev_vwc[is_vol_t]
                inc_vol         = inc_np[is_vol_t]
                sigma_i        = prev_sigma[is_vol_t]
                sigma_i_plus_1 = sigma_t_np[is_vol_t]

                valid = (
                    (sigma_i != 0) &
                    (~np.isnan(sigma_i)) &
                    (~np.isnan(sigma_i_plus_1))
                )

                # ---- Termini della formula ricorsva ------

                R_i = np.divide(
                    sigma_i_plus_1, sigma_i,
                    out=np.zeros_like(sigma_i_plus_1),
                    where=valid
                )

                x_i = b * vwc_i * (1/np.cos(inc_vol))

                A = np.exp(-x_i)

                B = (1- A * (1 + x_i))

                C = - R_i * x_i *(1 - A)

                x_i_1 = (- B + np.sqrt(B * B - 4 * A * C))/(2*A)

                nuovo_vwc = x_i_1 / (b * (1/np.cos(inc_vol)))

                prev_sigma[is_vol_t] = np.where(valid, sigma_i_plus_1, prev_sigma[is_vol_t])
                prev_vwc[is_vol_t]   = np.where(valid, nuovo_vwc,      prev_vwc[is_vol_t])
                vwc_data[t, is_vol_t] = np.where(valid, nuovo_vwc, np.nan)

    vwc_stack = xr.DataArray(
        vwc_data,
        coords=stack_vv.coords,
        dims=stack_vv.dims,
        name="VWC"
    )
    return vwc_stack

