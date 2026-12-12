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
from utils import *
from utils_SQLite_quaries import *
from utils_VWC_calc import *
from utils_phentracking import *


'''
Funzioni per il postprocessing del VWC p.es.
- downsampling
- smoothing
'''

'''
Funzione per il filtraggio dei valori non fisici dallo stack (Negativi)
'''
def filter_negative_vals(stack):
    filtered_stack = stack.where(stack >= 0)
    return filtered_stack.compute()


'''
Funzione per il filtraggio dei pixels sulla base dello Z-score
'''

def filter_outliers_zscore(stack, z_threshold = 3.0):

    mean = stack.mean(dim='time', skipna=True)
    dev_std = stack.std(dim='time', skipna=True)

    z_score = (stack - mean) / dev_std

    filtered_stack = stack.where(abs(z_score) <= z_threshold)

    return filtered_stack.compute()

'''
Funzione per l'applicazione della media a scala mobile su uno stack di immagini
'''
def rolling_average_stack(stack, time_wind = 3):
    smoothed_stack = stack.rolling(time=time_wind, center=True).mean()
    result_stack = smoothed_stack.fillna(stack)

    return result_stack.compute()

'''
Funzione per portare uno stack sulla griglia di riferimento del sito (prima del ricampionamento)
'''
def align_to_ref_grid(stack, ref_path):
    """
    Porta lo stack sulla griglia del raster ref_path (stessa risoluzione e CRS), così i blocchi
    del ricampionamento (downsampling_stack) partono dalla stessa origine per tutte le orbite.
    Nessuna interpolazione: lo scarto tra le origini deve essere un numero intero di pixel;
    le celle della griglia non coperte dallo stack diventano NaN, quelle fuori griglia si tagliano.
    Se lo stack è già sulla griglia di riferimento viene restituito invariato.
    """
    from affine import Affine
    with rasterio.open(ref_path) as ref:
        r_tr, r_h, r_w, r_crs = ref.transform, ref.height, ref.width, ref.crs
    s_tr = stack.rio.transform()
    s_crs = stack.rio.crs
    if s_crs is not None and r_crs is not None and rasterio.crs.CRS.from_user_input(s_crs) != r_crs:
        raise ValueError(f"CRS dello stack ({s_crs}) diverso da quello di riferimento ({r_crs})")
    if s_tr.b or s_tr.d or not (np.isclose(s_tr.a, r_tr.a) and np.isclose(s_tr.e, r_tr.e)):
        raise ValueError(f"Risoluzione dello stack ({s_tr.a}, {s_tr.e}) diversa da quella di "
                         f"riferimento ({r_tr.a}, {r_tr.e}): allineamento non previsto")
    off_x = (s_tr.c - r_tr.c) / r_tr.a
    off_y = (s_tr.f - r_tr.f) / r_tr.e
    if not (np.isclose(off_x, round(off_x), atol=1e-3) and np.isclose(off_y, round(off_y), atol=1e-3)):
        raise ValueError(f"Scarto tra le origini non intero ({off_x:.3f}, {off_y:.3f} pixel): "
                         f"allineamento non previsto")
    off_x, off_y = int(round(off_x)), int(round(off_y))
    if off_x == 0 and off_y == 0 and stack.sizes['x'] == r_w and stack.sizes['y'] == r_h:
        return stack
    # centri dei pixel della griglia di riferimento; lo scarto intero rende il match esatto
    xs = r_tr.c + (np.arange(r_w) + 0.5) * r_tr.a
    ys = r_tr.f + (np.arange(r_h) + 0.5) * r_tr.e
    tol = abs(r_tr.a) / 4
    out = stack.reindex(x=xs, y=ys, method='nearest', tolerance=tol)
    out = out.assign_coords(x=xs, y=ys)
    out = out.rio.write_crs(s_crs if s_crs is not None else r_crs)
    out = out.rio.write_transform(Affine(r_tr.a, 0, r_tr.c, 0, r_tr.e, r_tr.f))
    print(f"[griglia] stack {stack.sizes['y']}x{stack.sizes['x']} portato sulla griglia di riferimento "
          f"{r_h}x{r_w} (scarto {off_x}, {off_y} pixel)")
    return out

'''
Funzione per il ricampionamento spaziale di uno stack di immagini
'''
def downsampling_stack(stack, down_fact = 3, valist_th = 3):
    coarse_stack = stack.coarsen(
        x=down_fact,
        y=down_fact,
        boundary='pad'
    )
    average = coarse_stack.mean()
    std_dev = coarse_stack.std()
    valid_count = coarse_stack.count()
    filtered_result_mean = average.where(valid_count >= valist_th)
    filtered_result_std = std_dev.where(valid_count >= valist_th)



    if stack.rio.transform() is not None:
        original_transform = stack.rio.transform()

        # Ricalcolo della trasformazione affine (moltiplicazione per il fattore di scala)
        new_transform = Affine(
            original_transform.a * down_fact, original_transform.b, original_transform.c,
            original_transform.d, original_transform.e * down_fact, original_transform.f
        )

        # CORREZIONE 2: Ricalcolo matematico esatto dei vettori delle coordinate X e Y
        # Si calcola il centro del nuovo pixel a partire dalle coordinate dell'angolo (c ed f)
        new_x = new_transform.c + (np.arange(filtered_result_mean.sizes['x']) + 0.5) * new_transform.a
        new_y = new_transform.f + (np.arange(filtered_result_mean.sizes['y']) + 0.5) * new_transform.e

        # Sovrascrittura delle coordinate approssimate di xarray con quelle esatte
        filtered_result_mean = filtered_result_mean.assign_coords({
            'x': new_x,
            'y': new_y
        })
        filtered_result_std = filtered_result_std.assign_coords({
            'x': new_x,
            'y': new_y
        })

        # Scrittura del CRS e della nuova trasformazione affine nei metadati
        filtered_result_mean.rio.write_crs(stack.rio.crs, inplace=True)
        filtered_result_mean.rio.write_transform(new_transform, inplace=True)
        filtered_result_std.rio.write_crs(stack.rio.crs, inplace=True)
        filtered_result_std.rio.write_transform(new_transform, inplace=True)

    return filtered_result_mean.compute(), filtered_result_std.compute()

'''
Funzione per il downsampling di un singolo raster
'''

def downsampling_raster(raster, down_fact = 3, valist_th = 3):
    coarse_raster = raster.coarsen(
        x=down_fact,
        y=down_fact,
        boundary='pad'
    )

    average = coarse_raster.mean()
    valid_count = coarse_raster.count()

    filtered_result = average.where(valid_count >= valist_th)


    if raster.rio.transform() is not None:
        original_transform = raster.rio.transform()

        # Ricalcolo della matrice affine
        new_transform = Affine(
            original_transform.a * down_fact, original_transform.b, original_transform.c,
            original_transform.d, original_transform.e * down_fact, original_transform.f
        )

        # Ricalcolo matematico esatto dei vettori spaziali X e Y
        new_x = new_transform.c + (np.arange(filtered_result.sizes['x']) + 0.5) * new_transform.a
        new_y = new_transform.f + (np.arange(filtered_result.sizes['y']) + 0.5) * new_transform.e

        filtered_result = filtered_result.assign_coords({
            'x': new_x,
            'y': new_y
        })

        # Salvataggio dei metadati aggiornati
        filtered_result.rio.write_crs(raster.rio.crs, inplace=True)
        filtered_result.rio.write_transform(new_transform, inplace=True)

    return filtered_result.compute()

'''
Funzione per la cosruzione di uno stack dello stato fenologico individuato da dati SAR
'''
def build_simple_phenology_stack(stack_vv, bare2veg, att2vol_filtered, vol2att,
                                  bare_map_after_senescence,
                                  bare2veg_secondcrop=None,
                                  veg2bare_secondcrop=None):
    """
    Costruisce uno stack temporale dello stato fenologico semplificato.
    Codifica:
    0 = non classificato / fuori stagione
    1 = suolo nudo (bare)
    2 = suolo attenuato (att)
    3 = volume
    """
    n_times = len(stack_vv.time)
    n_y, n_x = stack_vv.shape[1], stack_vv.shape[2]

    def clean(arr):
        if arr is None:
            return np.full((n_y, n_x), np.nan, dtype=np.float32)
        a = arr.values.copy().astype(np.float32)
        a[a == -9999] = np.nan
        return a

    def expand(arr):
        return np.where(np.isfinite(arr), arr, np.nan)[np.newaxis, :, :]

    t_bare2veg = clean(bare2veg)
    t_att2vol  = clean(att2vol_filtered)
    t_vol2att  = clean(vol2att)
    t_senesc   = clean(bare_map_after_senescence)
    t_bare2veg_sc = clean(bare2veg_secondcrop)
    t_senesc_sc   = clean(veg2bare_secondcrop)

    t_b2v    = expand(t_bare2veg)
    t_a2v    = expand(t_att2vol)
    t_v2a    = expand(t_vol2att)
    t_sen    = expand(t_senesc)
    t_b2v_sc = expand(t_bare2veg_sc)
    t_sen_sc = expand(t_senesc_sc)

    state_data = np.zeros((n_times, n_y, n_x), dtype=np.int8)
    time_idx   = np.arange(n_times).reshape(-1, 1, 1)

    # --- Stato 1: suolo nudo ---
    cond_bare = (
        # Pre-emergenza primo crop
        (np.isfinite(t_b2v) & (time_idx < t_b2v)) |
        # Tra senescenza primo crop e emergenza secondo crop
        (np.isfinite(t_sen) & (time_idx >= t_sen) &
         (np.isnan(t_b2v_sc) | (time_idx < t_b2v_sc))) |
        # Dopo senescenza secondo crop
        (np.isfinite(t_sen_sc) & (time_idx >= t_sen_sc))
    )
    state_data[cond_bare] = 1

    # --- Stato 2: suolo attenuato ---
    # Primo crop: da bare->veg fino ad att->vol o senescenza
    cond_att_1 = (
        np.isfinite(t_b2v) &
        (time_idx >= t_b2v) &
        (np.isnan(t_a2v) | (time_idx < t_a2v)) &
        (np.isnan(t_sen) | (time_idx < t_sen))
    )
    # Post-volume primo crop: da vol->att fino a senescenza
    cond_att_post = (
        np.isfinite(t_v2a) &
        (time_idx >= t_v2a) &
        (np.isnan(t_sen) | (time_idx < t_sen))
    )
    # Secondo crop: da bare->veg_sc fino a senescenza_sc
    cond_att_sc = (
        np.isfinite(t_b2v_sc) &
        (time_idx >= t_b2v_sc) &
        (np.isnan(t_sen_sc) | (time_idx < t_sen_sc))
    )
    state_data[cond_att_1 | cond_att_post | cond_att_sc] = 2

    # --- Stato 3: volume ---
    # Da att->vol fino a vol->att o senescenza
    cond_vol = (
        np.isfinite(t_a2v) &
        (time_idx >= t_a2v) &
        (np.isnan(t_v2a) | (time_idx < t_v2a)) &
        (np.isnan(t_sen) | (time_idx < t_sen))
    )
    state_data[cond_vol] = 3

    # Costruzione stack xarray
    phenology_stack = xr.DataArray(
        state_data,
        coords=stack_vv.coords,
        dims=stack_vv.dims,
        name="phenology_state_simple"
    )

    # Diagnostica
    state_labels = {0: 'non class.', 1: 'bare', 2: 'att', 3: 'volume'}
    print(f"\n--- STATI SEMPLIFICATI PER FRAME ---")
    for t in range(n_times):
        date = str(stack_vv.time.values[t])[:10]
        frame = state_data[t]
        counts = {s: np.sum(frame == s) for s in state_labels if np.sum(frame == s) > 0}
        counts_str = ', '.join([f"{state_labels[s]}:{n}" for s, n in counts.items()])
        print(f"  t={t:02d} ({date}): {counts_str}")

    return phenology_stack
