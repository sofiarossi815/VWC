import os
import re
import sys
import time
import logging
import numpy as np
from datetime import datetime
import pandas as pd
import sqlite3
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)


'''
Funzioni per le quary dei file nel database
'''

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
          AND masked = 0
          AND sens = ?
        ORDER BY date ASC
    '''
    s1_params_vh = (site, orbit, track, year, month_start, month_end, sens)
    df_vh = pd.read_sql_query(query_vh, conn, params=s1_params_vh)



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
Funzione per fare la quary sui dati SAOCOM
'''

def get_filtered_data_SAOCOM(DB_NAME, site, year, month_start, month_end, orbit, track, rl,  masked_flag, sens):
    conn = sqlite3.connect(DB_NAME)

    # Parametri comuni per le query S1
    # Ordine: site, pol, orbit, track, year, month_start, month_end, masked_flag
    sao_params = [site, orbit, track, rl, year, month_start, month_end, masked_flag, sens]

    # --- 1. DATAFRAME SENTINEL-1 VV ---
    query_vv = '''
        SELECT date, track, orbit, filepath, pol, year, month, masked, sens
        FROM S1_clipped
        WHERE site = ?
          AND pol = 'vv'
          AND orbit = ?
          AND track = ?
          AND rl = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND masked = ?
          AND sens = ?
        ORDER BY date ASC
    '''
    df_vv = pd.read_sql_query(query_vv, conn, params=sao_params)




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
    for df in [df_vv,  df_SSM]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_vv, df_SSM, df_shape, df_raster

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
Funzione per fare una quary dei dati per il masking soil attenuated/volume
'''

def get_alpha2_decorr_data(DB_NAME, site, year, month_start, month_end, orbit, track, sens):
    conn = sqlite3.connect(DB_NAME)

    # Parametri comuni per le query S1
    # Ordine: site, pol, orbit, track, year, month_start, month_end, sens
    s1_params = [site, orbit, track, year, month_start, month_end, sens]

    # --- 1. DATAFRAME SENTINEL-1 alpha2 decorrelated ---
    query_alpha2 = '''
        SELECT date, track, orbit, filepath, pol, year, month, sens
        FROM alpha2_decorr
        WHERE site = ?
          AND pol = 'vv'
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND sens = ?
        ORDER BY date ASC
    '''
    df_alpha2 = pd.read_sql_query(query_alpha2, conn, params=s1_params)
    for df in [df_alpha2]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_alpha2

'''
Funzione per fare una quary delle mappe di VWC calcolate
'''
def get_VWC_data(DB_NAME, site, year, month_start, month_end, orbit, track, bpp, sens, V, type):
    conn = sqlite3.connect(DB_NAME)

    vwc_params = [site, orbit, track, year, month_start, month_end, bpp, sens, V, type]

    # --- 1. DATAFRAME SENTINEL-1 VH masked ---
    query_vwc = '''
        SELECT date, track, orbit, filepath, year, month, sens, bpp, vers
        FROM VWC_clipped
        WHERE site = ?
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND bpp = ?
          AND sens = ?
          AND vers = ?
          AND type = ?
        ORDER BY date ASC
    '''
    print(vwc_params)
    df_vwc = pd.read_sql_query(query_vwc, conn, params=vwc_params)
    for df in [df_vwc]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_vwc


'''
Funzione per fare una quary delle mappe di VWC calcolate da dati ottici
'''
def get_VWC_optical_data(DB_NAME, site, year, month_start, month_end, orbit, track, method, crop):
    conn = sqlite3.connect(DB_NAME)

    vwc_params = [site, orbit, track, year, month_start, month_end, crop, method]

    # --- 1. DATAFRAME SENTINEL-1 VH masked ---
    query_vwc = '''
        SELECT date, track, orbit, filepath, year, month, crop, method
        FROM VWC_opt_clipped
        WHERE site = ?
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND crop = ?
          AND method = ?
        ORDER BY date ASC
    '''
    df_vwc = pd.read_sql_query(query_vwc, conn, params=vwc_params)
    for df in [df_vwc]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_vwc


'''
Funzione per fare una quary delle mappe di NDVI
'''
def get_NDVI_data(DB_NAME, site, year, month_start, month_end, orbit=None, track=None, sens= None):
    conn = sqlite3.connect(DB_NAME)

    query_ndvi = '''
        SELECT date, track, orbit, filepath, year, month, sens
        FROM NDVI_clipped
        WHERE site = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND sens = ?
    '''
    ndvi_params = [site, year, month_start, month_end, sens]

    # filtri opzionali: aggiunti solo se il valore è specificato
    if orbit is not None:
        query_ndvi += ' AND orbit = ?'
        ndvi_params.append(orbit)
    if track is not None:
        query_ndvi += ' AND track = ?'
        ndvi_params.append(track)

    query_ndvi += ' ORDER BY date ASC'

    try:
        df_ndvi = pd.read_sql_query(query_ndvi, conn, params=ndvi_params)
    finally:
        conn.close()

    if not df_ndvi.empty:
        df_ndvi['date'] = pd.to_datetime(df_ndvi['date'], format='%Y%m%d')

    return df_ndvi

'''
Funzione per la quari dey rapporti vh/vv
'''

def get_VHVV_data(DB_NAME, site, year, month_start, month_end, orbit, track, masked_flag, sens):
    conn = sqlite3.connect(DB_NAME)

    # Parametri comuni per le query S1
    # Ordine: site, pol, orbit, track, year, month_start, month_end, masked_flag
    s1_params = [site, orbit, track, year, month_start, month_end, masked_flag, sens]


    query = '''
        SELECT date, track, orbit, filepath, pol, year, month, masked, sens
        FROM S1_clipped
        WHERE site = ?
          AND pol = 'vhvv'
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND masked = ?
          AND sens = ?
        ORDER BY date ASC
    '''
    df_vhvv = pd.read_sql_query(query, conn, params=s1_params)
    for df in [df_vhvv]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
    print(df_vhvv['masked'])

    return df_vhvv

