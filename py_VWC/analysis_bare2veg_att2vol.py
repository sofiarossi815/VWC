import os
import re
import sys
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
from utils_analysis import *
from datetime import datetime
from scipy.stats import pearsonr
import seaborn as sns
import statistics

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SITO = "ApulianTav"
ANNI = [2022]
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'
RONs = ['A146', 'D124']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
version = '_V8'
flag_field_scale = 1
flag_att2vol = 0    # 1 per estrarre/leggere att2vol e fare le statistiche/istogrammi dei pixel di transizione
flag_analysis = 0

EASICROM_PATH = '/home/rossi/ApulianTav/EASICROM_LAI_forcing_2022.xlsx'
# Colori per crop nell'istogramma bare2veg
HIST_CROPS = {
    'Tomato': 'red',
    'Winter cereals': '#D4A017',   # grano (ApulianTav)
}

############################################
# ----------------- INPUTS -----------------
############################################



############################################
# ----------------- MAIN -------------------
############################################
def find_raster(filename):
    for base in [primary_path, fallback_path]:
        full = os.path.join(base, filename)
        if os.path.isfile(full):
            return full
    raise FileNotFoundError(f"File '{filename}' non trovato né in primary né in fallback")


if flag_field_scale == 1:
    for ANNO in ANNI:
        df_shape, df_raster = get_crop_data(DB_NAME, SITO, ANNO)
        print(df_raster)
        crop_shape_master = gpd.read_file(df_shape['filepath'].iloc[0])
        print(crop_shape_master['CROP'].unique())
        crop_raster = open_raster(df_raster['filepath'].iloc[0])

        if SITO == 'ApulianTav':
            crop_shape_master['AREA'] = pd.to_numeric(crop_shape_master['AREA'], errors='coerce')
            crop_shape_master = crop_shape_master[crop_shape_master['AREA'] > 10000].copy()
            crops = ['Tomato', 'Winter cereals']

            # Grano: tengo solo i campi il cui 'id' è presente in EASICROM (gli altri crop restano invariati)
            df_EASICROM = pd.read_excel(EASICROM_PATH)
            ids_easicrom = set(df_EASICROM['id'].dropna())
            is_wheat = crop_shape_master['CROP'].str.contains('Winter cereals', na=False)
            keep = ~is_wheat | crop_shape_master['id'].isin(ids_easicrom)
            print(f"Grano: {(is_wheat & keep).sum()}/{is_wheat.sum()} campi presenti in EASICROM "
                  f"(id EASICROM totali: {len(ids_easicrom)})")
            crop_shape_master = crop_shape_master[keep].copy()
        elif SITO == 'Cologne':
            crop_shape_master = crop_shape_master[crop_shape_master['AREA_HA'] > 1].copy()
            crops = ['Winter soft wheat', "Spring soft wheat", "Sugar beet"]

        field_indices, pixel_counts_dict = get_field_idx(df_raster, crop_shape_master, crop_raster)

        for RON in RONs:
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            ORBITA = match.group(1)
            TRACK = match.group(2)

            # Gestione path con fallback a livello di file
            path = f"/home/rossi/mnt/kai/soil/work/data_SR/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}"
            trasplant_path_out = f"/home/rossi/VWC/roughness{version}/{SITO}/fieldscale_mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}/"
            os.makedirs(trasplant_path_out, exist_ok=True)

            raster_bare2veg = open_raster(f"{path}/mappa_bare2veg_{SITO}_12_cycle2.tif")
            #raster_veg2bare = open_raster(f"{path}/mappa_veg2bare_{SITO}_{str(M_FINE)}_cycle1.tif")
            #raster_vol2att  = open_raster(f"{path}/mappa_vol2atten_{SITO}_{str(M_FINE)}_cycle1.tif")
            #raster_bare2veg_2c = open_raster(f"{path}/mappa_bare2veg_second_crop_{SITO}_{str(M_FINE)}.tif")

            get_field_scale_info_fast_raster(field_indices, pixel_counts_dict, crop_shape_master, raster_bare2veg, trasplant_path_out, 'bare2veg', ANNO, ORBITA, TRACK)
            #get_field_scale_info_fast_raster(field_indices, pixel_counts_dict, crop_shape_master, raster_veg2bare, trasplant_path_out, 'veg2bare', ANNO, ORBITA, TRACK)
            #get_field_scale_info_fast_raster(field_indices, pixel_counts_dict, crop_shape_master, raster_vol2att, trasplant_path_out,  'vol2att',  ANNO, ORBITA, TRACK)
            #get_field_scale_info_fast_raster(field_indices, pixel_counts_dict, crop_shape_master, raster_bare2veg_2c, trasplant_path_out,  'bare2veg_2c',  ANNO, ORBITA, TRACK)

            # bare2veg
            df_bare2veg_mean = pd.read_excel(f'{trasplant_path_out}/bare2veg_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
            df_bare2veg_mean = df_bare2veg_mean[df_bare2veg_mean["n_pixels"] > 0]
            df_bare2veg_nan = pd.read_excel(f'{trasplant_path_out}/bare2veg_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
            df_bare2veg_nan = df_bare2veg_nan[df_bare2veg_nan["n_pixels"] > 0]
            df_bare2veg_std = pd.read_excel(f'{trasplant_path_out}/bare2veg_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
            df_bare2veg_std = df_bare2veg_std[df_bare2veg_std["n_pixels"] > 0]

            # Tengo solo i campi presenti in crop_shape_master (già filtrato per EASICROM), così il risultato
            # non dipende da eventuali file fieldscale vecchi rimasti su disco
            valid_ids = set(pd.to_numeric(crop_shape_master['RASTER_ID'], errors='coerce').dropna().astype('int64'))

            def keep_valid(df, name):
                if 'RASTER_ID' not in df.columns:
                    print(f"ATTENZIONE: {name} non ha la colonna RASTER_ID (colonne: {list(df.columns)}). Filtro non applicato.")
                    return df
                return df[pd.to_numeric(df['RASTER_ID'], errors='coerce').isin(valid_ids)].copy()

            print(f"[{RON}] campi per CROP nel file bare2veg PRIMA del filtro:\n{df_bare2veg_mean['CROP'].value_counts().to_string()}")
            df_bare2veg_mean = keep_valid(df_bare2veg_mean, 'bare2veg_mean')
            df_bare2veg_nan = keep_valid(df_bare2veg_nan, 'bare2veg_nan')
            df_bare2veg_std = keep_valid(df_bare2veg_std, 'bare2veg_stds')
            print(f"[{RON}] campi per CROP DOPO il filtro:\n{df_bare2veg_mean['CROP'].value_counts().to_string()}")

            # ---- Istogramma bare2veg (media a scala di campo): pomodoro vs grano ----
            data = {c: df_bare2veg_mean.loc[df_bare2veg_mean['CROP'] == c, 'mean'].dropna().values
                    for c in HIST_CROPS}
            data = {c: v for c, v in data.items() if len(v) > 0}

            if not data:
                print(f"ATTENZIONE: nessun dato bare2veg per {list(HIST_CROPS)} ({RON}). Salto l'istogramma.")
            else:
                # bin comuni, così le barre dei due crop sono confrontabili
                bins = np.histogram_bin_edges(np.concatenate(list(data.values())), bins=30)

                fig, ax = plt.subplots(figsize=(10, 6))
                for c, v in data.items():
                    ax.hist(v, bins=bins, alpha=0.6, color=HIST_CROPS[c], edgecolor='black',
                            linewidth=1.2, label=f'{c} (n={len(v)})')

                ax.set_xlabel('bare2veg [DOY]', fontsize=16, fontweight='bold')
                ax.set_ylabel('count', fontsize=16, fontweight='bold')
                ax.set_title(f'bare2veg - {RON} - {ANNO}', fontsize=18, fontweight='bold')
                ax.tick_params(labelsize=14)
                for lab in ax.get_xticklabels() + ax.get_yticklabels():
                    lab.set_fontweight('bold')
                ax.grid(True, ls='--', alpha=0.5)
                ax.legend(prop={'size': 14, 'weight': 'bold'})
                plt.tight_layout()
                plt.show()

            # ---- att2vol (solo se flag_att2vol == 1) ----
            if flag_att2vol == 1:
                raster_att2vol = open_raster(f"{path}/mappa_att2volume_{SITO}_{str(M_FINE)}_cycle1.tif")
                get_field_scale_info_fast_raster(field_indices, pixel_counts_dict, crop_shape_master, raster_att2vol, trasplant_path_out, 'att2vol', ANNO, ORBITA, TRACK)

                df_att2vol_mean = pd.read_excel(f'{trasplant_path_out}/att2vol_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                df_att2vol_mean = df_att2vol_mean[df_att2vol_mean["n_pixels"] > 0]
                df_att2vol_nan = pd.read_excel(f'{trasplant_path_out}/att2vol_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                df_att2vol_nan = df_att2vol_nan[df_att2vol_nan["n_pixels"] > 0]
                df_att2vol_std = pd.read_excel(f'{trasplant_path_out}/att2vol_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                df_att2vol_std = df_att2vol_std[df_att2vol_std["n_pixels"] > 0]

                n_campi_att2vol = []
                media_date_att2vol = []
                std_date_att2vol = []
                perc_pix_att2vol = []

                header = f"{'CROP':<15} | {'n° campi':>15} | {'mean date att2vol':>16} | {'std date att2vol':>15} | {'% pix att2vol mean ':>15} | {'% pix att2vol std':>15}"
                print(header)
                print("-" * len(header))

                for crop in crops:
                    df_att2vol_mean_c = df_att2vol_mean[df_att2vol_mean['CROP'] == crop].copy()
                    df_att2vol_nan_c = df_att2vol_nan[df_att2vol_nan['CROP'] == crop].copy()

                    perc = 100 - ((df_att2vol_nan_c['nan'].values / df_att2vol_nan_c['n_pixels'].values) * 100)
                    n_campi = df_att2vol_mean_c.shape[0]
                    media = df_att2vol_mean_c['mean'].mean()
                    std = df_att2vol_mean_c['mean'].std()
                    perc_mean = np.mean(perc)
                    perc_std = np.std(perc)
                    print(f'{crop}')
                    print('att2vol dates')
                    print(df_att2vol_mean_c[['mean']].describe())
                    print('att2vol nans')
                    print(df_att2vol_nan_c[['nan']].describe())
                    fig, ax = plt.subplots(1, 1, figsize=[6, 6])
                    ax.hist(perc, 40)
                    ax.set_xlabel('% transition pixels', fontsize=16)
                    ax.set_ylabel('count', fontsize=16)
                    ax.set_title(f'% transition pixels {crop}', fontsize=16, fontweight='bold')
                    plt.show()

                    n_campi_att2vol.append(n_campi)
                    media_date_att2vol.append(media)
                    std_date_att2vol.append(std)
                    perc_pix_att2vol.append(perc_mean)
                    print(f"{crop:<15} | {n_campi:>15} | {media:>16.2f} | {std:>15.2f} | {perc_mean:>15.2f} | {perc_std:>15.2f}")


# Carica i dataframe
# VWC

if flag_analysis == 1:
    trasplant_path = f"/ocean/work/data_SR/VWC/roughness/{SITO}/mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}/"
    df_shape, df_raster = get_crop_data(DB_NAME, SITO, ANNO)
    crop_shape = gpd.read_file(df_shape['filepath'].iloc[0])
    df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)

    # mapping degli indici delle tabelle con le date delle acquisizioni
    df_mapping = df_vv.reset_index()[['index', 'date']]
    df_mapping['date'] = pd.to_datetime(df_mapping['date'])
    df_mapping['date'] = df_mapping['date'].dt.strftime('%d-%m-%Y')
    mapping_dict = dict(zip(df_mapping['index'], df_mapping['date'].astype(str)))
    df_mean_tr = pd.read_excel(f"{trasplant_path}/TRANSPLANT_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_mode_tr = pd.read_excel(f"{trasplant_path}/TRANSPLANT_mode_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
    df_mean_tr = df_mean_tr.dropna()
    df_mode_tr = df_mode_tr.dropna()

    unique_crops = ['Tomato']  # df_mean_tr['CROP'].unique()
    df_mean_tr['Date'] = df_mean_tr['mean'].round().astype(int).map(mapping_dict)

    # Mappiamo la moda assicurandoci che sia un intero
    df_mode_tr['Date'] = df_mode_tr['mode'].astype(int).map(mapping_dict)

    # (Opzionale) Conversione esplicita in formato datetime per facilitare le operazioni successive
    df_mean_tr['Date'] = pd.to_datetime(df_mean_tr['Date'], format='%d-%m-%Y')
    df_mode_tr['Date'] = pd.to_datetime(df_mode_tr['Date'], format='%d-%m-%Y')
    crop_mean_dates = []
    crop_mode_dates = []
    print(df_mode_tr)
    for i in range(len(unique_crops)):
        crop = unique_crops[i]
        print(crop)
        means_tr_crop = df_mean_tr[df_mean_tr['CROP'] == crop]['mean'].values
        modes_tr_crop = df_mode_tr[df_mode_tr['CROP'] == crop]['mode'].values

        fig, ax = plt.subplots(1, 2, figsize=[12, 6], layout='tight')
        ax1, ax2 = ax.flatten()
        if len(means_tr_crop) > 0:
            bins_mode = int(np.max(modes_tr_crop))
            bins_mode = max(bins_mode, 1)
            # Mean
            ax1.hist(means_tr_crop, int(np.max(means_tr_crop)))
            ax1.set_xlim([0, int(np.max(means_tr_crop))])
            ax1.set_title('Mean transplant', fontsize=18)

            # Mode
            ax2.hist(modes_tr_crop, bins=bins_mode)
            ax2.set_xlim([0, int(np.max(modes_tr_crop))])
            ax2.set_title('Mode transplant', fontsize=18)
            fig.suptitle(f'Transplant date {crop}', fontsize=20)

            for axis in [ax1, ax2]:
                # Imposta le posizioni dei tick (es. ogni 2 o 3 indici per non affollare l'asse)
                tick_positions = df_mapping['index'].values[::2]
                tick_labels = df_mapping['date'].values[::2]

                axis.set_xticks(tick_positions)
                axis.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=10)
            plt.show()

        # valori riassuntivi per crop (indici di acquisizione), usati nel DataFrame finale
        crop_mean_dates.append(np.mean(means_tr_crop) if len(means_tr_crop) > 0 else np.nan)
        crop_mode_dates.append(pd.Series(modes_tr_crop).mode().iloc[0] if len(modes_tr_crop) > 0 else np.nan)

        if crop == 'Tomato':
            print(crop_shape.columns)
            tomato_mean_tr_df = df_mean_tr[df_mean_tr['CROP'] == crop].copy()
            tomato_mode_tr_df = df_mode_tr[df_mode_tr['CROP'] == crop].copy()
            print(tomato_mode_tr_df)
            tomato_df = crop_shape[crop_shape['CROP'] == crop].copy()
            tomato_df['date_LAI'] = pd.to_datetime({'year': ANNO, 'month': tomato_df['MONTH'], 'day': tomato_df['DAY']})
            df_merged = pd.merge(tomato_mean_tr_df, tomato_mode_tr_df, on='RASTER_ID', suffixes=('_mean', '_mode'))

            # Uniamo il risultato ottenuto con il dataframe delle geometrie (tomato_df)
            tomato_check_df = pd.merge(df_merged, tomato_df, on='RASTER_ID')
            print(tomato_check_df)

            # --- Calcolo dell'errore ---
            tomato_check_df['Error_days'] = (tomato_check_df['Date_mode'] - tomato_check_df['date_LAI']).dt.days

            # Calcolo delle metriche di errore
            mae = tomato_check_df['Error_days'].abs().mean()
            rmse = np.sqrt((tomato_check_df['Error_days']**2).mean())
            bias = tomato_check_df['Error_days'].mean()

            print("\n--- Analisi Errore Pomodoro ---")
            print(f"Mean Absolute Error (MAE): {mae:.2f} giorni")
            print(f"Root Mean Square Error (RMSE): {rmse:.2f} giorni")
            print(f"Bias (Errore Medio): {bias:.2f} giorni")

    mean_crop_tr_dates = pd.DataFrame({'CROP': unique_crops, 'mean_trs': crop_mean_dates, 'mode_trs': crop_mode_dates})
