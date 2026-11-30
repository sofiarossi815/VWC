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
from scipy.stats import linregress, gaussian_kde, pearsonr, spearmanr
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
import seaborn as sns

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


if SITO == 'ApulianTav':
    ORBIT_S2 = "U"
    TRACK_S2 = "0"
    crops =['Winter cereals', 'Tomato']
    bpp_list = [0.1, 0.12]
    RONs = ['A146','D124']
elif SITO == 'Cologne':
    ORBIT_S2 = "T31UGS"
    TRACK_S2 = "008"
    bpp_list = [0.1, 0.12, 0.14]
    RONs = ['A88','D139','D37']
    crops =['Winter soft wheat','Spring soft wheat','Winter barley', 'Sugar beet', 'Potatoes']

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

V = 8
version = '_V8'
TYPE = 'merged'
CROP = "all"
METHOD = "Val"


def get_stats(df_mean_VWC, filename):
    col_to_excl = ['RASTER_ID', 'CROP', 'n_pixels', 'id']
    col_to_excl_presenti = [c for c in col_to_excl if c in df_mean_VWC.columns]
    col_VWC = df_mean_VWC.columns.drop(col_to_excl_presenti)
    if not df_mean_VWC.empty:
        # Statistiche standard riga per riga (per ogni campo)
        stats = df_mean_VWC[col_VWC].agg(['mean', 'std', 'min', 'max'], axis=1)

        # Maschera per righe interamente NaN (idxmax/idxmin non le accettano)
        mask_all_na = df_mean_VWC[col_VWC].isna().all(axis=1)

        peak_date_str = pd.Series(index=df_mean_VWC.index, dtype=object)
        min_date_str = pd.Series(index=df_mean_VWC.index, dtype=object)

        peak_date_str.loc[~mask_all_na] = df_mean_VWC.loc[~mask_all_na, col_VWC].idxmax(axis=1)
        min_date_str.loc[~mask_all_na] = df_mean_VWC.loc[~mask_all_na, col_VWC].idxmin(axis=1)

        peak_dates_dt = pd.to_datetime(peak_date_str, format='%Y%m%d', errors='coerce')
        min_dates_dt = pd.to_datetime(min_date_str, format='%Y%m%d', errors='coerce')

        stats['peak_date'] = peak_date_str
        stats['peak_doy'] = peak_dates_dt.dt.dayofyear
        stats['min_date'] = min_date_str
        stats['min_doy'] = min_dates_dt.dt.dayofyear

        # --- Prima data in cui VWC > 0 (per ogni campo) ---
        def prima_data_positiva(row):
            positivi = row[row > 0]
            return positivi.index[0] if not positivi.empty else pd.NA

        first_pos_date_str = df_mean_VWC[col_VWC].apply(prima_data_positiva, axis=1)
        first_pos_dates_dt = pd.to_datetime(first_pos_date_str, format='%Y%m%d', errors='coerce')
        stats['first_positive_date'] = first_pos_date_str
        stats['first_positive_doy'] = first_pos_dates_dt.dt.dayofyear

        col_escluse = df_mean_VWC.columns.drop(col_VWC)
        df_completo = df_mean_VWC[col_escluse].join(stats)
        df_completo.to_excel(f'/home/rossi/VWC/{SITO}/stats_{filename}')

        # --- Media e deviazione standard del DOY di picco su tutti i campi ---
        mean_doy = stats['peak_doy'].mean()
        std_doy = stats['peak_doy'].std()

        # anno_rif: prendi il primo anno valido, non semplicemente .iloc[0]
        # (che potrebbe essere NaT se il primo campo ha righe tutte-NaN)
        anno_rif_series = peak_dates_dt.dt.year.dropna()
        if anno_rif_series.empty:
            print("Avviso: nessuna data di picco valida trovata, impossibile calcolare mean_peak_date.")
            return df_completo, mean_doy, std_doy
        anno_rif = anno_rif_series.iloc[0]

        mean_peak_date = pd.Timestamp(f'{int(anno_rif)}-01-01') + pd.Timedelta(days=mean_doy - 1)
        print(f"DOY medio del picco: {mean_doy:.1f} (± {std_doy:.1f} giorni) -> {mean_peak_date.date()}")
        return df_completo, mean_doy, std_doy
    else:
        print("Avviso: il DataFrame 'df_mean_VWC' è vuoto in questa fase dell'esecuzione.")
        return None, None, None




############################################
# ----------------- INPUTS -----------------
############################################
for ANNO in ANNI:
    print(ANNO)
    # Importo i raster e gli shapefile dei crop
    df_shape, df_raster = get_crop_data(DB_NAME, SITO, ANNO)
    crop_shape_master = gpd.read_file(df_shape['filepath'].iloc[0])
    #crop_shape_master = gpd.read_file('/home/rossi/ApulianTav/shapefiles/landuse_upd_2022.shp')
    print(crop_shape_master['CROP'].unique())
    crop_raster = open_raster(df_raster['filepath'].iloc[0])

    #crop_raster = open_raster('/home/rossi/ApulianTav/rasters/landuse_upd_2022.tif')
    print(crop_shape_master.head)
    for crop in crops:
        crop_for_filenames = crop.replace(" ", "_")
        # -------------- Select fields ------------------------
        crop_shape = crop_shape_master[crop_shape_master['CROP'].str.contains(crop)].copy()
        #crop_shape = crop_shape[crop_shape['MONTH']<=6].copy()
        if SITO == 'ApulianTav':
            crop_shape['area'] = pd.to_numeric(crop_shape['AREA'], errors='coerce')
            crop_shape = crop_shape[crop_shape['AREA']>10000].copy()
            crop_shape_clean = crop_shape.dropna(subset=['id'])
            print(crop_shape.columns)
            id_to_raster = dict(zip(crop_shape_clean['id'], crop_shape_clean['RASTER_ID']))
            if crop == 'Winter cereals':
                crop_shape = crop_shape_clean

            print(id_to_raster)

            #df_EASICROM = pd.read_excel(f'/ocean/work/data_SR/{SITO}/EASICROM_{ANNO}.xlsx')
            df_EASICROM = pd.read_excel(f'/home/rossi/ApulianTav/EASICROM_LAI_forcing_2022.xlsx')
            df_EASICROM['RASTER_ID'] = df_EASICROM['id'].map(id_to_raster)
            print(df_EASICROM[['RASTER_ID', 'id']])
        elif SITO == 'Cologne':
            crop_shape = crop_shape[crop_shape['AREA_HA']>1].copy()
        # Random extraction of some fields
        #if crop_shape.shape[0]>300:
        #    crop_shape = crop_shape.sample(n = int(np.round(0.5*crop_shape.shape[0])))

        field_indices, pixel_counts_dict = get_field_idx(df_raster, crop_shape, crop_raster)

        df_VWC_opt = get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBIT_S2, TRACK_S2, METHOD, CROP)
        vwc_opt_stack = load_stack_from_df(df_VWC_opt, "VWC_opt")
        print(df_VWC_opt['date'].values)
        dir_vwc_opt_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vwc_opt'
        os.makedirs(dir_vwc_opt_fieldscale, exist_ok = True)
        get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vwc_opt_stack,   dir_vwc_opt_fieldscale, f'VWC_opt_{crop_for_filenames}', ANNO, ORBIT_S2, TRACK_S2)




        for RON in RONs:
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            ORBITA = match.group(1)
            TRACK = match.group(2)
            print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
            #if crop == 'Winter cereals':
                #df_bare2veg_mean = pd.read_excel(f'/home/rossi/VWC/roughness{version}/{SITO}/fieldscale_mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}/bare2veg_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                #df_bare2veg_mean =df_bare2veg_mean[df_bare2veg_mean['RASTER_ID'].isin(crop_shape_clean['RASTER_ID'].values)]
                #df_bare2veg_mean.to_excel(f'/home/rossi/VWC/roughness{version}/{SITO}/fieldscale_mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}/bare2veg_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')



            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
            df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
            df_vh_masked =  get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, 1, SENS)
            # Estraggo gli indici dei pixel relativi ai campi

            vh_stack = load_stack_from_df(df_vh, "VH")
            vv_stack = load_stack_from_df(df_vv, "VV")
            vhvv_stack = vh_stack/vv_stack
            masked_vh_stack = load_stack_from_df(df_vh_masked,'Mask')
            ssm_stack = load_stack_from_df(df_SSM, "SSM")
            ndvi_stack = load_stack_from_df(df_ndvi, "NDVI")



            dir_vv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vv'
            os.makedirs(dir_vv_fieldscale, exist_ok = True)
            dir_vh_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vh'
            os.makedirs(dir_vh_fieldscale, exist_ok = True)
            dir_vhvv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vhvv'
            os.makedirs(dir_vhvv_fieldscale, exist_ok = True)
            dir_ssm_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ssm'
            os.makedirs(dir_ssm_fieldscale, exist_ok = True)
            dir_mask_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_mask'
            os.makedirs(dir_mask_fieldscale, exist_ok = True)
            dir_ndvi_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ndvi'
            os.makedirs(dir_ndvi_fieldscale, exist_ok = True)
            dir_ndvi_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ndvi'
            os.makedirs(dir_ndvi_fieldscale, exist_ok = True)
            trasplant_path = f"/home/rossi/VWC/roughness{version}/{SITO}/fieldscale_mappe_per_VWC_{ANNO}_{SENS}_{ORBITA}{TRACK}/"

            '''df_bare2veg = pd.read_excel(f'{trasplant_path}bare2veg_mode_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
            df_veg2bare = pd.read_excel(f'{trasplant_path}veg2bare_mode_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
            id_crop = crop_shape['RASTER_ID'].values
            df_bare2veg_filt = df_bare2veg[df_bare2veg['RASTER_ID'].isin(id_crop)].copy()
            dict_bare2veg = (df_bare2veg_filt.groupby('mode')['RASTER_ID'].apply(list).to_dict())
            print(dict_bare2veg)
            df_veg2bare_filt = df_veg2bare[df_veg2bare['RASTER_ID'].isin(id_crop)].copy()
            dict_veg2bare = (df_veg2bare_filt.groupby('mode')['RASTER_ID'].apply(list).to_dict())'''


            get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vhvv_stack, dir_vhvv_fieldscale, f'VHVV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vh_stack, dir_vh_fieldscale, f'VH_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vv_stack, dir_vv_fieldscale, f'VV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, ssm_stack, dir_ssm_fieldscale, f'SSM_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, ndvi_stack, dir_ndvi_fieldscale, f'NDVI_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, masked_vh_stack, dir_mask_fieldscale, f'MASK_{crop_for_filenames}', ANNO, ORBITA, TRACK)


            for bpp in bpp_list:
                print(bpp)

                df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, TYPE)

                VWC_stack = load_stack_from_df(df_VWC, "VWC")
                dir_vwc_fieldscale = f'/home/rossi/VWC/output_VWC{version}/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}'
                os.makedirs(dir_vwc_fieldscale, exist_ok = True)
                get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, VWC_stack, dir_vwc_fieldscale, f'VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}', ANNO, ORBITA, TRACK)

                #Carica i dataframe
                # VWC
                print(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_mean_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                print(df_mean_VWC)

                # VWC S2
                df_mean_VWC_opt = pd.read_excel(f"{dir_vwc_opt_fieldscale}/VWC_opt_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")
                df_stds_VWC_opt = pd.read_excel(f"{dir_vwc_opt_fieldscale}/VWC_opt_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")
                df_nan_VWC_opt = pd.read_excel(f"{dir_vwc_opt_fieldscale}/VWC_opt_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")
                df_invalid_VWC_opt = pd.read_excel(f"{dir_vwc_opt_fieldscale}/VWC_opt_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")
                print(df_mean_VWC_opt)

                # VV
                df_mean_VV = pd.read_excel(f"{dir_vv_fieldscale}/VV_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VV = pd.read_excel(f"{dir_vv_fieldscale}/VV_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VV = pd.read_excel(f"{dir_vv_fieldscale}/VV_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VV = pd.read_excel(f"{dir_vv_fieldscale}/VV_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                # VH/VV
                df_mean_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                # VH
                df_mean_VH = pd.read_excel(f"{dir_vh_fieldscale}/VH_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VH = pd.read_excel(f"{dir_vh_fieldscale}/VH_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VH = pd.read_excel(f"{dir_vh_fieldscale}/VH_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VH = pd.read_excel(f"{dir_vh_fieldscale}/VH_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                # SSM
                df_mean_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                # NDVI
                df_mean_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                # mask
                #df_mean_mask = pd.read_excel(f"{dir_mask_fieldscale}/mask_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                #df_stds_mask = pd.read_excel(f"{dir_mask_fieldscale}/mask_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                #df_nan_mask = pd.read_excel(f"{dir_mask_fieldscale}/mask_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                #df_invalid_mask = pd.read_excel(f"{dir_mask_fieldscale}/mask_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                ############################################
                # ----------------- MAIN -------------------
                ############################################
                sns.set_theme(style="whitegrid")
                df_pixels = df_mean_VV[['RASTER_ID', 'n_pixels']].copy()

                # Lista di tutti i dataframe da processare
                dataframes = {
                    "VWC_mean": df_mean_VWC,
                    "VWC_std": df_stds_VWC,
                    "VV": df_mean_VV,
                    "VHVV": df_mean_VHVV,
                    "SSM": df_mean_SSM,
                    "VWC_opt": df_mean_VWC_opt,
                    "VH": df_mean_VH
                }

                final_dfs = {}

                for name, df in dataframes.items():
                    # A. Rimuoviamo colonne "Unnamed" se presenti per evitare il KeyError
                    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

                    # B. Se n_pixels non c'è, facciamo il merge
                    if 'n_pixels' not in df.columns:
                        df = df.merge(df_pixels, on='RASTER_ID', how='left')

                    # C. Applichiamo i filtri (Cereal invernali e n_pixel > 5)

                    df = df[df['n_pixels'] > 5]

                    # D. Ordiniamo le colonne
                    # Identifichiamo le colonne data (stringhe di 8 cifre)
                    date_cols = sorted([c for c in df.columns if c.isdigit() and len(c) == 8])
                    cols_base = ['RASTER_ID', 'CROP']

                    # Ricostruiamo l'ordine: Base + Date + Pixel
                    new_order = cols_base + date_cols + ['n_pixels']

                    # Selezioniamo solo le colonne che esistono effettivamente
                    final_dfs[name] = df[[c for c in new_order if c in df.columns]]

                # 2. Riaggiorniamo le variabili originali
                df_mean_VWC = final_dfs["VWC_mean"]
                df_stds_VWC = final_dfs["VWC_std"]
                df_mean_VV = final_dfs["VV"]
                df_mean_VHVV = final_dfs["VHVV"]
                df_mean_SSM = final_dfs["SSM"]
                df_mean_VWC_opt = final_dfs["VWC_opt"]
                df_mean_VH = final_dfs["VH"]



                risultati_ssm = []
                risultati_avanzati = []
                mese_inizio = 1
                mese_fine = 7

                date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
                date_cols_array = np.array(date_cols_filtered)

                plot_dir = f'/home/rossi/VWC/{SITO}/plots_{ANNO}_{ORBITA}{TRACK}{version}'
                os.makedirs(plot_dir, exist_ok = True)

                get_stats(df_mean_VWC, f'VWC_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VWC, param = 'VWC', out_dir = f'{plot_dir}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}{version}.html')
                get_stats(df_mean_VWC_opt, f'VWC_opt_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VWC_opt, param = 'VWC_opt', out_dir = f'{plot_dir}/VWC_opt_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.html',connect_gaps = True)
                get_stats(df_mean_VH, f'VH_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VH, param = 'VH', out_dir = f'{plot_dir}/VH_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                get_stats(df_mean_VHVV, f'VHVV_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VHVV, param = 'VHVV', out_dir = f'{plot_dir}/VHVV_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                get_stats(df_mean_SSM, f'SSM_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_SSM, param = 'SSM', out_dir = f'{plot_dir}/SSM_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                create_interactive_plot(df_mean_NDVI, param = 'NDVI', out_dir = f'{plot_dir}/NDVI_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')

                # Violin plots
                create_violin_plot(df_mean_VH, param = 'VH' ,crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir = f'{plot_dir}/VH_violin_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                create_violin_plot(df_mean_VHVV, param = 'VHVV',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir = f'{plot_dir}/VHVV_violin_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')

                # Violin plot VWC
                '''fig_viol = create_violin_plot(df_mean_VWC, param = 'VWC',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir = f'{plot_dir}/VWC_violin_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                # Holdon dei plot raggruppando i crop sulla base della data bare2veg
                for data, raster_ids in dict_bare2veg.items():
                    raster_ids_str = [str(r) for r in raster_ids]
                    df_mean_VWC_data = df_mean_VWC[df_mean_VWC['RASTER_ID'].isin(raster_ids_str)].copy()
                    print(df_mean_VWC_data)
                    create_interactive_plot(df_mean_VWC_data, param= f'VWC_{data}_bare2veg_N_{len(raster_ids)}', out_dir=f'{plot_dir}/VWC_{data}_bare2veg_{crop_for_filenames}_veg2bare_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')'''
                    #hold_on_violin_plot(fig_viol, df_mean_VWC_data, param= f'VWC_{data}_bare2veg_N_{len(raster_ids)}',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir=f'{plot_dir}/VWC_violin_{crop_for_filenames}_veg2bare_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                # Holdon dei plot raggruppando i crop sulla base della data veg2bare
                #fig_viol_veg2bare = create_violin_plot(df_mean_VWC, param = 'VWC',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir = f'{plot_dir}/VWC_violin_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                # Holdon dei plot raggruppando i crop sulla base della data bare2veg
                '''for data, raster_ids in dict_veg2bare.items():
                    raster_ids_str = [str(r) for r in raster_ids]
                    df_mean_VWC_data = df_mean_VWC[df_mean_VWC['RASTER_ID'].isin(raster_ids_str)].copy()
                    print(df_mean_VWC_data)
                    create_interactive_plot(df_mean_VWC_data, param= f'VWC_{data}_veg2bare_N_{len(raster_ids)}', out_dir=f'{plot_dir}/VWC_{data}_veg2bare_{crop_for_filenames}_veg2bare_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                    #hold_on_violin_plot(fig_viol_veg2bare, df_mean_VWC_data, param= f'VWC_{data}_veg2bare_N_{len(raster_ids)}',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir=f'{plot_dir}/VWC_violin_{crop_for_filenames}_bare2veg_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')'''


                #fig_viol = create_violin_plot(df_mean_VWC_opt, param='VWC_opt',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir=f'{plot_dir}/VWC_violin_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                try:
                    fig_viol = create_violin_plot(df_mean_VWC_opt, param='VWC_opt', crop=crop, RON=RON, bpp=bpp, anno=ANNO, out_dir=f'{plot_dir}/VWC_violin_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                except Exception as e:
                    import traceback
                    print(f"ERRORE in create_violin_plot per VWC_opt: {e}")
                    traceback.print_exc()
                    fig_viol = None
                if crop == 'Winter cereals':
                    df_EASICROM = df_EASICROM.dropna(subset=['RASTER_ID'])
                    df_EASICROM['RASTER_ID'] = df_EASICROM['RASTER_ID'].astype('int64').astype(str)
                    ids_used = df_mean_VWC['RASTER_ID'].astype('int64').astype(str).values
                    df_EASICROM = df_EASICROM[df_EASICROM['RASTER_ID'].isin(ids_used)]
                    print(df_EASICROM)
                    hold_on_violin_plot(fig_viol, df_EASICROM, param='VWC_EASICROM',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir=f'{plot_dir}/VWC_violin_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}_EASICROM_LAI_FORCING.html')







                ############################################
                # ------------ PROXY FROM NDWI -------------
                ############################################


                df_interp, date_cols = interpolate_vwc_dates(df_mean_VWC, df_mean_VWC_opt)

                df_mean_VWC_melt = df_mean_VWC.melt(id_vars=['RASTER_ID'], value_vars=date_cols,                 var_name='Date', value_name=f'VWC_{ORBITA}{TRACK}')
                df_interp_melt = df_interp.melt(id_vars=['RASTER_ID'], value_vars=date_cols, var_name='Date', value_name=f'VWC_{ORBIT_S2}{TRACK_S2}')

                # Unione dei due dataset appaiando RASTER_ID e Data
                # MODIFICA QUI: Utilizzo del nuovo nome df_mean_VWC_melt
                merged_df = pd.merge(df_mean_VWC_melt, df_interp_melt, on=['RASTER_ID', 'Date'])

                # Rimozione dei valori nulli per il grafico
                merged_df = merged_df.dropna(subset=[f'VWC_{ORBITA}{TRACK}', f'VWC_{ORBIT_S2}{TRACK_S2}'])

                # Generazione della figura
                fig, ax = plt.subplots(figsize=(10, 8))
                raster_ids = merged_df['RASTER_ID'].unique()

                # Creazione di una palette di colori per i diversi campi
                colors = plt.cm.tab20(np.linspace(0, 1, min(len(raster_ids), 20)))

                # Disegno dei punti per ogni singolo RASTER_ID
                for i, r_id in enumerate(raster_ids):

                    subset = merged_df[merged_df['RASTER_ID'] == r_id]
                    color_idx = i % 20 # Ripetizione dei colori se i campi sono > 20
                    ax.scatter(subset[f'VWC_{ORBITA}{TRACK}'], subset[f'VWC_{ORBIT_S2}{TRACK_S2}'], label=f"ID: {r_id}", alpha=0.7, color=colors[color_idx])

                # Aggiunta della linea di perfetta concordanza 1:1
                min_val = min(merged_df[f'VWC_{ORBITA}{TRACK}'].min(), merged_df[f'VWC_{ORBIT_S2}{TRACK_S2}'].min())
                max_val = max(merged_df[f'VWC_{ORBITA}{TRACK}'].max(), merged_df[f'VWC_{ORBIT_S2}{TRACK_S2}'].max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Linea 1:1')

                # Formattazione
                ax.set_xlabel(f'VWC - Sensore 1 ({ORBITA}{TRACK})')
                ax.set_ylabel(f'VWC Interpolato - Sensore 2 (VWC_{ORBIT_S2}{TRACK_S2})')
                ax.set_title('Confronto VWC per RASTER_ID (Scatter Plot)')
                ax.grid(True, linestyle='--', alpha=0.5)

                plt.tight_layout()
                print(merged_df)


                # --- DENSITY PLOT CON REGRESSIONE ---
                x = pd.to_numeric(merged_df[f'VWC_{ORBIT_S2}{TRACK_S2}'], errors='coerce').values.astype(np.float64)
                y = pd.to_numeric(merged_df[f'VWC_{ORBITA}{TRACK}'], errors='coerce').values.astype(np.float64)

                mask_valid = np.isfinite(x) & np.isfinite(y)
                x = x[mask_valid]
                y = y[mask_valid]

                fig2, ax2 = plt.subplots(figsize=(10, 8))

                # --- Calcolo densità come conteggio (histogram 2D) ---
                n_bins = 100  # risoluzione della griglia, aumenta per più dettaglio

                counts, x_edges, y_edges = np.histogram2d(x, y, bins=n_bins)

                # Trova il bin di appartenenza di ogni punto
                x_idx = np.clip(np.searchsorted(x_edges, x) - 1, 0, n_bins - 1)
                y_idx = np.clip(np.searchsorted(y_edges, y) - 1, 0, n_bins - 1)
                point_counts = counts[x_idx, y_idx]  # conteggio del bin per ogni punto

                # Ordina per conteggio crescente (punti più densi sopra)
                sort_idx = np.argsort(point_counts)
                x_sorted = x[sort_idx]
                y_sorted = y[sort_idx]
                counts_sorted = point_counts[sort_idx]

                # Scatter colorato per conteggio
                sc = ax2.scatter(x_sorted, y_sorted, c=counts_sorted, s=10, cmap='viridis', alpha=0.7, linewidths=0)
                plt.colorbar(sc, ax=ax2, label='Conteggio punti')


                # --- Linea 1:1 ---
                min_val = min(x.min(), y.min())
                max_val = max(x.max(), y.max())
                ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1.5, label='1:1')

                # --- Regressione lineare preliminare ---
                slope0, intercept0, _, _, _ = linregress(x, y)
                residuals0 = y - (slope0 * x + intercept0)

                # --- Filtro outlier: rimuove i punti con residuo > ±2s ---
                sigma = np.std(residuals0)
                mask_inliers = np.abs(residuals0) <= 2 * sigma
                x_fit_data = x[mask_inliers]
                y_fit_data = y[mask_inliers]
                n_removed = np.sum(~mask_inliers)
                # Scatter outlier con X rossa
                mask_outliers = ~mask_inliers
                ax2.scatter(x[mask_outliers], y[mask_outliers],
                            marker='x', color='red', s=40, linewidths=1.2,
                            label=f'Outlier ({n_removed})', zorder=5)

                # --- Regressione finale sugli inlier ---
                slope, intercept, r_value, p_value, std_err = linregress(x_fit_data, y_fit_data)
                x_fit = np.array([min_val, max_val])
                y_fit = slope * x_fit + intercept
                r_spear, p_spear = spearmanr(x_fit_data, y_fit_data)
                ax2.plot(x_fit, y_fit, 'k-', lw=2.5, label=f'Regressione (slope={slope:.2f})')

                # --- Metriche ---
                residuals = y_fit_data - (slope * x_fit_data + intercept)
                rmse = np.sqrt(np.mean(residuals**2))
                bias = np.mean(y - x)
                ubrmse = np.sqrt(rmse**2 - bias**2)

                stats_text = (
                    f'$R$ = {r_value:.2f}\n'
                    f'$R_s$ = {r_spear:.2f}\n'
                    f'RMSE = {rmse:.2f}\n'
                    f'Bias = {bias:.2f}\n'
                    f'ubRMSE = {ubrmse:.2f}\n'
                    f'slope = {slope:.2f}\n'
                    f'intercept = {intercept:.2f}\n'
                    f'N = {len(x_fit_data)} ({n_removed} outlier rimossi)')

                ax2.text(0.95, 0.2,stats_text, transform=ax2.transAxes,
                         fontsize=14, verticalalignment='bottom', horizontalalignment='right',
                         bbox=dict(boxstyle='round', facecolor='white', alpha=1))

                ax2.set_xlabel(f'VWC Ottico - Sensore 2 ({ORBIT_S2}{TRACK_S2})')
                ax2.set_ylabel(f'VWC SAR - Sensore 1 ({ORBITA}{TRACK})')
                ax2.set_title('Density Plot VWC con Regressione Lineare (tutti i campi)')
                ax2.legend(loc='lower right')
                ax2.legend(loc='lower right')
                ax2.grid(True, linestyle='--', alpha=0.3)
                plt.tight_layout()
                fig2.savefig(f'{plot_dir}/regression_{crop_for_filenames}_bpp_{bpp}_{TYPE}_{ORBITA}{TRACK}_{ORBIT_S2}{TRACK_S2}.png')
                plt.show()

                ############################################
                # --------------- EASICROM -----------------
                ############################################

                if crop == 'Winter cereals':
                    # Assumendo di aver già eseguito la funzione interpolate_vwc_dates
                    df_interp_EASICROM, date_cols_EASICROM = interpolate_vwc_dates(df_mean_VWC, df_EASICROM)
                    get_stats(df_EASICROM, f'VWC_EASICROM_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')

                    df_mean_VWC_melt_EASICROM = df_mean_VWC.melt(id_vars=['RASTER_ID'], value_vars=date_cols_EASICROM, var_name='Date', value_name=f'VWC_{ORBITA}{TRACK}')
                    df_interp_EASICROM_melt = df_interp_EASICROM.melt(id_vars=['RASTER_ID'], value_vars=date_cols_EASICROM, var_name='Date', value_name=f'VWC_EASICROM')
                    print("df_mean_VWC_melt_EASICROM:")
                    print(df_mean_VWC_melt_EASICROM[['RASTER_ID', 'Date']].head())
                    print(df_mean_VWC_melt_EASICROM.dtypes)

                    print("\ndf_interp_EASICROM_melt:")
                    print(df_interp_EASICROM_melt[['RASTER_ID', 'Date']].head())
                    print(df_interp_EASICROM_melt.dtypes)

                    # Controlla se ci sono RASTER_ID in comune
                    ids_vwc = set(df_mean_VWC_melt_EASICROM['RASTER_ID'].unique())
                    ids_eas = set(df_interp_EASICROM_melt['RASTER_ID'].unique())
                    print(f"\nRASTER_ID in comune: {ids_vwc & ids_eas}")
                    print(f"Solo in VWC: {ids_vwc - ids_eas}")
                    print(f"Solo in EASICROM: {ids_eas - ids_vwc}")

                    # Controlla se ci sono Date in comune
                    dates_vwc = set(df_mean_VWC_melt_EASICROM['Date'].unique())
                    dates_eas = set(df_interp_EASICROM_melt['Date'].unique())
                    print(f"\nDate in comune: {dates_vwc & dates_eas}")

                    # Unione dei due dataset appaiando RASTER_ID e Data
                    # MODIFICA QUI: Utilizzo del nuovo nome df_mean_VWC_melt_EASICROM

                    print("Date RAW in df_mean_VWC_melt_EASICROM:")
                    print(df_mean_VWC_melt_EASICROM['Date'].values[:5])
                    print(df_mean_VWC_melt_EASICROM['Date'].dtype)

                    print("\nDate RAW in df_interp_EASICROM_melt:")
                    print(df_interp_EASICROM_melt['Date'].values[:5])
                    print(df_interp_EASICROM_melt['Date'].dtype)

                    def normalize_date_col(df, col='Date'):
                        df[col] = pd.to_datetime(df[col]).dt.strftime('%Y%m%d')
                        return df

                    df_mean_VWC_melt_EASICROM = normalize_date_col(df_mean_VWC_melt_EASICROM)
                    df_interp_EASICROM_melt   = normalize_date_col(df_interp_EASICROM_melt)
                    merged_df_EASICROM = pd.merge(df_mean_VWC_melt_EASICROM, df_interp_EASICROM_melt, on=['RASTER_ID', 'Date'])

                    # Rimozione dei valori nulli per il grafico
                    merged_df_EASICROM = merged_df_EASICROM.dropna(subset=[f'VWC_{ORBITA}{TRACK}', f'VWC_EASICROM'])

                    # Generazione della figura
                    fig, ax = plt.subplots(figsize=(6, 8))
                    raster_ids = merged_df_EASICROM['RASTER_ID'].unique()

                    # Creazione di una palette di colori per i diversi campi
                    colors = plt.cm.tab20(np.linspace(0, 1, min(len(raster_ids), 20)))

                    # Disegno dei punti per ogni singolo RASTER_ID
                    for i, r_id in enumerate(raster_ids):
                        subset = merged_df_EASICROM[merged_df_EASICROM['RASTER_ID'] == r_id]
                        color_idx = i % 20 # Ripetizione dei colori se i campi sono > 20
                        ax.scatter(subset[f'VWC_{ORBITA}{TRACK}'], subset[f'VWC_EASICROM'], label=f"ID: {r_id}", alpha=0.7, color=colors[color_idx])

                    # Aggiunta della linea di perfetta concordanza 1:1
                    min_val = min(merged_df_EASICROM[f'VWC_{ORBITA}{TRACK}'].min(), merged_df_EASICROM[f'VWC_EASICROM'].min())
                    max_val = max(merged_df_EASICROM[f'VWC_{ORBITA}{TRACK}'].max(), merged_df_EASICROM[f'VWC_EASICROM'].max())
                    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Linea 1:1')

                    # Formattazione
                    ax.set_xlabel(f'VWC - Sensore 1 ({ORBITA}{TRACK})')
                    ax.set_ylabel(f'VWC Interpolato - Sensore 2 (VWC_{ORBIT_S2}{TRACK_S2})')
                    ax.set_title('Confronto VWC per RASTER_ID (Scatter Plot)')
                    ax.grid(True, linestyle='--', alpha=0.5)

                    plt.tight_layout()
                    print(merged_df_EASICROM)


                    # --- DENSITY PLOT CON REGRESSIONE ---
                    x = pd.to_numeric(merged_df_EASICROM[f'VWC_EASICROM'], errors='coerce').values.astype(np.float64)
                    y = pd.to_numeric(merged_df_EASICROM[f'VWC_{ORBITA}{TRACK}'], errors='coerce').values.astype(np.float64)

                    mask_valid = np.isfinite(x) & np.isfinite(y)
                    x = x[mask_valid]
                    y = y[mask_valid]

                    fig2, ax2 = plt.subplots(figsize=(10, 8))

                    # --- Calcolo densità come conteggio (histogram 2D) ---
                    n_bins = 100  # risoluzione della griglia, aumenta per più dettaglio

                    counts, x_edges, y_edges = np.histogram2d(x, y, bins=n_bins)

                    # Trova il bin di appartenenza di ogni punto
                    x_idx = np.clip(np.searchsorted(x_edges, x) - 1, 0, n_bins - 1)
                    y_idx = np.clip(np.searchsorted(y_edges, y) - 1, 0, n_bins - 1)
                    point_counts = counts[x_idx, y_idx]  # conteggio del bin per ogni punto

                    # Ordina per conteggio crescente (punti più densi sopra)
                    sort_idx = np.argsort(point_counts)
                    x_sorted = x[sort_idx]
                    y_sorted = y[sort_idx]
                    counts_sorted = point_counts[sort_idx]

                    # Scatter colorato per conteggio
                    sc = ax2.scatter(x_sorted, y_sorted, c=counts_sorted, s=10, cmap='viridis', alpha=0.7, linewidths=0)
                    plt.colorbar(sc, ax=ax2, label='Conteggio punti')


                    # --- Linea 1:1 ---
                    min_val = min(x.min(), y.min())
                    max_val = max(x.max(), y.max())
                    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=1.5, label='1:1')

                    # --- Regressione lineare preliminare ---
                    slope0, intercept0, _, _, _ = linregress(x, y)
                    residuals0 = y - (slope0 * x + intercept0)

                    # --- Filtro outlier: rimuove i punti con residuo > ±2s ---
                    sigma = np.std(residuals0)
                    mask_inliers = np.abs(residuals0) <= 2 * sigma
                    x_fit_data = x[mask_inliers]
                    y_fit_data = y[mask_inliers]
                    n_removed = np.sum(~mask_inliers)
                    # Scatter outlier con X rossa
                    mask_outliers = ~mask_inliers
                    ax2.scatter(x[mask_outliers], y[mask_outliers],
                                marker='x', color='red', s=40, linewidths=1.2,
                                label=f'Outlier ({n_removed})', zorder=5)

                    # --- Regressione finale sugli inlier ---
                    slope, intercept, r_value, p_value, std_err = linregress(x_fit_data, y_fit_data)
                    x_fit = np.array([min_val, max_val])
                    y_fit = slope * x_fit + intercept
                    r_spear, p_spear = spearmanr(x_fit_data, y_fit_data)
                    ax2.plot(x_fit, y_fit, 'k-', lw=2.5, label=f'Regressione (slope={slope:.2f})')

                    # --- Metriche ---
                    residuals = y_fit_data - (slope * x_fit_data + intercept)
                    rmse = np.sqrt(np.mean(residuals**2))
                    bias = np.mean(y - x)
                    ubrmse = np.sqrt(rmse**2 - bias**2)

                    stats_text = (
                        f'$R$ = {r_value:.2f}\n'
                        f'$R_s$ = {r_spear:.2f}\n'
                        f'RMSE = {rmse:.2f}\n'
                        f'Bias = {bias:.2f}\n'
                        f'ubRMSE = {ubrmse:.2f}\n'
                        f'slope = {slope:.2f}\n'
                        f'intercept = {intercept:.2f}\n'
                        f'N = {len(x_fit_data)} ({n_removed} outlier rimossi)')

                    ax2.text(0.95, 0.2,stats_text, transform=ax2.transAxes,
                             fontsize=14, verticalalignment='bottom', horizontalalignment='right',
                             bbox=dict(boxstyle='round', facecolor='white', alpha=1))

                    ax2.set_xlabel(f'VWC EASICROM')
                    ax2.set_ylabel(f'VWC SAR - Sensore 1 ({ORBITA}{TRACK})')
                    ax2.set_title('Density Plot VWC con Regressione Lineare (tutti i campi)')
                    ax2.legend(loc='lower right')
                    ax2.legend(loc='lower right')
                    ax2.grid(True, linestyle='--', alpha=0.3)
                    plt.tight_layout()
                    fig2.savefig(f'{plot_dir}/regression_{crop_for_filenames}_bpp_{bpp}_{TYPE}_{ORBITA}{TRACK}_EASICROM_LAI_forcing.png')
                    plt.show()





