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
SITO = "Cologne"
ANNI = [2021]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
RONs = ['D37']

if SITO == 'ApulianTav':
    ORBIT_S2 = "T33TWG"
    TRACK_S2 = "079"
elif SITO == 'Cologne':
    ORBIT_S2 = "T31UGS"
    TRACK_S2 = "008"

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [ 0.1, 0.12, 0.14]
V = 7
version = '_V7'
TYPE = 'joinsen'
CROP = "cereals_wheat_barley"
METHOD = "Gao2015"





def get_stats(df_mean_VWC, filename):
    col_to_excl = ['RASTER_ID', 'CROP', 'n_pixels']
    col_VWC = df_mean_VWC.columns.drop(col_to_excl)
    if not df_mean_VWC.empty:
        # Calcolo delle statistiche
        stats = df_mean_VWC[col_VWC].agg(['mean', 'std', 'min', 'max'], axis=1)

        col_escluse = df_mean_VWC.columns.drop(col_VWC)
        df_completo = df_mean_VWC[col_escluse].join(stats)
        df_completo.to_excel(f'/home/rossi/VWC/{SITO}/stats_{filename}')
        return df_completo
    else:
        # Gestione del DataFrame vuoto
        print("Avviso: il DataFrame 'df_mean_VWC' è vuoto in questa fase dell'esecuzione.")


crops =['Winter soft wheat', 'Winter barley', 'Sugar beet']

############################################
# ----------------- INPUTS -----------------
############################################
for ANNO in ANNI:
    print(ANNO)
    # Importo i raster e gli shapefile dei crop
    df_shape, df_raster = get_crop_data(DB_NAME, SITO, ANNO)
    crop_shape_master = gpd.read_file(df_shape['filepath'].iloc[0])
    print(crop_shape_master['CROP'].unique())
    crop_raster = open_raster(df_raster['filepath'].iloc[0])
    print(crop_shape_master.head)
    for crop in crops:
        crop_for_filenames = crop.replace(" ", "_")
        # -------------- Select fields ------------------------
        crop_shape = crop_shape_master[crop_shape_master['CROP'].str.contains(crop)].copy()
        #crop_shape = crop_shape[crop_shape['MONTH']<=6].copy()
        if SITO == 'ApulianTav':
            crop_shape = crop_shape[crop_shape['area']>10000].copy()
            df_EASICROM = pd.read_excel(f'/ocean/work/data_SR/{SITO}/EASICROM_{ANNO}.xlsx')
        elif SITO == 'Cologne':
            crop_shape = crop_shape[crop_shape['AREA_HA']>1].copy()
        # Random extraction of some fields
        if crop_shape.shape[0]>300:
            crop_shape = crop_shape.sample(n = int(np.round(0.2*crop_shape.shape[0])))

        #field_indices, pixel_counts_dict = get_field_idx(df_raster, crop_shape, crop_raster)

        #df_VWC_opt = get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBIT_S2, TRACK_S2, METHOD, CROP)
        #vwc_opt_stack = load_stack_from_df(df_VWC_opt, "VWC_opt")

        dir_vwc_opt_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vwc_opt'
        os.makedirs(dir_vwc_opt_fieldscale, exist_ok = True)
        #get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vwc_opt_stack,   dir_vwc_opt_fieldscale, f'VWC_opt_{crop_for_filenames}', ANNO, ORBIT_S2, TRACK_S2)




        for RON in RONs:
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            ORBITA = match.group(1)
            TRACK = match.group(2)
            print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")



            #df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
            #df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
            # Estraggo gli indici dei pixel relativi ai campi

            #vh_stack = load_stack_from_df(df_vh, "VH")
            #vv_stack = load_stack_from_df(df_vv, "VV")
            #vhvv_stack = vh_stack/vv_stack
            #ssm_stack = load_stack_from_df(df_SSM, "SSM")
            #ndvi_stack = load_stack_from_df(df_ndvi, "NDVI")



            #dir_vv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vv'
            os.makedirs(dir_vv_fieldscale, exist_ok = True)
            #dir_vh_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vh'
            os.makedirs(dir_vh_fieldscale, exist_ok = True)
            #dir_vhvv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vhvv'
            os.makedirs(dir_vhvv_fieldscale, exist_ok = True)
            #dir_ssm_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ssm'
            os.makedirs(dir_ssm_fieldscale, exist_ok = True)
            #dir_mask_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_mask'
            os.makedirs(dir_mask_fieldscale, exist_ok = True)
            #dir_ndvi_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ndvi'
            os.makedirs(dir_ndvi_fieldscale, exist_ok = True)
            #dir_ndvi_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ndvi'
            os.makedirs(dir_ndvi_fieldscale, exist_ok = True)


            #get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vhvv_stack, dir_vhvv_fieldscale, f'VHVV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            #get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vh_stack, dir_vh_fieldscale, f'VH_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            #get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, vv_stack, dir_vv_fieldscale, f'VV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            #get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, ssm_stack, dir_ssm_fieldscale, f'SSM_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            #get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, ndvi_stack, dir_ndvi_fieldscale, f'NDVI_{crop_for_filenames}', ANNO, ORBITA, TRACK)


            for bpp in bpp_list:
                print(bpp)

                #df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, TYPE)

                #VWC_stack = load_stack_from_df(df_VWC, "VWC")
                dir_vwc_fieldscale = f'/home/rossi/VWC/output_VWC{version}/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}'
                os.makedirs(dir_vwc_fieldscale, exist_ok = True)
                #get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, VWC_stack, dir_vwc_fieldscale, f'VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}', ANNO, ORBITA, TRACK)

                # Carica i dataframe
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
                mese_fine = 6

                date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
                date_cols_array = np.array(date_cols_filtered)

                plot_dir = f'/home/rossi/VWC/{SITO}/plots_{ANNO}_{ORBITA}{TRACK}{version}'
                os.makedirs(plot_dir, exist_ok = True)

                get_stats(df_mean_VWC, f'VWC_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VWC, param = 'VWC', out_dir = f'{plot_dir}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}{version}.html')
                get_stats(df_mean_VWC_opt, f'VWC_opt_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VWC_opt, param = 'VWC_opt', out_dir = f'{plot_dir}/VWC_opt_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.html')
                get_stats(df_mean_VH, f'VH_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VH, param = 'VH', out_dir = f'{plot_dir}/VH_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                get_stats(df_mean_VHVV, f'VHVV_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_VHVV, param = 'VHVV', out_dir = f'{plot_dir}/VHVV_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                get_stats(df_mean_SSM, f'SSM_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
                create_interactive_plot(df_mean_SSM, param = 'SSM', out_dir = f'{plot_dir}/SSM_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')

                # Violin plots
                create_violin_plot(df_mean_VH, param = 'VH',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir = f'{plot_dir}/VH_violin_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                create_violin_plot(df_mean_VHVV, param = 'VHVV', out_dir = f'{plot_dir}/VHVV_violin_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                create_violin_plot(df_mean_NDVI, param = 'NDVI',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir = f'{plot_dir}/NDVI_violin_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                fig_viol = create_violin_plot(df_mean_VWC, param = 'VWC',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir = f'{plot_dir}/VWC_violin_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
                hold_on_violin_plot(fig_viol, df_mean_VWC_opt, param='VWC_opt',crop = crop, RON = RON, bpp = bpp, anno = ANNO, out_dir=f'{plot_dir}/VWC_violin_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')

                ############################################
                # ------------- NDVI vs VH/VV --------------
                ############################################

                date_cols_ndvi = [c for c in date_cols if c in df_mean_NDVI.columns]
                date_cols_vhvv = [c for c in date_cols if c in df_mean_VHVV.columns]

                df_mean_NDVI_melt = df_mean_NDVI.melt(
                id_vars=['RASTER_ID'], value_vars=date_cols_ndvi,
                var_name='Date', value_name='NDVI')
                df_mean_VHVV_melt = df_mean_VHVV.melt(
                id_vars=['RASTER_ID'], value_vars=date_cols_vhvv,
                var_name='Date', value_name=f'VHVV_{ORBITA}{TRACK}')
                #df_mean_VHVV_melt[f'VHVV_{ORBITA}{TRACK}'] = 10*np.log10(df_mean_VHVV_melt[f'VHVV_{ORBITA}{TRACK}'].values)

                merged_df_NDVI_VHVV = pd.merge(df_mean_NDVI_melt, df_mean_VHVV_melt, on=['RASTER_ID', 'Date'], how='outer')

                x_NDVI = pd.to_numeric(merged_df_NDVI_VHVV[f'NDVI'], errors='coerce').values.astype(np.float64)
                y_VHVV = pd.to_numeric(merged_df_NDVI_VHVV[f'VHVV_{ORBITA}{TRACK}'], errors='coerce').values.astype(np.float64)


                mask_valid_NDVI_VHVV = np.isfinite(x_NDVI) & np.isfinite(y_VHVV)
                x_NDVI = x_NDVI[mask_valid_NDVI_VHVV]
                y_VHVV = y_VHVV[mask_valid_NDVI_VHVV]

                # Generazione della figura
                fig, ax = plt.subplots(figsize=(7, 7))
                raster_ids = merged_df_NDVI_VHVV['RASTER_ID'].unique()

                # Creazione di una palette di colori per i diversi campi
                colors = plt.cm.tab20(np.linspace(0, 1, min(len(raster_ids), 20)))

                # Disegno dei punti per ogni singolo RASTER_ID
                for i, r_id in enumerate(raster_ids):

                    subset = merged_df_NDVI_VHVV[merged_df_NDVI_VHVV['RASTER_ID'] == r_id]
                    color_idx = i % 20 # Ripetizione dei colori se i campi sono > 20
                    ax.scatter(subset[f'NDVI'], subset[f'VHVV_{ORBITA}{TRACK}'], label=f"ID: {r_id}", alpha=0.7, color=colors[color_idx])

                # --- Regressione lineare preliminare ---
                slope, intercept, r_value, p_value, std_err = linregress(x_NDVI, y_VHVV)
                x_NDVI_fit = np.array([np.min(x_NDVI), np.max(x_NDVI)])
                y_VHVV_fit = intercept + (slope*x_NDVI_fit)

                r_spear, p_spear = spearmanr(x_NDVI, y_VHVV)

                stats_text = (
                    f'$R$ = {r_value:.2f}\n'
                    f'$R_s$ = {r_spear:.2f}\n'
                    #f'slope = {slope:.2f}\n'
                    #f'intercept = {intercept:.2f}\n'
                    f'N = {len(x_NDVI)}')

                ax.plot(x_NDVI_fit, y_VHVV_fit, linestyle='--', color='k', linewidth=2)

                ax.text(0.7, 0.2,stats_text, transform=ax.transAxes,
                         fontsize=16, verticalalignment='top', horizontalalignment='left',
                         bbox=dict(boxstyle='round', facecolor='white', alpha=1))

                ax.tick_params(axis='both', labelsize=16)
                # Formattazione
                ax.set_xlabel(f'NDVI', fontsize = 16, fontweight = 'bold')
                ax.set_ylabel(f'VH/VV ({ORBITA}{TRACK})', fontsize = 16, fontweight = 'bold')
                ax.set_title(f'NDVI vs VH/VV {ORBITA}{TRACK} \n  {crop} - n° fields: {len(raster_ids)}', fontsize = 18, fontweight = 'bold')
                ax.grid(True, linestyle='--', alpha=0.5)

                plt.tight_layout()
                plt.show()

                ############################################
                # ------------ PROXY FROM NDWI -------------
                ############################################

                # Assumendo di aver già eseguito la funzione interpolate_vwc_dates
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

                ax2.text(1.75, 0.2,stats_text, transform=ax2.transAxes,
                         fontsize=14, verticalalignment='bottom', horizontalalignment='right',
                         bbox=dict(boxstyle='round', facecolor='white', alpha=1))

                ax2.set_xlabel(f'VWC Ottico - Sensore 2 ({ORBIT_S2}{TRACK_S2})',
                fontsize=14, fontweight='bold')
                ax2.set_ylabel(f'VWC SAR - Sensore 1 ({ORBITA}{TRACK})',
                fontsize=14, fontweight='bold')
                ax2.tick_params(axis='both', labelsize=12)
                for label in ax2.get_xticklabels() + ax2.get_yticklabels():
                    label.set_fontsize(12)
                    label.set_fontweight('bold')
                ax2.set_title(f'{crop}', fontsize=18)
                ax2.legend(loc='lower right', fontsize=13, prop={'size': 13, 'weight': 'bold'})

                ax2.grid(True, linestyle='--', alpha=0.3)

                fig2.tight_layout()
                fig2.subplots_adjust(right=0.7)
                fig2.savefig(f'{plot_dir}/regression_{crop_for_filenames}_bpp_{bpp}_{TYPE}_{ORBITA}{TRACK}_{ORBIT_S2}{TRACK_S2}.png')
                #plt.show()


                ############################################
                # ------------------ NDVI ------------------
                ############################################
                # Assumendo di aver già eseguito la funzione interpolate_vwc_dates
                '''df_interp_NDVI, date_cols_NDVI = interpolate_vwc_dates(df_mean_VWC, df_mean_NDVI)

                df_mean_VWC_melt = df_mean_VWC.melt(id_vars=['RASTER_ID'], value_vars=date_cols_NDVI, var_name='Date', value_name=f'VWC_{ORBITA}{TRACK}')
                df_interp_NDVI_melt = df_interp_NDVI.melt(id_vars=['RASTER_ID'], value_vars=date_cols_NDVI, var_name='Date', value_name=f'VWC_NDVI')
                df_mean_VWC_melt['Date'] = df_mean_VWC_melt['Date'].astype(str)
                df_interp_NDVI_melt['Date'] = df_interp_NDVI_melt['Date'].astype(str)
                # Unione dei due dataset appaiando RASTER_ID e Data

                merged_df_NDVI = pd.merge(df_mean_VWC_melt, df_interp_NDVI_melt, on=['RASTER_ID', 'Date'])

                # Rimozione dei valori nulli per il grafico
                merged_df_NDVI = merged_df_NDVI.dropna(subset=[f'VWC_{ORBITA}{TRACK}', f'VWC_NDVI'])

                # Generazione della figura
                fig, ax = plt.subplots(figsize=(10, 8))
                raster_ids = merged_df_NDVI['RASTER_ID'].unique()

                # Creazione di una palette di colori per i diversi campi
                colors = plt.cm.tab20(np.linspace(0, 1, min(len(raster_ids), 20)))

                # Disegno dei punti per ogni singolo RASTER_ID
                for i, r_id in enumerate(raster_ids):
                    subset = merged_df_NDVI[merged_df_NDVI['RASTER_ID'] == r_id]
                    color_idx = i % 20 # Ripetizione dei colori se i campi sono > 20
                    ax.scatter(subset[f'VWC_{ORBITA}{TRACK}'], subset[f'VWC_NDVI'], label=f"ID: {r_id}", alpha=0.7, color=colors[color_idx])

                # Aggiunta della linea di perfetta concordanza 1:1
                min_val = min(merged_df_NDVI[f'VWC_{ORBITA}{TRACK}'].min(), merged_df_NDVI[f'VWC_NDVI'].min())
                max_val = max(merged_df_NDVI[f'VWC_{ORBITA}{TRACK}'].max(), merged_df_NDVI[f'VWC_NDVI'].max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Linea 1:1')

                # Formattazione
                ax.set_xlabel(f'VWC - Sensore 1 ({ORBITA}{TRACK})')
                ax.set_ylabel(f'VWC Interpolato - Sensore 2 (VWC_NDVI)')
                ax.set_title('Confronto VWC per RASTER_ID (Scatter Plot)')
                ax.grid(True, linestyle='--', alpha=0.5)

                plt.tight_layout()
                print(merged_df_NDVI)


                # --- DENSITY PLOT CON REGRESSIONE ---
                x = pd.to_numeric(merged_df_NDVI[f'VWC_NDVI'], errors='coerce').values.astype(np.float64)
                y = pd.to_numeric(merged_df_NDVI[f'VWC_{ORBITA}{TRACK}'], errors='coerce').values.astype(np.float64)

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

                ax2.set_xlabel(f'VWC Ottico - Sensore 2 (NDVI)')
                ax2.set_ylabel(f'VWC SAR - Sensore 1 ({ORBITA}{TRACK})')
                ax2.set_title('Density Plot VWC con Regressione Lineare (tutti i campi)')
                ax2.legend(loc='lower right')
                ax2.legend(loc='lower right')
                ax2.grid(True, linestyle='--', alpha=0.3)
                plt.tight_layout()
                fig2.savefig(f'{plot_dir}/regression_{crop_for_filenames}_bpp_{bpp}_{TYPE}_{ORBITA}{TRACK}_NDVI.png')
                plt.show()'''





