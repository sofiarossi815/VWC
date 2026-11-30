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
RONs = ['D37', 'A88', 'D139','A15']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.12, 0.14]
V = 5
version = '_5'
TYPE = 'joinsen'


crops =['Spring soft wheat', 'Winter soft wheat', 'Potatoes', 'Silage maize (as main fodder)','Sugar beet', 'Winter turnip rape','Winter barley']
############################################
# ----------------- INPUTS -----------------
############################################
for ANNO in ANNI:
    print(ANNO)
    # Importo i raster e gli shapefile dei crop
    df_shape, df_raster = get_crop_data(DB_NAME, SITO, ANNO)
    crop_shape = gpd.read_file(df_shape['filepath'].iloc[0])
    crop_raster = open_raster(df_raster['filepath'].iloc[0])
    for crop in crops:
        crop_for_filenames = crop.replace(" ", "_")
        # -------------- Select fields ------------------------
        crop_shape = crop_shape[crop_shape['CROP'].str.contains(crop)].copy()
        crop_shape = crop_shape[crop_shape['MONTH']<=6].copy()
        crop_shape = crop_shape[crop_shape['AREA_HA']>1].copy()
        # Random extraction of some fields
        if crop_shape.shape[0]>300:
            crop_shape = crop_shape.sample(n = int(np.round(0.2*crop_shape.shape[0])))
        print(crop_shape)


        for RON in RONs:
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            ORBITA = match.group(1)
            TRACK = match.group(2)
            print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")



            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
            # Estraggo gli indici dei pixel relativi ai campi
            field_indices, pixel_counts_dict = get_field_idx(df_vh, crop_shape, crop_raster)
            vh_stack = load_stack_from_df(df_vh, "VH")
            vv_stack = load_stack_from_df(df_vv, "VV")
            vhvv_stack = vh_stack/vv_stack
            ssm_stack = load_stack_from_df(df_SSM, "SSM")



            dir_vv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vv'
            os.makedirs(dir_vv_fieldscale, exist_ok = True)
            dir_vhvv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vhvv'
            os.makedirs(dir_vhvv_fieldscale, exist_ok = True)
            dir_ssm_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ssm'
            os.makedirs(dir_ssm_fieldscale, exist_ok = True)
            dir_mask_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_mask'
            os.makedirs(dir_mask_fieldscale, exist_ok = True)


            get_field_scale_info_fast(df_vh, field_indices, pixel_counts_dict, crop_shape, vhvv_stack, dir_vhvv_fieldscale, f'VHVV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            get_field_scale_info_fast(df_vh, field_indices, pixel_counts_dict, crop_shape, vv_stack, dir_vv_fieldscale, f'VV_{crop_for_filenames}', ANNO, ORBITA, TRACK)
            get_field_scale_info_fast(df_vh, field_indices, pixel_counts_dict, crop_shape, ssm_stack, dir_ssm_fieldscale, f'SSM_{crop_for_filenames}', ANNO, ORBITA, TRACK)

            for bpp in bpp_list:
                print(bpp)

                df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, TYPE)
                print(df_VWC)
                VWC_stack = load_stack_from_df(df_VWC, "VWC")
                dir_vwc_fieldscale = f'/home/rossi/VWC/output_VWC_{V}/{SITO}/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}'
                os.makedirs(dir_vwc_fieldscale, exist_ok = True)
                get_field_scale_info_fast(df_vh, field_indices, pixel_counts_dict, crop_shape, VWC_stack, dir_vwc_fieldscale, f'VWC_{crop_for_filenames}_{TYPE}', ANNO, ORBITA, TRACK)

                # Carica i dataframe
                # VWC
                df_mean_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_{TYPE}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_{TYPE}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VWC = pd.read_excel(f"{dir_vwc_fieldscale}/VWC_{crop_for_filenames}_{TYPE}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                print(df_mean_VWC)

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

                # SSM
                df_mean_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_SSM = pd.read_excel(f"{dir_ssm_fieldscale}/SSM_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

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
                    "SSM": df_mean_SSM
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

                risultati_ssm = []
                risultati_avanzati = []
                mese_inizio = 1
                mese_fine = 8

                date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
                date_cols_array = np.array(date_cols_filtered)

                # Calcolo delle statistiche per ogni campo
                col_to_excl = ['RASTER_ID', 'CROP', 'n_pixels']
                col_VWC = df_mean_VWC.columns.drop(col_to_excl)
                if not df_mean_VWC.empty:
                    # Calcolo delle statistiche
                    stats = df_mean_VWC[col_VWC].agg(['mean', 'std', 'min', 'max'], axis=1)

                    col_escluse = df_mean_VWC.columns.drop(col_VWC)
                    df_completo = df_mean_VWC[col_escluse].join(stats)
                    df_completo.to_excel(f'/home/rossi/VWC/{SITO}/VWC_stats_{crop_for_filenames}_{TYPE}_{bpp}_{ANNO}_{ORBITA}{TRACK}.xlsx')
                else:
                    # Gestione del DataFrame vuoto
                    print("Avviso: il DataFrame 'df_mean_VWC' è vuoto in questa fase dell'esecuzione.")


                create_interactive_plot(df_mean_VWC, param = 'VWC', out_dir = f'/home/rossi/VWC/{SITO}/VWC_plots_{crop_for_filenames}_{TYPE}_{bpp}_{ANNO}_{ORBITA}{TRACK}.html')

                '''for i in range(df_mean_VWC.shape[0]):
                    id_ = df_mean_VWC['RASTER_ID'].iloc[i]
                    n_pix = df_mean_VWC['n_pixels'].iloc[i]
                    # Estrazione delle 3 serie temporali
                    vwc = df_mean_VWC[date_cols_filtered].iloc[i].values
                    vhvv = df_mean_VHVV[date_cols_filtered].iloc[i].values
                    ssm = df_mean_SSM[date_cols_filtered].iloc[i].values

                    # Maschera stringente: tutti e 3 i parametri devono essere validi
                    mask = ~np.isnan(vwc) & ~np.isnan(vhvv) & ~np.isinf(vhvv) & ~np.isnan(ssm)

                    vwc_f = vwc[mask]
                    vhvv_f = vhvv[mask]
                    ssm_f = ssm[mask]
                    date_f = date_cols_array[mask]
                    # Servono almeno 4 punti per la correlazione parziale (df = n - 3)
                    if len(vwc_f) > 3:
                        # 1. Calcolo delle correlazioni standard e dei relativi p-value
                        r_vwc_vhvv, p_vwc_vhvv = pearsonr(vwc_f, vhvv_f)
                        r_vwc_ssm, p_vwc_ssm = pearsonr(vwc_f, ssm_f)
                        r_vhvv_ssm, p_vhvv_ssm = pearsonr(vhvv_f, ssm_f)

                        # 2. Calcolo della Correlazione Parziale
                        numeratore = r_vwc_vhvv - (r_vwc_ssm * r_vhvv_ssm)
                        denominatore = np.sqrt((1 - r_vwc_ssm**2) * (1 - r_vhvv_ssm**2))

                        if denominatore == 0:
                            corr_parziale = np.nan
                            p_parziale = np.nan
                        else:
                            corr_parziale = numeratore / denominatore

                            # Calcolo del p-value per la correlazione parziale
                            n = len(vwc_f)
                            k = 1 # Una variabile di controllo (SSM)
                            df_stats = n - 2 - k

                            # Gestione casi limite (es. correlazione perfetta) per evitare divisioni per zero
                            if df_stats > 0 and not np.isnan(corr_parziale) and abs(corr_parziale) < 1.0:
                                t_stat = corr_parziale * np.sqrt(df_stats / (1 - corr_parziale**2))
                                # Calcolo probabilità a due code (two-tailed)
                                p_parziale = 2 * t.sf(np.abs(t_stat), df_stats)
                            else:
                                p_parziale = np.nan
                        if r_vwc_vhvv < 0.2:
                            risultato = analizza_dinamiche_complesse(vwc_f, vhvv_f, date_f, id_, visualizza_isteresi=False)
                            #plotta_isteresi(vwc_f, vhvv_f, id_, r_vwc_vhvv)

                            if risultato is not None:
                                risultati_avanzati.append(risultato)

                        # 3. Salvataggio dei risultati completi
                        risultati_ssm.append({
                            'RASTER_ID': id_,
                            'n_dates': len(vwc_f),
                            'corr_standard': r_vwc_vhvv,
                            'p_standard': p_vwc_vhvv,
                            'corr_parziale': corr_parziale,
                            'p_parziale': p_parziale,
                            'corr_suolo': r_vhvv_ssm,
                            'p_suolo': p_vhvv_ssm,
                            'n_pixels': n_pix
                        })

                df_corr_results = pd.DataFrame(risultati_ssm)
                df_avanzato = pd.DataFrame(risultati_avanzati)
                df_avanzato.to_excel(f'/home/rossi/VWC/{SITO}/VWC_VHVV_{crop}_avanzato_correlation_results_{ANNO}_{ORBITA}{TRACK}.xlsx', index=False)

                # Visualizzazione o salvataggio
                print(df_corr_results.head())
                df_corr_results.to_excel(f'/home/rossi/VWC/{SITO}/VWC_VHVV_{crop}_correlation_results_{ANNO}_{ORBITA}{TRACK}.xlsx', index=False)

                df_corr_sig = analisi_statistica(df_corr_results)
                analisi_sensibilita(df_corr_sig)
                gdf_shape = gpd.read_file(df_shape['filepath'].iloc[0])
                analisi_spaziale(df_corr_results, gdf_shape)
                plot_analisi_suolo(df_corr_results.dropna())'''



