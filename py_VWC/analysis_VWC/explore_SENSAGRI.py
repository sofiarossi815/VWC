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
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
from rasterio.features import rasterize
import sqlite3
import geopandas as gpd
from .utils import *
from scipy.stats import pearsonr
import matplotlib.dates as mdates

########################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
ANNI = [ 2018]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
RONs = ['A146']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.1,0.12]

TYPE = 'merged'
version = '_V8'
V = 8


############################################
# ----------------- INPUTS -----------------
############################################

for ANNO in ANNI:
    print(ANNO)
    if ANNO == 2017:
        biom = pd.read_excel('/home/rossi/VWC/SENSAGRI/ITALY_BIOM&YIELD_2017_Fresh Biomass_ord.xlsx')
    elif ANNO == 2018:
        biom = pd.read_excel('/home/rossi/VWC/SENSAGRI/JC_ITALY_BIOM&YIELD_2018_Fresh Biomass_ord.xlsx')
    crop_shape = gpd.read_file(f'/home/rossi/VWC/SENSAGRI/boundaries_{ANNO}/boundaries_{ANNO}.shp')
    crop_raster_path = f"/home/rossi/VWC/SENSAGRI/SENSAGRI_BIOM_{ANNO}.tif"
    crop_raster = open_raster(crop_raster_path)
    # Percorso figure
    out_fig = f"/home/rossi/VWC/SENSAGRI/figures_{ANNO}{version}"
    os.makedirs(out_fig, exist_ok = True)

    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        track_str = str(TRACK)
        orbit_str = str(ORBITA)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        for bpp in bpp_list:
            df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, orbit_str, track_str, bpp, SENS, V, TYPE)
            print(df_VWC)

            ############################################
            # ----------------- OUTPUTS -----------------
            ############################################
            out_dir_VWC = f"/home/rossi/VWC/SENSAGRI/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}"
            os.makedirs(out_dir_VWC, exist_ok = True)
            out_dir = f"/home/rossi/VWC/SENSAGRI/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}"
            os.makedirs(out_dir, exist_ok = True)


            ############################################
            # -------------- PROCESSING ----------------
            ############################################


            VWC_stack = load_stack_from_df(df_VWC, "VWC")
            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
            vh_stack = load_stack_from_df(df_vh, "VH")
            vv_stack = load_stack_from_df(df_vv, "VV")
            vhvv_stack = vh_stack/vv_stack
            ssm_stack = load_stack_from_df(df_SSM, "SSM")
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, VWC_stack, out_dir, f"VWC_{bpp}", ANNO, ORBITA, TRACK)
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vhvv_stack, out_dir, f"VHVV", ANNO, ORBITA, TRACK)
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vv_stack, out_dir, f"VV", ANNO, ORBITA, TRACK)
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, ssm_stack, out_dir, f"SSM", ANNO, ORBITA, TRACK)

            ############################################
            # ----------- RESULTS ANALYSIS -------------
            ############################################
            df_mean_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_stds_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_nan_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_invalid_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

            df_mean_VV = pd.read_excel(f"{out_dir}/VV_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_stds_VV = pd.read_excel(f"{out_dir}/VV_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_nan_VV = pd.read_excel(f"{out_dir}/VV_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_invalid_VV = pd.read_excel(f"{out_dir}/VV_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

            df_mean_VHVV = pd.read_excel(f"{out_dir}/VHVV_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_stds_VHVV = pd.read_excel(f"{out_dir}/VHVV_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_nan_VHVV = pd.read_excel(f"{out_dir}/VHVV_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_invalid_VHVV = pd.read_excel(f"{out_dir}/VHVV_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

            df_mean_SSM = pd.read_excel(f"{out_dir}/SSM_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_stds_SSM = pd.read_excel(f"{out_dir}/SSM_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_nan_SSM = pd.read_excel(f"{out_dir}/SSM_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_invalid_SSM = pd.read_excel(f"{out_dir}/SSM_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")


            df_pixels = df_mean_VV[['Ref', 'n_pixels']].copy()

            dataframes = {
                "VWC_mean": df_mean_VWC,
                "VWC_std": df_stds_VWC,
                "VV": df_mean_VV,
                "VHVV": df_mean_VHVV,
                "SSM": df_mean_SSM,
                "VWC_inv": df_invalid_VWC,
                "VWC_nan": df_nan_VWC
}

            # 1. Calcolo dell'intersezione temporale (solo le date presenti in tutti i dataframe)
            date_sets = []
            for df in dataframes.values():
                # Estrazione delle date convertendole esplicitamente in formato stringa
                dates = {str(c) for c in df.columns if str(c).isdigit() and len(str(c)) == 8}
                date_sets.append(dates)

            # Estrazione delle sole date comuni e successivo ordinamento
            common_dates = set.intersection(*date_sets)
            sorted_common_dates = sorted(list(common_dates))

            new_order = ['Ref', 'CROP'] + sorted_common_dates + ['n_pixels']

            # 2. Allineamento strutturale dei DataFrame
            final_dfs = {}
            for name, df in dataframes.items():
                # Rimozione colonne artefatto
                df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

                # Integrazione dei dati spaziali
                if 'n_pixels' not in df.columns:
                    df = df.merge(df_pixels, on='Ref', how='left')

                # Uniformazione dei nomi delle colonne temporali in formato stringa
                df.columns = [str(c) if str(c).isdigit() and len(str(c)) == 8 else c for c in df.columns]

                # Estrazione mirata delle sole colonne comuni
                final_dfs[name] = df[new_order]

            df_mean_VWC = final_dfs["VWC_mean"]
            df_stds_VWC = final_dfs["VWC_std"]
            df_nan_VWC = final_dfs["VWC_nan"]
            df_invalid_VWC = final_dfs["VWC_inv"]
            df_mean_VV = final_dfs["VV"]
            df_mean_VHVV = final_dfs["VHVV"]
            df_mean_SSM = final_dfs["SSM"]

            risultati_ssm = []
            risultati_avanzati = []
            mese_inizio = 2
            mese_fine = 6

            date_cols = sorted_common_dates
            # Mantiene l'ordine originale dei file Excel per le elaborazioni numeriche
            date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
            date_cols_array = np.array(date_cols_filtered)
            nuovi_nomi = {}
            # Configurazione asse temporale locale per i grafici
            date_cols_datetime = pd.to_datetime(date_cols_filtered, format='%Y%m%d')
            sort_idx = np.argsort(date_cols_datetime)

            # Array ordinato cronologicamente per Matplotlib
            date_axis_datetime = date_cols_datetime[sort_idx]
            # Lista ordinata di stringhe per estrarre i dati dai DataFrame mantenendo intatte le chiavi Excel
            date_cols_filtered_sorted = [date_cols_filtered[idx] for idx in sort_idx]


            # --- INIZIO BLOCCO DIAGNOSTICO ---
            print("--- DIAGNOSTICA PRE-CICLO ---")
            colonne_vwc = set(df_mean_VWC.columns)
            colonne_richieste = set(date_cols_filtered)

            date_mancanti = colonne_richieste - colonne_vwc

            print(f"Date richieste dal filtro: {len(colonne_richieste)}")
            print(f"Date presenti nel df_mean_VWC: {len([c for c in df_mean_VWC.columns if c.isdigit()])}")

            if date_mancanti:
                print(f"ATTENZIONE: Mancano {len(date_mancanti)} date in df_mean_VWC!")
                print(f"Date specifiche mancanti: {sorted(list(date_mancanti))}")
                import sys
                sys.exit() # Interrompe l'esecuzione per permettere l'analisi dei print

            print(df_mean_VWC.columns)

            # ---- Regressione su tutti i dati ----
            t_days = '5 days'
            lista_risultati = []
            tolleranza_giorni = pd.Timedelta(t_days)

            for j in range(df_mean_VWC.shape[0]):
                search_term = str(crop_shape['Ref'].iloc[j]).strip().lower()
                row_ref = biom[biom['Ref_N'].str.strip().str.lower().str.contains(search_term, na=False)]

                # 1. Preparazione df_vwc (Lato Sinistro)
                #s_vwc = df_mean_VWC.iloc[j].copy()
                df_filtered = df_mean_VWC[df_mean_VWC['Ref'].str.strip().str.lower().str.contains(search_term)]
                if df_filtered.empty:
                    continue
                s_vwc = df_filtered.iloc[0].copy()
                if 'n_pixels' in s_vwc.index:
                    s_vwc = s_vwc.drop('n_pixels')

                df_vwc = s_vwc.dropna().to_frame(name='VWC')
                df_vwc.index = pd.to_datetime(df_vwc.index, format='%Y%m%d', errors='coerce')
                df_vwc = df_vwc.reset_index().rename(columns={'index': 'date'})
                df_vwc = df_vwc.dropna(subset=['date'])
                df_vwc = df_vwc.sort_values('date')

                if row_ref.empty:
                    continue

                # Preparazione df_biom (Lato Destro)
                df_biom = row_ref.melt(id_vars=['Unnamed: 0', 'Ref_N'], var_name='date', value_name='biom_value')
                df_biom = df_biom.dropna(subset=['biom_value'])
                df_biom['date'] = pd.to_datetime(df_biom['date'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
                df_biom = df_biom.dropna(subset=['date'])
                df_biom = df_biom.sort_values('date')

                # --- MODIFICA: Salviamo la data originale di biom prima del merge ---
                df_biom['date_biom'] = df_biom['date']

                # 3. Join con Tolleranza Temporale
                if not df_vwc.empty and not df_biom.empty:
                    merged_df = pd.merge_asof(
                        df_vwc,
                        df_biom,
                        on='date',
                        direction='nearest',
                        tolerance=tolleranza_giorni
                    )

                    # Filtriamo le righe che non hanno trovato una corrispondenza entro la tolleranza
                    merged_df = merged_df.dropna(subset=['biom_value'])

                    if not merged_df.empty:
                        # Rinominiamo 'date' in 'date_vwc' per evitare confusione nel dataset finale
                        merged_df = merged_df.rename(columns={'date': 'date_vwc'})

                        # Opzionale: Calcolo dello scarto temporale effettivo in giorni
                        merged_df['days_difference'] = (merged_df['date_vwc'] - merged_df['date_biom']).dt.days.abs()

                        merged_df['Original_Ref'] = search_term
                        lista_risultati.append(merged_df)

            # Creazione del DataFrame Finale
            if lista_risultati:
                df_finale = pd.concat(lista_risultati, ignore_index=True)

                # Riordino logico delle colonne principali per facilitarne la lettura
                colonne_ordinate = ['Original_Ref', 'date_vwc', 'VWC', 'date_biom', 'biom_value', 'days_difference']
                # Manteniamo anche eventuali altre colonne ereditate da biom se presenti
                altre_colonne = [c for c in df_finale.columns if c not in colonne_ordinate]
                df_finale = df_finale[colonne_ordinate + altre_colonne]

                print("--- DataFrame Finale con Doppia Data ---")
                print(df_finale)
                # --- NUOVO: controllo e rimozione duplicati (stessa misura biomassa riusata) ---
                dup_mask = df_finale.duplicated(subset=['Original_Ref', 'date_biom'], keep=False)
                n_dup = dup_mask.sum()
                if n_dup > 0:
                    print(f"ATTENZIONE: {n_dup} righe con misura biomassa riutilizzata su più date SAR entro la tolleranza.")
                    print(df_finale.loc[dup_mask, ['Original_Ref', 'date_vwc', 'date_biom', 'days_difference']])

                df_finale = (df_finale
                             .sort_values('days_difference')
                             .drop_duplicates(subset=['Original_Ref', 'date_biom'], keep='first')
                             .sort_values(['Original_Ref', 'date_vwc'])
                             .reset_index(drop=True))
                # --- FINE BLOCCO NUOVO ---
            else:
                print("Nessuna corrispondenza trovata entro la tolleranza specificata.")


            df_finale.to_excel(f'{out_dir}/data_for_regression.xlsx')

            # ---- Calcolo la regressione ----
            fig_lin, ax_lin = plt.subplots(1, 1, figsize=[8, 8])

            df_finale['VWC'] = pd.to_numeric(df_finale['VWC'], errors='coerce')
            df_finale['biom_value'] = pd.to_numeric(df_finale['biom_value'], errors='coerce')

            VWC_retr = df_finale['VWC'].values
            VWC_inter = df_finale['biom_value'].values

            x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(
                df_finale['biom_value'].values,
                df_finale['VWC'].values)

            ax_lin.scatter(df_finale['biom_value'].values, df_finale['VWC'].values,
                           s=60, color='green', edgecolor='white', linewidth=0.6,
                           alpha=0.85, zorder=3)

            ax_lin.plot(x_line, y_line, color='k', linestyle='--', alpha=0.8, lw=2.5,
                        zorder=2, label='Regression')

            if len(x_out) > 0:
                ax_lin.scatter(x_out, y_out, color='red', marker='x', s=70, linewidths=2,
                                label='Outliers (>2s)', zorder=10)

            ax_lin.set_xlabel('in situ VWC (nearest)', fontsize=20, fontweight='bold')
            ax_lin.set_ylabel('retrieved VWC', fontsize=20, fontweight='bold')
            fig_lin.suptitle(f'bpp: {bpp} - {ORBITA}{TRACK} - {t_days}', fontsize=22, fontweight='bold', y=0.96)

            global_max = max(np.nanmax(VWC_inter), np.nanmax(VWC_retr))
            ax_lin.set_xlim([0, global_max + 0.5])
            ax_lin.set_ylim([0, global_max + 0.5])

            ax_lin.tick_params(axis='both', labelsize=20, width=1.2, length=6)
            plt.setp(ax_lin.get_xticklabels(), fontweight='bold')
            plt.setp(ax_lin.get_yticklabels(), fontweight='bold')

            for spine in ax_lin.spines.values():
                spine.set_linewidth(1.3)

            ax_lin.grid(True, linestyle='--', alpha=0.35, linewidth=0.8)
            ax_lin.set_axisbelow(True)
            ax_lin.set_aspect('equal', adjustable='box')  # assi X/Y alla stessa scala, utile per confronti 1:1

            #ax_lin.legend(loc='upper left', fontsize=13, framealpha=0.92, edgecolor='gray')

            ax_lin.text(0.96, 0.03, stats_text, transform=ax_lin.transAxes, fontsize=20,
                        verticalalignment='bottom', horizontalalignment='right',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.92,
                                  edgecolor='gray', linewidth=1.2))

            fig_lin.savefig(f'{out_fig}/regress_pixels_field_bpp_{bpp}_{ORBITA}{TRACK}_{t_days}.png',
                            dpi=200, bbox_inches='tight')
            plt.close(fig_lin)

            # PLOT DELL'EVOLUZIONE TEMPORALE DI VWC VH/VV SSM E VV
            for i in range(df_mean_VWC.shape[0]):
                id_current = df_mean_VWC['Ref'].iloc[i]
                crop_current = df_mean_VWC['CROP'].iloc[i]
                n_pix = df_mean_VWC['n_pixels'].iloc[i]
                fig, (axr1, axr2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

                ax1_twin = axr1.twinx()
                ax2_twin = axr2.twinx()

                # --- Barplot dei del numero di pixel nulli e negativi per ogni icampo e per ogni data ---
                fig_bar, ax_bar = plt.subplots(2,1, figsize=[12,10], sharex=True)
                ax_bar1, ax_bar2 = ax_bar.flatten()
                ax_bar1.bar(date_axis_datetime, df_nan_VWC[date_cols_filtered_sorted].iloc[i], width = 5)
                ax_bar1.set_ylabel('N° pixels', fontsize=18)
                ax_bar1.set_xlabel('Date', fontsize=18)
                ax_bar1.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=14, fontweight='bold')

                ax_bar1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                ax_bar1.set_title('NaN pixels per date', fontsize=18)
                ax_bar2.bar(date_axis_datetime, df_invalid_VWC[date_cols_filtered_sorted].iloc[i], width = 5)
                ax_bar2.set_ylabel('N° pixels', fontsize=18)
                ax_bar2.set_xlabel('Date', fontsize=18)
                ax_bar2.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=14, fontweight='bold')
                ax_bar2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                ax_bar2.set_title('Negative pixels per date', fontsize=18)
                fig_bar.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK} \n n° field pixels: {n_pix}', fontsize=18, fontweight = 'bold',  y=0.99)
                fig_bar.subplots_adjust(top=0.82, right=0.75, left=0.1, bottom=0.18)
                plt.setp(ax_bar2.get_xticklabels(), rotation=45, ha='right', fontsize=14, fontweight='bold')
                plt.setp(ax_bar1.get_yticklabels(), ha='right', fontsize=14, fontweight='bold')
                plt.setp(ax_bar2.get_yticklabels(), ha='right', fontsize=14, fontweight='bold')
                #fig_bar.savefig(f'{out_fig}/invalid_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}.png')

                # --- PLOT 1: VH/VV e VWC (SATELLITE) ---
                l1, = axr1.plot(date_axis_datetime, df_mean_VHVV[date_cols_filtered_sorted].iloc[i],
                    color='red', marker='^', linestyle='-', linewidth = 3, label='VH/VV')

                l2 = ax1_twin.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                            yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o', linestyle='--',
                            capsize=3, label='estim VWC', elinewidth=2, linewidth = 3, alpha=0.8)

                lines_1 = [l1, l2]
                axr1.set_ylabel('VH/VV [ratio]', color='red', fontsize=18)
                ax1_twin.set_ylabel('VWC [kg/m²]', color='green', fontsize=18)

                # --- PLOT 2: VV e SSM (SATELLITE) ---
                l3, = axr2.plot(date_axis_datetime, df_mean_VV[date_cols_filtered_sorted].iloc[i],
                                color='blue', marker='s', linestyle='-', linewidth = 3, label='VV')
                l4, = ax2_twin.plot(date_axis_datetime, df_mean_SSM[date_cols_filtered_sorted].iloc[i],
                        color='orange', marker='x', linestyle='--', linewidth = 3, label='SSM')

                axr2.set_ylabel('VV', color='blue',fontsize=18)
                ax2_twin.set_ylabel('SSM [m³/m³]', color='orange',fontsize=18 )

                # --- GESTIONE GRAFICA DELL'ASSE TIMELINE ---
                axr2.set_xlabel('Data',fontsize=18)
                axr2.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=14, fontweight='bold')
                axr2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                plt.setp(axr2.get_xticklabels(), rotation=45, ha='right', fontsize=14, fontweight='bold')
                plt.setp(axr1.get_yticklabels(), ha='right', fontsize=14, fontweight='bold')
                plt.setp(axr2.get_yticklabels(), ha='right', fontsize=14, fontweight='bold')
                plt.setp(ax1_twin.get_yticklabels(), ha='left', fontsize=14, fontweight='bold')
                plt.setp(ax2_twin.get_yticklabels(), ha='left', fontsize=14, fontweight='bold')

                axr1.grid(True, linestyle='--', alpha=0.4)
                axr2.grid(True, linestyle='--', alpha=0.4)

                lines = lines_1 + [l3, l4]
                labels = [line.get_label() for line in lines]
                fig.legend(lines, labels, loc='center left', bbox_to_anchor=(0.7, 0.5), fontsize=16)

                fig.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK}', fontsize=18, fontweight = 'bold')
                fig.subplots_adjust(top=0.92, right=0.65, left=0.1, bottom=0.15)
                #plt.show()
                fig.savefig(f'{out_fig}/time_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}.png')




'''
# ORDINO I DATAFRAME IN INGRESSO PER IL CONFRONTO CON I VALORI STIMATI
date_meas = biom['Date'].unique()
cols = ['Ref_N', 'CROP'] + list(date_meas)
date_measures = []
for i in range(crop_shape.shape[0]):
    search_term = str(crop_shape['Ref'].iloc[i]).strip().lower()
    ref_df = biom[biom['Ref_N'].str.strip().str.lower().str.contains(search_term, na=False)]
    riga = {'Ref_N': ref_df['Ref_N'].iloc[0] if not ref_df.empty else None,
            'CROP': ref_df['Crop-EN'].iloc[0] if not ref_df.empty else None}

    for date in date_meas:
        # Verifico se la data esiste per quella specifica referenza
        if date in ref_df['Date'].values:
            # Filtro per data e calcolo la media sulla colonna di interesse
            valori_data = ref_df[ref_df['Date'] == date]['VWC_kg_m2']
            riga[date] = valori_data.mean()
        else:
            # Inserisco Not a Number se non ci sono misurazioni per quella data
            riga[date] = np.nan

    # Aggiungo la riga completata alla lista
    date_measures.append(riga)

# 4. Creazione finale del DataFrame
df_biom_meas = pd.DataFrame(date_measures, columns=cols)
df_biom_meas = df_biom_meas.dropna(subset=['Ref_N'])
if ANNO == 2017:
    df_biom_meas.to_excel('/home/rossi/VWC/SENSAGRI/ITALY_BIOM&YIELD_2017_Fresh Biomass_ord.xlsx')
elif ANNO == 2018:
    df_biom_meas.to_excel('/home/rossi/VWC/SENSAGRI/JC_ITALY_BIOM&YIELD_2018_Fresh Biomass_ord.xlsx')
print(df_biom_meas)'''


