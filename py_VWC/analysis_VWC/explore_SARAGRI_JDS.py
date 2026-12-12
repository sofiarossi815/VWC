import os
import re
import sys
# Aggiunge la radice del progetto (/home/rossi/VWC) al path per importare il pacchetto py_VWC
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
if root_dir not in sys.path:
    sys.path.append(root_dir)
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
import glob
from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *
from scipy.stats import pearsonr
from scipy.stats import t
import seaborn as sns
import matplotlib.dates as mdates


def match_sar_insitu(s_sar, df_biom, tolerance, value_name, field_id):
    """
    Abbina ogni data SAR (indice di s_sar in formato 'YYYYMMDD') alla misura in situ
    più vicina entro `tolerance`. df_biom deve avere le colonne 'date' e 'biom_value'.
    Ritorna: Field_ID, date_sar, <value_name>, date_biom, biom_value, days_difference.
    """
    cols = ['Field_ID', 'date_sar', value_name, 'date_biom', 'biom_value', 'days_difference']
    s = pd.to_numeric(s_sar, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty or df_biom is None or df_biom.empty:
        return pd.DataFrame(columns=cols)
    left = pd.DataFrame({'date': pd.to_datetime(s.index.astype(str), format='%Y%m%d', errors='coerce'),
                         value_name: s.values}).dropna(subset=['date']).sort_values('date')
    left['date'] = left['date'].astype('datetime64[ns]')
    right = df_biom[['date', 'biom_value']].copy()
    right['biom_value'] = pd.to_numeric(right['biom_value'], errors='coerce')
    right['date'] = pd.to_datetime(right['date'], errors='coerce')
    right = right.dropna().sort_values('date')
    right['date'] = right['date'].astype('datetime64[ns]')
    right['date_biom'] = right['date']
    if left.empty or right.empty:
        return pd.DataFrame(columns=cols)
    m = pd.merge_asof(left, right, on='date', direction='nearest', tolerance=tolerance).dropna(subset=['biom_value'])
    m = m.rename(columns={'date': 'date_sar'})
    m['days_difference'] = (m['date_sar'] - m['date_biom']).dt.days.abs()
    m['Field_ID'] = str(field_id)
    return m[cols]


def save_vhvv_regression(lista, out_path):
    """
    Unisce le coppie VH/VV - in situ, tiene per ogni misura in situ la data SAR più vicina,
    aggiunge VH/VV in dB e salva in Excel (stessa struttura usata dal confronto multi-anno).
    """
    cols = ['Field_ID', 'CROP', 'date_sar', 'VHVV', 'date_biom', 'biom_value', 'days_difference']
    lista = [d for d in lista if d is not None and not d.empty]
    df = pd.concat(lista, ignore_index=True) if lista else pd.DataFrame(columns=cols)
    df = (df.sort_values('days_difference')
            .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
            .sort_values(['Field_ID', 'date_sar'])
            .reset_index(drop=True))
    v = pd.to_numeric(df['VHVV'], errors='coerce')
    df['VHVV_dB'] = 10 * np.log10(v.where(v > 0))
    df.to_excel(out_path, index=False)
    print(f"Salvate {len(df)} coppie VH/VV - in situ in {out_path}")
    return df


############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "JDS"
ANNI = [2021, 2022, 2023, 2024]
M_INIZIO = 1    # finestra stagionale (mesi inclusi) usata per correlazioni, match e grafici
M_FINE = 9
SENS = 'S1'
POL = 'VV'
RONs = [ 'A117', 'D95']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.1]              # in V18 per JDS c'è solo bpp 0.1
TYPE = 'merged'               # 'merged' (100 m) oppure '250m_sm_avg' (output di analysis_VWC_tempAp_debug)
V = 18
version = f'_V{V}'

ORBIT_S2 = "U"
TRACK_S2 = "0"
METHOD = "Val"
CROP_OPT = "all"

# --- Colonne del VWC in situ nello shapefile ESU ---
VWC_COL = 'VWC_kg_m2'    # usata per interpolazione, match e regressioni
VWC_PLOT_COL = 'VWC_kg_m2' # usata nei grafici delle serie temporali (verificare che esista; altrimenti = VWC_COL)

# --- Impostazioni tipografiche comuni a tutti i plot ---
FS = 20
FW = 'bold'
FIELD_IDS = None
# --- Confronto SSM in situ / VWC in situ (solo il campo con la stazione) ---
# Per JDS non c'è (per ora) una stazione: SSM_STATION = None disattiva il grafico.
# Il file deve avere le colonne Datetime e SM_mean.
FIELD_SSM = None               # RASTER_ID del campo che contiene la stazione
SSM_STATION = None             # es. 'NOME_STAZIONE' (file {SSM_STATION}.csv in SSM_DIR)
SSM_DIR = "/home/rossi/VWC/JDS"
SSM_INSITU_SCALE = 1.0         # es. 0.01 se SM_mean è in % vol.

in_situ_SSM = None
if SSM_STATION is not None:
    _p = os.path.join(SSM_DIR, f'{SSM_STATION}.csv')
    if os.path.exists(_p):
        in_situ_SSM = pd.read_csv(_p)
        in_situ_SSM['Datetime'] = pd.to_datetime(in_situ_SSM['Datetime'], errors='coerce')
        in_situ_SSM['SM_mean'] = pd.to_numeric(in_situ_SSM['SM_mean'], errors='coerce') * SSM_INSITU_SCALE
        in_situ_SSM = in_situ_SSM.dropna(subset=['Datetime', 'SM_mean']).sort_values('Datetime')
    else:
        print(f"ATTENZIONE: file SSM in situ non trovato ({_p}): grafico SSM disattivato")

############################################
# ----------------- INPUTS -----------------
############################################
# Percorsi immagini
out_fig = f"/home/rossi/VWC/JDS/figures{version}"
os.makedirs(out_fig, exist_ok = True)


for ANNO in ANNI:

    biom_shape = gpd.read_file(f"/home/rossi/mnt/hav/soil/work/data_SR/JDS/shapefiles/ESU_{ANNO}.shp")
    biom = biom_shape
    biom_crop = biom.copy()
    ids_raster_esu = biom_shape['RASTER_ID'].unique()
    crop_shape = gpd.read_file(f'/home/rossi/mnt/hav/soil/work/data_SR/JDS/shapefiles/landuse_upd_{ANNO}.shp')
    crop_shape_esu = crop_shape[crop_shape['RASTER_ID'].isin(ids_raster_esu)].copy()
    crops = crop_shape_esu['CROP'].unique()          # colture senza ripetizioni
    crop_map = dict(zip(crop_shape_esu['RASTER_ID'], crop_shape_esu['CROP']))   # RASTER_ID -> coltura
    crop_raster_path = f'/home/rossi/mnt/hav/soil/work/data_SR/JDS/rasters/landuse_upd_{ANNO}.tif'
    crop_raster = open_raster(crop_raster_path)
    print(ids_raster_esu)

    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        for bpp in bpp_list:

            in_dir_VWC = f"/home/rossi/VWC/output_VWC{version}/JDS/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}/"

            in_dir = f"/home/rossi/VWC/JDS/"

            # Output per anno/orbita/bpp: è anche la cartella letta dallo script multi-anno
            out_dir = f"/home/rossi/VWC/JDS/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}"
            os.makedirs(out_dir, exist_ok = True)

            df_mean_VWC = pd.DataFrame()
            df_stds_VWC = pd.DataFrame()
            df_mean_VV = pd.DataFrame()
            df_mean_VHVV = pd.DataFrame()
            df_mean_SSM = pd.DataFrame()
            df_mean_alpha2 = pd.DataFrame()
            df_invalid_VWC = pd.DataFrame()
            df_nan_VWC = pd.DataFrame()


            pix_list = []      # purezza dei pixel (solo griglie più grossolane della mappa colture)
            for crop in crops:
                crop_for_filenames = crop.replace(" ", "_")
                f_vwc = f"{in_dir_VWC}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx"
                if not os.path.exists(f_vwc):
                    print(f"[{ANNO} {RON} bpp {bpp}] manca il VWC per campo di {crop}: {f_vwc}")
                    continue
                f_pix = f"{in_dir_VWC}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx"
                if os.path.exists(f_pix):
                    pix_list.append(pd.read_excel(f_pix))

                df_mean_VWC_c = pd.read_excel(f"{in_dir_VWC}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VWC_c = pd.read_excel(f"{in_dir_VWC}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VWC_c = pd.read_excel(f"{in_dir_VWC}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VWC_c = pd.read_excel(f"{in_dir_VWC}/VWC_{crop_for_filenames}_bpp_{bpp}_{TYPE}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                df_mean_VV_c = pd.read_excel(f"{in_dir}/fieldscale_vv_S1/VV_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VV_c = pd.read_excel(f"{in_dir}/fieldscale_vv_S1/VV_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VV_c = pd.read_excel(f"{in_dir}/fieldscale_vv_S1/VV_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VV_c = pd.read_excel(f"{in_dir}/fieldscale_vv_S1/VV_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                df_mean_VHVV_c = pd.read_excel(f"{in_dir}/fieldscale_vhvv_S1/VHVV_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_VHVV_c = pd.read_excel(f"{in_dir}/fieldscale_vhvv_S1/VHVV_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_VHVV_c = pd.read_excel(f"{in_dir}/fieldscale_vhvv_S1/VHVV_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_VHVV_c = pd.read_excel(f"{in_dir}/fieldscale_vhvv_S1/VHVV_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                df_mean_SSM_c = pd.read_excel(f"{in_dir}/fieldscale_ssm_S1/SSM_{crop_for_filenames}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_SSM_c = pd.read_excel(f"{in_dir}/fieldscale_ssm_S1/SSM_{crop_for_filenames}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_SSM_c = pd.read_excel(f"{in_dir}/fieldscale_ssm_S1/SSM_{crop_for_filenames}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_SSM_c = pd.read_excel(f"{in_dir}/fieldscale_ssm_S1/SSM_{crop_for_filenames}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

                '''df_mean_alpha2_c = pd.read_excel(f"{in_dir}/alpha2_{crop}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_stds_alpha2_c = pd.read_excel(f"{in_dir}/alpha2_{crop}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_nan_alpha2_c = pd.read_excel(f"{in_dir}/alpha2_{crop}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
                df_invalid_alpha2_c = pd.read_excel(f"{in_dir}/alpha2_{crop}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")'''

                df_mean_VWC = pd.concat([df_mean_VWC, df_mean_VWC_c], ignore_index=True)
                df_stds_VWC = pd.concat([df_stds_VWC, df_stds_VWC_c], ignore_index=True)
                df_mean_VV = pd.concat([df_mean_VV, df_mean_VV_c], ignore_index=True)
                df_mean_VHVV = pd.concat([df_mean_VHVV, df_mean_VHVV_c], ignore_index=True)
                df_mean_SSM = pd.concat([df_mean_SSM, df_mean_SSM_c], ignore_index=True)
                #df_mean_alpha2 = pd.concat([df_mean_alpha2, df_mean_alpha2_c], ignore_index=True)
                df_invalid_VWC = pd.concat([df_invalid_VWC, df_invalid_VWC_c], ignore_index=True)
                df_nan_VWC = pd.concat([df_nan_VWC, df_nan_VWC_c], ignore_index=True)

                # Filtro il RASTER_ID
                df_mean_VWC = df_mean_VWC[df_mean_VWC['RASTER_ID'].isin(ids_raster_esu)].copy()
                df_stds_VWC = df_stds_VWC[df_stds_VWC['RASTER_ID'].isin(ids_raster_esu)].copy()
                df_mean_VV = df_mean_VV[df_mean_VV['RASTER_ID'].isin(ids_raster_esu)].copy()
                df_mean_VHVV = df_mean_VHVV[df_mean_VHVV['RASTER_ID'].isin(ids_raster_esu)].copy()
                df_mean_SSM = df_mean_SSM[df_mean_SSM['RASTER_ID'].isin(ids_raster_esu)].copy()
                df_invalid_VWC = df_invalid_VWC[df_invalid_VWC['RASTER_ID'].isin(ids_raster_esu)].copy()
                df_nan_VWC = df_nan_VWC[df_nan_VWC['RASTER_ID'].isin(ids_raster_esu)].copy()
                #df_mean_VWC_opt = pd.read_excel(f"{out_dir_vwc_opt}/VWC_opt_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")


            if df_mean_VWC.empty:
                print(f"[{ANNO} {RON} bpp {bpp}] nessun VWC {TYPE} V{V} per i campi con ESU: salto")
                continue
            df_pixels = df_mean_VV[['RASTER_ID', 'n_pixels']].drop_duplicates(subset='RASTER_ID').copy()

            dataframes = {
                "VWC_mean": df_mean_VWC,
                "VWC_std": df_stds_VWC,
                "VV": df_mean_VV,
                "VHVV": df_mean_VHVV,
                "SSM": df_mean_SSM,
                #"alpha2" : df_mean_alpha2,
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

            new_order = ['RASTER_ID'] + sorted_common_dates + ['n_pixels']

            # Ordine dei campi di riferimento: tutti i dataframe vengono allineati su questi RASTER_ID,
            # così la riga i corrisponde allo stesso campo in tutti i dataframe
            ids_ref = df_mean_VWC['RASTER_ID'].drop_duplicates().sort_values().values

            # 2. Allineamento strutturale dei DataFrame
            final_dfs = {}
            for name, df in dataframes.items():
                # Uniformazione dei nomi delle colonne in formato stringa (prima del filtro 'Unnamed')
                df.columns = [str(c) for c in df.columns]

                # Rimozione colonne artefatto
                df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

                # Integrazione dei dati spaziali
                if 'n_pixels' not in df.columns:
                    df = df.merge(df_pixels, on='RASTER_ID', how='left')

                # Allineamento delle righe sugli stessi campi, nello stesso ordine
                df = (df.drop_duplicates(subset='RASTER_ID')
                        .set_index('RASTER_ID').reindex(ids_ref)
                        .rename_axis('RASTER_ID').reset_index())

                # Estrazione mirata delle sole colonne comuni
                final_dfs[name] = df[new_order]

            df_mean_VWC = final_dfs["VWC_mean"]
            df_stds_VWC = final_dfs["VWC_std"]
            df_nan_VWC = final_dfs["VWC_nan"]
            df_invalid_VWC = final_dfs["VWC_inv"]
            df_mean_VV = final_dfs["VV"]
            print(df_mean_VV)
            df_mean_VHVV = final_dfs["VHVV"]
            df_mean_SSM = final_dfs["SSM"]
            #df_mean_alpha2 = final_dfs["alpha2"]

            risultati_ssm = []
            risultati_avanzati = []
            mese_inizio = M_INIZIO
            mese_fine = M_FINE

            date_cols = sorted_common_dates
            # Mantiene l'ordine originale dei file Excel per le elaborazioni numeriche
            date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
            date_cols_array = np.array(date_cols_filtered)

            for i in range(df_mean_VWC.shape[0]):
                id_ = df_mean_VWC['RASTER_ID'].iloc[i]
                n_pix = df_mean_VWC['n_pixels'].iloc[i]

                vwc = df_mean_VWC[date_cols_filtered].iloc[i].to_numpy(dtype=float)
                vhvv = df_mean_VHVV[date_cols_filtered].iloc[i].to_numpy(dtype=float)
                ssm = df_mean_SSM[date_cols_filtered].iloc[i].to_numpy(dtype=float)

                mask = ~np.isnan(vwc) & ~np.isnan(vhvv) & ~np.isinf(vhvv) & ~np.isnan(ssm)

                vwc_f = vwc[mask]
                vhvv_f = vhvv[mask]
                ssm_f = ssm[mask]
                date_f = date_cols_array[mask]

                if len(vwc_f) > 3:
                    r_vwc_vhvv, p_vwc_vhvv = pearsonr(vwc_f, vhvv_f)
                    r_vwc_ssm, p_vwc_ssm = pearsonr(vwc_f, ssm_f)
                    r_vhvv_ssm, p_vhvv_ssm = pearsonr(vhvv_f, ssm_f)

                    numeratore = r_vwc_vhvv - (r_vwc_ssm * r_vhvv_ssm)
                    denominatore = np.sqrt((1 - r_vwc_ssm**2) * (1 - r_vhvv_ssm**2))

                    if denominatore == 0:
                        corr_parziale = np.nan
                        p_parziale = np.nan
                    else:
                        corr_parziale = numeratore / denominatore
                        n = len(vwc_f)
                        k = 1
                        df_stats = n - 2 - k

                        if df_stats > 0 and not np.isnan(corr_parziale) and abs(corr_parziale) < 1.0:
                            t_stat = corr_parziale * np.sqrt(df_stats / (1 - corr_parziale**2))
                            p_parziale = 2 * t.sf(np.abs(t_stat), df_stats)
                        else:
                            p_parziale = np.nan

                    if r_vwc_vhvv < 0.2:
                        risultato = analizza_dinamiche_complesse(vwc_f, vhvv_f, date_f, id_, visualizza_isteresi=False)
                        if risultato is not None:
                            risultati_avanzati.append(risultato)

                    risultati_ssm.append({
                        'RASTER_ID': id_,
                        'CROP': crop_map.get(id_, 'NA'),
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
            df_avanzato.to_excel(f'{out_dir}/VWC_VHVV_avanzato_correlation_results_{ANNO}_{ORBITA}{TRACK}_{TYPE}.xlsx', index=False)
            df_corr_results.to_excel(f'{out_dir}/VWC_VHVV_correlation_results_{ANNO}_{ORBITA}{TRACK}_{TYPE}.xlsx', index=False)



            # normalize(): misure dello stesso giorno con orari diversi diventano la stessa data
            biom_crop['Date_dt'] = pd.to_datetime(biom_crop['DATA']).dt.normalize()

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
            print(f"Date presenti nel df_mean_VWC: {len([c for c in df_mean_VWC.columns if str(c).isdigit()])}")

            if date_mancanti:
                print(f"ATTENZIONE: Mancano {len(date_mancanti)} date in df_mean_VWC!")
                print(f"Date specifiche mancanti: {sorted(list(date_mancanti))}")
                import sys
                sys.exit() # Interrompe l'esecuzione per permettere l'analisi dei print

            #df_interp_opt, date_cols_opt = interpolate_vwc_dates(df_mean_VWC, df_mean_VWC_opt, id_col='id')
            #print(f"df_interp_opt: {df_interp_opt.shape[0]} righe, valori non-NaN totali: {df_interp_opt[date_cols_opt].notna().sum().sum()}")

            # ------------------------------------------------------------------
            # Match SAR - in situ "nearest" (stesso metodo di Cologne e SENSAGRI)
            # salvato in data_for_regression.xlsx per il confronto multi-anno
            # ------------------------------------------------------------------
            t_days = '5 days'
            tolleranza_giorni = pd.Timedelta(t_days)
            COLS_REGR = ['Field_ID', 'CROP', 'date_vwc', 'VWC', 'date_biom', 'biom_value', 'days_difference']
            lista_risultati = []
            lista_vhvv = []
            for i in range(df_mean_VWC.shape[0]):
                id_current = df_mean_VWC['RASTER_ID'].iloc[i]
                crop_current = crop_map.get(id_current, 'NA')
                biom_id_m = biom_crop[biom_crop['RASTER_ID']==id_current]
                if biom_id_m.empty:
                    continue
                df_b = (biom_id_m.groupby('Date_dt', as_index=False)[VWC_COL].mean()
                                .rename(columns={'Date_dt': 'date', VWC_COL: 'biom_value'})
                                .dropna(subset=['biom_value']).sort_values('date'))
                df_b['date'] = df_b['date'].astype('datetime64[ns]')
                df_b['date_biom'] = df_b['date']

                # VH/VV vs in situ: match indipendente dalla validità del VWC stimato
                row_vhvv = df_mean_VHVV[df_mean_VHVV['RASTER_ID'] == id_current]
                if not row_vhvv.empty:
                    m_vhvv = match_sar_insitu(row_vhvv.iloc[0][date_cols_filtered_sorted], df_b,
                                              tolleranza_giorni, 'VHVV', id_current)
                    m_vhvv['CROP'] = crop_current
                    lista_vhvv.append(m_vhvv)

                s_vwc = pd.to_numeric(df_mean_VWC[date_cols_filtered_sorted].iloc[i], errors='coerce').dropna()
                df_v = pd.DataFrame({'date': pd.to_datetime(s_vwc.index, format='%Y%m%d'), 'VWC': s_vwc.values}).sort_values('date')
                df_v['date'] = df_v['date'].astype('datetime64[ns]')
                if df_v.empty or df_b.empty:
                    continue

                m = pd.merge_asof(df_v, df_b, on='date', direction='nearest', tolerance=tolleranza_giorni)
                m = m.dropna(subset=['biom_value'])
                if m.empty:
                    continue
                m = m.rename(columns={'date': 'date_vwc'})
                m['days_difference'] = (m['date_vwc'] - m['date_biom']).dt.days.abs()
                m['Field_ID'] = str(id_current)
                m['CROP'] = crop_current
                lista_risultati.append(m)

            df_regr = pd.concat(lista_risultati, ignore_index=True)[COLS_REGR] if lista_risultati else pd.DataFrame(columns=COLS_REGR)
            # Una misura in situ usata una sola volta (la data SAR più vicina)
            df_regr = (df_regr.sort_values('days_difference')
                            .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
                            .sort_values(['Field_ID', 'date_vwc'])
                            .reset_index(drop=True))
            out_dir_regr = out_dir
            os.makedirs(out_dir_regr, exist_ok=True)
            # Purezza dei pixel del campo sulla griglia del VWC (solo informativa; a 100 m vale 1)
            _pix = pd.concat(pix_list, ignore_index=True).drop_duplicates('id') if pix_list else None
            if _pix is not None:
                df_regr = add_purity(df_regr, 'Field_ID', _pix)
            df_regr.to_excel(f'{out_dir_regr}/data_for_regression_{TYPE}.xlsx', index=False)
            save_vhvv_regression(lista_vhvv, f'{out_dir_regr}/data_for_regression_VHVV.xlsx')
            print(f"{ORBITA}{TRACK} bpp {bpp}: {len(df_regr)} coppie SAR-in situ entro {t_days}")

            # ------------------------------------------------------------------
            # Regressione VWC ottico (interpolato) vs VWC S1, tutti i campi
            # ------------------------------------------------------------------
            '''df_vwc_opt_melt = df_interp_opt.melt(id_vars=['id'], value_vars=date_cols_opt,
                                                var_name='date_str', value_name='VWC_opt')
            df_vwc_s1_melt = df_mean_VWC.melt(id_vars=['id'], value_vars=date_cols_opt,
                                            var_name='date_str', value_name='VWC_S1')
            merged_opt_s1 = pd.merge(df_vwc_s1_melt, df_vwc_opt_melt, on=['id', 'date_str'])
            merged_opt_s1['VWC_opt'] = pd.to_numeric(merged_opt_s1['VWC_opt'], errors='coerce')
            merged_opt_s1['VWC_S1'] = pd.to_numeric(merged_opt_s1['VWC_S1'], errors='coerce')
            merged_opt_s1 = merged_opt_s1.dropna(subset=['VWC_S1', 'VWC_opt'])

            if not merged_opt_s1.empty:
                density_plot_regression(
                    merged_opt_s1['VWC_opt'], merged_opt_s1['VWC_S1'],
                    xlabel='VWC Ottico (S2, interpolato su date S1)',
                    ylabel='VWC SAR (S1)',
                    title=f'VWC Ottico vs SAR - bpp {bpp} - {ORBITA}{TRACK}',
                    out_path=f'{out_fig}/regress_VWC_opt_vs_S1_bpp_{bpp}_{ORBITA}{TRACK}.png'
                )
            else:
                print(f"ATTENZIONE: nessuna sovrapposizione VWC_opt/VWC_S1 per bpp={bpp}/{ORBITA}{TRACK}.")'''

            VHVV_stacked = []
            VWC_inter_stacked = []
            for i in range(df_mean_VWC.shape[0]):
                id_current = df_mean_VWC['RASTER_ID'].iloc[i]
                crop_current = crop_map.get(id_current, 'NA')
                n_pix = df_mean_VWC['n_pixels'].iloc[i]

                biom_id = biom_crop[biom_crop['RASTER_ID']==id_current].copy()

                if not biom_id.empty:
                    biom_id = biom_id.groupby('Date_dt', as_index=False).mean(numeric_only=True)
                    biom_id = biom_id.sort_values('Date_dt')

                fig, (axr1, axr2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

                ax1_twin = axr1.twinx()
                ax2_twin = axr2.twinx()

                # ----- Interpolate in situ data -----
                biom_id_reg = biom_id.set_index('Date_dt')
                biom_id_reg.index = pd.to_datetime(biom_id_reg.index).normalize()
                print(biom_id)
                sentinel_dates = pd.to_datetime(date_cols_filtered_sorted).normalize()
                nuovo_indice = biom_id_reg.index.union(sentinel_dates).sort_values()
                VWC_biom_id = biom_id_reg[VWC_COL]
                # limit_area='inside': nessuna estrapolazione prima della prima / dopo l'ultima misura
                df_VWC_inter = (VWC_biom_id.reindex(nuovo_indice)
                                .interpolate(method='time', limit_area='inside').rename('VWC_inter'))
                # Filtro i valori interpolati sulle sole date Sentinel
                df_VWC_inter = df_VWC_inter.loc[sentinel_dates]


                # ---- Calcolo la regressione tra VWC stimato e misurato----
                VWC_inter = np.asarray(df_VWC_inter.values, dtype=float)
                VWC_retr = np.asarray(df_mean_VWC[date_cols_filtered_sorted].iloc[i].values, dtype=float)
                print(f' {len(VWC_inter)}, {len(VWC_retr)}')
                print(f' {VWC_inter}\n {VWC_retr}')
                valid_reg = ~np.isnan(VWC_inter) & ~np.isnan(VWC_retr)
                stats_text = 'n.d.'   # usato anche nel grafico semplice più sotto
                if valid_reg.sum() > 2:
                    x_reg = VWC_inter[valid_reg]
                    y_reg = VWC_retr[valid_reg]
                    fig_lin, ax_lin = plt.subplots(1,1,figsize=[8,8])
                    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(x_reg, y_reg)
                    ax_lin.scatter(x_reg, y_reg)
                    ax_lin.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
                    ax_lin.set_xlabel('in situ VWC (interpolated)', fontsize=FS, fontweight=FW)
                    ax_lin.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
                    global_max = max(np.max(x_reg), np.max(y_reg))

                    ax_lin.set_xlim([0, global_max+0.5])
                    ax_lin.set_ylim([0, global_max+0.5])
                    fig_lin.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK} - {ANNO}', fontsize=FS, fontweight=FW,  y=0.96)
                    if len(x_out) > 0:
                        ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                    ax_lin.text(0.05, 0.95, stats_text, transform=ax_lin.transAxes, fontsize=FS-6,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                    ax_lin.tick_params(axis='both', labelsize=FS)
                    plt.setp(ax_lin.get_yticklabels(), ha='right', fontweight=FW)
                    plt.setp(ax_lin.get_xticklabels(), ha='right', fontweight=FW)
                    if ax_lin.get_legend_handles_labels()[0]:
                        ax_lin.legend(prop={'weight': FW, 'size': 20})
                    fig_lin.savefig(f'{out_fig}/regress_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{ANNO}_{TYPE}.png')
                    plt.close(fig_lin)
                else:
                    print(f"Campo {id_current}: coppie in situ/SAR insufficienti per la regressione ({valid_reg.sum()}).")

                # ------------------------------------------------------------------
                # Regressione VWC ottico (interpolato) vs biomassa in situ, per campo
                # Disattivata: df_interp_opt non è disponibile per questo dataset.
                # Per riattivarla, ripristinare interpolate_vwc_dates(...) sopra e togliere le virgolette.
                # ------------------------------------------------------------------
                VWC_opt_field = np.full(len(date_cols_filtered_sorted), np.nan)
                '''row_opt = df_interp_opt[df_interp_opt['id'] == id_current]
                if not row_opt.empty and not biom_id.empty:
                    s_opt = pd.to_numeric(row_opt.iloc[0][date_cols_filtered_sorted], errors='coerce')
                    VWC_opt_field = s_opt.values

                    mask_opt_valid = ~np.isnan(VWC_opt_field) & ~np.isnan(VWC_inter)
                    if mask_opt_valid.sum() > 3:
                        fig_lin_opt, ax_lin_opt = plt.subplots(1, 1, figsize=[8, 8])
                        x_opt, y_opt, x_out_opt, y_out_opt, x_line_opt, y_line_opt, stats_text_opt = calc_stats_std(
                            VWC_inter[mask_opt_valid], VWC_opt_field[mask_opt_valid])
                        ax_lin_opt.scatter(VWC_inter[mask_opt_valid], VWC_opt_field[mask_opt_valid], color='darkorange')
                        ax_lin_opt.plot(x_line_opt, y_line_opt, 'orange', linestyle='--', alpha=0.7, lw=2)
                        ax_lin_opt.set_xlabel('in situ VWC (interpolated)', fontsize=FS, fontweight=FW)
                        ax_lin_opt.set_ylabel('VWC from S2 (interpolated)', fontsize=FS, fontweight=FW)
                        global_max_opt = max(np.nanmax(VWC_inter[mask_opt_valid]), np.nanmax(VWC_opt_field[mask_opt_valid]))
                        ax_lin_opt.set_xlim([0, global_max_opt + 0.5])
                        ax_lin_opt.set_ylim([0, global_max_opt + 0.5])
                        fig_lin_opt.suptitle(f'Field: {id_current} - VWC from S2 vs in situ - bpp: {bpp} - {ORBITA}{TRACK}',
                                            fontsize=FS, fontweight=FW, y=0.96)
                        if len(x_out_opt) > 0:
                            ax_lin_opt.scatter(x_out_opt, y_out_opt, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                        ax_lin_opt.text(0.05, 0.95, stats_text_opt, transform=ax_lin_opt.transAxes, fontsize=FS-6,
                                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                        ax_lin_opt.tick_params(axis='both', labelsize=FS)
                        plt.setp(ax_lin_opt.get_yticklabels(), ha='right', fontweight=FW)
                        plt.setp(ax_lin_opt.get_xticklabels(), ha='right', fontweight=FW)
                        if ax_lin_opt.get_legend_handles_labels()[0]:
                            ax_lin_opt.legend(prop={'weight': FW, 'size': 20})
                        fig_lin_opt.savefig(f'{out_fig}/regress_VWC_opt_vs_insitu_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{ANNO}.png')
                        plt.close(fig_lin_opt)
                    else:
                        VWC_opt_field = np.full(len(date_cols_filtered_sorted), np.nan)
                else:
                    VWC_opt_field = np.full(len(date_cols_filtered_sorted), np.nan)'''

                # ---- Calcolo la regressione tra VWC misurato e VH/VV ----

                VWC_inter = np.asarray(df_VWC_inter.values, dtype=float)
                #VV_f = 1/(df_mean_VV[date_cols_filtered_sorted].iloc[i].values)
                VHVV_f = np.asarray(df_mean_VHVV[date_cols_filtered_sorted].iloc[i].values, dtype=float)
                VHVV_stacked.append(VHVV_f)
                VWC_inter_stacked.append(VWC_inter)



                # --- Barplot del numero di pixel nulli e negativi per ogni campo e per ogni data ---
                fig_bar, ax_bar = plt.subplots(2,1, figsize=[12,10], sharex=True)
                ax_bar1, ax_bar2 = ax_bar.flatten()
                ax_bar1.bar(date_axis_datetime, df_nan_VWC[date_cols_filtered_sorted].iloc[i], width = 5)
                ax_bar1.set_ylabel('N° pixels', fontsize=FS, fontweight=FW)
                ax_bar1.set_xlabel('Date', fontsize=FS, fontweight=FW)
                ax_bar1.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=FS, fontweight=FW)

                ax_bar1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                ax_bar1.set_title('NaN pixels per date', fontsize=FS, fontweight=FW)
                ax_bar2.bar(date_axis_datetime, df_invalid_VWC[date_cols_filtered_sorted].iloc[i], width = 5)
                ax_bar2.set_ylabel('N° pixels', fontsize=FS, fontweight=FW)
                ax_bar2.set_xlabel('Date', fontsize=FS, fontweight=FW)
                ax_bar2.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=FS, fontweight=FW)
                ax_bar2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                ax_bar2.set_title('Negative pixels per date', fontsize=FS, fontweight=FW)
                fig_bar.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK} - {ANNO} \n n° field pixels: {n_pix}', fontsize=FS, fontweight=FW,  y=0.99)
                fig_bar.subplots_adjust(top=0.82, right=0.75, left=0.1, bottom=0.18)
                plt.setp(ax_bar2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax_bar1.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax_bar2.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
                fig_bar.savefig(f'{out_fig}/invalid_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{ANNO}_{TYPE}.png')
                plt.close(fig_bar)



                # --- PLOT 1: VH/VV e VWC (SATELLITE) ---
                #l1, = axr1.plot(date_axis_datetime, df_mean_VHVV[date_cols_filtered_sorted].iloc[i], color='red', marker='^', linestyle='-', linewidth = 3, label='VH/VV')

                l2 = ax1_twin.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                                        yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o', linestyle='--',
                                        capsize=3, label='estim VWC', elinewidth=2, linewidth = 3, alpha=0.8)

                # --- VWC ottico (S2 interpolato) nel grafico serie temporale ---
                lines_1 = [l2]
                if not np.all(np.isnan(VWC_opt_field)):
                    l_opt, = ax1_twin.plot(date_axis_datetime, VWC_opt_field,
                                            color='darkorange', marker='^', linestyle='-', linewidth=3, label='VWC from S2')
                    lines_1.append(l_opt)

                # --- PLOT 1: VWC MISURATO (IN-SITU) ---
                if not biom_id.empty:
                    l5, = ax1_twin.plot(biom_id['Date_dt'].values, biom_id[VWC_PLOT_COL].values,
                                        color='black', marker='*', linestyle='-', linewidth=3, label='in situ  VWC')
                    lines_1.append(l5)

                #axr1.set_ylabel('VH/VV [ratio]', color='red', fontsize=FS)
                ax1_twin.set_ylabel('VWC [kg/m²]', color='green', fontsize=FS, fontweight=FW, labelpad=40)

                # --- PLOT 2: VV e SSM (SATELLITE) ---
                '''l3, = axr2.plot(date_axis_datetime, df_mean_alpha2[date_cols_filtered_sorted].iloc[i],
                                color='blue', marker='s', linestyle='-', linewidth = 3, label='alpha2')'''
                l4, = ax2_twin.plot(date_axis_datetime, df_mean_SSM[date_cols_filtered_sorted].iloc[i].values/10000,
                                    color='orange', marker='x', linestyle='--', linewidth = 3, label='SSM')

                axr2.set_yticks([])   # alpha2 disattivato: l'asse sinistro resta vuoto
                ax2_twin.set_ylabel('SSM [m³/m³]', color='orange',fontsize=FS, fontweight=FW, labelpad=40)

                # --- GESTIONE GRAFICA DELL'ASSE TIMELINE ---
                axr2.set_xlabel('Data',fontsize=FS, fontweight=FW)
                axr2.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=FS, fontweight=FW)
                axr2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                plt.setp(axr2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(axr1.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
                plt.setp(axr2.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax1_twin.get_yticklabels(), ha='left', fontsize=FS, fontweight=FW)
                plt.setp(ax2_twin.get_yticklabels(), ha='left', fontsize=FS, fontweight=FW)

                axr1.grid(True, linestyle='--', alpha=0.4)
                axr2.grid(True, linestyle='--', alpha=0.4)

                lines = lines_1 + [ l4]
                labels = [line.get_label() for line in lines]
                fig.legend(lines, labels, loc='center left', bbox_to_anchor=(0.7, 0.5), prop={'weight': FW, 'size': 20})

                fig.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK} - {ANNO}', fontsize=FS, fontweight=FW)
                fig.subplots_adjust(top=0.82, right=0.6, left=0.1, bottom=0.18)
                #plt.show()
                fig.savefig(f'{out_fig}/time_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{ANNO}_{TYPE}.png')
                plt.close(fig)




                # ------------------ Grafico Semplice Inizio ---------------
                # --- PLOT: VWC misurato (in situ) vs stimato (satellite) vs ottico, con statistiche di regressione ---
                fig_vwc, ax_vwc = plt.subplots(1, 1, figsize=[10, 7])

                l2 = ax_vwc.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                        yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o',
                        linestyle='--', capsize=3, label='estim VWC', elinewidth=2, linewidth=3, alpha=0.8)

                lines = [l2]

                # --- VWC ottico anche nel grafico semplice ---
                if not np.all(np.isnan(VWC_opt_field)):
                    l_opt2, = ax_vwc.plot(date_axis_datetime, VWC_opt_field,
                                        color='darkorange', marker='^', linestyle='-', linewidth=3, label='VWC from S2')
                    lines.append(l_opt2)

                if not biom_id.empty:
                    l5, = ax_vwc.plot(biom_id['Date_dt'].values, biom_id[VWC_PLOT_COL].values,
                        color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                    lines.append(l5)

                ax_vwc.set_ylabel('VWC [kg/m²]', fontsize=FS, fontweight=FW, labelpad=15)
                ax_vwc.set_xlabel('Data', fontsize=FS, fontweight=FW)

                ax_vwc.set_xticks(date_axis_datetime)
                ax_vwc.set_xticklabels(date_axis_datetime, fontsize=FS, fontweight=FW)
                ax_vwc.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                plt.setp(ax_vwc.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax_vwc.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)

                ax_vwc.grid(True, linestyle='--', alpha=0.4)
                ax_vwc.tick_params(axis='both', labelsize=FS)

                # Legenda in alto a sinistra, statistiche in alto a destra: non si sovrappongono
                labels = [line.get_label() for line in lines]
                ax_vwc.legend(lines, labels, loc='upper left', framealpha=0.9, prop={'weight': FW, 'size': 20})

                ax_vwc.text(0.98, 0.97, stats_text, transform=ax_vwc.transAxes, fontsize=FS,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.92, edgecolor='gray'))

                fig_vwc.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp} - {ORBITA}{TRACK} - {ANNO}',
                    fontsize=FS, fontweight=FW, y=0.97)
                fig_vwc.subplots_adjust(top=0.88, bottom=0.22, left=0.1, right=0.97)

                fig_vwc.savefig(f'{out_fig}/vwc_insitu_vs_estim_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{ANNO}_{TYPE}.png',
                    dpi=200, bbox_inches='tight')
                plt.close(fig_vwc)


                # ------------------ Grafico Semplice Fine ---------------

                # ------------------------------------------------------------------
                # SSM in situ (stazione) sull'asse destro, VWC in situ sul sinistro
                # Solo per il campo che contiene la stazione (FIELD_SSM)
                # ------------------------------------------------------------------
                if in_situ_SSM is not None and pd.to_numeric(id_current, errors='coerce') == FIELD_SSM:
                    # Finestra temporale: periodo delle date SAR usate
                    t0 = date_axis_datetime.min() - tolleranza_giorni
                    t1 = date_axis_datetime.max() + pd.Timedelta(days=1)
                    ssm_st = in_situ_SSM[(in_situ_SSM['Datetime'] >= t0) & (in_situ_SSM['Datetime'] <= t1)]

                    fig_ssm, ax_v = plt.subplots(1, 1, figsize=[10, 6])
                    ax_s = ax_v.twinx()
                    lines_ssm = []

                    # Asse sinistro: VWC in situ
                    if not biom_id.empty:
                        biom_id_plot = biom_id.iloc[2:]
                        l_v, = ax_v.plot(biom_id_plot['Date_dt'].values, biom_id_plot[VWC_PLOT_COL].values, color='darkgreen', linestyle='-', linewidth=4,marker = 'o', markersize = 12, label='in situ VWC')
                        lines_ssm.append(l_v)
                    ax_v.set_ylabel('VWC [kg/m²]', fontsize=FS, fontweight=FW)

                    # Asse destro: SSM misurata dalla stazione
                    if ssm_st.empty:
                        print(f"Campo {id_current}: nessuna SSM in situ ({SSM_STATION}) tra {t0:%Y-%m-%d} e {t1:%Y-%m-%d}")
                    else:
                        l_st, = ax_s.plot(ssm_st['Datetime'], ssm_st['SM_mean'], color='tab:blue', linewidth=2, label=f'in situ SSM ')
                        lines_ssm.append(l_st)

                    ax_s.set_ylabel('SSM [m³/m³]', fontsize=FS, fontweight=FW, labelpad=15)

                    ax_v.set_xlabel('Date', fontsize=FS, fontweight=FW)
                    ax_v.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                    plt.setp(ax_v.get_xticklabels(), rotation=0, ha='right', fontsize=FS, fontweight=FW)
                    plt.setp(ax_v.get_yticklabels(), fontsize=FS, fontweight=FW)
                    plt.setp(ax_s.get_yticklabels(), fontsize=FS, fontweight=FW)
                    ax_v.grid(True, linestyle='--', alpha=0.4)

                    if lines_ssm:
                        ax_v.legend(lines_ssm, [ln.get_label() for ln in lines_ssm], loc='upper left',
                                    framealpha=0.9, prop={'weight': FW, 'size': FS - 4})

                    fig_ssm.savefig(f'{out_fig}/ssm_insitu_estim_vwc_field_{id_current}_{crop_current}_{ORBITA}{TRACK}_{ANNO}.png',
                                    dpi=200, bbox_inches='tight')
                    plt.close(fig_ssm)



            # ------------------------------------------------------------------
            # Regressione VH/VV (dB) vs VWC in situ interpolato, tutti i campi
            # ------------------------------------------------------------------
            print(f' {len(VWC_inter_stacked)}, {len(VHVV_stacked)}')
            # Le liste contengono un array per campo: si uniscono in un unico vettore
            x_all = np.concatenate(VWC_inter_stacked) if VWC_inter_stacked else np.array([])
            v_all = np.concatenate(VHVV_stacked) if VHVV_stacked else np.array([])
            y_all = 10*np.log10(np.where(v_all > 0, v_all, np.nan))
            ok_all = np.isfinite(x_all) & np.isfinite(y_all)
            if ok_all.sum() > 2:
                x_all, y_all = x_all[ok_all], y_all[ok_all]
                fig_lin, ax_lin = plt.subplots(1,1,figsize=[8,8])
                x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(x_all, y_all)
                ax_lin.scatter(x_all, y_all, color = 'darkolivegreen')
                ax_lin.plot(x_line, y_line, 'k--', alpha=0.5, lw=2)
                ax_lin.set_xlabel('measured VWC [kg/m^2] (interpolated)', fontsize=FS, fontweight=FW)
                ax_lin.set_ylabel('C-band VH/VV [dB]', fontsize=FS, fontweight=FW)
                ax_lin.tick_params(axis='both', labelsize=FS)
                fig_lin.suptitle(f'  measured VWC vs VH/VV {ANNO} - {ORBITA}{TRACK} \n campaign fields ({", ".join(map(str, crops))})', fontsize=FS, fontweight=FW,  y=0.96)
                if len(x_out) > 0:
                    ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                ax_lin.text(0.7, 0.05, stats_text, transform=ax_lin.transAxes, fontsize=FS-6, fontweight=FW,
                        verticalalignment='bottom',horizontalalignment = 'left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                plt.setp(ax_lin.get_yticklabels(),ha='right',  fontweight=FW)
                plt.setp(ax_lin.get_xticklabels(), ha='right', fontweight=FW)
                if ax_lin.get_legend_handles_labels()[0]:
                    ax_lin.legend(prop={'weight': FW, 'size': 20})
                fig_lin.savefig(f'{out_fig}/regress_VHVV_VWC_allfields_bpp_{bpp}_{ORBITA}{TRACK}_{ANNO}_{TYPE}.png')
                plt.close(fig_lin)
            else:
                print(f"Punti insufficienti ({ok_all.sum()}) per la regressione VH/VV - VWC {ANNO} {ORBITA}{TRACK}")
