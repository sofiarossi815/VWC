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
    cols = ['Field_ID', 'date_sar', 'VHVV', 'date_biom', 'biom_value', 'days_difference']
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

SITO = "ApulianTav"
ANNO = 2022
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
RONs = [ 'A146', 'D124', 'A44']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.1]
TYPE = '250m_sm_avg'
V = 18
version = f'_V{V}'

ORBIT_S2 = "U"
TRACK_S2 = "0"
METHOD = "Val"
CROP_OPT = "all"

# --- Impostazioni tipografiche comuni a tutti i plot ---
FS = 20
FW = 'bold'

# --- Confronto SSM in situ / SSM stimata / VWC in situ (solo un campo) ---
FIELD_SSM = 1                  # 'id' del campo che contiene la stazione
SSM_STATION = 'CREA_DW_29'     # stazione in situ (file {SSM_STATION}.csv)
SSM_INSITU_SCALE = 1.0         # es. 0.01 se SM_mean è in % vol.

# Orario (UTC) di acquisizione: le date SAR non hanno l'ora
ACQ_TIME = {'A146': pd.Timedelta(hours=17), 'D124': pd.Timedelta(hours=5), 'A44': pd.Timedelta(hours=17)}

############################################
# ----------------- INPUTS -----------------
############################################

biom_shape = gpd.read_file('/home/rossi/mnt/ocean/projects/ASI_SARAGRI_multimission_multifrequency/ground_data/ApulianTavoliere/SARAGRI_campagna2022/2022_Dataset_SARAGRI_CREA_SHP_2022.09.29/2022_Dataset_SARAGRI_CREA_SHP_2022.09.29.shp')
biom = pd.read_excel('/home/rossi/VWC/SARAGRI/Dataset_SARAGRI_CREA_Durum Wheat & Mustard_2022.xlsx')
crop_shape = gpd.read_file('/home/rossi/mnt/ocean/projects/ASI_SARAGRI_multimission_multifrequency/ground_data/ApulianTavoliere/SARAGRI_campagna2022/2022_FRUMENTO/FRUMENTO.shp')

in_situ_SSM = pd.read_csv(f'/home/rossi/mnt/ocean/data/insitu_data/calibration/AT_c_temp/{SSM_STATION}.csv', sep = ',')
in_situ_SSM['Datetime'] = pd.to_datetime(in_situ_SSM['Datetime'])
in_situ_SSM['SM_mean'] = pd.to_numeric(in_situ_SSM['SM_mean'], errors='coerce') * SSM_INSITU_SCALE
in_situ_SSM = in_situ_SSM.dropna(subset=['Datetime', 'SM_mean']).sort_values('Datetime')

crop_raster_path = f'/home/rossi/VWC/SARAGRI/SARAGRI_2022_wheat.tif'
crop_raster = open_raster(crop_raster_path)

# Percorsi immagini
out_fig = f"/home/rossi/VWC/SARAGRI/figures{version}"
os.makedirs(out_fig, exist_ok = True)




# --- Dati VWC ottici (comuni, non dipendono da RON/bpp) ---

df_VWC_opt = get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBIT_S2, TRACK_S2, METHOD, CROP_OPT)
VWC_opt_stack = load_stack_from_df(df_VWC_opt, "VWC_opt")
out_dir_vwc_opt = f"/home/rossi/VWC/SARAGRI/fieldscale_vwc_opt"
os.makedirs(out_dir_vwc_opt, exist_ok=True)
SARAGRI_get_field_scale_info_fast(df_VWC_opt, crop_shape, crop_raster, VWC_opt_stack, out_dir_vwc_opt, "VWC_opt", ANNO, ORBIT_S2, TRACK_S2)

OPT_PARAM = {}   # TYPE -> nome del file del CWC S2 sulla griglia del VWC SAR
for RON in RONs:
    match = re.match(r"([a-zA-Z])(\d+)", RON)
    ORBITA = match.group(1)
    TRACK = match.group(2)
    print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
    for bpp in bpp_list:
        ############################################
        # ----------------- OUTPUTS -----------------
        ############################################

        out_dir_VWC = f"/home/rossi/VWC/SARAGRI/fieldscale_2022_{SENS}_{ORBITA}{TRACK}_{bpp}{version}"
        os.makedirs(out_dir_VWC, exist_ok = True)
        out_dir = f"/home/rossi/VWC/SARAGRI/fieldscale_2022_{SENS}_{ORBITA}{TRACK}"
        os.makedirs(out_dir, exist_ok = True)


        ############################################
        # -------------- PROCESSING ----------------
        ############################################

        crop_raster = open_raster(crop_raster_path)

        df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, TYPE)
        if df_VWC is None or df_VWC.empty:
            print(f"[SKIP] nessuna mappa VWC {TYPE} V{V} nel DB per {ANNO} {ORBITA}{TRACK} bpp={bpp}")
            continue
        VWC_stack = load_stack_from_df(df_VWC, "VWC")
        # Indici dei campi sulla griglia del VWC (250 m: nearest = sottopixel centrale); il resto resta a 100 m
        crop_raster_VWC, pix_VWC = crop_raster_to_grid(crop_raster_path, df_VWC['filepath'].iloc[0])
        pix_VWC.to_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx", index=False)
        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
        df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
        df_alpha2 = concat_and_dedup(df_prec = df_alpha2)
        df_SSM = concat_and_dedup(df_prec = df_SSM)
        vh_stack = load_stack_from_df(df_vh, "VH")
        vv_stack = load_stack_from_df(df_vv, "VV")
        alpha2_stack = load_stack_from_df(df_alpha2, "alpha2")

        vhvv_stack = vh_stack/vv_stack
        ssm_stack = load_stack_from_df(df_SSM, "SSM")
        # CWC S2 alla stessa risoluzione del VWC SAR (250 m: media 3x3 come per il SAR), una volta per anno
        if TYPE not in OPT_PARAM:
            opt_c, opt_agg = stack_to_vwc_grid(VWC_opt_stack, df_VWC['filepath'].iloc[0])
            OPT_PARAM[TYPE] = f"VWC_opt_{TYPE}" if opt_agg else "VWC_opt"
            if opt_agg:
                SARAGRI_get_field_scale_info_fast(df_VWC_opt, crop_shape, crop_raster_VWC, opt_c, out_dir_vwc_opt, OPT_PARAM[TYPE], ANNO, ORBIT_S2, TRACK_S2)
        opt_param = OPT_PARAM[TYPE]
        SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster_VWC, VWC_stack, out_dir_VWC, f"VWC_{bpp}_{TYPE}", ANNO, ORBITA, TRACK)
        SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vhvv_stack, out_dir, f"VHVV", ANNO, ORBITA, TRACK)

        SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vv_stack, out_dir, f"VV", ANNO, ORBITA, TRACK)
        SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, ssm_stack, out_dir, f"SSM", ANNO, ORBITA, TRACK)
        SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vh_stack, out_dir, f"VH", ANNO, ORBITA, TRACK)
        SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, alpha2_stack, out_dir, f"alpha2", ANNO, ORBITA, TRACK)

        ############################################
        # ----------- RESULTS ANALYSIS -------------
        ############################################
        df_mean_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_stds_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_nan_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_invalid_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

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

        df_mean_alpha2 = pd.read_excel(f"{out_dir}/alpha2_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_stds_alpha2 = pd.read_excel(f"{out_dir}/alpha2_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_nan_alpha2 = pd.read_excel(f"{out_dir}/alpha2_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_invalid_alpha2 = pd.read_excel(f"{out_dir}/alpha2_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

        df_mean_VWC_opt = pd.read_excel(f"{out_dir_vwc_opt}/{opt_param}_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")


        df_pixels = df_mean_VV[['id', 'n_pixels']].copy()

        dataframes = {
            "VWC_mean": df_mean_VWC,
            "VWC_std": df_stds_VWC,
            "VV": df_mean_VV,
            "VHVV": df_mean_VHVV,
            "SSM": df_mean_SSM,
            "alpha2" : df_mean_alpha2,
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

        new_order = ['id'] + sorted_common_dates + ['n_pixels']

        # 2. Allineamento strutturale dei DataFrame
        final_dfs = {}
        for name, df in dataframes.items():
            # Rimozione colonne artefatto
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

            # Integrazione dei dati spaziali
            if 'n_pixels' not in df.columns:
                df = df.merge(df_pixels, on='id', how='left')

            # Uniformazione dei nomi delle colonne temporali in formato stringa
            df.columns = [str(c) if str(c).isdigit() and len(str(c)) == 8 else c for c in df.columns]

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
        df_mean_alpha2 = final_dfs["alpha2"]

        risultati_ssm = []
        risultati_avanzati = []
        mese_inizio = 3
        mese_fine = 6

        date_cols = sorted_common_dates
        # Mantiene l'ordine originale dei file Excel per le elaborazioni numeriche
        date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
        date_cols_array = np.array(date_cols_filtered)

        for i in range(df_mean_VWC.shape[0]):
            id_ = df_mean_VWC['id'].iloc[i]
            n_pix = df_mean_VWC['n_pixels'].iloc[i]

            vwc = df_mean_VWC[date_cols_filtered].iloc[i].values
            vhvv = df_mean_VHVV[date_cols_filtered].iloc[i].values
            ssm = df_mean_SSM[date_cols_filtered].iloc[i].values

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


        nuovi_nomi = {}
        for col in biom.columns:
            if 'Ref_N' in col:
                nuovi_nomi[col] = 'Ref_N'
            elif 'Date' in col:
                nuovi_nomi[col] = 'Date'

        biom = biom.rename(columns=nuovi_nomi)
        biom.columns = biom.columns.str.strip()

        biom_crop = biom[biom['Ref_N'].str.startswith('FRU', na=False)].copy()
        biom_crop['Date_dt'] = pd.to_datetime(biom_crop['Date'])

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

        df_interp_opt, date_cols_opt = interpolate_vwc_dates(df_mean_VWC, df_mean_VWC_opt, id_col='id')
        print(f"df_interp_opt: {df_interp_opt.shape[0]} righe, valori non-NaN totali: {df_interp_opt[date_cols_opt].notna().sum().sum()}")

        # ------------------------------------------------------------------
        # Match SAR - in situ "nearest" (stesso metodo di Cologne e SENSAGRI)
        # salvato in data_for_regression.xlsx per il confronto multi-anno
        # ------------------------------------------------------------------
        t_days = '5 days'
        tolleranza_giorni = pd.Timedelta(t_days)
        COLS_REGR = ['Field_ID', 'date_vwc', 'VWC', 'date_biom', 'biom_value', 'days_difference']
        lista_risultati = []
        lista_vhvv = []
        for i in range(df_mean_VWC.shape[0]):
            id_current = df_mean_VWC['id'].iloc[i]
            # (?!\d): ESU1 non deve agganciare ESU10, ESU11, ...
            biom_id_m = biom_crop[biom_crop['Ref_N'].str.contains(rf"ESU{id_current}(?!\d)", na=False, regex=True)]
            if biom_id_m.empty:
                continue
            df_b = (biom_id_m.groupby('Date_dt', as_index=False)['VWC_avg'].mean()
                             .rename(columns={'Date_dt': 'date', 'VWC_avg': 'biom_value'})
                             .dropna(subset=['biom_value']).sort_values('date'))
            df_b['date'] = df_b['date'].astype('datetime64[ns]')
            df_b['date_biom'] = df_b['date']

            # VH/VV vs in situ: match indipendente dalla validità del VWC stimato
            row_vhvv = df_mean_VHVV[df_mean_VHVV['id'] == id_current]
            if not row_vhvv.empty:
                lista_vhvv.append(match_sar_insitu(row_vhvv.iloc[0][date_cols_filtered_sorted], df_b,
                                                   tolleranza_giorni, 'VHVV', id_current))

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
            lista_risultati.append(m)

        df_regr = pd.concat(lista_risultati, ignore_index=True)[COLS_REGR] if lista_risultati else pd.DataFrame(columns=COLS_REGR)
        # Una misura in situ usata una sola volta (la data SAR più vicina)
        df_regr = (df_regr.sort_values('days_difference')
                          .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
                          .sort_values(['Field_ID', 'date_vwc'])
                          .reset_index(drop=True))
        out_dir_regr = f"/home/rossi/VWC/SARAGRI/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}"
        os.makedirs(out_dir_regr, exist_ok=True)
        # Purezza dei pixel del campo sulla griglia del VWC (solo informativa)
        _pix = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") if os.path.exists(f"{out_dir_VWC}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") else None
        df_regr = add_purity(df_regr, 'Field_ID', _pix)
        df_regr.to_excel(f'{out_dir_regr}/data_for_regression_{TYPE}.xlsx', index=False)
        save_vhvv_regression(lista_vhvv, f'{out_dir_regr}/data_for_regression_VHVV.xlsx')
        print(f"SARAGRI {ORBITA}{TRACK} bpp {bpp}: {len(df_regr)} coppie SAR-in situ entro {t_days}")

        # ------------------------------------------------------------------
        # Regressione VWC ottico (interpolato) vs VWC S1, tutti i campi
        # ------------------------------------------------------------------
        df_vwc_opt_melt = df_interp_opt.melt(id_vars=['id'], value_vars=date_cols_opt,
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
                xlabel='CWC ottico (S2, interpolato su date S1)',
                ylabel='VWC SAR (S1)',
                title=f'CWC ottico (S2) vs VWC SAR - bpp {bpp} - {ORBITA}{TRACK}',
                out_path=f'{out_fig}/regress_VWC_opt_vs_S1_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png'
            )
        else:
            print(f"ATTENZIONE: nessuna sovrapposizione VWC_opt/VWC_S1 per bpp={bpp}/{ORBITA}{TRACK}.")

        VHVV_stacked = []
        VWC_inter_stacked = []
        for i in range(df_mean_VWC.shape[0]):
            id_current = df_mean_VWC['id'].iloc[i]
            crop_current = 'WHEAT'
            n_pix = df_mean_VWC['n_pixels'].iloc[i]

            # (?!\d): ESU1 non deve agganciare ESU10, ESU11, ...
            biom_id = biom_crop[biom_crop['Ref_N'].str.contains(rf"ESU{id_current}(?!\d)", na=False, regex=True)].copy()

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
            VWC_biom_id = biom_id_reg['VWC_avg']
            df_VWC_inter = VWC_biom_id.reindex(nuovo_indice).interpolate(method='time').rename('VWC_inter')
            # Filtro i valori inte
            df_VWC_inter = df_VWC_inter.loc[sentinel_dates]


            # ---- Calcolo la regressione tra VWC stimato e misurato----
            VWC_inter = df_VWC_inter.values
            VWC_retr = df_mean_VWC[date_cols_filtered_sorted].iloc[i].values
            print(f' {len(VWC_inter)}, {len(VWC_retr)}')
            print(f' {VWC_inter}\n {VWC_retr}')
            valid_reg = ~np.isnan(np.asarray(VWC_inter, dtype=float)) & ~np.isnan(np.asarray(VWC_retr, dtype=float))
            stats_text = 'n.d.'   # usato anche nel grafico semplice più sotto
            if valid_reg.sum() > 2:
                fig_lin, ax_lin = plt.subplots(1,1,figsize=[8,8])
                x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(VWC_inter, VWC_retr)
                ax_lin.scatter(VWC_inter, VWC_retr)
                ax_lin.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
                ax_lin.set_xlabel('in vitu VWC (interpolated)', fontsize=FS, fontweight=FW)
                ax_lin.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
                global_max = max(np.nanmax(VWC_inter), np.nanmax(VWC_retr))

                ax_lin.set_xlim([0, global_max+0.5])
                ax_lin.set_ylim([0, global_max+0.5])
                fig_lin.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK}', fontsize=FS, fontweight=FW,  y=0.96)
                if len(x_out) > 0:
                    ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
                ax_lin.text(0.05, 0.95, stats_text, transform=ax_lin.transAxes, fontsize=FS-6,
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                ax_lin.tick_params(axis='both', labelsize=FS)
                plt.setp(ax_lin.get_yticklabels(), ha='right', fontweight=FW)
                plt.setp(ax_lin.get_xticklabels(), ha='right', fontweight=FW)
                if ax_lin.get_legend_handles_labels()[0]:
                    ax_lin.legend(prop={'weight': FW, 'size': 20})
                fig_lin.savefig(f'{out_fig}/regress_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png')
                plt.close(fig_lin)
            else:
                print(f"Campo {id_current}: coppie in situ/SAR insufficienti per la regressione ({valid_reg.sum()}).")

            # ------------------------------------------------------------------
            # Regressione VWC ottico (interpolato) vs biomassa in situ, per campo
            # ------------------------------------------------------------------
            row_opt = df_interp_opt[df_interp_opt['id'] == id_current]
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
                    ax_lin_opt.set_ylabel('CWC from S2 (interpolated)', fontsize=FS, fontweight=FW)
                    global_max_opt = max(np.nanmax(VWC_inter[mask_opt_valid]), np.nanmax(VWC_opt_field[mask_opt_valid]))
                    ax_lin_opt.set_xlim([0, global_max_opt + 0.5])
                    ax_lin_opt.set_ylim([0, global_max_opt + 0.5])
                    fig_lin_opt.suptitle(f'Field: {id_current} - CWC from S2 vs in situ VWC - bpp: {bpp} - {ORBITA}{TRACK}',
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
                    fig_lin_opt.savefig(f'{out_fig}/regress_VWC_opt_vs_insitu_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png')
                    plt.close(fig_lin_opt)
                else:
                    VWC_opt_field = np.full(len(date_cols_filtered_sorted), np.nan)
            else:
                VWC_opt_field = np.full(len(date_cols_filtered_sorted), np.nan)

            # ---- Calcolo la regressione tra VWC misurato e 1/VV ----

            VWC_inter = df_VWC_inter.values
            #VV_f = 1/(df_mean_VV[date_cols_filtered_sorted].iloc[i].values)
            VHVV_f = df_mean_VHVV[date_cols_filtered_sorted].iloc[i].values
            VHVV_stacked.append(VHVV_f)
            VWC_inter_stacked.append(VWC_inter)



                # --- Barplot dei del numero di pixel nulli e negativi per ogni icampo e per ogni data ---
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
            fig_bar.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK} \n n° field pixels: {n_pix}', fontsize=FS, fontweight=FW,  y=0.99)
            fig_bar.subplots_adjust(top=0.82, right=0.75, left=0.1, bottom=0.18)
            plt.setp(ax_bar2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
            plt.setp(ax_bar1.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
            plt.setp(ax_bar2.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
            fig_bar.savefig(f'{out_fig}/invalid_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png')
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
                                        color='darkorange', marker='^', linestyle='-', linewidth=3, label='CWC from S2')
                lines_1.append(l_opt)

            # --- PLOT 1: VWC MISURATO (IN-SITU) ---
            if not biom_id.empty:
                l5, = ax1_twin.plot(biom_id['Date_dt'].values, biom_id['VWC_avg'].values,
                                    color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                lines_1.append(l5)

            #axr1.set_ylabel('VH/VV [ratio]', color='red', fontsize=FS)
            ax1_twin.set_ylabel('VWC/CWC [kg/m²]', color='green', fontsize=FS, fontweight=FW, labelpad=40)

            # --- PLOT 2: VV e SSM (SATELLITE) ---
            l3, = axr2.plot(date_axis_datetime, df_mean_alpha2[date_cols_filtered_sorted].iloc[i],
                            color='blue', marker='s', linestyle='-', linewidth = 3, label='alpha2')
            l4, = ax2_twin.plot(date_axis_datetime, df_mean_SSM[date_cols_filtered_sorted].iloc[i].values/10000,
                                color='orange', marker='x', linestyle='--', linewidth = 3, label='SSM')

            axr2.set_ylabel('alpha2', color='blue',fontsize=FS, fontweight=FW)
            ax2_twin.set_ylabel('SSM [m³/m³]', color='orange',fontsize=FS, fontweight=FW, labelpad=40)

            # --- GESTIONE GRAFICA DELL'ASSE TIMELINE ---
            axr2.set_xlabel('Date',fontsize=FS, fontweight=FW)
            axr2.set_xticks(date_axis_datetime, labels=date_axis_datetime, fontsize=FS, fontweight=FW)
            axr2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(axr2.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
            plt.setp(axr1.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
            plt.setp(axr2.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
            plt.setp(ax1_twin.get_yticklabels(), ha='left', fontsize=FS, fontweight=FW)
            plt.setp(ax2_twin.get_yticklabels(), ha='left', fontsize=FS, fontweight=FW)

            axr1.grid(True, linestyle='--', alpha=0.4)
            axr2.grid(True, linestyle='--', alpha=0.4)

            lines = lines_1 + [l3, l4]
            labels = [line.get_label() for line in lines]
            fig.legend(lines, labels, loc='center left', bbox_to_anchor=(0.7, 0.5), prop={'weight': FW, 'size': 20})

            fig.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK}', fontsize=FS, fontweight=FW)
            fig.subplots_adjust(top=0.82, right=0.6, left=0.1, bottom=0.18)
            #plt.show()
            fig.savefig(f'{out_fig}/time_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png')
            plt.close(fig)




            # ------------------ Grafico Semplice Inizio ---------------
            # --- PLOT: VWC misurato (in situ) vs stimato (satellite) vs ottico, con statistiche di regressione ---
            fig_vwc, ax_vwc = plt.subplots(1, 1, figsize=[10, 7])

            '''l2 = ax_vwc.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                      yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o',
                      linestyle='--', capsize=3, label='estim VWC', elinewidth=2, linewidth=3, alpha=0.8)'''

            l2, = ax_vwc.plot(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                      color='green', marker='o',linestyle='--', label='estim VWC', linewidth=3, alpha=1)

            lines = [l2]

            # --- VWC ottico anche nel grafico semplice ---
            if not np.all(np.isnan(VWC_opt_field)):
                l_opt2, = ax_vwc.plot(date_axis_datetime, VWC_opt_field,
                                       color='darkorange', marker='^', linestyle='-', linewidth=3, label='CWC from S2')
                lines.append(l_opt2)

            if not biom_id.empty:
                l5, = ax_vwc.plot(biom_id['Date_dt'].values, biom_id['VWC_avg'].values,
                       color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                lines.append(l5)

            ax_vwc.set_ylabel('VWC/CWC [kg/m²]', fontsize=FS, fontweight=FW, labelpad=15)
            ax_vwc.set_xlabel('Date', fontsize=FS, fontweight=FW)

            ax_vwc.set_xticks(date_axis_datetime)
            ax_vwc.set_xticklabels(date_axis_datetime, fontsize=FS, fontweight=FW)
            ax_vwc.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            plt.setp(ax_vwc.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
            plt.setp(ax_vwc.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)

            ax_vwc.grid(True, linestyle='--', alpha=0.4)
            ax_vwc.tick_params(axis='both', labelsize=FS)

                        # Legenda fuori dal grafico, a destra in alto
            labels = [line.get_label() for line in lines]
            ax_vwc.legend(lines, labels,
                          loc='upper left',
                          bbox_to_anchor=(1.02, 1.0),   # x>1 = fuori dagli assi
                          borderaxespad=0,
                          framealpha=0.9,
                          prop={'weight': FW, 'size': 20})

            # Statistiche fuori dal grafico, a destra, sotto la legenda
            ax_vwc.text(1.02, 0.45, stats_text,
                        transform=ax_vwc.transAxes,
                        fontsize=FS,
                        verticalalignment='top',
                        horizontalalignment='left',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.92, edgecolor='gray'))

            fig_vwc.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp} - {ORBITA}{TRACK}',
                             fontsize=FS, fontweight=FW, y=0.97)
            # right < 1 per lasciare spazio a legenda e testo
            fig_vwc.subplots_adjust(top=0.88, bottom=0.22, left=0.1, right=0.72)


            fig_vwc.savefig(f'{out_fig}/vwc_insitu_vs_estim_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png',
                dpi=200, bbox_inches='tight')
            plt.close(fig_vwc)


            # ------------------ Grafico Semplice Fine ---------------

            # ------------------------------------------------------------------
            # SSM in situ (stazione) e stimata (S1) sull'asse destro, VWC in situ sul sinistro
            # Solo per il campo che contiene la stazione (FIELD_SSM)
            # ------------------------------------------------------------------
            if pd.to_numeric(id_current, errors='coerce') == FIELD_SSM:
                ssm_st = in_situ_SSM

                fig_ssm, ax_v = plt.subplots(1, 1, figsize=[10, 6])
                ax_s = ax_v.twinx()
                lines_ssm = []

                # Asse sinistro: VWC in situ
                if not biom_id.empty:
                    biom_id_plot = biom_id.iloc[2:]
                    l_v, = ax_v.plot(biom_id_plot['Date_dt'].values, biom_id_plot['VWC_avg'].values, color='darkgreen', linestyle='-', linewidth=4,marker = 'o', markersize = 12, label='in situ VWC')
                    lines_ssm.append(l_v)
                ax_v.set_ylabel('VWC [kg/m²]', fontsize=FS, fontweight=FW)

                # Asse destro: SSM misurata dalla stazione e stimata da S1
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

                ax_v.legend(lines_ssm, [ln.get_label() for ln in lines_ssm], loc='upper left',
                            framealpha=0.9, prop={'weight': FW, 'size': FS - 4})

                fig_ssm.savefig(f'{out_fig}/ssm_insitu_estim_vwc_field_{id_current}_{crop_current}_{TYPE}.png',
                                dpi=200, bbox_inches='tight')
                plt.close(fig_ssm)



        print(f' {len(VWC_inter_stacked)}, {len(VHVV_stacked)}')
        print(f' {VWC_inter_stacked}\n {VHVV_stacked}')
        fig_lin, ax_lin = plt.subplots(1,1,figsize=[8,8])
        VHVV_stacked = 10*np.log10(VHVV_stacked)
        x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(VWC_inter_stacked, VHVV_stacked)
        print(VHVV_stacked)
        ax_lin.scatter( VWC_inter_stacked,VHVV_stacked, color = 'darkolivegreen')
        ax_lin.plot(x_line, y_line, 'k--', alpha=0.5, lw=2)
        ax_lin.set_xlabel('measured VWC [kg/m^2] (interpolated)', fontsize=FS, fontweight=FW)
        ax_lin.set_ylabel('C-band VH/VV', fontsize=FS, fontweight=FW)
        ax_lin.tick_params(axis='both', labelsize=FS)
        #global_max = max(np.nanmax(VWC_inter), np.nanmax(VV_f))

        #ax_lin.set_xlim([0, global_max+0.5])
        #ax_lin.set_ylim([0, global_max+0.5])
        fig_lin.suptitle(f'  measured VWC vs VH/VV SARAGRI 2022 \n campaign wheat fields', fontsize=FS, fontweight=FW,  y=0.96)
        if len(x_out) > 0:
            ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
        ax_lin.text(0.7, 0.05, stats_text, transform=ax_lin.transAxes, fontsize=FS-6, fontweight=FW,
                verticalalignment='bottom',horizontalalignment = 'left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        plt.setp(ax_lin.get_yticklabels(),ha='right',  fontweight=FW)
        plt.setp(ax_lin.get_xticklabels(), ha='right', fontweight=FW)
        if ax_lin.get_legend_handles_labels()[0]:
            ax_lin.legend(prop={'weight': FW, 'size': 20})
        fig_lin.savefig(f'{out_fig}/regress_VHVV_VWC_{crop_current}_{ORBITA}{TRACK}_{TYPE}.png')
        plt.close(fig_lin)
