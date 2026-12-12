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
from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *
from scipy.stats import pearsonr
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


########################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
ANNI = [2017, 2018]
M_INIZIO = 1
M_FINE = 9
SENS = 'S1'
POL = 'VV'
RONs = ['A146', 'D124', 'A44']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [0.1]

TYPE = '250m_sm_avg'
V = 18
version = f'_V{V}'

# Colture escluse dai grafici di regressione SAR - in situ (restano nel file data_for_regression.xlsx,
# con la colonna CROP presa dallo shapefile dei campi)
EXCLUDE_CROPS = ['Chickpea', 'Olive', 'Vetch']

ORBIT_S2 = "U"
TRACK_S2 = "0"
METHOD = "Val"
CROP_OPT = "all"

# --- Impostazioni tipografiche comuni a tutti i plot ---
FS = 20
FW = 'bold'


############################################
# ----------------- INPUTS -----------------
############################################

for ANNO in ANNI:
    print(ANNO)
    if ANNO == 2017:
        biom = pd.read_excel('/home/rossi/VWC/SENSAGRI/ITALY_BIOM&YIELD_2017_Fresh_Biomass_ord.xlsx')
    elif ANNO == 2018:
        biom = pd.read_excel('/home/rossi/VWC/SENSAGRI/JC_ITALY_BIOM&YIELD_2018_Fresh_Biomass_ord.xlsx')
    crop_shape = gpd.read_file(f'/home/rossi/VWC/SENSAGRI/boundaries_{ANNO}/boundaries_{ANNO}.shp')
    crop_raster_path = f"/home/rossi/VWC/SENSAGRI/SENSAGRI_BIOM_{ANNO}.tif"
    crop_raster = open_raster(crop_raster_path)
    # Percorso figure
    out_fig = f"/home/rossi/VWC/SENSAGRI/figures_{ANNO}{version}"
    os.makedirs(out_fig, exist_ok = True)

    # --- Dati VWC ottici (comuni a tutti i RON/bpp di questo anno) ---
    df_VWC_opt = get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBIT_S2, TRACK_S2, METHOD, CROP_OPT)
    VWC_opt_stack = load_stack_from_df(df_VWC_opt, "VWC_opt")
    out_dir_vwc_opt = f"/home/rossi/VWC/SENSAGRI/fieldscale_vwc_opt_{ANNO}"
    os.makedirs(out_dir_vwc_opt, exist_ok=True)
    SENSAGRI_get_field_scale_info_fast(df_VWC_opt, crop_shape, crop_raster, VWC_opt_stack,
                                        out_dir_vwc_opt, "VWC_opt", ANNO, ORBIT_S2, TRACK_S2)

    OPT_PARAM = {}   # TYPE -> nome del file del CWC S2 sulla griglia del VWC SAR
    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        track_str = str(TRACK)
        orbit_str = str(ORBITA)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        for bpp in bpp_list:
            df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, orbit_str, track_str, bpp, SENS, V, TYPE)
            if df_VWC is None or df_VWC.empty:
                print(f"[SKIP] nessuna mappa VWC {TYPE} V{V} nel DB per {ANNO} {ORBITA}{TRACK} bpp={bpp}")
                continue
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
            # Indici dei campi sulla griglia del VWC (250 m: nearest = sottopixel centrale); il resto resta a 100 m
            crop_raster_VWC, pix_VWC = crop_raster_to_grid(crop_raster_path, df_VWC['filepath'].iloc[0])
            pix_VWC.to_excel(f"{out_dir}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx", index=False)
            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
            df_SSM = concat_and_dedup(df_prec = df_SSM)
            vh_stack = load_stack_from_df(df_vh, "VH")
            vv_stack = load_stack_from_df(df_vv, "VV")
            vhvv_stack = vh_stack/vv_stack
            ssm_stack = load_stack_from_df(df_SSM, "SSM")
            # CWC S2 alla stessa risoluzione del VWC SAR (250 m: media 3x3 come per il SAR), una volta per anno
            if TYPE not in OPT_PARAM:
                opt_c, opt_agg = stack_to_vwc_grid(VWC_opt_stack, df_VWC['filepath'].iloc[0])
                OPT_PARAM[TYPE] = f"VWC_opt_{TYPE}" if opt_agg else "VWC_opt"
                if opt_agg:
                    SENSAGRI_get_field_scale_info_fast(df_VWC_opt, crop_shape, crop_raster_VWC, opt_c, out_dir_vwc_opt, OPT_PARAM[TYPE], ANNO, ORBIT_S2, TRACK_S2)
            opt_param = OPT_PARAM[TYPE]
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster_VWC, VWC_stack, out_dir, f"VWC_{bpp}_{TYPE}", ANNO, ORBITA, TRACK)
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vhvv_stack, out_dir, f"VHVV", ANNO, ORBITA, TRACK)
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vv_stack, out_dir, f"VV", ANNO, ORBITA, TRACK)
            SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, ssm_stack, out_dir, f"SSM", ANNO, ORBITA, TRACK)

            ############################################
            # ----------- RESULTS ANALYSIS -------------
            ############################################
            df_mean_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_{TYPE}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_stds_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_{TYPE}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_nan_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_{TYPE}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
            df_invalid_VWC = pd.read_excel(f"{out_dir}/VWC_{bpp}_{TYPE}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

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

            # Dato ottico field-scale
            df_mean_VWC_opt = pd.read_excel(f"{out_dir_vwc_opt}/{opt_param}_mean_fieldscale_{ANNO}_{ORBIT_S2}{TRACK_S2}.xlsx")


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

            # VWC ottico interpolato sulle date S1
            df_interp_opt, date_cols_opt = interpolate_vwc_dates(df_mean_VWC, df_mean_VWC_opt, id_col='Ref')
            print(f"VWC_opt interpolato: {df_interp_opt.shape[0]} campi, "
                  f"{df_interp_opt[date_cols_opt].notna().sum().sum()} valori non-NaN su "
                  f"{df_interp_opt.shape[0]*len(date_cols_opt)}")

            # ---- Regressione su tutti i dati ----
            t_days = '5 days'
            lista_risultati = []
            lista_vhvv = []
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
                df_vwc['date'] = df_vwc['date'].astype('datetime64[ns]')

                if row_ref.empty:
                    continue

                # Preparazione df_biom (Lato Destro)
                df_biom = row_ref.melt(id_vars=['Unnamed: 0', 'Ref_N'], var_name='date', value_name='biom_value')
                df_biom = df_biom.dropna(subset=['biom_value'])
                df_biom['date'] = pd.to_datetime(df_biom['date'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
                df_biom = df_biom.dropna(subset=['date'])
                df_biom = df_biom.sort_values('date')
                df_biom['date'] = df_biom['date'].astype('datetime64[ns]')

                # --- MODIFICA: Salviamo la data originale di biom prima del merge ---
                df_biom['date_biom'] = df_biom['date']

                # VH/VV vs in situ: match indipendente dalla validità del VWC stimato
                row_vhvv = df_mean_VHVV[df_mean_VHVV['Ref'] == df_filtered['Ref'].iloc[0]]
                if not row_vhvv.empty:
                    lista_vhvv.append(match_sar_insitu(row_vhvv.iloc[0][date_cols_filtered_sorted], df_biom,
                                                       tolleranza_giorni, 'VHVV', search_term))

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
                # --- controllo e rimozione duplicati (stessa misura biomassa riusata) ---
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
            else:
                print("Nessuna corrispondenza trovata entro la tolleranza specificata.")
                # Evita di salvare il df_finale della combinazione RON/bpp precedente
                df_finale = pd.DataFrame(columns=['Original_Ref', 'date_vwc', 'VWC', 'date_biom', 'biom_value', 'days_difference'])


            # Coltura di ogni campo (shapefile), per poter escludere colture dai grafici
            crop_by_ref = dict(zip(crop_shape['Ref'].astype(str).str.strip().str.lower(), crop_shape['CROP']))
            df_finale['CROP'] = df_finale['Original_Ref'].astype(str).str.strip().str.lower().map(crop_by_ref)
            # Coppie salvate anche nella cartella con la versione (letta da explore_multicampaign_VWC):
            # quella senza versione viene sovrascritta a ogni run
            # Purezza dei pixel del campo sulla griglia del VWC (solo informativa)
            _pix = pd.read_excel(f"{out_dir}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") if os.path.exists(f"{out_dir}/VWC_{bpp}_{TYPE}_pixels_{ANNO}_{ORBITA}{TRACK}.xlsx") else None
            df_finale = add_purity(df_finale, 'Original_Ref', _pix, dict(zip(crop_shape['Ref'], crop_shape['id'])))
            df_finale.to_excel(f'{out_dir}/data_for_regression_{TYPE}.xlsx', index=False)
            df_finale.to_excel(f'{out_dir_VWC}/data_for_regression_{TYPE}.xlsx', index=False)
            save_vhvv_regression(lista_vhvv, f'{out_dir}/data_for_regression_VHVV.xlsx')

            # ---- Calcolo la regressione (senza le colture in EXCLUDE_CROPS) ----
            df_plot = df_finale[~df_finale['CROP'].isin(EXCLUDE_CROPS)].copy()
            if len(df_plot) < len(df_finale):
                print(f"Esclusi dal grafico {len(df_finale) - len(df_plot)} punti di {EXCLUDE_CROPS}")
            if len(df_plot) > 2:
                fig_lin, ax_lin = plt.subplots(1, 1, figsize=[8, 8])

                df_plot['VWC'] = pd.to_numeric(df_plot['VWC'], errors='coerce')
                df_plot['biom_value'] = pd.to_numeric(df_plot['biom_value'], errors='coerce')

                VWC_retr = df_plot['VWC'].values
                VWC_inter = df_plot['biom_value'].values

                x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(
                    df_plot['biom_value'].values,
                    df_plot['VWC'].values)

                ax_lin.scatter(df_plot['biom_value'].values, df_plot['VWC'].values,
                               s=60, color='green', edgecolor='white', linewidth=0.6,
                               alpha=0.85, zorder=3)

                ax_lin.plot(x_line, y_line, color='k', linestyle='--', alpha=0.8, lw=2.5,
                            zorder=2, label='Regression')

                if len(x_out) > 0:
                    ax_lin.scatter(x_out, y_out, color='red', marker='x', s=70, linewidths=2,
                                    label='Outliers (>2s)', zorder=10)

                ax_lin.set_xlabel('in situ VWC (nearest)', fontsize=FS, fontweight=FW)
                ax_lin.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
                fig_lin.suptitle(f'bpp: {bpp} - {ORBITA}{TRACK} - {t_days}', fontsize=FS, fontweight=FW, y=0.96)

                global_max = max(np.nanmax(VWC_inter), np.nanmax(VWC_retr))
                ax_lin.set_xlim([0, global_max + 0.5])
                ax_lin.set_ylim([0, global_max + 0.5])

                ax_lin.tick_params(axis='both', labelsize=FS, width=1.2, length=6)
                plt.setp(ax_lin.get_xticklabels(), fontweight=FW)
                plt.setp(ax_lin.get_yticklabels(), fontweight=FW)

                for spine in ax_lin.spines.values():
                    spine.set_linewidth(1.3)

                ax_lin.grid(True, linestyle='--', alpha=0.35, linewidth=0.8)
                ax_lin.set_axisbelow(True)
                ax_lin.set_aspect('equal', adjustable='box')  # assi X/Y alla stessa scala, utile per confronti 1:1

                ax_lin.text(0.96, 0.03, stats_text, transform=ax_lin.transAxes, fontsize=FS,
                            verticalalignment='bottom', horizontalalignment='right',
                            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.92,
                                      edgecolor='gray', linewidth=1.2))

                fig_lin.savefig(f'{out_fig}/regress_pixels_field_bpp_{bpp}_{ORBITA}{TRACK}_{t_days}_{TYPE}.png',
                                dpi=200, bbox_inches='tight')
                plt.close(fig_lin)
            else:
                print(f"Punti insufficienti per la regressione SAR-in situ ({len(df_plot)}) - bpp {bpp} {ORBITA}{TRACK}.")

            # ------------------------------------------------------------------
            # Regressione VWC ottico (interpolato) vs VWC SAR (S1), tutti i campi
            # ------------------------------------------------------------------
            df_vwc_opt_melt = df_interp_opt.melt(id_vars=['Ref'], value_vars=date_cols_opt,
                                                  var_name='date_str', value_name='VWC_opt')
            df_vwc_s1_melt = df_mean_VWC.melt(id_vars=['Ref'], value_vars=date_cols_opt,
                                               var_name='date_str', value_name='VWC_S1')
            merged_opt_s1 = pd.merge(df_vwc_s1_melt, df_vwc_opt_melt, on=['Ref', 'date_str'])

            # FIX: forza dtype numerico (interpolate_vwc_dates produce colonne 'object')
            merged_opt_s1['VWC_opt'] = pd.to_numeric(merged_opt_s1['VWC_opt'], errors='coerce')
            merged_opt_s1['VWC_S1'] = pd.to_numeric(merged_opt_s1['VWC_S1'], errors='coerce')
            merged_opt_s1 = merged_opt_s1.dropna(subset=['VWC_S1', 'VWC_opt'])

            if not merged_opt_s1.empty:
                fig_os, ax_os = plt.subplots(1, 1, figsize=[8, 8])
                xo, yo, xo_out, yo_out, xo_line, yo_line, stats_text_os = calc_stats_std(
                    merged_opt_s1['VWC_opt'].values, merged_opt_s1['VWC_S1'].values)

                ax_os.scatter(merged_opt_s1['VWC_opt'].values, merged_opt_s1['VWC_S1'].values,
                              s=60, color='steelblue', edgecolor='white', linewidth=0.6, alpha=0.85, zorder=3)
                ax_os.plot(xo_line, yo_line, color='k', linestyle='--', alpha=0.8, lw=2.5, zorder=2, label='Regression')
                if len(xo_out) > 0:
                    ax_os.scatter(xo_out, yo_out, color='red', marker='x', s=70, linewidths=2,
                                  label='Outliers (>2s)', zorder=10)

                ax_os.set_xlabel('CWC ottico (S2, interpolato su date S1)', fontsize=FS, fontweight=FW)
                ax_os.set_ylabel('VWC SAR (S1)', fontsize=FS, fontweight=FW)
                fig_os.suptitle(f'CWC ottico (S2) vs VWC SAR - bpp {bpp} - {ORBITA}{TRACK}', fontsize=FS, fontweight=FW, y=0.96)

                global_max_os = max(np.nanmax(merged_opt_s1['VWC_opt'].values), np.nanmax(merged_opt_s1['VWC_S1'].values))
                ax_os.set_xlim([0, global_max_os + 0.5])
                ax_os.set_ylim([0, global_max_os + 0.5])

                ax_os.tick_params(axis='both', labelsize=FS, width=1.2, length=6)
                plt.setp(ax_os.get_xticklabels(), fontweight=FW)
                plt.setp(ax_os.get_yticklabels(), fontweight=FW)
                for spine in ax_os.spines.values():
                    spine.set_linewidth(1.3)
                ax_os.grid(True, linestyle='--', alpha=0.35, linewidth=0.8)
                ax_os.set_axisbelow(True)
                ax_os.set_aspect('equal', adjustable='box')

                ax_os.text(0.96, 0.03, stats_text_os, transform=ax_os.transAxes, fontsize=FS,
                          verticalalignment='bottom', horizontalalignment='right',
                          bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.92,
                                    edgecolor='gray', linewidth=1.2))

                fig_os.savefig(f'{out_fig}/regress_VWC_opt_vs_S1_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png',
                              dpi=200, bbox_inches='tight')
                plt.close(fig_os)
            else:
                print(f"ATTENZIONE: nessuna sovrapposizione VWC_opt/VWC_S1 per bpp={bpp}/{ORBITA}{TRACK}.")

            # ------------------------------------------------------------------
            # Regressione VWC ottico (interpolato) vs biomassa in situ, tutti i campi
            # ------------------------------------------------------------------
            lista_risultati_opt = []
            for _, row_opt in df_interp_opt.iterrows():
                search_term = str(row_opt['Ref']).strip().lower()
                row_ref = biom[biom['Ref_N'].str.strip().str.lower().str.contains(search_term, na=False)]
                if row_ref.empty:
                    continue

                s_opt = pd.to_numeric(row_opt[date_cols_opt], errors='coerce')
                df_opt = s_opt.dropna().to_frame(name='VWC_opt')
                df_opt.index = pd.to_datetime(df_opt.index, format='%Y%m%d', errors='coerce')
                df_opt = df_opt.reset_index().rename(columns={'index': 'date'}).dropna(subset=['date']).sort_values('date')
                if df_opt.empty:
                    continue
                # FIX: allinea la risoluzione datetime prima del merge_asof
                df_opt['date'] = df_opt['date'].astype('datetime64[ns]')

                df_biom_opt = row_ref.melt(id_vars=['Unnamed: 0', 'Ref_N'], var_name='date', value_name='biom_value')
                df_biom_opt = df_biom_opt.dropna(subset=['biom_value'])
                df_biom_opt['date'] = pd.to_datetime(df_biom_opt['date'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
                df_biom_opt = df_biom_opt.dropna(subset=['date']).sort_values('date')
                # FIX: stessa risoluzione datetime del lato sinistro
                df_biom_opt['date'] = df_biom_opt['date'].astype('datetime64[ns]')
                df_biom_opt['date_biom'] = df_biom_opt['date']

                merged_opt_biom = pd.merge_asof(df_opt, df_biom_opt, on='date',
                                                 direction='nearest', tolerance=tolleranza_giorni)
                merged_opt_biom = merged_opt_biom.dropna(subset=['biom_value'])
                if not merged_opt_biom.empty:
                    merged_opt_biom = merged_opt_biom.rename(columns={'date': 'date_opt'})
                    merged_opt_biom['days_difference'] = (merged_opt_biom['date_opt'] - merged_opt_biom['date_biom']).dt.days.abs()
                    merged_opt_biom['Original_Ref'] = search_term
                    lista_risultati_opt.append(merged_opt_biom)

            if lista_risultati_opt:
                df_finale_opt = pd.concat(lista_risultati_opt, ignore_index=True)

                dup_mask_opt = df_finale_opt.duplicated(subset=['Original_Ref', 'date_biom'], keep=False)
                if dup_mask_opt.sum() > 0:
                    print(f"ATTENZIONE: {dup_mask_opt.sum()} righe VWC_opt con misura biomassa riutilizzata.")
                    df_finale_opt = (df_finale_opt.sort_values('days_difference')
                                      .drop_duplicates(subset=['Original_Ref', 'date_biom'], keep='first')
                                      .reset_index(drop=True))

                df_finale_opt.to_excel(f'{out_dir}/data_for_regression_VWC_opt_{TYPE}.xlsx')

                # FIX: forza dtype numerico prima di calc_stats_std
                df_finale_opt['VWC_opt'] = pd.to_numeric(df_finale_opt['VWC_opt'], errors='coerce')
                df_finale_opt['biom_value'] = pd.to_numeric(df_finale_opt['biom_value'], errors='coerce')
                df_finale_opt = df_finale_opt.dropna(subset=['VWC_opt', 'biom_value'])
                # stesse colture escluse del grafico SAR - in situ
                df_finale_opt = df_finale_opt[~df_finale_opt['Original_Ref'].astype(str).str.strip().str.lower()
                                              .map(crop_by_ref).isin(EXCLUDE_CROPS)]

                if len(df_finale_opt) > 2:
                    fig_lin_opt, ax_lin_opt = plt.subplots(1, 1, figsize=[8, 8])
                    x_opt, y_opt, x_out_opt, y_out_opt, x_line_opt, y_line_opt, stats_text_opt = calc_stats_std(
                        df_finale_opt['biom_value'].values, df_finale_opt['VWC_opt'].values)

                    ax_lin_opt.scatter(df_finale_opt['biom_value'].values, df_finale_opt['VWC_opt'].values,
                                       s=60, color='darkorange', edgecolor='white', linewidth=0.6, alpha=0.85, zorder=3)
                    ax_lin_opt.plot(x_line_opt, y_line_opt, color='k', linestyle='--', alpha=0.8, lw=2.5,
                                    zorder=2, label='Regression')
                    if len(x_out_opt) > 0:
                        ax_lin_opt.scatter(x_out_opt, y_out_opt, color='red', marker='x', s=70, linewidths=2,
                                           label='Outliers (>2s)', zorder=10)

                    ax_lin_opt.set_xlabel('in situ VWC (nearest)', fontsize=FS, fontweight=FW)
                    ax_lin_opt.set_ylabel('CWC ottico (S2 interpolato)', fontsize=FS, fontweight=FW)
                    fig_lin_opt.suptitle(f'CWC ottico (S2) vs VWC in situ - {ORBITA}{TRACK} - {t_days}', fontsize=FS, fontweight=FW, y=0.96)

                    global_max_opt = max(np.nanmax(df_finale_opt['biom_value'].values), np.nanmax(df_finale_opt['VWC_opt'].values))
                    ax_lin_opt.set_xlim([0, global_max_opt + 0.5])
                    ax_lin_opt.set_ylim([0, global_max_opt + 0.5])

                    ax_lin_opt.tick_params(axis='both', labelsize=FS, width=1.2, length=6)
                    plt.setp(ax_lin_opt.get_xticklabels(), fontweight=FW)
                    plt.setp(ax_lin_opt.get_yticklabels(), fontweight=FW)
                    for spine in ax_lin_opt.spines.values():
                        spine.set_linewidth(1.3)
                    ax_lin_opt.grid(True, linestyle='--', alpha=0.35, linewidth=0.8)
                    ax_lin_opt.set_axisbelow(True)
                    ax_lin_opt.set_aspect('equal', adjustable='box')

                    ax_lin_opt.text(0.96, 0.03, stats_text_opt, transform=ax_lin_opt.transAxes, fontsize=FS,
                                    verticalalignment='bottom', horizontalalignment='right',
                                    bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.92,
                                              edgecolor='gray', linewidth=1.2))

                    fig_lin_opt.savefig(f'{out_fig}/regress_VWC_opt_vs_insitu_bpp_{bpp}_{ORBITA}{TRACK}_{t_days}_{TYPE}.png',
                                        dpi=200, bbox_inches='tight')
                    plt.close(fig_lin_opt)
                else:
                    print(f"Dati insufficienti per la regressione VWC_opt vs in situ ({len(df_finale_opt)} punti).")
            else:
                print("Nessuna corrispondenza trovata VWC_opt/biomassa entro la tolleranza specificata.")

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
                #fig_bar.savefig(f'{out_fig}/invalid_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}.png')
                plt.close(fig_bar)

                # --- PLOT 1: VH/VV e VWC (SATELLITE) ---
                l1, = axr1.plot(date_axis_datetime, df_mean_VHVV[date_cols_filtered_sorted].iloc[i],
                    color='red', marker='^', linestyle='-', linewidth = 3, label='VH/VV')

                l2 = ax1_twin.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                            yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o', linestyle='--',
                            capsize=3, label='estim VWC', elinewidth=2, linewidth = 3, alpha=0.8)

                lines_1 = [l1, l2]

                # VWC ottico (S2 interpolato)
                row_opt_i = df_interp_opt[df_interp_opt['Ref'] == id_current]
                s_opt_plot = None
                if not row_opt_i.empty:
                    s_opt_plot = pd.to_numeric(row_opt_i.iloc[0][date_cols_filtered_sorted], errors='coerce')
                    if s_opt_plot.notna().any():
                        l_opt, = ax1_twin.plot(date_axis_datetime, s_opt_plot.values,
                                               color='darkorange', marker='^', linestyle='-', linewidth=3, label='CWC ottico (S2)')
                        lines_1.append(l_opt)

                # Biomassa in situ
                search_term_i = str(id_current).strip().lower()
                row_ref_i = biom[biom['Ref_N'].str.strip().str.lower().str.contains(search_term_i, na=False)]
                df_biom_i = pd.DataFrame(columns=['date', 'biom_value'])
                if not row_ref_i.empty:
                    df_biom_i = row_ref_i.melt(id_vars=['Unnamed: 0', 'Ref_N'], var_name='date', value_name='biom_value')
                    df_biom_i = df_biom_i.dropna(subset=['biom_value'])
                    df_biom_i['date'] = pd.to_datetime(df_biom_i['date'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
                    df_biom_i = df_biom_i.dropna(subset=['date']).sort_values('date')
                    if not df_biom_i.empty:
                        l_biom, = ax1_twin.plot(df_biom_i['date'].values, df_biom_i['biom_value'].values,
                                                color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                        lines_1.append(l_biom)

                axr1.set_ylabel('VH/VV [ratio]', color='red', fontsize=FS, fontweight=FW)
                ax1_twin.set_ylabel('VWC/CWC [kg/m²]', color='green', fontsize=FS, fontweight=FW)

                # --- PLOT 2: VV e SSM (SATELLITE) ---
                l3, = axr2.plot(date_axis_datetime, df_mean_VV[date_cols_filtered_sorted].iloc[i],
                                color='blue', marker='s', linestyle='-', linewidth = 3, label='VV')
                l4, = ax2_twin.plot(date_axis_datetime, df_mean_SSM[date_cols_filtered_sorted].iloc[i],
                        color='orange', marker='x', linestyle='--', linewidth = 3, label='SSM')

                axr2.set_ylabel('VV', color='blue',fontsize=FS, fontweight=FW)
                ax2_twin.set_ylabel('SSM [m³/m³]', color='orange',fontsize=FS, fontweight=FW)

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

                lines = lines_1 + [l3, l4]
                labels = [line.get_label() for line in lines]
                fig.legend(lines, labels, loc='center left', bbox_to_anchor=(0.7, 0.5), fontsize=FS, prop={'weight': FW})

                fig.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp}- {ORBITA}{TRACK}', fontsize=FS, fontweight=FW)
                fig.subplots_adjust(top=0.92, right=0.65, left=0.1, bottom=0.18)
                #plt.show()
                fig.savefig(f'{out_fig}/time_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png')
                plt.close(fig)

                # ------------------------------------------------------------------
                # NUOVO: grafico semplice con SOLO VWC SAR, VWC ottico e VWC in situ
                # ------------------------------------------------------------------
                fig_vwc, ax_vwc = plt.subplots(1, 1, figsize=[10, 7])

                l2s = ax_vwc.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                          yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o',
                          linestyle='--', capsize=3, label='estim VWC (SAR)', elinewidth=2, linewidth=3, alpha=0.8)
                lines_simple = [l2s]

                if s_opt_plot is not None and s_opt_plot.notna().any():
                    l_opt_s, = ax_vwc.plot(date_axis_datetime, s_opt_plot.values,
                                           color='darkorange', marker='^', linestyle='-', linewidth=3, label='CWC ottico (S2)')
                    lines_simple.append(l_opt_s)

                if not df_biom_i.empty:
                    l_biom_s, = ax_vwc.plot(df_biom_i['date'].values, df_biom_i['biom_value'].values,
                                            color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                    lines_simple.append(l_biom_s)

                ax_vwc.set_ylabel('VWC/CWC [kg/m²]', fontsize=FS, fontweight=FW, labelpad=15)
                ax_vwc.set_xlabel('Data', fontsize=FS, fontweight=FW)
                ax_vwc.set_xticks(date_axis_datetime)
                ax_vwc.set_xticklabels(date_axis_datetime, fontsize=FS, fontweight=FW)
                ax_vwc.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                plt.setp(ax_vwc.get_xticklabels(), rotation=45, ha='right', fontsize=FS, fontweight=FW)
                plt.setp(ax_vwc.get_yticklabels(), ha='right', fontsize=FS, fontweight=FW)
                ax_vwc.grid(True, linestyle='--', alpha=0.4)
                ax_vwc.tick_params(axis='both', labelsize=FS)

                labels_simple = [line.get_label() for line in lines_simple]
                ax_vwc.legend(lines_simple, labels_simple, loc='upper left', fontsize=FS, framealpha=0.9, prop={'weight': FW})

                fig_vwc.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp} - {ORBITA}{TRACK}',
                                  fontsize=FS, fontweight=FW, y=0.97)
                fig_vwc.subplots_adjust(top=0.88, bottom=0.22, left=0.1, right=0.97)
                fig_vwc.savefig(f'{out_fig}/vwc_sar_opt_insitu_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}_{TYPE}.png',
                                dpi=200, bbox_inches='tight')
                plt.close(fig_vwc)
