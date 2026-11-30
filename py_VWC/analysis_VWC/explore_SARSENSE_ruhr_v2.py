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
from .utils import *
from .utils_analysis import *
from scipy.stats import pearsonr
import seaborn as sns
import matplotlib.dates as mdates

############################################
# -------------- FUNCTIONS ----------------
############################################

def interpolate_val_to_target(df_val, val_date_cols, target_dates_dt, target_date_labels, max_gap_days=15):
    """
    Interpola i valori VWC_Val (S2, date sparse) sulle date target (S1),
    campo per campo. Ritorna un DataFrame con la stessa struttura di
    RASTER_ID/CROP/Field_ID + colonne = target_date_labels.
    """
    val_dates_dt = pd.to_datetime(val_date_cols, format='%Y%m%d')
    x_target = target_dates_dt.values.astype('datetime64[D]').astype(float)

    records = []
    for idx, row in df_val.iterrows():
        s = pd.to_numeric(row[val_date_cols], errors='coerce')
        valid_mask = s.notna().values

        if valid_mask.sum() < 2:
            interp_values = np.full(len(target_dates_dt), np.nan)
        else:
            x_known = val_dates_dt[valid_mask].values.astype('datetime64[D]').astype(float)
            y_known = s.values[valid_mask]
            sort_idx = np.argsort(x_known)
            x_known = x_known[sort_idx]
            y_known = y_known[sort_idx]

            interp_values = np.interp(x_target, x_known, y_known, left=np.nan, right=np.nan)

            # Maschera i target troppo lontani dal punto S2 più vicino (niente estrapolazione azzardata)
            gap_too_far = np.array([np.min(np.abs(x_known - xt)) > max_gap_days for xt in x_target])
            interp_values[gap_too_far] = np.nan

        rec = {col: row[col] for col in ['RASTER_ID', 'CROP', 'Field_ID'] if col in row.index}
        rec.update(dict(zip(target_date_labels, interp_values)))
        records.append(rec)

    return pd.DataFrame(records)

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
ANNO = 2016
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'
RONs = ['D37', 'A88', 'D139']
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
bpp_list = [ 0.12, 0.14]
TYPE = 'merged'
flag_field_scale = 1
flag_field_scale_VWC = 1
V = 11
version = f'_V{V}'


# --- Impostazioni tipografiche comuni a tutti i plot ---
FS = 20
FW = 'bold'

############################################
# ----------------- INPUTS -----------------
############################################
crop_shape = gpd.read_file('/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp')

crop_raster_path = f'/home/rossi/VWC/SARSense/rasters/landuse_upd_SARSense_2019.tif'
#biom_shape = gpd.read_file('')
if ANNO == 2019:
    biom = pd.read_excel('/home/rossi/VWC/SARSense/SARSENSE_VWC_org.xlsx')
    # Output figure
    out_fig = f"/home/rossi/VWC/SARSense/figures{version}"
else:
    biom = pd.read_excel('/home/rossi/VWC/ICOS_field/VWC_ICOS_avg.xlsx')
    biom['Date'] = pd.to_datetime(biom['Date']).copy()
    biom = biom[biom['Date'].dt.year == ANNO].copy()
    print(biom)
    # Filtro solo il campo ICOS
    crop_shape = crop_shape[crop_shape['LUSE_NOTES'] == 'ICOS field'].copy()
    # Output figure
    out_fig = f"/home/rossi/VWC/ICOS_field/figures{version}"
print(crop_shape)

os.makedirs(out_fig, exist_ok = True)


all_regr = {}   # (bpp, RON) -> df_finale
ts_store = {}   # (bpp, RON) -> dati per serie temporale
COLORS  = {'D37': 'tab:blue', 'A88': 'tab:red',  'D139': 'tab:green'}
MARKERS = {'D37': 'o', 'A88': 's', 'D139': '^'}

for RON in RONs:
    match = re.match(r"([a-zA-Z])(\d+)", RON)
    ORBITA = match.group(1)
    TRACK = match.group(2)
    track_str = str(TRACK)
    orbit_str = str(ORBITA)
    print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
    for bpp in bpp_list:
        ############################################
        # ----------------- OUTPUTS -----------------
        ############################################
        out_dir_VWC = f"/home/rossi/VWC/SARSense/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}{version}"
        os.makedirs(out_dir_VWC, exist_ok = True)
        out_dir = f"/home/rossi/VWC/SARSense/fieldscale_{ANNO}_{SENS}_{ORBITA}{TRACK}_{bpp}"
        os.makedirs(out_dir, exist_ok = True)

        ############################################
        # -------------- PROCESSING ----------------
        ############################################

        crop_raster = open_raster(crop_raster_path)
        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO,   ANNO, M_INIZIO,M_FINE, orbit_str, track_str, MASKED, SENS)
        if flag_field_scale_VWC == 1:
            df_VWC = get_VWC_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, orbit_str, track_str, bpp, SENS, V, TYPE)
            df_VWC_Val = get_VWC_optical_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, 'U', '0', "Val", "all")
            print(df_VWC)
            VWC_stack = load_stack_from_df(df_VWC, "VWC")
            VWC_stack_Val = load_stack_from_df(df_VWC_Val, "VWC_Val")
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, VWC_stack, out_dir_VWC, f"VWC_{bpp}", ANNO, ORBITA, TRACK)
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, VWC_stack_Val, out_dir_VWC, f"VWC_Val", ANNO, ORBITA, TRACK)

        if flag_field_scale == 1:
            vh_stack = load_stack_from_df(df_vh, "VH")
            vv_stack = load_stack_from_df(df_vv, "VV")
            vhvv_stack = vh_stack/vv_stack
            ssm_stack = load_stack_from_df(df_SSM, "SSM")

            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vhvv_stack, out_dir, f"VHVV", ANNO, ORBITA, TRACK)
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, vv_stack, out_dir, f"VV", ANNO, ORBITA, TRACK)
            SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, ssm_stack, out_dir, f"SSM", ANNO, ORBITA, TRACK)


        ############################################
        # ----------- RESULTS ANALYSIS -------------
        ############################################
        df_mean_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_stds_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_nan_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_invalid_VWC = pd.read_excel(f"{out_dir_VWC}/VWC_{bpp}_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

        df_mean_VWC_Val = pd.read_excel(f"{out_dir_VWC}/VWC_Val_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_stds_VWC_Val = pd.read_excel(f"{out_dir_VWC}/VWC_Val_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_nan_VWC_Val = pd.read_excel(f"{out_dir_VWC}/VWC_Val_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_invalid_VWC_Val = pd.read_excel(f"{out_dir_VWC}/VWC_Val_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")


        print(df_mean_VWC_Val)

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

        sns.set_theme(style="whitegrid")
        df_pixels = df_mean_VV[['RASTER_ID', 'n_pixels']].copy()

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

        # stessa cosa ma per sentinel2
        val_date_cols_all = [c for c in df_mean_VWC_Val.columns if str(c).isdigit() and len(str(c)) == 8]


        new_order = ['RASTER_ID', 'CROP', 'Field_ID'] + sorted_common_dates + ['n_pixels']

        # 2. Allineamento strutturale dei DataFrame
        final_dfs = {}
        for name, df in dataframes.items():
            # Rimozione colonne artefatto
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

            # Integrazione dei dati spaziali
            if 'n_pixels' not in df.columns:
                df = df.merge(df_pixels, on='RASTER_ID', how='left')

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
        mese_inizio = 3
        mese_fine = 9

        date_cols = sorted_common_dates
        # Mantiene l'ordine originale dei file Excel per le elaborazioni numeriche
        date_cols_filtered = [d for d in date_cols if mese_inizio <= int(d[4:6]) <= mese_fine]
        val_date_cols_filtered = [d for d in val_date_cols_all if mese_inizio <= int(d[4:6]) <= mese_fine]
        date_cols_array = np.array(date_cols_filtered)


        for i in range(df_mean_VWC.shape[0]):
            id_ = df_mean_VWC['RASTER_ID'].iloc[i]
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
        df_avanzato.to_excel(f'{out_dir}/VWC_VHVV_avanzato_correlation_results_{ANNO}_{ORBITA}{TRACK}.xlsx', index=False)
        df_corr_results.to_excel(f'{out_dir}/VWC_VHVV_correlation_results_{ANNO}_{ORBITA}{TRACK}.xlsx', index=False)


        nuovi_nomi = {}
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

        # ---- REGRESSIONE LINEARE SU TUTTI I DATI ----
        t_days = '5 days'
        lista_risultati = []
        tolleranza_giorni = pd.Timedelta(t_days)

        # Filtro solo sul crop grano
        crops = df_mean_VWC['CROP'].unique()
        print(crops)
        sel_crops = ['Winter cereals','Spring cereals']

        df_mean_VWC = df_mean_VWC[df_mean_VWC['CROP'].isin(sel_crops)].copy()
        print(df_mean_VWC)
        print(crop_shape)
        for j in range(df_mean_VWC.shape[0]):
            search_term = str(df_mean_VWC['Field_ID'].iloc[j]).strip().lower()
            print(search_term)
            row_ref = biom[biom['FID'].str.strip().str.lower().str.contains(search_term, na=False, regex=False)]
            print(row_ref)

            df_filtered = df_mean_VWC[df_mean_VWC['Field_ID'].str.strip().str.lower().str.contains(search_term)]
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
            df_biom = row_ref.melt(id_vars=['FID'], var_name='date', value_name='biom_value')
            df_biom = df_biom.dropna(subset=['biom_value'])
            df_biom['date'] = pd.to_datetime(df_biom['date'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
            df_biom = df_biom.dropna(subset=['date'])
            df_biom = df_biom.sort_values('date')
            df_biom['date'] = df_biom['date'].astype('datetime64[ns]')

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

                    merged_df['Field_ID'] = search_term
                    lista_risultati.append(merged_df)

        # Creazione del DataFrame Finale
        if lista_risultati:
            df_finale = pd.concat(lista_risultati, ignore_index=True)

            # Riordino logico delle colonne principali per facilitarne la lettura
            colonne_ordinate = ['Field_ID', 'date_vwc', 'VWC', 'date_biom', 'biom_value', 'days_difference']
            # Manteniamo anche eventuali altre colonne ereditate da biom se presenti
            altre_colonne = [c for c in df_finale.columns if c not in colonne_ordinate]
            df_finale = df_finale[colonne_ordinate + altre_colonne]

            print("--- DataFrame Finale con Doppia Data ---")
            print(df_finale)

            # NUOVO: controllo e rimozione duplicati (stessa misura biomassa riusata su più date SAR)
            dup_mask = df_finale.duplicated(subset=['Field_ID', 'date_biom'], keep=False)
            n_dup = dup_mask.sum()
            if n_dup > 0:
                print(f"ATTENZIONE: {n_dup} righe con misura biomassa riutilizzata su più date SAR entro la tolleranza.")
                print(df_finale.loc[dup_mask, ['Field_ID', 'date_vwc', 'date_biom', 'days_difference']])

            df_finale = (df_finale
                         .sort_values('days_difference')
                         .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
                         .sort_values(['Field_ID', 'date_vwc'])
                         .reset_index(drop=True))
        else:
            print("Nessuna corrispondenza trovata entro la tolleranza specificata.")
        df_finale.to_excel(f'{out_dir}/data_for_regression.xlsx')
        all_regr[(bpp, RON)] = df_finale.copy()

        # ---- Calcolo la regressione ----
        fig_lin, ax_lin = plt.subplots(1,1,figsize=[8,8])
        df_finale['VWC'] = pd.to_numeric(df_finale['VWC'], errors='coerce')
        df_finale['biom_value'] = pd.to_numeric(df_finale['biom_value'], errors='coerce')

        VWC_retr = df_finale['VWC'].values
        VWC_inter = df_finale['biom_value'].values

        x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(
            df_finale['biom_value'].values,
            df_finale['VWC'].values
        )
        ax_lin.scatter(df_finale['biom_value'].values, df_finale['VWC'].values)
        ax_lin.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
        ax_lin.set_xlabel('in vitu VWC (nearest)', fontsize=FS, fontweight=FW)
        ax_lin.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
        fig_lin.suptitle(f'bpp: {bpp}- {ORBITA}{TRACK} - {t_days}', fontsize=FS, fontweight=FW, y=0.96)
        if len(x_out) > 0:
            ax_lin.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
        ax_lin.text(0.05, 0.95, stats_text, transform=ax_lin.transAxes, fontsize=FS-6,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        global_max = max(np.nanmax(VWC_inter), np.nanmax(VWC_retr))

        ax_lin.set_xlim([0, global_max+0.5])
        ax_lin.set_ylim([0, global_max+0.5])
        ax_lin.tick_params(axis='both', labelsize=FS)
        plt.setp(ax_lin.get_xticklabels(), fontweight=FW)
        plt.setp(ax_lin.get_yticklabels(), fontweight=FW)
        if ax_lin.get_legend_handles_labels()[0]:
            ax_lin.legend(fontsize=FS, prop={'weight': FW})
        fig_lin.savefig(f'{out_fig}/regress_pixels_field_bpp_{bpp}_{ORBITA}{TRACK}_{t_days}.png')
        plt.close(fig_lin)


        ## ---------------- REGRESSIONE VWC_Val (S2 interpolato su date S1) vs BIOMASSA IN-SITU ----------------

        max_gap_days_val = 15  # tarabile

        df_mean_VWC_Val_interp = interpolate_val_to_target(
            df_mean_VWC_Val,
            val_date_cols_all,
            date_axis_datetime,
            date_cols_filtered_sorted,
            max_gap_days=max_gap_days_val)
        print(f"Copertura interpolazione VWC_Val: {df_mean_VWC_Val_interp[date_cols_filtered_sorted].notna().sum().sum()} valori non-NaN su {df_mean_VWC_Val_interp.shape[0]*len(date_cols_filtered_sorted)}")


        t_days_val = '15 days'
        tolleranza_giorni_val = pd.Timedelta(t_days_val)

        df_mean_VWC_Val_interp_sel =         df_mean_VWC_Val_interp[df_mean_VWC_Val_interp['CROP'].isin(sel_crops)].copy()

        lista_risultati_val = []

        for j in range(df_mean_VWC_Val_interp_sel.shape[0]):
            search_term = str(df_mean_VWC_Val_interp_sel['Field_ID'].iloc[j]).strip().lower()

            row_ref = biom[biom['FID'].str.strip().str.lower().str.contains(search_term, na=False, regex=False)]
            if row_ref.empty:
                continue

            df_filtered = df_mean_VWC_Val_interp_sel[df_mean_VWC_Val_interp_sel['Field_ID'].str.strip().str.lower().str.contains(search_term)]
            if df_filtered.empty:
                continue

            s_val = df_filtered.iloc[0][date_cols_filtered_sorted]
            df_val = s_val.dropna().to_frame(name='VWC_Val')
            df_val.index = pd.to_datetime(df_val.index, format='%Y%m%d', errors='coerce')
            df_val = df_val.reset_index().rename(columns={'index': 'date'}).dropna(subset=['date']).sort_values('date')

            if df_val.empty:
                continue
            df_val['date'] = df_val['date'].astype('datetime64[ns]')

            df_biom = row_ref.melt(id_vars=['FID'], var_name='date', value_name='biom_value')
            df_biom = df_biom.dropna(subset=['biom_value'])
            df_biom['date'] = pd.to_datetime(df_biom['date'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
            df_biom = df_biom.dropna(subset=['date']).sort_values('date')
            df_biom['date'] = df_biom['date'].astype('datetime64[ns]')
            df_biom['date_biom'] = df_biom['date']

            merged_df_val = pd.merge_asof(
                df_val, df_biom, on='date', direction='nearest', tolerance=tolleranza_giorni_val
    )
            merged_df_val = merged_df_val.dropna(subset=['biom_value'])

            if not merged_df_val.empty:
                merged_df_val = merged_df_val.rename(columns={'date': 'date_val'})
                merged_df_val['days_difference'] = (merged_df_val['date_val'] - merged_df_val['date_biom']).dt.days.abs()
                merged_df_val['Field_ID'] = search_term
                lista_risultati_val.append(merged_df_val)

        if lista_risultati_val:
            df_finale_val = pd.concat(lista_risultati_val, ignore_index=True)
            colonne_ordinate_val = ['Field_ID', 'date_val', 'VWC_Val', 'date_biom', 'biom_value', 'days_difference']
            altre_colonne_val = [c for c in df_finale_val.columns if c not in colonne_ordinate_val]
            df_finale_val = df_finale_val[colonne_ordinate_val + altre_colonne_val]
            print(f"Numero di match trovati (VWC_Val interpolato): {len(df_finale_val)}")

            # NUOVO: controllo e rimozione duplicati (stessa misura biomassa riusata su più date ottiche)
            dup_mask_val = df_finale_val.duplicated(subset=['Field_ID', 'date_biom'], keep=False)
            n_dup_val = dup_mask_val.sum()
            if n_dup_val > 0:
                print(f"ATTENZIONE: {n_dup_val} righe VWC_Val con misura biomassa riutilizzata su più date entro la tolleranza.")
                print(df_finale_val.loc[dup_mask_val, ['Field_ID', 'date_val', 'date_biom', 'days_difference']])

            df_finale_val = (df_finale_val
                              .sort_values('days_difference')
                              .drop_duplicates(subset=['Field_ID', 'date_biom'], keep='first')
                              .sort_values(['Field_ID', 'date_val'])
                              .reset_index(drop=True))
        else:
            df_finale_val = pd.DataFrame()
            print("Nessuna corrispondenza trovata per VWC_Val interpolato.")

        df_finale_val.to_excel(f'{out_dir}/data_for_regression_VWC_Val_interp.xlsx')
        if not df_finale_val.empty and len(df_finale_val) > 2:
            df_finale_val['VWC_Val'] = pd.to_numeric(df_finale_val['VWC_Val'], errors='coerce')
            df_finale_val['biom_value'] = pd.to_numeric(df_finale_val['biom_value'], errors='coerce')

            fig_lin_val, ax_lin_val = plt.subplots(1, 1, figsize=[8, 8])

            x_val, y_val, x_out_val, y_out_val, x_line_val, y_line_val, stats_text_val = calc_stats_std(
                df_finale_val['biom_value'].values,
                df_finale_val['VWC_Val'].values)
            ax_lin_val.scatter(df_finale_val['biom_value'].values, df_finale_val['VWC_Val'].values)
            ax_lin_val.plot(x_line_val, y_line_val, 'orange', linestyle='--', alpha=0.7, lw=2)
            ax_lin_val.set_xlabel('in situ VWC (nearest)', fontsize=FS, fontweight=FW)
            ax_lin_val.set_ylabel('VWC ottico (S2 interpolato - Valencia)', fontsize=FS, fontweight=FW)
            fig_lin_val.suptitle(f'VWC_Val interp (S2) vs biomassa in situ - {t_days_val}', fontsize=FS, fontweight=FW, y=0.96)

            if len(x_out_val) > 0:
                ax_lin_val.scatter(x_out_val, y_out_val, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
            ax_lin_val.text(0.05, 0.95, stats_text_val, transform=ax_lin_val.transAxes, fontsize=FS-6,
                             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

            global_max_val = max(np.nanmax(df_finale_val['biom_value'].values), np.nanmax(df_finale_val['VWC_Val'].values))
            ax_lin_val.set_xlim([0, global_max_val + 0.5])
            ax_lin_val.set_ylim([0, global_max_val + 0.5])
            ax_lin_val.tick_params(axis='both', labelsize=FS)
            plt.setp(ax_lin_val.get_xticklabels(), fontweight=FW)
            plt.setp(ax_lin_val.get_yticklabels(), fontweight=FW)
            if ax_lin_val.get_legend_handles_labels()[0]:
                ax_lin_val.legend(fontsize=FS, prop={'weight': FW})

            fig_lin_val.savefig(f'{out_fig}/regress_VWC_Val_interp_vs_insitu_bpp_{bpp}_{ORBITA}{TRACK}_{t_days_val}.png')
            plt.close(fig_lin_val)
            print(f"Salvato: regress_VWC_Val_interp_vs_insitu_bpp_{bpp}_{ORBITA}{TRACK}_{t_days_val}.png ({len(df_finale_val)} punti)")
        else:
            print(f"Dati insufficienti per la regressione VWC_Val vs biomassa in situ ({0 if df_finale_val.empty else len(df_finale_val)} match trovati).")

        # ------------------------------------------------------------------
        # Regressione VWC ottico (S2, interpolato su date S1) vs VWC SAR (S1), tutti i campi
        # ------------------------------------------------------------------
        df_vwc_s1_melt = df_mean_VWC.melt(
            id_vars=['RASTER_ID'], value_vars=date_cols_filtered_sorted,
            var_name='date_str', value_name='VWC_S1')
        df_vwc_opt_melt = df_mean_VWC_Val_interp_sel.melt(
            id_vars=['RASTER_ID'], value_vars=date_cols_filtered_sorted,
            var_name='date_str', value_name='VWC_opt')
        merged_opt_s1 = pd.merge(df_vwc_s1_melt, df_vwc_opt_melt, on=['RASTER_ID', 'date_str'])

        merged_opt_s1['VWC_S1'] = pd.to_numeric(merged_opt_s1['VWC_S1'], errors='coerce')
        merged_opt_s1['VWC_opt'] = pd.to_numeric(merged_opt_s1['VWC_opt'], errors='coerce')
        merged_opt_s1 = merged_opt_s1.dropna(subset=['VWC_S1', 'VWC_opt'])

        if not merged_opt_s1.empty:
            density_plot_regression(
                merged_opt_s1['VWC_opt'], merged_opt_s1['VWC_S1'],
                xlabel='VWC from S2 (interpolated)',
                ylabel='VWC SAR (S1)',
                title=f'VWC from S2 vs SAR - bpp {bpp} - {ORBITA}{TRACK}',
                out_path=f'{out_fig}/regress_VWC_opt_vs_S1_bpp_{bpp}_{ORBITA}{TRACK}.png'
            )
        else:
            print(f"ATTENZIONE: nessuna sovrapposizione VWC_opt/VWC_S1 per bpp={bpp}/{ORBITA}{TRACK}.")

        ts_store[(bpp, RON)] = dict(
            df_mean=df_mean_VWC.copy(),          # già filtrato sui crop selezionati
            dates=date_axis_datetime,
            cols=list(date_cols_filtered_sorted),
        )
        ## ---------------- PLOT DELLA SERIE TEMPORALE ----------------

        for i in range(df_mean_VWC.shape[0]):
            id_current = df_mean_VWC['RASTER_ID'].iloc[i]
            crop_current = df_mean_VWC['CROP'].iloc[i]
            n_pix = df_mean_VWC['n_pixels'].iloc[i]


            row_val = df_mean_VWC_Val[df_mean_VWC_Val['RASTER_ID'] == id_current]
            if not row_val.empty:
                s_val = row_val.iloc[0][val_date_cols_filtered]
                s_val = pd.to_numeric(s_val, errors='coerce').dropna()
                val_dates = pd.to_datetime(s_val.index, format='%Y%m%d')
                val_values = s_val.values
            else:
                val_dates = pd.DatetimeIndex([])
                val_values = np.array([])

            # Biomassa in situ per questo campo (per il grafico semplice e per la serie temporale)
            search_term_i = str(df_mean_VWC['Field_ID'].iloc[i]).strip().lower() if 'Field_ID' in df_mean_VWC.columns else str(id_current).strip().lower()
            row_ref_i = biom[biom['FID'].str.strip().str.lower().str.contains(search_term_i, na=False, regex=False)]
            if not row_ref_i.empty:
                df_biom_i = row_ref_i.melt(id_vars=['FID'], var_name='date', value_name='biom_value')
                df_biom_i = df_biom_i.dropna(subset=['biom_value'])
                df_biom_i['date'] = pd.to_datetime(df_biom_i['date'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
                df_biom_i = df_biom_i.dropna(subset=['date']).sort_values('date')
            else:
                df_biom_i = pd.DataFrame(columns=['date', 'biom_value'])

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
            l_val, = ax1_twin.plot(val_dates, val_values,
                    color='orange', marker='^', linestyle='-', linewidth=3, label='VWC Valencia (opt)')

            lines_1 = [l1, l2, l_val]

            # Biomassa in situ anche nella serie temporale a doppio pannello
            if not df_biom_i.empty:
                l_biom, = ax1_twin.plot(df_biom_i['date'].values, df_biom_i['biom_value'].values,
                                        color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                lines_1.append(l_biom)

            axr1.set_ylabel('VH/VV [ratio]', color='red', fontsize=FS, fontweight=FW)
            ax1_twin.set_ylabel('VWC [kg/m²]', color='green', fontsize=FS, fontweight=FW)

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
            fig.subplots_adjust(top=0.92, right=0.65, left=0.1, bottom=0.15)
            #plt.show()
            fig.savefig(f'{out_fig}/time_pixels_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}.png')
            plt.close(fig)

            # ------------------------------------------------------------------
            # Grafico semplice con SOLO VWC SAR, VWC ottico e VWC in situ
            # ------------------------------------------------------------------
            fig_vwc, ax_vwc = plt.subplots(1, 1, figsize=[9, 7])

            '''l2s = ax_vwc.errorbar(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],
                      yerr=df_stds_VWC[date_cols_filtered_sorted].iloc[i], color='green', marker='o',
                      linestyle='--', capsize=3, label='estim VWC (SAR)', elinewidth=2, linewidth=3, alpha=0.8)'''

            l2s, = ax_vwc.plot(date_axis_datetime, df_mean_VWC[date_cols_filtered_sorted].iloc[i],color='green', marker='o',
                      linestyle='--', label='estim VWC (SAR)', linewidth=3, alpha=0.8)
            lines_simple = [l2s]

            if val_values.size > 0:
                l_opt_s, = ax_vwc.plot(val_dates, val_values,
                                       color='darkorange', marker='^', linestyle='-', linewidth=3, label='VWC from S2 ')
                lines_simple.append(l_opt_s)

            if not df_biom_i.empty:
                l_biom_s, = ax_vwc.plot(df_biom_i['date'].values, df_biom_i['biom_value'].values,
                                        color='black', marker='*', linestyle='-', linewidth=3, label='in situ VWC')
                lines_simple.append(l_biom_s)

            ax_vwc.set_ylabel('VWC [kg/m²]', fontsize=FS, fontweight=FW, labelpad=15)
            ax_vwc.set_xlabel('Data', fontsize=18, fontweight=FW)
            ax_vwc.set_xticks(date_axis_datetime)
            ax_vwc.set_xticklabels(date_axis_datetime, fontsize=18, fontweight=FW)
            ax_vwc.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(ax_vwc.get_xticklabels(), rotation=45, ha='right', fontsize=18, fontweight=FW)
            plt.setp(ax_vwc.get_yticklabels(), ha='right', fontsize=18, fontweight=FW)
            ax_vwc.grid(True, linestyle='--', alpha=0.4)
            ax_vwc.tick_params(axis='both', labelsize=16)

            labels_simple = [line.get_label() for line in lines_simple]
            ax_vwc.legend(lines_simple, labels_simple, loc='upper left', fontsize=FS, framealpha=0.9, prop={'weight': FW})

            fig_vwc.suptitle(f'Field: {id_current} - Crop: {crop_current} - bpp: {bpp} - {ORBITA}{TRACK}',
                              fontsize=FS, fontweight=FW, y=0.97)
            fig_vwc.subplots_adjust(top=0.88, bottom=0.22, left=0.1, right=0.97)
            fig_vwc.savefig(f'{out_fig}/vwc_sar_opt_insitu_field_{id_current}_{crop_current}_bpp_{bpp}_{ORBITA}{TRACK}.png',
                            dpi=200, bbox_inches='tight')
            plt.close(fig_vwc)


for bpp in bpp_list:
    fig_c, ax_c = plt.subplots(1, 1, figsize=[8, 8])
    pooled = []

    # scatter per orbita, colori diversi
    for RON in RONs:
        d = all_regr.get((bpp, RON))
        if d is None or d.empty:
            continue
        xb = pd.to_numeric(d['biom_value'], errors='coerce')
        yv = pd.to_numeric(d['VWC'], errors='coerce')
        m = xb.notna() & yv.notna()

        ax_c.scatter(xb[m], yv[m], s=80, color=COLORS[RON], marker=MARKERS[RON],
                     alpha=0.8, label=RON, edgecolor='k', linewidth=0.8)
        pooled.append(pd.DataFrame({'x': xb[m].values, 'y': yv[m].values}))

    if not pooled:
        plt.close(fig_c)
        continue

    # UNA sola regressione sui dati uniti
    P = pd.concat(pooled, ignore_index=True)
    x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(P['x'].values, P['y'].values)

    ax_c.plot(x_line, y_line, 'k--', lw=3, alpha=0.7, label='Regression (all)')
    if len(x_out) > 0:
        ax_c.scatter(x_out, y_out, color='red', marker='x', s=120, linewidths=3,
                     label='Outliers (>2s)', zorder=10)

    ax_c.text(0.05, 0.95, stats_text, transform=ax_c.transAxes, fontsize=FS-2,
              fontweight=FW, verticalalignment='top',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    gmax = max(P['x'].max(), P['y'].max())
    ax_c.set_xlim([0, gmax + 0.5])
    ax_c.set_ylim([0, gmax + 0.5])
    ax_c.set_xlabel('in situ VWC (nearest)', fontsize=FS, fontweight=FW)
    ax_c.set_ylabel('retrieved VWC', fontsize=FS, fontweight=FW)
    ax_c.tick_params(axis='both', labelsize=FS)
    plt.setp(ax_c.get_xticklabels(), fontweight=FW)
    plt.setp(ax_c.get_yticklabels(), fontweight=FW)
    ax_c.legend(loc='lower right', fontsize=FS, prop={'weight': FW})
    fig_c.suptitle(f'bpp: {bpp} - {"+".join(RONs)} - {t_days}',
                   fontsize=FS, fontweight=FW, y=0.96)
    fig_c.savefig(f'{out_fig}/regress_pixels_field_bpp_{bpp}_{"_".join(RONs)}_{t_days}.png',
                  dpi=200, bbox_inches='tight')
    plt.close(fig_c)
