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
from scipy.stats import linregress, spearmanr
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
import sqlite3
import geopandas as gpd
from py_VWC.utils.utils import *
from py_VWC.utils.utils_analysis import *
from scipy.stats import pearsonr
import seaborn as sns
from scipy.stats import gaussian_kde

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SITO = "Cologne"

M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
if SENS == 'S1':
    if SITO == 'ApulianTav':
        RONs = [ 'A146', 'D124', 'A44']
        bpp_list = [0.12, 0.1]
        ANNI = [2017, 2018, 2019, 2020,2021, 2022, 2023, 2024, 2025]
    elif SITO == 'Cologne':
        RONs = [ 'D37', 'A88', 'D139', 'A15', 'A139']
        ANNI = [2021, 2022, 2023, 2024, 2025]
elif SENS == 'SAO1':
    if SITO == 'ApulianTav':
            RONs = ['AS4', 'AS3', 'DS4']
            bpp_list = [0.12, 0.1]
            ANNI = [2021, 2022, 2023, 2024, 2025]
    elif SITO == 'Cologne':
        RONs = ['AS4', 'AS3', 'DS4', 'DS3']
        RONs = [ 'DS3']
        ANNI = [2021, 2022, 2023, 2024, 2025]

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
TOL_DAYS = 0 if SENS == 'S1' else 6   # tolleranza temporale per l'accoppiamento NDVI-VH/VV
RON_TOL = ['A44', 'A15', 'A139']    # orbite S1 accoppiate con tolleranza come le SAOCOM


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


def is_date_col(c):
    """True se il nome colonna è una data YYYYMMDD (stringa o intero letto da Excel)."""
    s = str(c)
    return s.isdigit() and len(s) == 8


def check_unique_ids(df, name):
    """Avvisa se un RASTER_ID compare più volte (il melt lo duplicherebbe a monte)."""
    dup = df['RASTER_ID'].duplicated(keep=False)
    if dup.any():
        print(f"[WARN] {name}: {df.loc[dup, 'RASTER_ID'].nunique()} RASTER_ID duplicati -> tengo la prima occorrenza")
        return df.drop_duplicates(subset='RASTER_ID', keep='first').reset_index(drop=True)
    return df

def is_readable(path):
    """True se il raster si apre correttamente (scarta file vuoti/corrotti)."""
    try:
        with rasterio.open(path):
            return True
    except Exception:
        print(f"[WARN] raster illeggibile, scartato: {path}")
        return False

merged_per_ron = {RON: [] for RON in RONs}
summary_rows = []

for ANNO in ANNI:
    print(ANNO)
    # Importo i raster e gli shapefile dei crop
    df_shape, df_raster = get_crop_data(DB_NAME, SITO, ANNO)
    crop_shape_master = gpd.read_file(df_shape['filepath'].iloc[0])

    if SITO == 'ApulianTav':
        crop_shape_master['AREA'] = pd.to_numeric(crop_shape_master['AREA'], errors='coerce')
        crop_shape_master = crop_shape_master[crop_shape_master['AREA']>10000].copy()
        crops = ['Olive groves (oil)', 'Vineyard (wine)', 'Vineyard (table)', 'Tomato', 'Winter cereals', 'Mixed orchard (Olives - Vines)','Arboreto consociato (Oliveti Frutteto)', 'Fallow', 'Pomegranate trees', 'Asparagus', 'Artichoke', 'Noci', 'Chick peas', 'Irrigated horticultural crops', 'Early peach trees', 'Medicinal and aromatic plants', 'Broad beans', 'Eggplant', 'Foraggiere', 'Onions',  'Maize', 'Cherry trees',  'Peppers', 'Celery', 'Zucchini/Pumpkin', 'Anguria', 'Melon', 'Fruit trees', 'Sorgo', 'Spinacio', 'Almond trees', 'Broccoli/Cauliflower/Turnip', 'Erba medica/Trifoglio', 'Origano','Lenticchie', 'Lupino/Cicerchie']
    elif SITO == 'Cologne':
        crop_shape_master = crop_shape_master[crop_shape_master['AREA_HA']>1].copy()
        crops =["Winter soft wheat","Potatoes","Silage maize (as main fodder)", "Permanent grassland","Sugar beet","Winter barley","Arable grass","Green bean / French bean","Spring soft wheat","Winter oilseed rape","Broad bean",
                "Green pea","Alfalfa / Lucerne","Peas for grain production","Asparagus","Spring mixed cereals",
                "Winter rye","Spring oats","Strawberries","Clover grass","Soybeans", "Maize (excl. sweet corn/silage maize)","Field bean / Broad bean / Horse bean","Lupins",
                "Onions / Leeks","Winter spelt","Winter oats",
                "Various clover varieties","Berries / Soft fruit","Winter mixed cereals","Carrots (incl. fodder carrots)","Mixed crops in row cultivation",
                "Dill / Borage","Fodder beet","Winter durum wheat","Parsley","Miscanthus / Elephant grass","Spring oilseed rape","Clover-alfalfa mixture",
                "Pome fruit e.g., apples, pears","Mixed crops seed mixture","Mixed legumes / cereals","Alfalfa-grass mixture","Spring barley","Asters (Summer aster)","Sunflowers"
                ,"Chicory","Parsnips","Stone fruit","Celery / Celeriac","Sorghum (Broomcorn / Sweet sorghum)",
                "Rhubarb","White mustard","Grass seed multiplication","Marigolds (Calendula)","Pumpkin/Squash (Zucchini, ornamental)","Flax / Linseed","Violets and Pansies",
                "Spring rye","Clover mixture (excl. fenugreek)","Basil","Tomatoes","Nurseries (excl. berries)","Lettuce (Garden, Lollo Rosso)","Tulips",
                "Peonies (incl. tree peonies)","Walnuts","Mixed peas/beans","Spinach","Chard, Beetroot","Auberginen","Spring durum wheat","Hemp","Winter turnip rape",
                "Cucumber (incl. pickling cucumber)","Phacelia","Dahlias","Safflower","Sudan grass, Sweet sorghum","Vineyards","Tall wheatgrass / Szarvasi grass",
                "Turf / Sod","Steinklee","Turnip","Coriander / Cilantro"]

    crop_shape_master = crop_shape_master[crop_shape_master['CROP'].isin(crops)]

    crop_raster = open_raster(df_raster['filepath'].iloc[0])


    field_indices, pixel_counts_dict = get_field_idx(crop_raster)

    for RON in RONs:
        if SENS == 'S1':
            match = re.match(r"([a-zA-Z])(\d+)", RON)
        elif SENS == 'SAO1':
            match = re.match(r"([AD])(\D\d)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)

        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        if SENS == 'S1' and RON not in RON_TOL:
            df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE,  orbit = ORBITA, track = TRACK, sens = SENS)
        elif SENS == 'SAO1' or RON in RON_TOL:
            df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE,  orbit = None, track = None, sens = 'S1')
            print(df_ndvi)
            df_ndvi = df_ndvi.drop_duplicates(subset='date', keep='first').reset_index(drop=True)

        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
        df_vhvv = get_VHVV_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)
        if not df_vhvv.empty:
            df_vhvv = df_vhvv[df_vhvv['filepath'].apply(is_readable)].reset_index(drop=True)
        if not df_ndvi.empty:
            df_ndvi = df_ndvi[df_ndvi['filepath'].apply(is_readable)].reset_index(drop=True)
        print(df_ndvi)
        print(df_vhvv)
        if df_vhvv.empty or df_ndvi.empty:
            print(f"[SKIP] {ANNO} {RON}: VHVV={len(df_vhvv)} immagini, NDVI={len(df_ndvi)} immagini")
            continue

        ref_path = df_raster['filepath'].iloc[0]
        ndvi_stack = load_stack_from_df(df_ndvi, "NDVI")
        vhvv_stack = load_stack_from_df(df_vhvv, "VHVV", ref_path=ref_path)
        if ndvi_stack is None or vhvv_stack is None:
            print(f"[SKIP] {ANNO} {RON}: stack non disponibile")
            continue
        dir_ndvi_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ndvi_{SENS}_bare_th'
        os.makedirs(dir_ndvi_fieldscale, exist_ok = True)


        dir_vhvv_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_vhvv_{SENS}_bare_th'
        os.makedirs(dir_vhvv_fieldscale, exist_ok = True)
        print("crop_raster:", crop_raster.shape)
        print("vhvv_stack:", vhvv_stack.shape)
        print("ndvi_stack:", ndvi_stack.shape)
        with rasterio.open(df_vhvv['filepath'].iloc[0]) as src:
            print(src.shape, src.crs, src.transform)
        with rasterio.open(df_raster['filepath'].iloc[0]) as src:
            print(src.shape, src.crs, src.transform)


        get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape_master, vhvv_stack, dir_vhvv_fieldscale, f'VHVV', ANNO, ORBITA, TRACK)
        get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape_master, ndvi_stack, dir_ndvi_fieldscale, f'NDVI', ANNO, ORBITA, TRACK)


        # Carica i dataframe
        # NDVI
        df_mean_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_stds_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_nan_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_invalid_NDVI = pd.read_excel(f"{dir_ndvi_fieldscale}/NDVI_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")

        # VH/VV
        df_mean_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_stds_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_stds_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_nan_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_nan_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")
        df_invalid_VHVV = pd.read_excel(f"{dir_vhvv_fieldscale}/VHVV_invalid_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx")





        plot_dir = f'/home/rossi/VWC/{SITO}/plots_{ANNO}_{ORBITA}{TRACK}'
        os.makedirs(plot_dir, exist_ok = True)


        get_stats(df_mean_NDVI, f'NDVI_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
        #create_interactive_plot(df_mean_NDVI, param = 'NDVI', out_dir = f'{plot_dir}/NDVI__mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')
        #create_violin_plot(df_mean_NDVI, param = 'NDVI', out_dir = f'{plot_dir}/NDVI_violin_mean_fieldscale_{ANNO}_{ORBITA}{TRACK}.html')


        ############################################
        # ------------- NDVI vs VH/VV --------------
        ############################################
        # Date prese indipendentemente da ciascun dataframe (non più solo l'intersezione)
        date_cols_ndvi = sorted([c for c in df_mean_NDVI.columns if is_date_col(c)], key=str)
        date_cols_vhvv = sorted([c for c in df_mean_VHVV.columns if is_date_col(c)], key=str)

        df_mean_NDVI['RASTER_ID'] = df_mean_NDVI['RASTER_ID'].astype(int)
        df_mean_VHVV['RASTER_ID'] = df_mean_VHVV['RASTER_ID'].astype(int)

        # Un solo record per campo, altrimenti il melt duplica le righe a monte
        df_mean_NDVI = check_unique_ids(df_mean_NDVI, 'NDVI')
        df_mean_VHVV = check_unique_ids(df_mean_VHVV, 'VHVV')

        print('# --------- CHECK dimensioni prima del merge -----------')
        print(f'# n° campi NDVI: {df_mean_NDVI.shape[0]}, n° date NDVI: {len(date_cols_ndvi)}')
        print(f'# n° campi VHVV: {df_mean_VHVV.shape[0]}, n° date VHVV: {len(date_cols_vhvv)}')

        col_vhvv = f'VHVV_{ORBITA}{TRACK}'

        df_mean_NDVI_melt = df_mean_NDVI.melt(
        id_vars=['RASTER_ID'], value_vars=date_cols_ndvi,
        var_name='Date_NDVI', value_name='NDVI')
        df_mean_VHVV_melt = df_mean_VHVV.melt(
        id_vars=['RASTER_ID'], value_vars=date_cols_vhvv,
        var_name='Date_VHVV', value_name=col_vhvv)

        df_mean_NDVI_melt['Date_NDVI'] = pd.to_datetime(df_mean_NDVI_melt['Date_NDVI'].astype(str), format='%Y%m%d').astype('datetime64[ns]')
        df_mean_VHVV_melt['Date_VHVV'] = pd.to_datetime(df_mean_VHVV_melt['Date_VHVV'].astype(str), format='%Y%m%d').astype('datetime64[ns]')

        # Valori numerici e rimozione dei NaN PRIMA del merge:
        # così ogni data VH/VV viene agganciata al NDVI valido più vicino
        df_mean_NDVI_melt['NDVI'] = pd.to_numeric(df_mean_NDVI_melt['NDVI'], errors='coerce')
        df_mean_VHVV_melt[col_vhvv] = pd.to_numeric(df_mean_VHVV_melt[col_vhvv], errors='coerce')
        df_mean_NDVI_melt = df_mean_NDVI_melt[np.isfinite(df_mean_NDVI_melt['NDVI'])]
        df_mean_VHVV_melt = df_mean_VHVV_melt[np.isfinite(df_mean_VHVV_melt[col_vhvv])]

        df_mean_NDVI_melt = df_mean_NDVI_melt.sort_values('Date_NDVI', kind='stable').reset_index(drop=True)
        df_mean_VHVV_melt = df_mean_VHVV_melt.sort_values('Date_VHVV', kind='stable').reset_index(drop=True)
        #df_mean_VHVV_melt[col_vhvv] = 10*np.log10(df_mean_VHVV_melt[col_vhvv].values)

        print('# --------- CHECK dimensioni prima del merge (valori validi) -----------')
        print(f'# n° NDVI: {df_mean_NDVI_melt.shape[0]}')
        print(f'# n° VHVV: {df_mean_VHVV_melt.shape[0]}')

        merged_df_NDVI_VHVV = pd.merge_asof(
            df_mean_VHVV_melt, df_mean_NDVI_melt,
            left_on='Date_VHVV', right_on='Date_NDVI', by='RASTER_ID',
            direction='nearest', tolerance=pd.Timedelta(days=6 if RON in RON_TOL else TOL_DAYS))

        # Elimina le date VH/VV senza NDVI entro la tolleranza
        merged_df_NDVI_VHVV = merged_df_NDVI_VHVV.dropna(subset=['Date_NDVI'])

        # differenza in giorni tra le due date
        merged_df_NDVI_VHVV['dt_days'] = (merged_df_NDVI_VHVV['Date_VHVV'] - merged_df_NDVI_VHVV['Date_NDVI']).dt.days

        # Accoppiamento uno-a-uno: per ogni (campo, data NDVI) tengo la data VH/VV più vicina;
        # a parità di distanza tengo la data VH/VV più vecchia (spareggio deterministico)
        merged_df_NDVI_VHVV = (merged_df_NDVI_VHVV
            .assign(abs_dt=merged_df_NDVI_VHVV['dt_days'].abs())
            .sort_values(['abs_dt', 'Date_VHVV'], kind='stable')
            .drop_duplicates(subset=['RASTER_ID', 'Date_NDVI'], keep='first')
            .drop(columns='abs_dt')
            .sort_values(['RASTER_ID', 'Date_VHVV'])
            .reset_index(drop=True))

        # Controlli di coerenza
        assert not merged_df_NDVI_VHVV.duplicated(['RASTER_ID', 'Date_NDVI']).any(), "Duplicati (RASTER_ID, Date_NDVI)"
        assert not merged_df_NDVI_VHVV.duplicated(['RASTER_ID', 'Date_VHVV']).any(), "Duplicati (RASTER_ID, Date_VHVV)"

        print('# --------- CHECK dimensioni dopo il merge -----------')
        print(f'# dimensioni merged: {merged_df_NDVI_VHVV.shape[0]}')
        if not merged_df_NDVI_VHVV.empty:
            print(f"# |dt| medio: {merged_df_NDVI_VHVV['dt_days'].abs().mean():.1f} giorni, max: {merged_df_NDVI_VHVV['dt_days'].abs().max()} giorni")

        x_NDVI = merged_df_NDVI_VHVV['NDVI'].values.astype(np.float64)
        y_VHVV = merged_df_NDVI_VHVV[col_vhvv].values.astype(np.float64)


        mask_valid_NDVI_VHVV = np.isfinite(x_NDVI) & np.isfinite(y_VHVV)
        x_NDVI = x_NDVI[mask_valid_NDVI_VHVV]
        y_VHVV = y_VHVV[mask_valid_NDVI_VHVV]
        if len(x_NDVI) == 0:
            print(f"[SKIP] {ANNO} {RON}: nessuna coppia NDVI-VH/VV valida")
            continue

        print(f"NDVI max prima del merge: {df_mean_NDVI_melt['NDVI'].max():.3f}")
        print(f"NDVI max dopo il merge:   {np.nanmax(x_NDVI):.3f}")
        print(f"punti con NDVI > 0.8: {(x_NDVI > 0.8).sum()}, di cui con VH/VV > 0.7: {((x_NDVI > 0.8) & (y_VHVV > 0.7)).sum()}")

        if not merged_df_NDVI_VHVV.empty:
            merged_per_ron[RON].append(
                merged_df_NDVI_VHVV[['RASTER_ID', 'NDVI', col_vhvv]]
                .rename(columns={col_vhvv: 'VHVV'})
                .assign(ANNO=ANNO))





        # Generazione della figura
        fig, ax = plt.subplots(figsize=(7, 7))
        raster_ids = merged_df_NDVI_VHVV['RASTER_ID'].unique()

        # Creazione di una palette di colori per i diversi campi
        colors = plt.cm.tab20(np.linspace(0, 1, max(min(len(raster_ids), 20), 1)))

        # Disegno dei punti per ogni singolo RASTER_ID
        for i, r_id in enumerate(raster_ids):

            subset = merged_df_NDVI_VHVV[merged_df_NDVI_VHVV['RASTER_ID'] == r_id]
            color_idx = i % len(colors) # Ripetizione dei colori se i campi sono > 20
            ax.scatter(subset['NDVI'], subset[col_vhvv], label=f"ID: {r_id}", alpha=0.7, color=colors[color_idx])

        # --- Regressione lineare ---
        if len(x_NDVI) < 2 or len(y_VHVV) < 2:
            print("Skipping: not enough valid samples for regression.")
            plt.close(fig)
        else:
            slope, intercept, r_value, p_value, std_err = linregress(x_NDVI, y_VHVV)
            x_NDVI_fit = np.array([np.min(x_NDVI), np.max(x_NDVI)])
            y_VHVV_fit = slope * x_NDVI_fit + intercept

            th = 10*np.log10(intercept + (slope*0.3))
            summary_rows.append({'SITO': SITO, 'ANNO': ANNO, 'RON': RON, 'THRESHOLD': th, 'R_VHVV_NDVI': r_value})

            r_spear, p_spear = spearmanr(x_NDVI, y_VHVV)

            stats_text = (
                f'$R$ = {r_value:.2f}\n'
                f'$R_s$ = {r_spear:.2f}\n'
                #f'slope = {slope:.2f}\n'
                #f'intercept = {intercept:.2f}\n'
                f'N = {len(x_NDVI)}'
                #f'th = {th:.2f}'
                )

            ax.plot(x_NDVI_fit, y_VHVV_fit, linestyle='--', color='k', linewidth=2)

            ax.text(0.3, 0.95,stats_text, transform=ax.transAxes,
                        fontsize=20, verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=1))

            ax.tick_params(axis='both', labelsize=16)
            ax.set_xlim([-0.5, 1])
            ax.set_ylim([0, 0.7])
            # Formattazione
            ax.set_xlabel(f'NDVI', fontsize = 16, fontweight = 'bold')
            ax.set_ylabel(f'VH/VV ({ORBITA}{TRACK})', fontsize = 16, fontweight = 'bold')
            ax.set_title(f'VH/VV vs NDVI {ORBITA}{TRACK}', fontsize = 18, fontweight = 'bold')
            ax.grid(True, linestyle='--', alpha=0.5)


            plt.tight_layout()
            fig.savefig(f'{dir_ndvi_fieldscale}/VHVV_NDVI_{ANNO}_{SENS}_{ORBITA}{TRACK}.png')
            plt.close(fig)


            # Generazione del density plot
            xy = np.vstack([x_NDVI, y_VHVV])
            z = gaussian_kde(xy)(xy)

            # Ordina i punti in modo che quelli più densi siano disegnati sopra (esteticamente meglio)
            idx = z.argsort()
            x_sorted, y_sorted, z_sorted = x_NDVI[idx], y_VHVV[idx], z[idx]

            fig, ax = plt.subplots(figsize=(8, 6))
            sc = ax.scatter(x_sorted, y_sorted, c=z_sorted, s=8, cmap="viridis")

            cbar = plt.colorbar(sc, label="Density")
            cbar.set_label("Density", fontsize=20, fontweight = 'bold')
            cbar.ax.tick_params(labelsize=18)
            ax.plot(x_NDVI_fit, y_VHVV_fit, linestyle='--', color='r', linewidth=2)

            ax.text(0.3, 0.95,stats_text, transform=ax.transAxes,
                        fontsize=20, verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=1))

            ax.tick_params(axis='both', labelsize=16)
            ax.set_xlim([-0.5, 1])
            ax.set_ylim([0, 0.7])
            # Formattazione
            ax.set_xlabel(f'NDVI', fontsize = 20, fontweight = 'bold')
            ax.set_ylabel(f'VH/VV ({SENS}-{ORBITA}{TRACK})', fontsize = 20, fontweight = 'bold')
            ax.tick_params(labelsize=18)
            ax.set_title(f'VH/VV vs NDVI {ORBITA}{TRACK} - n° fields: {len(raster_ids)}', fontsize = 18, fontweight = 'bold')
            ax.grid(True, linestyle='--', alpha=0.5)




            plt.tight_layout()
            fig.savefig(f'{dir_ndvi_fieldscale}/density_VHVV_NDVI_{ANNO}_{ORBITA}{TRACK}.png')
            plt.close(fig)


dir_ndvi_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_ndvi_{SENS}_bare_th'

for RON, lista in merged_per_ron.items():
    if not lista:
        print(f"[SKIP] {RON}: nessun dato")
        continue

    df_all = pd.concat(lista, ignore_index=True)
    df_all = df_all[np.isfinite(df_all['NDVI']) & np.isfinite(df_all['VHVV'])]

    # Salvataggio dei dati cumulati (tutti gli anni) per il grafico riepilogativo C/L
    df_all.assign(SENS=SENS, RON=RON).to_csv(
        f'{dir_ndvi_fieldscale}/merged_NDVI_VHVV_allyears_{SENS}_{RON}.csv', index=False)

    x = df_all['NDVI'].to_numpy(np.float64)
    y = df_all['VHVV'].to_numpy(np.float64)
    if len(x) < 2:
        continue

    slope, intercept, r_value, _, _ = linregress(x, y)
    r_spear, _ = spearmanr(x, y)
    n_fields = df_all[['ANNO', 'RASTER_ID']].drop_duplicates().shape[0]
    anni = f"{df_all['ANNO'].min()}-{df_all['ANNO'].max()}"
    x_fit = np.array([x.min(), x.max()])

    # Statistiche ricalcolate sui dati cumulati (prima veniva riusato lo stats_text dell'ultimo anno)
    stats_text = (
        f'$R$ = {r_value:.2f}\n'
        f'$R_s$ = {r_spear:.2f}\n'
        f'N = {len(x)}')

    # density plot
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(x[idx], y[idx], c=z[idx], s=8, cmap="viridis")
    cbar = plt.colorbar(sc)
    cbar.set_label("Density", fontsize=20, fontweight='bold')
    cbar.ax.tick_params(labelsize=18)
    ax.plot(x_fit, slope * x_fit + intercept, linestyle='--', color='r', linewidth=2)

    ax.text(0.03, 0.97, stats_text, transform=ax.transAxes,
        fontsize=20, va='top', ha='left',
        bbox=dict(boxstyle='round', facecolor='white', alpha=1))

    ax.set_xlim([-0.5, 1])
    ax.set_ylim([0, 0.7])
    ax.set_xlabel('NDVI', fontsize=20, fontweight='bold')
    ax.set_ylabel(f'VH/VV ({SENS}-{RON})', fontsize=20, fontweight='bold')
    ax.tick_params(labelsize=18)
    ax.set_title(f'VH/VV vs NDVI {RON} {anni}', fontsize=18, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    fig.savefig(f'{dir_ndvi_fieldscale}/density_VHVV_NDVI_{anni}_{SENS}_{RON}.png')
    plt.close(fig)

df_summary = pd.DataFrame(summary_rows, columns=['SITO', 'ANNO', 'RON', 'THRESHOLD', 'R_VHVV_NDVI'])
df_summary.to_excel(f'/home/rossi/VWC/{SITO}/summary_VHVV_NDVI_{SENS}.xlsx', index=False)
print(df_summary)
