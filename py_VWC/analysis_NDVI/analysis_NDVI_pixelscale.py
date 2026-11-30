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
# -------------- STILE GRAFICI -------------
############################################
FS_LABEL = 22     # etichette degli assi (e della colorbar)
FS_TICK = 18      # numeri sulle tacche degli assi
FS_LEGEND = 16    # legende
FS_TITLE = 20     # titoli dei pannelli
FS_TEXT = 20      # riquadro con R, R_s, N
LEGEND_NCOL = 4   # n° di colonne della legenda sotto la figura per angolo d'incidenza
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)   # nasconde gli avvisi 'findfont' sul grassetto
plt.rcParams.update({
    'font.weight': 'bold',
    'axes.labelsize': FS_LABEL, 'axes.labelweight': 'bold',
    'axes.titlesize': FS_TITLE, 'axes.titleweight': 'bold',
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEGEND, 'legend.title_fontsize': FS_LEGEND,
    'figure.titlesize': FS_TITLE + 2, 'figure.titleweight': 'bold',
    'mathtext.default': 'bf',   # anche R e R_s in grassetto
})

############################################
# -------------- PARAMETERS ----------------
############################################
RIESTRAI = True   # True: estrae i valori dei pixel dai raster e li salva; False: legge i file salvati e fa solo i grafici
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
ID_COL = 'RASTER_ID'   # colonna dello shapefile con l'ID dei campi usato nel raster dei campi
N_PLOT = 50000         # n° max di pixel disegnati nei density plot (la regressione usa tutti i pixel)
INC_BINS = [27, 30, 33, 36, 39, 42, 45, 47]   # classi di angolo d'incidenza [°] per la regressione per range
INC_PER_RON = True    # True: ripete l'analisi per angolo d'incidenza anche per ogni singola orbita
VHVV_MASKED = 0       # VH/VV calcolato con VV non mascherata (0) o mascherata (1)
TAG_MASK = f'_masked{VHVV_MASKED}'   # suffisso per tenere separati i risultati delle due versioni


def is_readable(path):
    """True se il raster si apre correttamente (scarta file vuoti/corrotti)."""
    try:
        with rasterio.open(path):
            return True
    except Exception:
        print(f"[WARN] raster illeggibile, scartato: {path}")
        return False


def align_dates(df_vhvv, df_ndvi, tol_days):
    """Allinea le date VH/VV e NDVI (stessa logica del merge a scala di campo, ma a livello di immagine).
    Restituisce una riga per coppia con gli indici delle immagini in df_vhvv e df_ndvi."""
    d_v = pd.DataFrame({'Date_VHVV': pd.to_datetime(df_vhvv['date'].astype(str)).astype('datetime64[ns]'),
                        'i_vhvv': np.arange(len(df_vhvv))}).sort_values('Date_VHVV', kind='stable')
    d_n = pd.DataFrame({'Date_NDVI': pd.to_datetime(df_ndvi['date'].astype(str)).astype('datetime64[ns]'),
                        'i_ndvi': np.arange(len(df_ndvi))}).sort_values('Date_NDVI', kind='stable')

    m = pd.merge_asof(d_v, d_n, left_on='Date_VHVV', right_on='Date_NDVI',
                      direction='nearest', tolerance=pd.Timedelta(days=tol_days))
    m = m.dropna(subset=['Date_NDVI'])
    m['dt_days'] = (m['Date_VHVV'] - m['Date_NDVI']).dt.days

    # Accoppiamento uno-a-uno: per ogni data NDVI tengo la data VH/VV più vicina (a parità, la più vecchia)
    m = (m.assign(abs_dt=m['dt_days'].abs())
          .sort_values(['abs_dt', 'Date_VHVV'], kind='stable')
          .drop_duplicates(subset=['Date_NDVI'], keep='first')
          .drop(columns='abs_dt')
          .sort_values('Date_VHVV')
          .reset_index(drop=True))
    m['i_ndvi'] = m['i_ndvi'].astype(int)
    return m


def threshold_std(x, y, slope, intercept, x0=0.3):
    """Deviazione standard della soglia (dB) a NDVI = x0.
    Dispersione dei punti attorno alla retta valutata in x0 (deviazione standard di previsione),
    propagata da lineare a dB con 10/ln(10) * sd / VH/VV(x0)."""
    n = len(x)
    if n < 3:
        return np.nan
    y0 = intercept + slope * x0
    s_res = np.sqrt(np.sum((y - (intercept + slope * x))**2) / (n - 2))
    sxx = np.sum((x - x.mean())**2)
    sd_lin = s_res * np.sqrt(1 + 1/n + (x0 - x.mean())**2 / sxx)
    return 10 / np.log(10) * sd_lin / y0 if y0 > 0 else np.nan


merged_per_ron = {RON: [] for RON in RONs}
summary_rows = []
rng = np.random.default_rng(0)
inc_hist = {}      # angoli d'incidenza di una sola data per RON (per l'istogramma)
all_rons = []      # dati cumulati di tutte le orbite (per la regressione per range d'angolo)

for ANNO in ANNI:
    print(ANNO)
    if RIESTRAI:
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

        # Pixel dei soli campi selezionati (filtro su area e colture come a scala di campo)
        valid_ids = set(pd.to_numeric(crop_shape_master[ID_COL], errors='coerce').dropna().astype(int))
        ids_sel = [i for i in field_indices if int(i) in valid_ids]
        if not ids_sel:
            print(f"[SKIP] {ANNO}: nessun campo del raster corrisponde allo shapefile (controlla ID_COL)")
            continue
        pix_rows = np.concatenate([field_indices[i][0] for i in ids_sel])
        pix_cols = np.concatenate([field_indices[i][1] for i in ids_sel])
        pix_rid = np.concatenate([np.full(pixel_counts_dict[i], int(i)) for i in ids_sel])
        print(f"# campi selezionati: {len(ids_sel)}, pixel: {len(pix_rid)}")

    for RON in RONs:
        if SENS == 'S1':
            match = re.match(r"([a-zA-Z])(\d+)", RON)
        elif SENS == 'SAO1':
            match = re.match(r"([AD])(\D\d)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)

        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        dir_ndvi_pixelscale = f'/home/rossi/VWC/{SITO}/pixelscale_ndvi_{SENS}_bare_th{TAG_MASK}'
        os.makedirs(dir_ndvi_pixelscale, exist_ok = True)
        col_vhvv = f'VHVV_{ORBITA}{TRACK}'
        file_pixels = f'{dir_ndvi_pixelscale}/pixel_values_{ANNO}_{SENS}_{ORBITA}{TRACK}.pkl'

        if not RIESTRAI:
            # Lettura dei valori dei pixel già estratti
            if not os.path.exists(file_pixels):
                print(f"[SKIP] {ANNO} {RON}: file non trovato {file_pixels} (rilancia con RIESTRAI = True)")
                continue
            merged_df_NDVI_VHVV = pd.read_pickle(file_pixels)
            print(f"# valori dei pixel letti da: {file_pixels}")
        else:
            if SENS == 'S1' and RON not in RON_TOL:
                df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE,  orbit = ORBITA, track = TRACK, sens = SENS)
            elif SENS == 'SAO1' or RON in RON_TOL:
                df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE,  orbit = None, track = None, sens = 'S1')
                print(df_ndvi)
                df_ndvi = df_ndvi.drop_duplicates(subset='date', keep='first').reset_index(drop=True)

            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
            df_vhvv = get_VHVV_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, VHVV_MASKED, SENS)
            if not df_vhvv.empty:
                df_vhvv = df_vhvv[df_vhvv['filepath'].apply(is_readable)].reset_index(drop=True)
            if not df_ndvi.empty:
                df_ndvi = df_ndvi[df_ndvi['filepath'].apply(is_readable)].reset_index(drop=True)
            print(df_ndvi)
            print(df_vhvv)
            if df_vhvv.empty or df_ndvi.empty:
                print(f"[SKIP] {ANNO} {RON}: VHVV={len(df_vhvv)} immagini, NDVI={len(df_ndvi)} immagini")
                continue

            ############################################
            # ------- 1) ALLINEAMENTO DELLE DATE -------
            ############################################
            tol = 6 if RON in RON_TOL else TOL_DAYS
            pairs = align_dates(df_vhvv, df_ndvi, tol)

            print('# --------- CHECK allineamento date -----------')
            print(f'# n° date VHVV: {len(df_vhvv)}, n° date NDVI: {len(df_ndvi)}, coppie: {len(pairs)}')
            if pairs.empty:
                print(f"[SKIP] {ANNO} {RON}: nessuna coppia di date entro {tol} giorni")
                continue
            print(f"# |dt| medio: {pairs['dt_days'].abs().mean():.1f} giorni, max: {pairs['dt_days'].abs().max()} giorni")

            # Carico solo le immagini accoppiate, nello stesso ordine: l'immagine k di uno stack va con la k dell'altro
            df_vhvv_al = df_vhvv.iloc[pairs['i_vhvv'].to_numpy()].reset_index(drop=True)
            df_ndvi_al = df_ndvi.iloc[pairs['i_ndvi'].to_numpy()].reset_index(drop=True)

            ref_path = df_raster['filepath'].iloc[0]
            ndvi_stack = load_stack_from_df(df_ndvi_al, "NDVI")
            vhvv_stack = load_stack_from_df(df_vhvv_al, "VHVV", ref_path=ref_path)
            # Angolo di incidenza
            inc_map = open_raster(df_inc['filepath'].iloc[0])

            if ndvi_stack is None or vhvv_stack is None:
                print(f"[SKIP] {ANNO} {RON}: stack non disponibile")
                continue

            print("crop_raster:", crop_raster.shape)
            print("vhvv_stack:", vhvv_stack.shape)
            print("ndvi_stack:", ndvi_stack.shape)
            if vhvv_stack.shape[0] != len(pairs) or ndvi_stack.shape[0] != len(pairs):
                print(f"[SKIP] {ANNO} {RON}: n° immagini negli stack diverso dal n° di coppie")
                continue

            ############################################
            # ------ 2) ESTRAZIONE A SCALA DI PIXEL ----
            ############################################
            records = []
            for k, pair in enumerate(pairs.itertuples(index=False)):
                ndvi_img = np.squeeze(np.asarray(ndvi_stack[k], dtype=np.float64))
                vhvv_img = np.squeeze(np.asarray(vhvv_stack[k], dtype=np.float64))
                if ndvi_img.shape != crop_raster.shape or vhvv_img.shape != crop_raster.shape:
                    print(f"[WARN] {pair.Date_VHVV.date()}: griglia diversa dal raster dei campi, data scartata")
                    continue
                ndvi_pix = ndvi_img[pix_rows, pix_cols]
                vhvv_pix = vhvv_img[pix_rows, pix_cols]
                inc_pix = np.degrees(inc_map[pix_rows, pix_cols])   # mappa in radianti -> gradi
                ok = np.isfinite(ndvi_pix) & np.isfinite(vhvv_pix)
                records.append(pd.DataFrame({
                    'RASTER_ID': pix_rid[ok],
                    'Date_VHVV': pair.Date_VHVV,
                    'Date_NDVI': pair.Date_NDVI,
                    'dt_days': pair.dt_days,
                    'NDVI': ndvi_pix[ok].astype(np.float32),
                    col_vhvv: vhvv_pix[ok].astype(np.float32),
                    'INC': inc_pix[ok].astype(np.float32)
                    }))

            merged_df_NDVI_VHVV = pd.concat(records, ignore_index=True) if records else pd.DataFrame()

            # Salvataggio dei valori estratti (pixel x date) per poter rifare i grafici senza riestrarre
            if not merged_df_NDVI_VHVV.empty:
                merged_df_NDVI_VHVV.to_pickle(file_pixels)
                print(f"# valori dei pixel salvati in: {file_pixels}")

        print('# --------- CHECK dimensioni dopo l\'estrazione -----------')
        print(f'# pixel validi (pixel x date): {merged_df_NDVI_VHVV.shape[0]}')

        if merged_df_NDVI_VHVV.empty:
            print(f"[SKIP] {ANNO} {RON}: nessun pixel valido")
            continue

        ############################################
        # ------------ 3) REGRESSIONE --------------
        ############################################
        x_NDVI = merged_df_NDVI_VHVV['NDVI'].values.astype(np.float64)
        y_VHVV = merged_df_NDVI_VHVV[col_vhvv].values.astype(np.float64)

        print(f"NDVI max:   {np.nanmax(x_NDVI):.3f}")
        print(f"punti con NDVI > 0.8: {(x_NDVI > 0.8).sum()}, di cui con VH/VV > 0.7: {((x_NDVI > 0.8) & (y_VHVV > 0.7)).sum()}")

        merged_per_ron[RON].append(
            merged_df_NDVI_VHVV[['RASTER_ID', 'NDVI', col_vhvv, 'INC']]
            .rename(columns={col_vhvv: 'VHVV'})
            .assign(ANNO=ANNO))

        # Istogramma: una sola data per RON (quella con più pixel validi, la prima volta che il RON compare)
        if RON not in inc_hist:
            d0 = merged_df_NDVI_VHVV['Date_VHVV'].value_counts().idxmax()
            inc_hist[RON] = merged_df_NDVI_VHVV.loc[merged_df_NDVI_VHVV['Date_VHVV'] == d0, 'INC'].to_numpy(np.float64)
            print(f"# INC {RON} ({d0.date()}): min {np.nanmin(inc_hist[RON]):.1f}, max {np.nanmax(inc_hist[RON]):.1f}")

        raster_ids = merged_df_NDVI_VHVV['RASTER_ID'].unique()

        # --- Regressione lineare (su tutti i pixel) ---
        if len(x_NDVI) < 2 or len(y_VHVV) < 2:
            print("Skipping: not enough valid samples for regression.")
        else:
            slope, intercept, r_value, p_value, std_err = linregress(x_NDVI, y_VHVV)
            x_NDVI_fit = np.array([np.min(x_NDVI), np.max(x_NDVI)])
            y_VHVV_fit = slope * x_NDVI_fit + intercept

            th = 10*np.log10(intercept + (slope*0.3))
            th_std = threshold_std(x_NDVI, y_VHVV, slope, intercept)
            summary_rows.append({'SITO': SITO, 'ANNO': ANNO, 'RON': RON, 'THRESHOLD': th, 'THRESHOLD_STD': th_std, 'R_VHVV_NDVI': r_value})

            r_spear, p_spear = spearmanr(x_NDVI, y_VHVV)

            stats_text = (
                f'$R$ = {r_value:.2f}\n'
                f'$R_s$ = {r_spear:.2f}\n'
                f'N = {len(x_NDVI)}'
                )

            # Sottocampione solo per i grafici (la KDE su milioni di pixel non è gestibile)
            sel = rng.choice(len(x_NDVI), size=min(N_PLOT, len(x_NDVI)), replace=False)
            x_p, y_p = x_NDVI[sel], y_VHVV[sel]

            # Generazione del density plot
            xy = np.vstack([x_p, y_p])
            z = gaussian_kde(xy)(xy)

            # Ordina i punti in modo che quelli più densi siano disegnati sopra (esteticamente meglio)
            idx = z.argsort()
            x_sorted, y_sorted, z_sorted = x_p[idx], y_p[idx], z[idx]

            fig, ax = plt.subplots(figsize=(8, 6))
            sc = ax.scatter(x_sorted, y_sorted, c=z_sorted, s=2, cmap="viridis")

            cbar = plt.colorbar(sc, label="Density")
            cbar.set_label("Density")
            ax.plot(x_NDVI_fit, y_VHVV_fit, linestyle='--', color='r', linewidth=2)

            ax.text(0.3, 0.95,stats_text, transform=ax.transAxes,
                        fontsize=FS_TEXT, verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=1))

            ax.set_xlim([-0.5, 1])
            ax.set_ylim([0, 0.7])
            # Formattazione
            ax.set_xlabel(f'NDVI')
            ax.set_ylabel(f'VH/VV ({SENS}-{ORBITA}{TRACK})')
            ax.set_title(f'VH/VV vs NDVI pixel {ORBITA}{TRACK} - n° fields: {len(raster_ids)}')
            ax.grid(True, linestyle='--', alpha=0.5)

            plt.tight_layout()
            fig.savefig(f'{dir_ndvi_pixelscale}/density_VHVV_NDVI_pixel_{ANNO}_{SENS}_{ORBITA}{TRACK}.png')
            plt.close(fig)


dir_ndvi_pixelscale = f'/home/rossi/VWC/{SITO}/pixelscale_ndvi_{SENS}_bare_th{TAG_MASK}'

for RON, lista in merged_per_ron.items():
    if not lista:
        print(f"[SKIP] {RON}: nessun dato")
        continue

    df_all = pd.concat(lista, ignore_index=True)
    df_all = df_all[np.isfinite(df_all['NDVI']) & np.isfinite(df_all['VHVV'])]
    all_rons.append(df_all.assign(RON=RON))

    # Salvataggio dei dati cumulati (tutti gli anni)
    df_all.assign(SENS=SENS, RON=RON).to_csv(
        f'{dir_ndvi_pixelscale}/merged_NDVI_VHVV_pixel_allyears_{SENS}_{RON}.csv', index=False)

    x = df_all['NDVI'].to_numpy(np.float64)
    y = df_all['VHVV'].to_numpy(np.float64)
    if len(x) < 2:
        continue

    slope, intercept, r_value, _, _ = linregress(x, y)
    r_spear, _ = spearmanr(x, y)
    anni = f"{df_all['ANNO'].min()}-{df_all['ANNO'].max()}"
    th_all = 10*np.log10(intercept + (slope*0.3))
    th_all_std = threshold_std(x, y, slope, intercept)
    summary_rows.append({'SITO': SITO, 'ANNO': anni, 'RON': RON, 'THRESHOLD': th_all, 'THRESHOLD_STD': th_all_std, 'R_VHVV_NDVI': r_value})
    x_fit = np.array([x.min(), x.max()])

    stats_text = (
        f'$R$ = {r_value:.2f}\n'
        f'$R_s$ = {r_spear:.2f}\n'
        f'N = {len(x)}')

    # density plot (sottocampione)
    sel = rng.choice(len(x), size=min(N_PLOT, len(x)), replace=False)
    xs, ys = x[sel], y[sel]
    xy = np.vstack([xs, ys])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(xs[idx], ys[idx], c=z[idx], s=2, cmap="viridis")
    cbar = plt.colorbar(sc)
    cbar.set_label("Density")
    ax.plot(x_fit, slope * x_fit + intercept, linestyle='--', color='r', linewidth=2)

    ax.text(0.03, 0.97, stats_text, transform=ax.transAxes,
        fontsize=FS_TEXT, va='top', ha='left',
        bbox=dict(boxstyle='round', facecolor='white', alpha=1))

    ax.set_xlim([-0.5, 1])
    ax.set_ylim([0, 0.7])
    ax.set_xlabel('NDVI')
    ax.set_ylabel(f'VH/VV ({SENS}-{RON})')
    ax.set_title(f'VH/VV vs NDVI pixel {RON} {anni}')
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    fig.savefig(f'{dir_ndvi_pixelscale}/density_VHVV_NDVI_pixel_{anni}_{SENS}_{RON}.png')
    plt.close(fig)

############################################
# ---- ANALISI PER ANGOLO D'INCIDENZA ------
############################################
# Istogramma degli angoli d'incidenza osservati su tutte le orbite (una data per RON)
if inc_hist:
    inc_all = np.concatenate([v[np.isfinite(v)] for v in inc_hist.values()])
    bins_hist = np.arange(np.floor(inc_all.min()), np.ceil(inc_all.max()) + 0.5, 0.5)

    fig, ax = plt.subplots(figsize=(8, 6))
    for RON, inc in inc_hist.items():
        inc = inc[np.isfinite(inc)]
        ax.hist(inc, bins=bins_hist, histtype='step', linewidth=2, label=f'{RON} (N={len(inc)})')
    for b in INC_BINS:
        ax.axvline(b, color='grey', linestyle=':', linewidth=1)
    ax.set_xlabel('Incidence angle [°]')
    ax.set_ylabel('n° pixel')
    ax.set_title(f'Incidence angle - {SITO} {SENS}')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig.savefig(f'{dir_ndvi_pixelscale}/hist_INC_{SENS}.png')
    plt.close(fig)

# Regressione VH/VV vs NDVI per range d'angolo d'incidenza
def plot_inc(df_inc_all, gruppo, out_png):
    """Regressione VH/VV vs NDVI per classe d'angolo d'incidenza e figura a 4 pannelli.
    gruppo: 'ALL' (tutte le orbite insieme) oppure il nome di una singola orbita (RON)."""
    inc_rows = []
    df_inc_all = df_inc_all[np.isfinite(df_inc_all['INC'])].copy()
    df_inc_all['INC_RANGE'] = pd.cut(df_inc_all['INC'], bins=INC_BINS, right=False)
    anni = f"{df_inc_all['ANNO'].min()}-{df_inc_all['ANNO'].max()}"
    gruppi = [(r, g) for r, g in df_inc_all.groupby('INC_RANGE', observed=True) if len(g) >= 2]

    if gruppi:
        NDVI_BINS = np.arange(-0.2, 1.0001, 0.05)   # classi di NDVI per mediana e quartili di VH/VV
        MIN_PIX = 50                                # n° minimo di pixel per mostrare una classe di NDVI
        colori = plt.cm.plasma(np.linspace(0, 0.85, len(gruppi)))

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(28, 6.5), gridspec_kw={'width_ratios': [1.6, 1, 1, 1]})
        centri, pendenze, err_pend, soglie, soglie_std, r_pear, r_spea = [], [], [], [], [], [], []

        for col, (r, g) in zip(colori, gruppi):
            x = g['NDVI'].to_numpy(np.float64)
            y = g['VHVV'].to_numpy(np.float64)
            label = f"{r.left:g}-{r.right:g}"

            slope, intercept, r_value, _, std_err = linregress(x, y)
            r_spear, _ = spearmanr(x, y)
            th_inc = 10*np.log10(intercept + (slope*0.3))
            th_inc_std = threshold_std(x, y, slope, intercept)
            inc_rows.append({'SITO': SITO, 'ANNO': anni, 'GRUPPO': gruppo, 'INC_RANGE': label,
                             'RON': ', '.join(sorted(g['RON'].unique())), 'N': len(x),
                             'SLOPE': slope, 'INTERCEPT': intercept,
                             'THRESHOLD': th_inc, 'THRESHOLD_STD': th_inc_std, 'R_VHVV_NDVI': r_value, 'RS_VHVV_NDVI': r_spear})
            centri.append((r.left + r.right) / 2)
            pendenze.append(slope)
            err_pend.append(std_err)
            soglie.append(th_inc)
            soglie_std.append(th_inc_std)
            r_pear.append(r_value)
            r_spea.append(r_spear)

            # Mediana e quartili di VH/VV per classi di NDVI
            grp = g.groupby(pd.cut(g['NDVI'], bins=NDVI_BINS), observed=True)['VHVV']
            st = grp.quantile([0.25, 0.5, 0.75]).unstack()
            st['n'] = grp.size()
            st = st[st['n'] >= MIN_PIX]
            xc = np.array([iv.mid for iv in st.index])

            ax1.fill_between(xc, st[0.25], st[0.75], color=col, alpha=0.15)
            ax1.plot(xc, st[0.5], 'o-', color=col, markersize=4, linewidth=2,
                     label=f'{label}°  (R={r_value:.2f}, N={len(x)})')
            x_fit = np.array([x.min(), x.max()])
            ax1.plot(x_fit, slope * x_fit + intercept, linestyle='--', color=col, linewidth=1.5)

        # (a) relazione VH/VV - NDVI per classe d'angolo
        ax1.axvline(0.3, color='grey', linestyle=':', linewidth=1)
        ax1.set_xlim([-0.2, 1])
        ax1.set_ylim([0, 0.7])
        ax1.set_xlabel('NDVI')
        ax1.set_ylabel(f'VH/VV ({SENS})')
        ax1.set_title('Mediana e IQR di VH/VV (- - regressione)')

        # (b) pendenza vs angolo d'incidenza
        ax2.errorbar(centri, pendenze, yerr=err_pend, color='k', linewidth=1, zorder=1)
        ax2.scatter(centri, pendenze, c=colori, s=90, edgecolor='k', zorder=2)
        ax2.set_xlabel('Incidence angle [°]')
        ax2.set_ylabel('Slope VH/VV vs NDVI')
        ax2.set_title('Sensibilità all\'NDVI')

        # (c) threshold vs angolo d'incidenza
        ax3.errorbar(centri, soglie, yerr=soglie_std, color='k', linewidth=1, capsize=4, zorder=1)
        ax3.scatter(centri, soglie, c=colori, s=90, edgecolor='k', zorder=2)
        ax3.set_xlabel('Incidence angle [°]')
        ax3.set_ylabel('Threshold [dB]')
        ax3.set_title('VH/VV a NDVI = 0.3 (± std)')

        # Fit lineare della soglia in funzione dell'angolo d'incidenza (centri delle classi)
        c_arr, s_arr = np.array(centri), np.array(soglie)
        ok = np.isfinite(s_arr)
        if ok.sum() >= 3:
            fit = linregress(c_arr[ok], s_arr[ok])
            xx = np.array([c_arr[ok].min(), c_arr[ok].max()])
            ax3.plot(xx, fit.intercept + fit.slope * xx, color='r', linestyle='--', linewidth=2, zorder=3)
            segno = '+' if fit.intercept >= 0 else '-'
            eq_text = (f'Th = {fit.slope:.3f}$\\cdot\\theta$ {segno} {abs(fit.intercept):.2f}\n'
                       f'$R^2$ = {fit.rvalue**2:.2f}')
            ax3.text(0.97, 0.97, eq_text,
                     transform=ax3.transAxes, ha='right', va='top', fontsize=FS_LEGEND,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=1))
            fit_rows.append({'SITO': SITO, 'ANNO': anni, 'GRUPPO': gruppo, 'N_CLASSI': int(ok.sum()),
                             'SLOPE_DB_PER_DEG': fit.slope, 'SLOPE_STDERR': fit.stderr,
                             'INTERCEPT_DB': fit.intercept, 'R2': fit.rvalue**2, 'P_VALUE': fit.pvalue})
        else:
            print(f"[INFO] {gruppo}: meno di 3 classi d'angolo, fit della soglia non calcolato")

        # (d) correlazione vs angolo d'incidenza
        ax4.plot(centri, r_pear, color='k', linewidth=1, zorder=1, label='$R$ (Pearson)')
        ax4.scatter(centri, r_pear, c=colori, s=90, edgecolor='k', marker='o', zorder=2)
        ax4.plot(centri, r_spea, color='k', linewidth=1, linestyle='--', zorder=1, label='$R_s$ (Spearman)')
        ax4.scatter(centri, r_spea, c=colori, s=90, edgecolor='k', marker='s', zorder=2)
        ax4.set_ylim([0, 1])
        ax4.set_xlabel('Incidence angle [°]')
        ax4.set_ylabel('Correlation')
        ax4.set_title('Correlazione VH/VV - NDVI')
        ax4.legend(loc='lower left')

        for ax in (ax1, ax2, ax3, ax4):
            ax.grid(True, linestyle='--', alpha=0.5)

        fig.suptitle(f'VH/VV vs NDVI per angolo d\'incidenza - {SITO} {SENS} {anni} - orbite: {gruppo} (VV masked={VHVV_MASKED})')
        plt.tight_layout()
        # Legenda delle classi d'angolo sotto la figura (i colori valgono per tutti i pannelli)
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, title="Incidence angle", loc='upper center',
                   bbox_to_anchor=(0.5, 0.0), ncol=min(len(gruppi), LEGEND_NCOL), frameon=False)
        fig.savefig(out_png, bbox_inches='tight')
        plt.close(fig)
    return inc_rows


inc_rows = []
fit_rows = []   # fit lineare soglia vs angolo d'incidenza (una riga per GRUPPO)
if all_rons:
    df_inc_all = pd.concat(all_rons, ignore_index=True)
    anni = f"{df_inc_all['ANNO'].min()}-{df_inc_all['ANNO'].max()}"

    # Tutte le orbite insieme
    inc_rows += plot_inc(df_inc_all, 'ALL', f'{dir_ndvi_pixelscale}/VHVV_NDVI_pixel_INC_{anni}_{SENS}.png')

    # Una figura per orbita: l'angolo varia solo lungo lo swath (near -> far range), a parità di orbita e ora di passaggio
    if INC_PER_RON:
        for RON, df_ron in df_inc_all.groupby('RON'):
            inc_rows += plot_inc(df_ron, RON, f'{dir_ndvi_pixelscale}/VHVV_NDVI_pixel_INC_{anni}_{SENS}_{RON}.png')

df_summary_inc = pd.DataFrame(inc_rows, columns=['SITO', 'ANNO', 'GRUPPO', 'INC_RANGE', 'RON', 'N', 'SLOPE', 'INTERCEPT', 'THRESHOLD', 'THRESHOLD_STD', 'R_VHVV_NDVI', 'RS_VHVV_NDVI'])
df_summary_inc.to_excel(f'/home/rossi/VWC/{SITO}/summary_VHVV_NDVI_pixel_INC_{SENS}{TAG_MASK}.xlsx', index=False)
print(df_summary_inc)

df_fit_inc = pd.DataFrame(fit_rows, columns=['SITO', 'ANNO', 'GRUPPO', 'N_CLASSI', 'SLOPE_DB_PER_DEG', 'SLOPE_STDERR', 'INTERCEPT_DB', 'R2', 'P_VALUE'])
df_fit_inc.to_excel(f'/home/rossi/VWC/{SITO}/summary_VHVV_NDVI_pixel_INC_FIT_{SENS}{TAG_MASK}.xlsx', index=False)
print(df_fit_inc)

df_summary = pd.DataFrame(summary_rows, columns=['SITO', 'ANNO', 'RON', 'THRESHOLD', 'THRESHOLD_STD', 'R_VHVV_NDVI'])
df_summary.to_excel(f'/home/rossi/VWC/{SITO}/summary_VHVV_NDVI_pixel_{SENS}{TAG_MASK}.xlsx', index=False)
print(df_summary)
