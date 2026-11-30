import os
import re
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from Dobson import mv2alpha_Dobs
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
from rasterstats import zonal_stats


############################################
# -------------- FUNCTIONS -----------------
############################################

def open_raster(raster_path):
    with rasterio.open(raster_path) as src:
        raster = src.read(1).astype('float32')
    return raster

def get_filtered_data(site, year, month_start, month_end, orbit, track, masked_flag):
    conn = sqlite3.connect(DB_NAME)

    # Parametri comuni per le query S1
    # Ordine: site, pol, orbit, track, year, month_start, month_end, masked_flag
    s1_params = [site, orbit, track, year, month_start, month_end, masked_flag]

    # --- 1. DATAFRAME SENTINEL-1 VV ---
    query_vv = '''
        SELECT date, track, orbit, filepath, pol, year, month, masked
        FROM S1_clipped
        WHERE site = ?
          AND pol = 'vv'
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND masked = ?
        ORDER BY date ASC
    '''
    df_vv = pd.read_sql_query(query_vv, conn, params=s1_params)

    # --- 2. DATAFRAME SENTINEL-1 VH ---
    query_vh = '''
        SELECT date, track, orbit, filepath, pol, year, month, masked
        FROM S1_clipped
        WHERE site = ?
          AND pol = 'vh'
          AND orbit = ?
          AND track = ?
          AND year = ?
          AND month BETWEEN ? AND ?
          AND masked = ?
        ORDER BY date ASC
    '''
    df_vh = pd.read_sql_query(query_vh, conn, params=s1_params)


    # --- 3. DATAFRAME SHAPEFILE CROP (Filtro su Sito e Anno) ---
    query_shape = '''
        SELECT year, filepath, site
        FROM shape_crop
        WHERE site = ? AND year = ?
    '''
    df_shape = pd.read_sql_query(query_shape, conn, params=[site, year])

    # --- 4. DATAFRAME RASTER CROP (Filtro su Sito e Anno) ---
    query_raster = '''
        SELECT year, filepath, site
        FROM raster_crop
        WHERE site = ? AND year = ?
    '''

    df_raster = pd.read_sql_query(query_raster, conn, params=[site, year])

    # --- 5. DATAFRAME SSM ---
    query_ssm = '''
        SELECT date, track, orbit, filepath, year, month
        FROM SSM_clipped
        WHERE site = ?
        AND orbit = ?
        AND track = ?
        AND year = ?
        AND month BETWEEN ? AND ?
        ORDER BY date ASC
    '''

    df_SSM = pd.read_sql_query(query_ssm, conn, params=[site,orbit,track,year, month_start, month_end])

    # --- 6. DATAFRAME incidence angle ---
    query_inc = '''
        SELECT orbit, track, filepath
        FROM S1_inc_clipped
        WHERE site = ?
        AND orbit = ?
        AND track = ?
    '''

    df_inc = pd.read_sql_query(query_inc, conn, params=[site,orbit,track])
    conn.close()

    # Formattazione date
    for df in [df_vv, df_vh, df_SSM]:
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

    return df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc

def get_field_scale_val(SITO, ANNO,M_INIZIO,M_FINE, ORBITA, TRACK, MASKED):
    df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc= get_filtered_data(SITO, ANNO,M_INIZIO,M_FINE, ORBITA, TRACK, MASKED)
    print(df_inc)

    crop_shape = gpd.read_file(df_shape['filepath'].iloc[0])
    crop_raster = open_raster(df_raster['filepath'].iloc[0])
    inc_map = open_raster(df_inc['filepath'].iloc[0])
    # Assicuriamoci che il CRS coincida (fondamentale per il masking)
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    try_cols = ['FIELD_NAME', 'RASTER_ID', 'CROP']

    # Individuazione delle colonne che sono effettivamente presenti nel DataFrame
    cols_read = crop_shape.columns.intersection(try_cols)
    vh_vv_means_df = crop_shape[cols_read].copy()
    vv_means_df = crop_shape[cols_read].copy()

    for date in df_vv['date'].values:
        vv_path = df_vv[df_vv['date']==date]['filepath'].iloc[0]
        vh_path = df_vh[df_vh['date']==date]['filepath'].iloc[0]
        #ssm_path = df_SSM[df_SSM['date']==date]['filepath'].iloc[0]
        print(date)
        #print(vv_path)
        #print(vh_path)
        #print(ssm_path)

        vv_map = open_raster(vv_path)
        vh_map = open_raster(vh_path)
        #ssm_map = open_raster(ssm_path)

        # calcolo VH/VV
        vh_vv_map = vh_map/vv_map

        # medie per data
        date_means_vh_vv = []
        date_means_vv = []
        for id_ in crop_shape['RASTER_ID']:
            coords = np.where(crop_raster == id_)
            field_vh_vv = vh_vv_map[coords]
            field_vv = vv_map[coords]
            pos_field_vh_vv = field_vh_vv[np.isfinite(field_vh_vv) & (field_vh_vv > 0)]
            pos_field_vv = field_vv[np.isfinite(field_vv) & (field_vv > 0)]
            date_means_vh_vv.append(np.mean(pos_field_vh_vv))
            date_means_vv.append(np.mean(pos_field_vv))

        mean_dB_vh_vv = 10*np.log10(date_means_vh_vv)
        mean_dB_vv = 10*np.log10(date_means_vv)

        col_name = f"mean_{pd.to_datetime(date).strftime('%Y%m%d')}_lin"
        colname_dB = f"mean_{pd.to_datetime(date).strftime('%Y%m%d')}_dB"
        vh_vv_means_df[col_name] = date_means_vh_vv
        vh_vv_means_df[colname_dB] = mean_dB_vh_vv

        vv_means_df[col_name] = date_means_vv
        vv_means_df[colname_dB] = mean_dB_vv


    vh_vv_means_df.to_excel(f'/home/rossi/{SITO}/vh_vv_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx')
    vv_means_df.to_excel(f'/home/rossi/{SITO}/vv_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx')

def forward_smoothing_doy(df, cols, window_days=15, doy_col='DOY'):
    """
    Applica uno smoothing forward basato sul Day of Year (DOY),
    gestendo correttamente le lacune temporali (gaps).
    """
    df_temp = df.copy()

    # 1. Convertiamo il DOY in un oggetto Timedelta per abilitare il rolling temporale
    # e lo impostiamo come indice
    df_temp['temp_index'] = pd.to_timedelta(df_temp[doy_col], unit='D')
    df_temp = df_temp.set_index('temp_index')

    # 2. Ordiniamo in modo decrescente per simulare il "forward"
    df_temp = df_temp.sort_index(ascending=False)

    # 3. Applichiamo il rolling basato sui giorni (es. '15D')
    window_str = f"{window_days}D"
    smoothed = df_temp[cols].rolling(window=window_str, min_periods=1).median()

    # 4. Riordiniamo in modo crescente (ordine originale)
    smoothed = smoothed.sort_index(ascending=True)

    # 5. Ripristiniamo l'indice originale del DataFrame di partenza
    smoothed.index = df.index

    return smoothed


def double_sigmoid(t, base, amp, t1, t2, k1, k2):
    """
    Funzione matematica della doppia sigmoide per la fenologia.
    """
    growth = 1 / (1 + np.exp(-k1 * (t - t1)))
    senescence = 1 / (1 + np.exp(-k2 * (t - t2)))
    return base + amp * (growth - senescence)

def fit_phenology_sigmoid(df, time_col='DOY', val_col='VWC'):
    """
    Fitta una doppia sigmoide ai dati temporali per estrarre il ciclo fenologico.
    """
    # 1. Pulizia e ordinamento
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    # Servono almeno 6 punti validi per stimare 6 parametri
    if len(df_clean) < 6:
        print(f"Dati insufficienti per fittare {val_col}")
        return df[val_col]

    t = df_clean[time_col].values
    y = df_clean[val_col].values

    # 2. Stime Iniziali
    base_guess = np.min(y)
    amp_guess = np.max(y) - base_guess

    # Ipotizziamo che la crescita massima sia a 1/3 del tempo e la senescenza a 2/3
    t1_guess = np.percentile(t, 33)
    t2_guess = np.percentile(t, 66)

    # Rate di crescita standard
    k1_guess, k2_guess = 0.1, 0.1

    p0 = [base_guess, amp_guess, t1_guess, t2_guess, k1_guess, k2_guess]

    # Impostiamo dei limiti (Bounds) per mantenere i parametri fisicamente sensati
    # t1 deve avvenire prima di t2, i tassi devono essere positivi
    bounds = (
        [0, 0, min(t)-200, min(t), 0.01, 0.01], # Limiti inferiori
        [np.max(y)*1.5, np.max(y)*2, max(t), max(t)+200, 1.0, 1.0] # Limiti superiori
    )

    try:
        # 4. Ottimizzazione non lineare
        popt, pcov = curve_fit(double_sigmoid, t, y, p0=p0, bounds=bounds, maxfev=10000)

        # Estrazione dei parametri specifici di senescenza
        t1_opt = popt[2]
        k1_opt = popt[4]
        t2_opt = popt[3]
        k2_opt = popt[5]

        # 5. Generiamo la curva fittata per i DOY del DataFrame originale
        df_temp = df.copy()
        df_temp['smoothed'] = double_sigmoid(df_temp[time_col].values, *popt)

        # Restituisce la colonna smussata e i due parametri richiesti
        return df_temp['smoothed'], t1_opt, k1_opt, t2_opt, k2_opt

    except RuntimeError:
        print(f"ATTENZIONE: Fit della doppia sigmoide non convergente per {val_col}.")
        # Se fallisce, restituisce i dati originali e NaN per indicare l'errore di ottimizzazione
        return df[val_col], np.nan, np.nan, np.nan, np.nan



############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Spain_CyL"
ANNO = 2020
M_INIZIO = 1     # Marzo
M_FINE = 12     # Ottobre
ORBITA = 'D'    # 'A' per Ascending, 'D' per Descending
TRACK = 154     # Il numero della track
MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati



############################################
# ---------------- MAIN --------------------
############################################

# funzione per l'estrazione del VH/VV e VV medi a scala di campo
#get_field_scale_val(SITO, ANNO,M_INIZIO,M_FINE, ORBITA, TRACK, MASKED)

vh_vv_means_df = pd.read_excel(f'/home/rossi/{SITO}/vh_vv_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx')


cols_lin = [c for c in vh_vv_means_df.columns if c.endswith('_lin')]
cols_lin_sorted = sorted(cols_lin, key=lambda x: x.split('_')[1])
cols_dB = [c for c in vh_vv_means_df.columns if c.endswith('_dB')]
cols_dB_sorted = sorted(cols_dB, key=lambda x: x.split('_')[1])
dates = pd.to_datetime([c.split('_')[1] for c in cols_lin_sorted])

#group_volume = vh_vv_means_df[vh_vv_means_df['CROP'].isin(['Tomato'])]
#group_atten  = vh_vv_means_df[vh_vv_means_df['CROP'].isin(['Winter cereals'])]
group_volume = vh_vv_means_df[vh_vv_means_df['CROP'].isin(['Sugar beet','Maize', 'Sunflower'])]
group_atten  = vh_vv_means_df[vh_vv_means_df['CROP'].isin(['Wheat'])]
df_group = group_volume[group_volume['FIELD_NAME'].isin(['I-I LA001 41', 'I-I LA004 173','I-I RO014 1-2'])]



# Plot VH/VV
start_DOY = 92
end_DOY = 250
day_wind = 30
fig, ax = plt.subplots(1,1,figsize=(10,8),layout='tight')
doy_1_aprile = 92
doy_1_luglio = 183
doy_1_settembre = 245
d1 = doy_1_aprile
d2 = doy_1_luglio
d3 = doy_1_settembre
# Aggiunta degli sfondi colorati
# Il parametro alpha controlla la trasparenza (0 trasparente, 1 opaco)
ax.axvspan(doy_1_aprile, doy_1_luglio, color='green', alpha=0.1)
ax.axvspan(doy_1_luglio, doy_1_settembre, color='orange', alpha=0.1)
ax.text((d1 + d2) / 2-20, -5, 'Early crop growth',
        ha='center', va='bottom', fontsize=18, fontweight='bold', color='darkgreen')

ax.text((d2 + d3) / 2, -11, 'Mature vegetation',
        ha='center', va='bottom', fontsize=18, fontweight='bold', color='orangered')
for i in range(len(df_group)):


    crop = df_group['CROP'].iloc[i]
    #field_name = df_group['FIELD_NAME'].iloc[i]
    y_lin = df_group[cols_lin_sorted].iloc[i]
    y_dB = df_group[cols_dB_sorted].iloc[i]
    valid_mask = np.isfinite(y_lin) & (y_lin > 0)

    # Filtriamo le date corrispondenti ai valori validi
    current_dates = dates#[valid_mask.values]
    current_DOY = pd.to_datetime(dates).dayofyear
    field_df = pd.DataFrame({'DOY':current_DOY,'y_lin':y_dB})
    field_df = field_df[(field_df['DOY']<=end_DOY) & (field_df['DOY']>=start_DOY)].copy()

    #field_df['y_lin_sigmoid'], t1_opt, k1_opt, t2_opt, k2_opt = fit_phenology_sigmoid(field_df, time_col='DOY', val_col='y_lin')

    field_df['y_lin_t_smooth'] = forward_smoothing_doy(field_df, ['y_lin'], window_days=day_wind, doy_col='DOY')
    print(f"Number of dates: {len(current_dates)}")
    print(f"Number of values: {len(y_dB)}")


    ax.plot(field_df['DOY'].values, field_df['y_lin'].values, label = f'{crop}', lw= 3.5)
    #ax.plot(field_df['DOY'].values, field_df['y_lin_sigmoid'].values, label = 'VH/VV smoothed', lw= 3)
    #ax.plot(field_df['DOY'].values, field_df['y_lin_t_smooth'].values, label = 'VH/VV time smoothed', lw= 3)
    #ax.axvline(x=t1_opt, color='red', linestyle='--', linewidth=2, label=f'1° flesso DOY = {t1_opt:.0f} k = {k1_opt:.2f}')
    #ax.axvline(x=t2_opt, color='red', linestyle='--', linewidth=2, label=f'2° flesso DOY = {t2_opt:.0f} k = {k2_opt:.2f}')

    ax.set_xlabel(f'DOY [{ANNO}]', fontsize= 18, fontweight = 'bold')
    ax.set_ylabel(r'$\sigma_{VH}/\sigma_{VV}$', fontsize= 18, fontweight = 'bold')
    assi = [ax]
    for ax in assi:
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(16)
            label.set_fontweight('bold')
    for ax in assi:
        # Applica lo spessore a tutti i bordi di ogni asse
        for spine in ax.spines.values():
            spine.set_linewidth(3)
    ax.margins(x=0)
    ax.set_title(f'{crop}', fontsize = 18, fontweight = 'bold')
    ax.legend(prop={'weight': 'bold', 'size': 18},
            frameon=True,
            bbox_to_anchor=(0.5, -0.10),   # Centra la legenda orizzontalmente sotto l'asse X
            loc='upper center',            # Allinea la parte superiore della legenda alle coordinate specificate
            ncol=3                        # Opzionale: distribuisce le voci su più colonne per un layout orizzontale
            )
fig.savefig('test_EGU.png')
#plt.show()
