"""
Media dei pixel in un intorno QUADRATO attorno al centro (centro escluso) e correlazione
tra il pixel centrale originale e il nuovo pixel (nello STESSO pixel, senza lag).

raggio R = semi-lato del quadrato (finestra (2R+1) x (2R+1)):
  R = 1  -> 8 vicini
  R = 2  -> 24 vicini
  R = 3  -> 48 vicini, ecc.

Passare mappe GIA' prive di trend (output di detrend_poly) e con NaN dove non valido.
"""
import os
import re
import sys
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
from scripts_VWC_2D.Mironov import compute_sm_mironov_analytic, mv2alpha_Mir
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
from py_VWC.utils.utils import *
from dateutil.relativedelta import relativedelta
import datetime
from scipy.ndimage import uniform_filter


def neighbor_mean(z, raggio=1, min_frac=0.6, keep_mask=True):
    """Ogni pixel = media dei pixel validi del quadrato (2R+1)x(2R+1), centro escluso.
    min_frac: frazione minima di pixel del vicinato che deve essere valida, altrimenti NaN.
    keep_mask: se True i pixel centrali non validi restano NaN."""
    size = 2 * raggio + 1
    n_vicini = size * size - 1

    valid = np.isfinite(z)
    v = np.where(valid, z, 0.0).astype(np.float64)
    vm = valid.astype(np.float64)

    # media mobile * numero di celle = somma sulla finestra; poi si toglie il centro
    s = uniform_filter(v, size=size, mode='constant', cval=0.0) * size * size - v
    n = np.rint(uniform_filter(vm, size=size, mode='constant', cval=0.0) * size * size - vm)

    ok = n >= min_frac * n_vicini
    if keep_mask:
        ok &= valid
    out = np.full(z.shape, np.nan, dtype=np.float32)
    out[ok] = (s[ok] / n[ok]).astype(np.float32)
    return out


def scatter_plot(z, z_f, titolo='', x_axis = '', y_axis = '', path=None, max_punti=500_000,
                               seed=0, show=False):
    """Scatter (densita' esagonale) tra il raster originale e quello con la media dei vicini,
    sui soli pixel validi in entrambi. Mostra r0, retta 1:1 e retta di regressione.
    Ritorna un dict con r0, pendenza, intercetta e n. pixel."""
    z = np.asarray(z, dtype=np.float64)
    z_f = np.asarray(z_f, dtype=np.float64)
    m = np.isfinite(z) & np.isfinite(z_f)
    o, f = z[m].astype(np.float64), z_f[m].astype(np.float64)
    n = o.size
    r0 = np.corrcoef(o, f)[0, 1]
    pend, interc = np.polyfit(o, f, 1)                      # f = pend * o + interc

    rng = np.random.default_rng(seed)
    if n > max_punti:                                       # solo per il disegno, i numeri usano tutti i pixel
        sel = rng.choice(n, max_punti, replace=False)
        os_, fs_ = o[sel], f[sel]
    else:
        os_, fs_ = o, f

    lo, hi = np.percentile(np.concatenate([os_, fs_]), [0.5, 99.5])
    fig, ax = plt.subplots(figsize=(7, 6.3))
    hb = ax.hexbin(os_, fs_, gridsize=90, bins='log', mincnt=1, extent=(lo, hi, lo, hi), cmap='viridis')
    xs = np.array([lo, hi])
    ax.plot(xs, xs, 'k--', lw=1, label='1:1')
    ax.plot(xs, pend * xs + interc, 'r-', lw=1.5, label=f'regressione: y = {pend:.3f} x + {interc:.3g}')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_axis)
    ax.set_title(f'{titolo}\nr0 = {r0:.3f}   n = {n:,} pixel'.replace(',', '.'))
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label='n. pixel (scala log)')
    plt.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return {'r0': r0, 'pendenza': pend, 'intercetta': interc, 'n_pixel': n}



def preprocess(z):
    if isinstance(z, xr.DataArray):
        z = z.where((z != 0) & np.isfinite(z))
    else:
        z = np.asarray(z, dtype=float).copy()
        z[(z == 0) | ~np.isfinite(z)] = np.nan

    return z
############################################
# -------------- PARAMETRI -----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'

if SENS == 'S1':
    if SITO == 'ApulianTav':
        RONs = ['A146', 'D124', 'A44']
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

    if SITO == 'Cologne':
        RONs = ['D37', 'A88', 'D139', 'A15']
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

    if SITO == 'JDS':
        RONs = ['A117']
        ANNI = [ 2021, 2022, 2023, 2024, 2025]
        ANNI = [ 2020]
elif SENS == 'SAO1':
    if SITO == 'ApulianTav':
            RONs = ['AS4', 'AS3', ]
            ANNI = [2023, 2024, 2025, 2026]
    elif SITO == 'Cologne':
        RONs = ['AS3', 'DS4', 'DS3', 'AS4']
        ANNI = [2023, 2024, 2025, 2026]

MASKED = 0              # 0 per file GTC originali, 1 per file gia' mascherati
flag = ''          # 'alpha' (soil moisture) oppure 'sigma' (backscatter)
SIGMA_IS_LINEAR = True  # solo per flag='sigma': True se il backscatter e' lineare (non dB)



RAGGIO = 1              # 1 = media degli 8 pixel circostanti (quadrato 3x3, centro escluso)



#########################
# ------ OUTPUT ---------
#########################
dir_out = f'/home/rossi/VWC/{SITO}/autocorrelation_analysis/'
dir_scatter = os.path.join(dir_out, 'scatter_images')
os.makedirs(dir_scatter, exist_ok=True)

############################################
# ---------------- ANALISI -----------------
############################################

for ANNO in ANNI:
    print(f"\n\n########## ANNO {ANNO} ##########")

    for RON in RONs:

        print(f"\n----- RON: {RON} -----")
        dir_rasters = f'/home/rossi/mnt/hav/soil/work/data_SR/{SITO}/{SENS}_alpha2_decorr_{RON}'
        os.makedirs(dir_rasters, exist_ok=True)


        if SENS == 'S1':
            match = re.match(r"([a-zA-Z])(\d+)", RON)
        elif SENS == 'SAO1':
            match = re.match(r"([AD])(\D\d)", RON)

        ORBITA, TRACK = match.group(1), match.group(2)

        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
            DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
        if df_vv.empty or df_SSM.empty:
            print(f"[SKIP] {ANNO} {RON}: VV={len(df_vv)} immagini, SSM={len(df_SSM)} immagini")
            continue


        print(df_vv)
        print(df_SSM)
        clay_map = open_raster(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0])/100
        theta_map = open_raster(df_inc['filepath'].iloc[0])






        path_riferimento = df_vv.iloc[0]['filepath']
        with xr.open_dataset(path_riferimento, engine="rasterio") as ref_ds:
            ref = ref_ds[list(ref_ds.data_vars)[0]]          # di solito 'band_data', dims (band, y, x)
            if 'band' in ref.dims:
                ref = ref.isel(band=0, drop=True)            # tolgo la banda: restano (y, x)
            y, x = ref['y'].values, ref['x'].values          # coordinate caricate in memoria

        stack_vv = load_stack_from_df(df_vv, name="VV")
        stack_vv = stack_vv.chunk({'time': -1})
        print(stack_vv.sizes['time'], stack_vv.chunks)
        stack_vv_smth = stack_vv.rolling(time=3, center=True, min_periods=1).mean()

        for t in range(df_SSM.shape[0]):
            date = df_SSM['date'].iloc[t]
            #curr_vv = stack_vv.sel(time=date)
            #curr_vv = preprocess(curr_vv)
            #curr_vv_smth = stack_vv_smth.sel(time=date)
            #curr_vv_smth = preprocess(curr_vv_smth)
            print(f"  [{t + 1}/{df_SSM.shape[0]}] {date}")
            filepath = df_SSM['filepath'].iloc[t]
            orig_filename = os.path.basename(filepath)


            if flag == '':
                alpha2_filename = orig_filename.replace("_SSM_", "_alpha2_")
                print(alpha2_filename)

                curr_map = open_raster(filepath)
                curr_map_alpha2 = ssm2alpha2_MIR(curr_map/10000, SENS, 'VV', clay_map, theta_map)


                z_raw = preprocess(curr_map_alpha2)

                z_f = neighbor_mean(z_raw, raggio=RAGGIO)
                z_f_da = xr.DataArray(z_f, dims=('y', 'x'), coords={'y': y, 'x': x}, name='alpha2')
                save_raster(z_f_da, path_riferimento, os.path.join(dir_rasters, alpha2_filename),         local_fallback_dir=None)

                '''if t % 10 == 0:                                   # t = 0, 50, 100, ...
                    tag = pd.to_datetime(date).strftime('%Y%m%d')
                    scatter_plot(
                        z_raw, z_f,
                        titolo=f'{SITO} {RON} {tag} ', x_axis = 'originale (pixel centrale)', y_axis = f'media dei vicini (quadrato {2 * RAGGIO + 1}x{2 * RAGGIO + 1}, centro escluso)',
                        path=os.path.join(dir_scatter, f'scatter_alpha_{SITO}_{RON}_{tag}.png'))
                    scatter_plot(
                        curr_vv, curr_vv_smth,
                        titolo=f'{SITO} {RON} {tag} ', x_axis = r'$\sigma_{VV}$', y_axis = r'$\sigma_{VV}$ smoothed',
                        path=os.path.join(dir_scatter, f'scatter_sigma_{SITO}_{RON}_{tag}.png'))

                    scatter_plot(
                        curr_vv_smth, z_raw,
                        titolo=f'{SITO} {RON} {tag} ', x_axis = r'$\sigma_{VV}$ smoothed', y_axis = 'alpha2',
                        path=os.path.join(dir_scatter, f'scatter_sigma_smoothed_alpha_raw_{SITO}_{RON}_{tag}.png'))
                    scatter_plot(
                        curr_vv, z_raw,
                        titolo=f'{SITO} {RON} {tag} ', x_axis = r'$\sigma_{VV}$', y_axis = 'alpha2',
                        path=os.path.join(dir_scatter, f'scatter_sigma_alpha_raw_{SITO}_{RON}_{tag}.png'))
                    scatter_plot(
                        curr_vv_smth, z_f,
                        titolo=f'{SITO} {RON} {tag} ', x_axis = r'$\sigma_{VV}$ smoothed', y_axis = 'alpha2 averaged',
                        path=os.path.join(dir_scatter, f'scatter_sigma_smoothed_alpha_aver_{SITO}_{RON}_{tag}.png'))'''

