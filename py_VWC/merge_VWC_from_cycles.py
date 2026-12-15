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
from py_VWC.utils.utils_SQLite_quaries import *
from dateutil.relativedelta import relativedelta
import datetime

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "Cologne"
# (V19) argomenti opzionali, come nel main: python merge_VWC_from_cycles.py SITO [ANNI=2017,2019] [RONS=D37,A88]
#       [BPP=0.12] [VERSION=_V18]; senza argomenti valgono i valori scritti sotto
_cli = sys.argv[1:]
if _cli and '=' not in _cli[0]:
    SITO = _cli[0]
_cli_kv = dict(a.split('=', 1) for a in _cli if '=' in a)
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'

if SENS == 'S1':
    if SITO == 'ApulianTav':
        #RONs = [ 'A146', 'D124', 'A44']   # le tracce senza output VWC vengono saltate con un avviso
        RONs = [ 'A44']
        bpp_list = [0.12, 0.1]
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

    if SITO == 'Cologne':
        #RONs = [ 'D37', 'A88', 'D139']
        RONs = ['A15']
        bpp_list = [ 0.1,0.12, 0.14]
        ANNI = [2015, 2016, 2017, 2018, 2019, 2020,2021, 2022, 2023, 2024, 2025, 2026]

    if SITO == 'JDS':
        RONs = [ 'D95', 'A117']
        bpp_list = [ 0.1,0.12, 0.14]
        ANNI = [ 2021, 2022, 2023, 2024, 2025]
if SENS == 'SAO1':
    if SITO == 'ApulianTav':
        RON_S1 = 'D124'
        RONs = ['AS4', 'AS3', 'DS4']
        bpp_list = [ 0.12, 0.1]
        ANNI = [2025]
    if SITO == 'Cologne':
        RON_S1 = 'D37'
        RONs = ['AS4', 'AS3', 'DS4', 'DS3']
        bpp_list = [ 0.1,0.12, 0.14, 0.2]
        ANNI = [2025]


MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

version = '_V19'
if 'ANNI' in _cli_kv:
    ANNI = [int(a) for a in _cli_kv['ANNI'].split(',')]
if 'RONS' in _cli_kv:
    RONs = _cli_kv['RONS'].split(',')
if 'BPP' in _cli_kv:
    bpp_list = [float(b) for b in _cli_kv['BPP'].split(',')]
if 'VERSION' in _cli_kv:
    version = _cli_kv['VERSION']
print(f"merge: SITO={SITO} version={version} ANNI={ANNI} RONs={RONs} bpp={bpp_list}")

'''
Regole del merge (per ogni pixel e data, quando entrambi i cicli hanno la data):
Negli output dei cicli (main_VWC): 0 = fuori dal periodo vegetativo del ciclo (suolo nudo),
NaN = periodo vegetativo con VWC non calcolato, oppure pixel senza coltura nel ciclo (NaN in tutte
le date). "Coltura nel ciclo" = pixel finito in almeno una data del ciclo (ha un bare2veg).
1. un ciclo con valore diverso da 0 -> quel valore (per costruzione al massimo un ciclo ha la coltura
   nella stessa data; i casi con VWC > 0 in entrambi i cicli vengono contati nel log e sommati)
2. altrimenti, un ciclo NaN che ha la coltura nel pixel -> NaN (coltura presente, VWC non calcolato:
   prima diventava 0 se l altro ciclo era 0, es. campo 3 SARAGRI D124 2022)
3. altrimenti, almeno un ciclo = 0 -> 0 (suolo nudo)
4. altrimenti NaN
Se la data c è in un solo ciclo si usa quel ciclo così com è.
'''



############################################
# ----------------- LOOP -------------------
############################################

for ANNO_INIZIO in ANNI:
    for RON in RONs:
        # --- DIRECTORY ---
        if SENS == 'S1':
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            dir_vwc   = f'/home/rossi/mnt/hav/soil/work/data_SR//VWC/output_VWC{version}/{SITO}'
            dir_vwc_f = f'/home/rossi/VWC/output_VWC{version}/{SITO}'   # fallback locale del main (H1)
        elif SENS == 'SAO1':
            dir_vwc   = f'/home/rossi/mnt/hav/soil/work/data_SR//VWC/output_VWC_SAO1{version}/{SITO}'
            dir_vwc_f = f'/home/rossi/VWC/output_VWC_SAO1{version}/{SITO}'
            match = re.match(r"([AD])(\D\d)", RON)

        ORBITA = match.group(1)
        TRACK  = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

        for bpp in bpp_list:

            def list_cycle(cycle):
                # GeoTIFF del ciclo su /hav e nel fallback locale del main (stesso nome file: vale /hav)
                name = f"output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_{cycle}"
                files = {}
                for base in (dir_vwc_f, dir_vwc):
                    d = os.path.join(base, name)
                    if os.path.isdir(d):
                        files.update({f: os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.tif')})
                n_local = sum(p.startswith(dir_vwc_f) for p in files.values())
                if n_local:
                    print(f"[WARNING] {name}: {n_local} file presi dal fallback locale {dir_vwc_f}")
                return sorted(files.values())

            dir_VWC_cycle_1 = list_cycle("cycle1")
            dir_VWC_cycle_2 = list_cycle("cycle2")
            if not dir_VWC_cycle_1 and not dir_VWC_cycle_2:
                print(f"[SKIP] {RON} bpp={bpp} {ANNO_INIZIO}: nessun output VWC dei cicli, salto.")
                continue
            print(f"cycle1: {len(dir_VWC_cycle_1)} file, cycle2: {len(dir_VWC_cycle_2)} file")
            dir_vwc_m = f'{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_merged/'
            os.makedirs(dir_vwc_m, exist_ok=True)
            n_conflicts_tot = 0
            n_crop_nan_tot = 0

            def crop_mask(paths):
                # pixel con coltura nel ciclo = finito in almeno una data del ciclo
                m = None
                for f in paths:
                    a = np.isfinite(open_raster(f))
                    m = a if m is None else (m | a)
                return m
            has_crop1 = crop_mask(dir_VWC_cycle_1) if dir_VWC_cycle_1 else None
            has_crop2 = crop_mask(dir_VWC_cycle_2) if dir_VWC_cycle_2 else None
            for nm, hc in [("cycle1", has_crop1), ("cycle2", has_crop2)]:
                if hc is not None:
                    print(f"pixel con coltura in {nm}: {int(hc.sum())}")

            # Load degli stack per ogni ciclo
            empty_df = pd.DataFrame({'filepath': pd.Series(dtype=str), 'date': pd.Series(dtype='datetime64[ns]')})
            VWC_df_cycle1 = load_df_from_pathlist(dir_VWC_cycle_1) if dir_VWC_cycle_1 else empty_df
            VWC_df_cycle2 = load_df_from_pathlist(dir_VWC_cycle_2) if dir_VWC_cycle_2 else empty_df
            reference_path = (dir_VWC_cycle_1 or dir_VWC_cycle_2)[0]
            dates = np.unique(np.concatenate([VWC_df_cycle1['date'].dropna().dt.date.values,
            VWC_df_cycle2['date'].dropna().dt.date.values]))
            dates = np.array([d for d in dates if d.year == ANNO_INIZIO])
            print(dates)
            for date in dates:

                merged_VWC_filepath = f'{dir_vwc_m}/VWC_merged_{date.strftime("%Y%m%d")}.tif'
                VWC_date_cycle1 = None
                VWC_date_cycle2 = None
                dir_VWC_cycle1 = dir_VWC_cycle2 = 'N/A'

                # --- Cycle 1 ---
                match1 = VWC_df_cycle1[VWC_df_cycle1['date'].dt.date == date]
                if not match1.empty:
                    dir_VWC_cycle1 = match1['filepath'].iloc[0]
                    if os.path.exists(dir_VWC_cycle1):
                        VWC_date_cycle1 = open_raster(dir_VWC_cycle1)
                    else:
                        print(f"[WARNING] File non trovato per cycle1 in data {date}: {dir_VWC_cycle1}")
                else:
                    print(f"[INFO] Nessun dato cycle1 per la data {date}")

                # --- Cycle 2 ---
                match2 = VWC_df_cycle2[VWC_df_cycle2['date'].dt.date == date]
                if not match2.empty:
                    dir_VWC_cycle2 = match2['filepath'].iloc[0]
                    if os.path.exists(dir_VWC_cycle2):
                        VWC_date_cycle2 = open_raster(dir_VWC_cycle2)
                    else:
                        print(f"[WARNING] File non trovato per cycle2 in data {date}: {dir_VWC_cycle2}")
                else:
                    print(f"[INFO] Nessun dato cycle2 per la data {date}")

                # --- Gestione a valle: cosa fare se uno dei due manca ---
                if VWC_date_cycle1 is None and VWC_date_cycle2 is None:
                    print(f"[SKIP] Nessun raster disponibile per la data {date}, salto.")
                    continue
                elif VWC_date_cycle1 is None:
                    VWC_merged = VWC_date_cycle2   # solo cycle2 disponibile
                elif VWC_date_cycle2 is None:
                    VWC_merged = VWC_date_cycle1   # solo cycle1 disponibile
                else:
                    # entrambi disponibili: regole 1-4 (vedi sopra)
                    print(f"Data: {date}")
                    print(f"  File cycle1: {dir_VWC_cycle1}")
                    print(f"  File cycle2: {dir_VWC_cycle2}")
                    c1, c2 = VWC_date_cycle1, VWC_date_cycle2
                    nz1 = np.isfinite(c1) & (c1 != 0)
                    nz2 = np.isfinite(c2) & (c2 != 0)
                    VWC_merged = np.full(c1.shape, np.nan, dtype=np.float32)
                    val = nz1 | nz2                                                  # regola 1
                    VWC_merged[val] = (np.where(nz1, c1, 0) + np.where(nz2, c2, 0))[val]
                    crop_nan = (np.isnan(c1) & has_crop1) | (np.isnan(c2) & has_crop2)   # regola 2
                    zero = ~val & ((c1 == 0) | (c2 == 0)) & ~crop_nan                # regola 3
                    VWC_merged[zero] = 0.0
                    n_crop_nan = int((~val & crop_nan & ((c1 == 0) | (c2 == 0))).sum())
                    n_crop_nan_tot += n_crop_nan
                    # controllo dell'ipotesi dei cicli: solo segnalazione, i valori non vengono modificati
                    n_conflicts = int(np.sum((c1 > 0) & (c2 > 0)))
                    if n_conflicts:
                        n_conflicts_tot += n_conflicts
                        print(f"[WARNING] {date}: {n_conflicts} pixel con VWC > 0 in entrambi i cicli (sommati)")


                # Salviamo il raster ottenuto dal merge dei diversi cicli
                if isinstance(VWC_merged, np.ndarray):
                    ref_ds = rioxarray.open_rasterio(reference_path)
                    if 'band' in ref_ds.dims and ref_ds.sizes['band'] == 1:
                        ref_ds = ref_ds.squeeze('band', drop=True)

                    VWC_merged = xr.DataArray(
                        VWC_merged,
                        dims=ref_ds.dims,
                        coords=ref_ds.coords,
                    )
                    VWC_merged = VWC_merged.rio.write_crs(ref_ds.rio.crs)
                    VWC_merged = VWC_merged.rio.write_transform(ref_ds.rio.transform())

                save_raster(VWC_merged, reference_path, merged_VWC_filepath)

            print(f"[INFO] {RON} bpp={bpp} {ANNO_INIZIO}: pixel-data NaN per coltura non calcolata "
                  f"(prima 0 nel merged) = {n_crop_nan_tot}")
            msg = (f"{RON} bpp={bpp} {ANNO_INIZIO}: pixel-data con VWC > 0 in entrambi i cicli = {n_conflicts_tot}")
            print(("[WARNING] " if n_conflicts_tot else "[OK] ") + msg)









