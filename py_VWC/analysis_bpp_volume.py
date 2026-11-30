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
from utils import *
from utils_analysis import *
from utils import *
from utils_SQLite_quaries import *
from utils_VWC_calc import *
from utils_phentracking import *
from utils_postprocess import *

############################################
# -------------- FUNCTIONS -----------------
############################################


def extract_polygon_from_raster(raster, shp, raster_name="VV", id_col="geometry"):
    if shp.crs != raster.rio.crs:
        shp = shp.to_crs(raster.rio.crs)

    results, skipped = [], []
    for idx, row in shp.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            skipped.append((idx, "vuota")); continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        try:
            clipped = raster.rio.clip([geom], crs=raster.rio.crs,
                                      all_touched=True, drop=True)
        except NoDataInBounds:
            skipped.append((idx, "nessun pixel")); continue

        # ... qui il resto della tua logica (medie per data, ecc.)
        results.append((idx, clipped))

    print(f"Estratti: {len(results)} | Saltati: {len(skipped)}")
    for s in skipped:
        print("  ", s)
    return results, skipped

def plot_raster_with_geometry(stack, gdf, title="Raster + Geometria", band_index=0):
    # Prendi una sola banda/data (prima dimensione dello stack: band, time, ecc.)
    first_dim = stack.dims[0]
    raster = stack.isel({first_dim: band_index})
    data = raster.values.astype(float)

    # Assicura che la geometria sia un GeoDataFrame/GeoSeries nel CRS del raster
    if not isinstance(gdf, (gpd.GeoDataFrame, gpd.GeoSeries)):
        gdf = gpd.GeoSeries([gdf], crs=stack.rio.crs)
    elif gdf.crs != stack.rio.crs:
        gdf = gdf.to_crs(stack.rio.crs)

    # Extent in coordinate reali: [xmin, xmax, ymin, ymax]
    xmin, ymin, xmax, ymax = raster.rio.bounds()

    # Stretch robusto (298 percentile)
    vmin, vmax = np.nanpercentile(data, [2, 98])

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(data, cmap="viridis", vmin=vmin, vmax=vmax,
                   extent=[xmin, xmax, ymin, ymax])
    plt.colorbar(im, ax=ax, label="VV")

    # Contorni dei poligoni (funziona con Polygon e MultiPolygon)
    gdf.boundary.plot(ax=ax, color="red", linewidth=1.5)

    ax.set_title(f"{title}  {first_dim} {band_index}", fontsize=14)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    stats = f"Min: {np.nanmin(data):.3f} | Max: {np.nanmax(data):.3f} | Mean: {np.nanmean(data):.3f}"
    ax.text(0.5, -0.08, stats, transform=ax.transAxes, ha="center", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    plt.show()

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"

if SITO == "ApulianTav":
    ANNI = [2021, 2022]
    shp = gpd.read_file("/home/rossi/VWC/ISAFORM_2021_2022/Pomodoro_ISAFORM/Pomodoro_ISAFORM.shp")
    M_INIZIO = 4
    M_FINE = 12
    RONs = [ 'A146', 'D124']
if SITO == "Cologne":
    shp = gpd.read_file("/home/rossi/VWC/ICOS_field/ICOS_shp/ICOS_shp.shp")
    ANNI = [2017]
    M_INIZIO = 4
    M_FINE = 12
    RONs = [ 'D37', 'A88', 'D139']

SENS = 'S1'
POL = 'VV'

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati

rough_flag = 1
############################################
# ----------------- LOOP -------------------
############################################

print(f"----{SITO}----")
print(shp)
for ANNO in ANNI:
    print(f"----{ANNO}----")
    if SITO == 'ApulianTav':
        shp_year = shp[shp['ANNO']==ANNO].copy()
        df_biom_year = pd.read_excel(f"/home/rossi/VWC/ISAFORM_2021_2022/SMARTIES_{ANNO}.xlsx")
        df_biom_year = df_biom_year[['data', 'field','Plant_VWC_Avg_kg_m2']].copy()
        #df_biom_year = df_biom_year[['data','Tot_VWC_Avg_kg_m2']].copy()
        if ANNO == 2022:
            df_biom_year = df_biom_year[df_biom_year['field'] == 'avg_field']
            shp_year = shp[shp['name']== 'avg_field'].copy()
        print(shp_year)
    elif SITO == "Cologne":
        shp_year = shp
        df_biom = pd.read_excel(f"/home/rossi/VWC/ICOS_field/VWC_ICOS_avg.xlsx")
        df_biom_year = df_biom[df_biom['Date'].dt.year == ANNO].copy()
        df_biom_year = df_biom_year[['Date','VWC_kg_m2_avg']].copy()
    print(df_biom_year)



    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

        # =============================================================
        # -------- IMPORT DEI RASTER NECESSARI PER IL CALCOLO  --------
        # =============================================================

        # Leggi il database per ogni anno e ogni orbita
        df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, MASKED, SENS)
        map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
        map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)
        map_inc = xr.open_dataset(df_inc['filepath'].iloc[0], engine="rasterio").band_data.isel(band=0)


        # Database delle mappe mascherate per suolo attenuato/volume
        df_vh_masked = get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO,M_FINE, ORBITA, TRACK, 1, SENS)
        # Database delle mappe VHVV
        df_vhvv = get_VHVV_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)

        stack_vv = load_stack_from_df(df_vv, "VV")
        stack_vh = load_stack_from_df(df_vh, "VH")
        stack_ssm = load_stack_from_df(df_SSM, "SSM")
        stack_ssm = stack_ssm.reindex_like(stack_vv, method="nearest")
        stack_vhvv = load_stack_from_df(df_vhvv, "VHVV")
        stack_vh_masked = load_stack_from_df(df_vh_masked, "VH_m")

        # --- Allineamento alla griglia di stack_vv (riferimento) ---
        stack_vh        = stack_vh.reindex_like(stack_vv,       method="nearest")
        stack_ssm       = stack_ssm.reindex_like(stack_vv,      method="nearest")
        stack_vhvv      = stack_vhvv.reindex_like(stack_vv,     method="nearest")
        stack_vh_masked = stack_vh_masked.reindex_like(stack_vv, method="nearest")
        df_stack_info = pd.DataFrame({'index': range(stack_vv.shape[0]),
                                    'date': stack_vv.time.values
                                    })
        print(df_stack_info)
        print(df_vv.shape[0])
        print(df_vh.shape[0])
        print(df_SSM.shape[0])
        print(df_vhvv.shape[0])
        print(df_vhvv)
        print(df_vh_masked.shape[0])
        print(df_vh_masked)
        print(df_vv['date'])
        plot_raster_with_geometry(stack_vv, shp_year, title="Raster + Geometria", band_index=0)


        dir_analysis_bpp = f'/home/rossi/VWC/bpp_analysis/{SITO}/{ANNO}_{SENS}_{ORBITA}{TRACK}'
        os.makedirs(dir_analysis_bpp, exist_ok = True)



        # Passaggio BARE -> VEG
        print('-------- BARE -> VEG --------')
        bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness(stack_vv, stack_vhvv, stack_ssm, df_text, df_inc, SENS, POL, soglia_bare=10**(-7.7/10))
        avg_rough = (roughness_map1+roughness_map2)/2
        # Passaggio ATT -> VOL
        print('-------- ATT -> VOL --------')
        att2vol, _, _ = run_dynamic_att2vol_V2(stack_vh_masked, bare2veg=bare2veg,
        min_frames_before=3, min_frames_after=3)
        # Passaggio VOL -> ATT
        print('-------- VOL -> ATT --------')
        vol2att = run_dynamic_volume_atten(
        stack_vh_masked, calib_att2vol_map=att2vol,
        min_frames_before=2, min_frames_after=2, min_volume_window=3)
        # Passaggio VEG -> BARE
        print('-------- VEG -> BARE --------')
        veg2bare = run_dynamic_roughness_post_harvest_V2(
        stack_vv, stack_vhvv, stack_ssm, df_text, df_inc,
        SENS, POL, calib_start_map=bare2veg, soglia_bare=10**(-7.7/10))

        # Estrazione valori
        df_vv_extr = extract_polygon_from_raster(stack_vv, shp, raster_name="VV", id_col='geometry')
        df_vh_extr = extract_polygon_from_raster(stack_vh, shp, raster_name="VH", id_col='geometry')
        df_inc_extr = extract_polygon_from_raster(map_inc, shp, raster_name="inc", id_col='geometry')
        df_sand_extr = extract_polygon_from_raster(map_sand, shp, raster_name="sand", id_col='geometry')
        df_clay_extr = extract_polygon_from_raster(map_clay, shp, raster_name="clay", id_col='geometry')

        print(df_vv)




