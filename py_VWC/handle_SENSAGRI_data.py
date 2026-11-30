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
from .utils import *
from .utils_analysis import *
from scipy.stats import pearsonr
import matplotlib.dates as mdates


def rasterize_func(gdf,output_raster_path,feature,transform,raster_crs,out_shape):
    shapes = [(geom, value) for geom, value in zip(gdf.geometry, gdf[f'{feature}'])]

    rasterized = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype='int32'
    )

    # Save output raster
    with rasterio.open(
        output_raster_path,
        'w',
        driver='GTiff',
        height=out_shape[0],
        width=out_shape[1],
        count=1,
        dtype='int32',
        crs=raster_crs,
        transform=transform
    ) as dst:
        dst.write(rasterized, 1)


ANNI = [2017]

with rasterio.open('/home/rossi/mnt/hav/soil/work/data_SR/ApulianTav/S1_SSM_clipped_A146/clipped_SSM_P_20150119_S1A_IW_GRDH_1SDV_20150119T164847_MN02_RL4200.vv.GTC_v3_0_MAP.img') as src:
    meta = src.meta.copy()
    transform = src.transform
    out_shape = (src.height, src.width)
    raster_crs = src.crs

for ANNO in ANNI:
    print(ANNO)
    if ANNO == 2017:
        biom = pd.read_excel('/home/rossi/VWC/SENSAGRI/ITALY_BIOM&YIELD_2017_Fresh_Biomass.xlsx', engine="openpyxl")
    elif ANNO == 2018:
        biom = pd.read_excel('/home/rossi/VWC/SENSAGRI/JC_ITALY_BIOM&YIELD_2018_Fresh_Biomass.xlsx', engine="openpyxl")
    crop_shape = gpd.read_file(f'/home/rossi/VWC/SENSAGRI/boundaries_{ANNO}/boundaries_{ANNO}.shp')
    # raster di riferimento

    crop_raster_path = f"/home/rossi/VWC/SENSAGRI/SENSAGRI_BIOM_{ANNO}.tif"
    rasterize_func(crop_shape,crop_raster_path,'id',transform,raster_crs,out_shape)
    crop_raster = open_raster(crop_raster_path)


# ORDINO I DATAFRAME IN INGRESSO PER IL CONFRONTO CON I VALORI STIMATI
date_meas = biom['Date'].unique()
cols = ['Ref_N', 'CROP'] + list(date_meas)
date_measures = []
for i in range(crop_shape.shape[0]):
    search_term = str(crop_shape['Ref'].iloc[i]).strip().lower()
    ref_df = biom[biom['Ref_N'].str.strip().str.lower().str.contains(search_term, na=False)]
    riga = {'Ref_N': ref_df['Ref_N'].iloc[0] if not ref_df.empty else None,
            'CROP': ref_df['Crop-EN'].iloc[0] if not ref_df.empty else None}

    for date in date_meas:
        # Verifico se la data esiste per quella specifica referenza
        if date in ref_df['Date'].values:
            # Filtro per data e calcolo la media sulla colonna di interesse
            valori_data = ref_df[ref_df['Date'] == date]['VWC_kg_m2']
            riga[date] = valori_data.mean()
        else:
            # Inserisco Not a Number se non ci sono misurazioni per quella data
            riga[date] = np.nan

    # Aggiungo la riga completata alla lista
    date_measures.append(riga)

# 4. Creazione finale del DataFrame
df_biom_meas = pd.DataFrame(date_measures, columns=cols)
df_biom_meas = df_biom_meas.dropna(subset=['Ref_N'])
if ANNO == 2017:
    df_biom_meas.to_excel('/home/rossi/VWC/SENSAGRI/ITALY_BIOM&YIELD_2017_Fresh_Biomass_ord.xlsx')
elif ANNO == 2018:
    df_biom_meas.to_excel('/home/rossi/VWC/SENSAGRI/JC_ITALY_BIOM&YIELD_2018_Fresh_Biomass_ord.xlsx')
print(df_biom_meas)
