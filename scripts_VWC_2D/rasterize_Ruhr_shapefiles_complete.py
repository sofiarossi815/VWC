import os
import re
from datetime import datetime
import geopandas as gpd
import pandas as pd
import fiona
import rasterio
from rasterio import features
import numpy as np
from shapely.validation import make_valid
from rasterstats import zonal_stats
from rasterio.enums import ColorInterp
from rasterio.features import rasterize
import matplotlib.pyplot as plt

############################################
# -------------- FUNCTIONS ----------------
############################################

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




############################################
# ----------------- INPUTS -----------------
############################################
# raster di riferimento
with rasterio.open('/ocean/SMOSAR_v3/SMOSAR_v3_0_sites/Images_S1/Cologne_S1_A015_S1_GTC_MN02_RL5100/S1A_IW_GRDH_1SDV_20141205T171556_MN02_RL5100.vh.GTC') as src:
    meta = src.meta.copy()
    transform = src.transform
    out_shape = (src.height, src.width)
    raster_crs = src.crs

# Shapefile di input



############################################
# ----------------- OUTPUTS -----------------
############################################

dir_out_shp = '/ocean/work/data_SR/Cologne/shapefiles_complete/'
os.makedirs(dir_out_shp, exist_ok = True)
dir_out_rast = '/ocean/work/data_SR/Cologne/rasters_complete/'
os.makedirs(dir_out_rast, exist_ok = True)


############################################
# -------------- PROCESSING ----------------
############################################

for year in [2021,2022]:
    filename_shp = f'/ocean/work/data_SR/Cologne/shapefiles_complete/landuse_Ruhr_{year}.shp'
    shape_year = gpd.read_file(filename_shp)
    shape_year = shape_year.to_crs(raster_crs)
    filename_rast = f'landuse_Ruhr_{year}.tif'


    rasterize_func(shape_year,os.path.join(dir_out_rast,filename_rast),'RASTER_ID',transform,raster_crs,out_shape)







