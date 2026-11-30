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
# -------------- PARAMETERS ----------------
############################################

crop_map_standard = {
    # Cereals and Arable Crops (Cereali e seminativi)
    'winter_cereal': 'Winter cereals',
    'summer_cereal': 'Spring cereals',  # "Spring" è il termine agronomico standard per i cereali estivi/primaverili
    'corn': 'Maize',

    # Oilseeds (Oleaginose)
    'winter_rapeseed': 'Winter oilseed rape',

    # Root crops (Colture da radice/tubero)
    'sugar_beet': 'Sugar beet',
    'potato': 'Potatoes',

    # Land Cover and Soil (Copertura del suolo e suolo nudo)
    'bare_soil': 'Bare soil',
    'baresoil_field': 'Bare soil',  # Uniformato alla stessa dicitura di destinazione

    # Infrastructure and Non-Agricultural (Infrastrutture e aree non agricole)
    'road': 'Roads',
    'powerplant': 'Power plant',

    # Unclassified (Non classificato)
    'unknown': 'Unknown'
}
mapping_df = pd.DataFrame(list(crop_map_standard.items()), columns=['Original_Name', 'English_Name'])
mapping_dict = dict(zip(mapping_df['Original_Name'], mapping_df['English_Name']))

############################################
# ----------------- INPUTS -----------------
############################################




# raster di riferimento
with rasterio.open('/kai/soil/work/data_SR/Cologne/S1_SSM_clipped_D139/clipped_SSM_P_20150107_S1A_IW_GRDH_1SDV_20150107T054145_MN02_RL5110.vv.GTC_v3_0_MAP.img') as src:
    meta = src.meta.copy()
    transform = src.transform
    out_shape = (src.height, src.width)
    raster_crs = src.crs

# Shapefile di input
#orig_shp = gpd.read_file('/ocean/projects/SARSense/data_campaigns/SARSense Campaign 2019/from_Carsten_&_David/SARSense2019/Data/Vegetation sampling shape/SHAPE/SARSense_2019_LUSE_april.shp')

orig_shp = gpd.read_file('/home/rossi/VWC/SARSense/shapefiles/SARSense_2019_LUSE_april.shp')

############################################
# ----------------- OUTPUTS -----------------
############################################
year = 2019
dir_out_shp = '/home/rossi/VWC/SARSense/shapefiles'
os.makedirs(dir_out_shp, exist_ok = True)
dir_out_rast = '/home/rossi/VWC/SARSense/rasters'
os.makedirs(dir_out_rast, exist_ok = True)


############################################
# -------------- PROCESSING ----------------
############################################

# Riproietto
orig_shp = orig_shp.to_crs(raster_crs)
#orig_shp = orig_shp[orig_shp['Shape_Area']>10000].copy()
print(orig_shp.shape[0])
print(orig_shp['LUSE_25apr'].unique())
# Aggiungo le colonne con la data di trapianto

filename_shp = f'landuse_upd_SARSense_{year}.shp'
filename_rast = f'landuse_upd_SARSense_{year}.tif'
print(orig_shp.shape[0])

# 2. Estrarre giorno e mese come numeri interi

orig_shp['RASTER_ID'] = orig_shp.index+1

orig_shp['CROP'] = orig_shp['LUSE_25apr'].astype(str).str.strip().replace(mapping_dict)
orig_shp.to_file(os.path.join(dir_out_shp,filename_shp))

rasterize_func(orig_shp,os.path.join(dir_out_rast,filename_rast),'RASTER_ID',transform,raster_crs,out_shape)







