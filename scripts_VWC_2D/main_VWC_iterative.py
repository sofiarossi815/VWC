import os
import re
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from Dobson import mv2alpha_Dobs
from scipy.ndimage import gaussian_filter
import pandas as pd
from rasterio.enums import Resampling

############################################
# -------------- FUNCTIONS -----------------
############################################



def open_raster(raster_path):
    with rasterio.open(raster_path, driver = 'ENVI') as src:
        raster = src.read(1).astype('float32')
    return raster



############################################
# ----------------- MAIN -------------------
############################################

## ------------- PARAMETERS ----------------
band = 'C'
label_run = 'N_4'
alg_vers = '_iterative'

startdate = '20060419'
enddate = '20060802'


## ----------------INPUT FILES -----------------
# File di input sigma0 VV
input_file_sigma0_VV = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_VV.txt"
with open(input_file_sigma0_VV, 'r') as f:
    file_lines_sigma0_VV = [line.strip() for line in f if line.strip()]

# File di input sigma0 VH
input_file_sigma0_VH = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_VH.txt"
with open(input_file_sigma0_VH, 'r') as f:
    file_lines_sigma0_VH = [line.strip() for line in f if line.strip()]

## -------------- OUTPUT FILES -----------------
path_VWC = f'/home/rossi/VWC/AGRISAR/run_{label_run}{alg_vers}/VWC_outputs_{band}'
os.makedirs(path_VWC, exist_ok=True)


### ---------------- TAU2phi -----------------
# In questo caso si calcola il parametro sulla prima data perchè non ci sono date in cui il suolo è nudo
filename_sigma0_VV_start = next((f for f in file_lines_sigma0_VV if re.search(startdate, f)), None).strip()
filename_sigma0_VH_start = next((f for f in file_lines_sigma0_VH if re.search(startdate, f)), None).strip()

# SIGMA0 start
with rasterio.open(filename_sigma0_VV_start, driver = 'ENVI') as src_sigma0:
    sigma0_VV_map_start = src_sigma0.read(1).astype('float32')
    height = src_sigma0.height
    width = src_sigma0.width
    out_meta = src_sigma0.profile.copy()

VWC_map_n = np.ones([height,width])*0.3

sigma0_VH_map_start = open_raster(filename_sigma0_VH_start)

tau2_phi_map = sigma0_VH_map_start/sigma0_VV_map_start


############################################
# --------------- VWC LOOP -----------------
############################################

dates = []
for line in file_lines_sigma0_VV:
    full_path_sigma0_VV = line.strip()
    # estrai il nome del file
    filename_sigma0_VV = os.path.basename(full_path_sigma0_VV).strip()
    # Isolate the date
    match = re.compile(r"(\d{8})").search(filename_sigma0_VV)
    file_date = match.group(1)
    dates.append(file_date)

# salva la prima mappa e la seconda con valori tutti pari alla prima
for j in range(0,2):
    date = dates[j]
    # Save the output rasters
    out_meta.update({
        "driver": "GTiff",      # Change driver to GeoTIFF
        "dtype": "float32",
        "count": 1,
        "compress": "lzw"
        })

    # Save VWC maps
    output_path = f"{path_VWC}/VWC_maps_10m_{band}_VV_{date}.tif"
    with rasterio.open(output_path, "w", **out_meta) as dest:
        dest.write(VWC_map_n, 1)



for i in range(1,len(dates)-1):
    date_n = dates[i]
    date_n1 = dates[i+1]
    print(date_n)
    print(date_n1)
    # DATA N
    filename_sigma0_VV_n = next((f for f in file_lines_sigma0_VV if re.search(date_n, f)), None).strip()
    #print(f"Matching file found: {filename_sigma0_VV}")
    filename_sigma0_VH_n = next((f for f in file_lines_sigma0_VH if re.search(date_n, f)), None).strip()
    #print(f"Matching file found: {filename_sigma0_VH}")
    VV_n = open_raster(filename_sigma0_VV_n)
    VH_n = open_raster(filename_sigma0_VH_n)
    VH_VV_n = VH_n/VV_n

    filename_sigma0_VV_n1 = next((f for f in file_lines_sigma0_VV if re.search(date_n1, f)), None).strip()
    #print(f"Matching file found: {filename_sigma0_VV}")
    filename_sigma0_VH_n1 = next((f for f in file_lines_sigma0_VH if re.search(date_n1, f)), None).strip()

    VV_n1 = open_raster(filename_sigma0_VV_n1)
    VH_n1 = open_raster(filename_sigma0_VH_n1)
    VH_VV_n1 = VH_n1/VV_n1

    VWC_map_n1 = ((VH_VV_n1-tau2_phi_map)/(VH_VV_n-tau2_phi_map))*VWC_map_n

    # Sovrascrivo la mappa VWC_n per il prossimo loop
    VWC_map_n = VWC_map_n1
    # Save the output rasters
    out_meta.update({
        "driver": "GTiff",      # Change driver to GeoTIFF
        "dtype": "float32",
        "count": 1,
        "compress": "lzw"
        })

    # Save VWC maps
    output_path = f"{path_VWC}/VWC_maps_10m_{band}_VV_{date_n1}.tif"
    with rasterio.open(output_path, "w", **out_meta) as dest:
        dest.write(VWC_map_n1, 1)

