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

def ssm2alpha2_L(ssm_map, band, pol, sand_map, clay_map, theta_map):
    # Converts SSM to alpha^2
    # Depending on the band selects a model
    # - L -> Dobson
    freq = 1.3e9
    if pol == 'VV':
        alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[3]
    elif pol == 'HH':
        alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def ssm2alpha2_C(ssm_map, band, pol, sand_map, clay_map, theta_map):
    # Converts SSM to alpha^2
    # Depending on the band selects a model
    # - C -> Hallikainen
    freq = 5.3e9
    if pol == 'VV':
        alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[3]
    elif pol == 'HH':
        alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def roughness(sigma0, alpha2):
    roughness_map = sigma0/alpha2
    return roughness_map

def tau(sigma0, alpha2, roughness):
    tau_map = np.sqrt(sigma0/(alpha2*roughness))
    return tau_map

def VWC(tau,bb_pp,theta):
    VWC_map = np.log(1/tau)/(bb_pp * 1/np.cos(theta))
    return VWC_map

def open_raster(raster_path):
    with rasterio.open(raster_path, driver = 'ENVI') as src:
        raster = src.read(1).astype('float32')
    return raster



############################################
# ----------------- MAIN -------------------
############################################

## ------------- PARAMETERS ----------------
band = 'C'
pol = 'VV'
label_run = 'N_4'

startdate = '20060419'
enddate = '20060802'

# bb_pp coefficient
# Parametri accettabili
bb_df = pd.DataFrame({'bb_HH_C':[0.12],
                        'bb_VV_C':[0.18],
                        'bb_HH_L':[0.0],
                        'bb_VV_L':[0.05]})

# Parametri sbagliati
'''bb_df = pd.DataFrame({'bb_HH_C':[0.025],
                        'bb_VV_C':[0.05],
                        'bb_HH_L':[0.0],
                        'bb_VV_L':[0.05]})'''
bb_pp = bb_df[f'bb_{pol}_{band}'].iloc[0]


## ----------------INPUT FILES -----------------
# File di input sigma0
input_file_sigma0 = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_{pol}.txt"
with open(input_file_sigma0, 'r') as f:
    file_lines_sigma0 = [line.strip() for line in f if line.strip()]

# File di input di theta [rad]
# Gestisci inc ang map mancanti per banda L e polarizzazione VV
if band == 'L' and pol == 'VV':
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_L_HH.txt"
else:
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_{band}_{pol}.txt"

with open(input_file_theta, 'r') as f:
    file_lines_theta = [line.strip() for line in f if line.strip()]

# File di input SSM in banda L per il calcolo di alpha2
input_file_SSM_L = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_L_{pol}_{label_run}.txt"
with open(input_file_SSM_L, 'r') as f:
    file_lines_SSM_L = [line.strip() for line in f if line.strip()]

# File di input SSM in banda C per il calcolo della roughness
input_file_SSM_C = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_C_{pol}_{label_run}.txt"
with open(input_file_SSM_C, 'r') as f:
    file_lines_SSM_C = [line.strip() for line in f if line.strip()]

# Directories sand e clay maps
path_sand = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/sandgeo_const_10m.dat"
path_clay = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/claygeo_const_10m.dat"
# Importa mappe di sand e clay
sand_map = open_raster(path_sand)/100
clay_map = open_raster(path_clay)/100

## -------------- OUTPUT FILES -----------------
path_VWC_start = f'/home/rossi/VWC/AGRISAR/run_{label_run}/VWC_outputs_start_C_L'
os.makedirs(path_VWC_start, exist_ok=True)
path_VWC_end = f'/home/rossi/VWC/AGRISAR/run_{label_run}/VWC_outputs_end_C_L'
os.makedirs(path_VWC_end, exist_ok=True)
path_alpha = f'/home/rossi/VWC/AGRISAR/run_{label_run}/alpha2_outputs_C_L'
os.makedirs(path_alpha, exist_ok=True)

### ---------------- ROUGHNESS -----------------
# La roughness su DEMMIN è calcolata solo nel caso della prima e dell'ultima data
filename_sigma0_start = next((f for f in file_lines_sigma0 if re.search(startdate, f)), None).strip()
filename_sigma0_end = next((f for f in file_lines_sigma0 if re.search(enddate, f)), None).strip()
filename_theta_start = next((f for f in file_lines_theta if re.search(startdate, f)), None).strip()
filename_theta_end = next((f for f in file_lines_theta if re.search(enddate, f)), None).strip()
filename_SSM_start = next((f for f in file_lines_SSM_C if re.search(startdate, f)), None).strip()
filename_SSM_end = next((f for f in file_lines_SSM_C if re.search(enddate, f)), None).strip()

# SIGMA0 start
with rasterio.open(filename_sigma0_start, driver = 'ENVI') as src_sigma0:
    sigma0_map_start = src_sigma0.read(1).astype('float32')
    out_meta = src_sigma0.profile.copy()
# THETA start
theta_map_start = open_raster(filename_theta_start)
# SSM start
SSM_map_start = open_raster(filename_SSM_start)/10000
# SIGMA0 end
sigma0_map_end = open_raster(filename_sigma0_end)
# THETA end
theta_map_end = open_raster(filename_theta_end)
# SSM end
SSM_map_end = open_raster(filename_SSM_end)/10000

# Retrieval of alpha2 from SSM map
alpha2_start = ssm2alpha2_C(SSM_map_start, band, pol, sand_map, clay_map, theta_map_start)
alpha2_end = ssm2alpha2_C(SSM_map_end, band, pol, sand_map, clay_map, theta_map_end)

# calculate Roughness
output_rough_start = f'/home/rossi/VWC/AGRISAR/run_{label_run}/rough_start_{band}_{pol}.tif'
output_rough_end = f'/home/rossi/VWC/AGRISAR/run_{label_run}/rough_end_{band}_{pol}.tif'
roughness_start = roughness(sigma0_map_start,alpha2_start)
roughness_end = roughness(sigma0_map_end,alpha2_end)
with rasterio.open(output_rough_start, "w", **out_meta) as dest:
        dest.write(roughness_start, 1)
with rasterio.open(output_rough_end, "w", **out_meta) as dest:
        dest.write(roughness_end, 1)

############################################
# --------------- VWC LOOP -----------------
############################################

for line in file_lines_sigma0:
    # Elimina spazi e \n
    full_path_sigma0 = line.strip()
    # estrai il nome del file
    filename_sigma0 = os.path.basename(full_path_sigma0).strip()
    # Isolate the date
    match = re.compile(r"(\d{8})").search(filename_sigma0)
    file_date = match.group(1)
    print(f"Date: {file_date}")

    # Find the incidence angle file on the same date
    filename_theta = next((f for f in file_lines_theta if re.search(file_date, f)), None).strip()
    print(f"Matching Theta file found: {filename_theta}")

    # Find the SSM map for the same date derived from L band
    filename_SSM_L = next((f for f in file_lines_SSM_L if re.search(file_date, f)), None).strip()
    print(f"Matching SSM file found: {filename_SSM_L}")
    if os.path.exists(filename_SSM_L):
        print(f"File exists: {filename_SSM_L}")

    # Open the rasters
    # SIGMA0
    sigma0_map = open_raster(full_path_sigma0)

    # THETA
    theta_map = open_raster(filename_theta)

    # SSM da banda L
    SSM_map = open_raster(filename_SSM_L)/10000

    # Retrieval of alpha2 from L bandSSM map
    alpha2 = ssm2alpha2_L(SSM_map, band, pol, sand_map, clay_map, theta_map)
    # evaluate tau2_start
    tau_map_start = tau(sigma0_map, alpha2, roughness_start)
    # Evaluate tau2_end
    tau_map_end = tau(sigma0_map, alpha2, roughness_end)
    # Derive VWC_start
    VWC_map_start = VWC(tau_map_start, bb_pp, theta_map)
    # Derive VWC_end
    VWC_map_end = VWC(tau_map_end, bb_pp, theta_map)



    # Save the output rasters
    out_meta.update({
        "driver": "GTiff",      # Change driver to GeoTIFF
        "dtype": "float32",
        "count": 1,
        "compress": "lzw"
        })

    # Save VWC maps
    output_path_start = f"{path_VWC_start}/VWC_maps_10m_{band}_L_{pol}_{file_date}.tif"
    with rasterio.open(output_path_start, "w", **out_meta) as dest:
        dest.write(VWC_map_start, 1)
    output_path_end = f"{path_VWC_end}/VWC_maps_10m_{band}_L_{pol}_{file_date}.tif"
    with rasterio.open(output_path_end, "w", **out_meta) as dest:
        dest.write(VWC_map_end, 1)
    output_path_start = f"{path_VWC_start}/VWC_maps_10m_{band}_L_{pol}_{file_date}.tif"

    # Save ALPHA2 map
    output_path_alpha = f"{path_alpha}/alpha2_maps_10m_{band}_L_{pol}_{file_date}.tif"
    with rasterio.open(output_path_alpha, "w", **out_meta) as dest:
        dest.write(alpha2, 1)


    print(f"Saved: {file_date}")
