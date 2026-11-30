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
from Mironov import mv2alpha_Mir
############################################
# -------------- FUNCTIONS -----------------
############################################

def ssm2alpha2_C(ssm_map, band, pol, sand_map, clay_map, theta_map):
    # - C -> Hallikainen
    freq = 5.3e9
    if pol == 'VV':
        alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[3]
    elif pol == 'HH':
        alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def ssm2alpha2_L(ssm_map, band, pol, sand_map, clay_map, theta_map):
    freq = 1.3e9
    if pol == 'VV':
        alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[3]
    elif pol == 'HH':
        alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def ssm2alpha2_MIR(ssm_map, sens, pol, clay_map, theta_map):
    if band == 'C':
        freq = 5.3e9
    elif band == 'L':
        freq = 1.3e9
    if pol == 'VV':
        alpha = mv2alpha_Mir(ssm_map, freq, clay_map, theta_map)[1]
    if pol == 'HH':
        alpha = mv2alpha_Mir(ssm_map, freq, clay_map, theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def roughness(sigma0, alpha2):
    roughness_map = sigma0/alpha2
    return roughness_map

def tau(sigma0, alpha2, roughness):
    tau2_map = np.sqrt(sigma0/(alpha2*roughness))
    return tau2_map

def VWC(tau,bb_pp,theta):
    VWC_map = np.log(1/tau)/(bb_pp * 1/np.cos(theta))
    return VWC_map

def open_raster_profile(raster_path):
    with rasterio.open(raster_path, driver = 'ENVI') as src_10m:
        raster = src_10m.read(1).astype('float32')
        h_10, w_10 = src_10m.height, src_10m.width
        profile_10m = src_10m.profile
    return raster, h_10, w_10

def open_raster_resamp(raster_path, h, w):
    with rasterio.open(raster_path, driver = 'ENVI') as src_30m:
        data_30m_upsampled = src_30m.read(
            1,
            out_shape=(h, w),
            resampling=Resampling.nearest  # Mantenere i valori originali
        ).astype('float32')
    return data_30m_upsampled

def open_raster(raster_path):
    with rasterio.open(raster_path, driver = 'ENVI') as src:
        raster = src.read(1).astype('float32')
    return raster

def open_raster_tiff(raster_path):
    with rasterio.open(raster_path) as src:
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

# Parametri accettabili
bb_df = pd.DataFrame({'bb_HH_C':[0.07],
                        'bb_VV_C':[0.08],
                        'bb_HH_L':[0.0],
                        'bb_VV_L':[0.05]})



bb_pp = bb_df[f'bb_{pol}_{band}'].iloc[0]


## ----------------INPUT FILES -----------------
# File di input sigma0 VV
input_file_sigma0_VV = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_VV.txt"
with open(input_file_sigma0_VV, 'r') as f:
    file_lines_sigma0_VV = [line.strip() for line in f if line.strip()]

# File di input sigma0 HH
input_file_sigma0_HH = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_HH.txt"
with open(input_file_sigma0_HH, 'r') as f:
    file_lines_sigma0_HH = [line.strip() for line in f if line.strip()]

# File di input sigma0
input_file_sigma0 = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_{pol}.txt"
with open(input_file_sigma0, 'r') as f:
    file_lines_sigma0 = [line.strip() for line in f if line.strip()]

# File di input sigma0
input_file_sigma0_VH = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_VH.txt"
with open(input_file_sigma0_VH, 'r') as f:
    file_lines_sigma0_VH = [line.strip() for line in f if line.strip()]

# File di input di theta [rad]
# Gestisci inc ang map mancanti per banda L e polarizzazione VV
if band == 'L' and pol == 'VV':
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_L_HH.txt"
else:
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_{band}_{pol}.txt"
with open(input_file_theta, 'r') as f:
    file_lines_theta = [line.strip() for line in f if line.strip()]

# File di input SSM
input_file_SSM = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_mean_{band}_{pol}_{label_run}.txt"
with open(input_file_SSM, 'r') as f:
    file_lines_SSM = [line.strip() for line in f if line.strip()]

# Directories sand e clay maps
path_sand = "/home/rossi/mnt/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/sandgeo_const_10m.dat"
path_clay = "/home/rossi/mnt/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/claygeo_const_10m.dat"
# Importa mappe di sand e clay

sand_map, h, w = open_raster_profile(path_sand)
sand_map = sand_map/100
clay_map = open_raster(path_clay)
clay_map = clay_map/100

## -------------- OUTPUT FILES -----------------
output_path = f'/home/rossi/VWC/AGRISAR/run_{label_run}_C/'
path_VWC_start = f'{output_path}VWC_outputs_start'
os.makedirs(path_VWC_start, exist_ok=True)
path_VWC_end = f'{output_path}VWC_outputs_end'
os.makedirs(path_VWC_end, exist_ok=True)
path_alpha = f'{output_path}alpha2_outputs'
os.makedirs(path_alpha, exist_ok=True)

### ---------------- ROUGHNESS -----------------
# La roughness su DEMMIN è calcolata solo nel caso della prima e dell'ultima data
filename_sigma0_start = next((f for f in file_lines_sigma0 if re.search(startdate, f)), None).strip()
filename_sigma0_end = next((f for f in file_lines_sigma0 if re.search(enddate, f)), None).strip()
filename_theta_start = next((f for f in file_lines_theta if re.search(startdate, f)), None).strip()
filename_theta_end = next((f for f in file_lines_theta if re.search(enddate, f)), None).strip()
filename_SSM_start = next((f for f in file_lines_SSM if re.search(startdate, f)), None).strip()
filename_SSM_end = next((f for f in file_lines_SSM if re.search(enddate, f)), None).strip()

# SIGMA0 start
with rasterio.open(filename_sigma0_start, driver = 'ENVI') as src_sigma0:
    sigma0_map_start = src_sigma0.read(1).astype('float32')
    out_meta = src_sigma0.profile.copy()
# THETA start
theta_map_start = open_raster(filename_theta_start)
# SSM start
SSM_map_start = open_raster_resamp(filename_SSM_start,h,w)
SSM_map_start = SSM_map_start/10000
# SIGMA0 end
sigma0_map_end = open_raster(filename_sigma0_end)
# THETA end
theta_map_end = open_raster(filename_theta_end)
# SSM end
SSM_map_end = open_raster_resamp(filename_SSM_end,h,w)
SSM_map_end = SSM_map_end/10000

# Retrieval of alpha2 from SSM map
alpha2_start = ssm2alpha2_C(SSM_map_start, band, pol, sand_map, clay_map, theta_map_start)
alpha2_end = ssm2alpha2_C(SSM_map_end, band, pol, sand_map, clay_map, theta_map_end)

#alpha2_start = ssm2alpha2_MIR(SSM_map_start, band, pol, clay_map, theta_map_start)
#alpha2_end = ssm2alpha2_MIR(SSM_map_end, band, pol, clay_map, theta_map_end)

# calculate Roughness
output_rough_start = f'{output_path}rough_start_{band}_{pol}.tif'
output_rough_end = f'{output_path}rough_end_{band}_{pol}.tif'
roughness_start = roughness(sigma0_map_start,alpha2_start)
roughness_end = roughness(sigma0_map_end,alpha2_end)
with rasterio.open(output_rough_start, "w", **out_meta) as dest:
        dest.write(roughness_start, 1)
with rasterio.open(output_rough_end, "w", **out_meta) as dest:
        dest.write(roughness_end, 1)

############################################
# --------------- VWC LOOP -----------------
############################################
total_lines = len(file_lines_sigma0_VV)
print(total_lines)
# Save the output rasters
out_meta.update({
    "driver": "GTiff",      # Change driver to GeoTIFF
    "dtype": "float32",
    "count": 1,
    "compress": "lzw"
    })
veg_path = "/home/rossi/VWC/AGRISAR/veg_soil/"
os.makedirs(veg_path, exist_ok = True)
for i in range(1,total_lines-1):
    print(i)
    line_i_m1 = file_lines_sigma0_VV[i-1].strip()
    line_i = file_lines_sigma0_VV[i].strip()
    line_i_p1 = file_lines_sigma0_VV[i+1].strip()

    filename_sigma0_VV_i_m1 = os.path.basename(line_i_m1).strip()
    print(line_i_m1)
    filename_sigma0_VV_i = os.path.basename(line_i).strip()
    filename_sigma0_VV_i_p1 = os.path.basename(line_i_p1).strip()

    file_date_i_m1 = re.compile(r"(\d{8})").search(filename_sigma0_VV_i_m1).group(1)
    file_date_i = re.compile(r"(\d{8})").search(filename_sigma0_VV_i).group(1)
    file_date_i_p1 = re.compile(r"(\d{8})").search(filename_sigma0_VV_i_p1).group(1)

    filename_sigma0_VH_i_m1 = next((f for f in file_lines_sigma0_VH if re.search(file_date_i_m1, f)), None).strip()
    filename_sigma0_VH_i = next((f for f in file_lines_sigma0_VH if re.search(file_date_i, f)), None).strip()
    filename_sigma0_VH_i_p1 = next((f for f in file_lines_sigma0_VH if re.search(file_date_i_p1, f)), None).strip()

    bare_soil_i_m1 = ((open_raster(filename_sigma0_VH_i_m1)/open_raster(line_i_m1))<(10**(-8/10)))*1
    bare_soil_i = ((open_raster(filename_sigma0_VH_i)/open_raster(line_i))<(10**(-8/10)))*1
    bare_soil_i_p1 = ((open_raster(filename_sigma0_VH_i_p1)/open_raster(line_i_p1))<(10**(-8/10)))*1
    veg_soil_i_m1 = np.logical_not(bare_soil_i_m1.astype(bool)) * 1
    veg_soil_i    = np.logical_not(bare_soil_i.astype(bool)) * 1
    veg_soil_i_p1 = np.logical_not(bare_soil_i_p1.astype(bool)) * 1
    if i == 1:
        veg_i_m1 = np.logical_not(bare_soil_i_m1.astype(bool))*1
        # Save veg maps
        output_path = f"{veg_path}/veg_maps_10m_{band}_{file_date_i_m1}.tif"
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(veg_i_m1, 1)

    if i == 10:
        veg_i_p1 = np.logical_not(bare_soil_i_p1.astype(bool))*1
        # Save veg maps
        output_path = f"{veg_path}/veg_maps_10m_{band}_{file_date_i_p1}.tif"
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(veg_i_p1, 1)

    veg_i = ((veg_soil_i_m1 + veg_soil_i + veg_soil_i_p1) >= 2)*1
    output_path = f"{veg_path}/veg_maps_10m_{band}_{file_date_i}.tif"
    with rasterio.open(output_path, "w", **out_meta) as dest:
        dest.write(veg_i, 1)




for line in file_lines_sigma0_VV:
    # Elimina spazi e \n
    full_path_sigma0_VV = line.strip()
    # estrai il nome del file
    filename_sigma0_VV = os.path.basename(full_path_sigma0_VV).strip()
    # Isolate the date
    match = re.compile(r"(\d{8})").search(filename_sigma0_VV)
    file_date = match.group(1)
    print(f"Date: {file_date}")

    # Find the sigma0 HH file on the same date
    filename_sigma0_HH = next((f for f in file_lines_sigma0_HH if re.search(file_date, f)), None).strip()
    print(f"Matching HH file found: {filename_sigma0_HH}")

    # Find the sigma0 VV file on the same date
    filename_sigma0 = next((f for f in file_lines_sigma0 if re.search(file_date, f)), None).strip()
    print(f"Matching VV file found: {filename_sigma0}")

    # Find the sigma0 VH file on the same date
    filename_sigma0_VH = next((f for f in file_lines_sigma0_VH if re.search(file_date, f)), None).strip()
    print(f"Matching VH file found: {filename_sigma0_VH}")


    # Find the incidence angle file on the same date
    filename_theta = next((f for f in file_lines_theta if re.search(file_date, f)), None).strip()
    print(f"Matching Theta file found: {filename_theta}")

    # Find the SSM map for the same date
    filename_SSM = next((f for f in file_lines_SSM if re.search(file_date, f)), None).strip()
    print(f"Matching SSM file found: {filename_SSM}")
    if os.path.exists(filename_SSM):
        print(f"File exists: {filename_SSM}")

    # Open the rasters
    # SIGMA0 VV
    sigma0_map_VV = open_raster(full_path_sigma0_VV)
    # SIGMA0 HH
    sigma0_map_HH = open_raster(filename_sigma0_HH)
    # SIGMA0 VH
    sigma0_map_VH = open_raster(filename_sigma0_VH)
    # VH/VV
    veg_soil = open_raster_tiff(f'{veg_path}veg_maps_10m_C_{file_date}.tif')


    # SIGMA0
    sigma0_map = open_raster(filename_sigma0)

    # THETA
    theta_map = open_raster(filename_theta)

    # SSM
    SSM_map = open_raster_resamp(filename_SSM,h,w)
    SSM_map = SSM_map/10000

    # Retrieval of alpha2 from SSM map
    alpha2 = ssm2alpha2_C(SSM_map, band, pol, sand_map, clay_map, theta_map)
    #alpha2 = ssm2alpha2_MIR(SSM_map, band, pol, clay_map, theta_map)
    # evaluate tau2_start
    tau_map_start = tau(sigma0_map, alpha2, roughness_start)
    # Evaluate tau2_end
    tau_map_end = tau(sigma0_map, alpha2, roughness_end)
    # Derive VWC_start
    VWC_map_start = VWC(tau_map_start, bb_pp, theta_map)
    VWC_map_start_masked = VWC_map_start*veg_soil
    # Derive VWC_end
    VWC_map_end = VWC(tau_map_end, bb_pp, theta_map)*veg_soil



    # Save the output rasters
    out_meta.update({
        "driver": "GTiff",      # Change driver to GeoTIFF
        "dtype": "float32",
        "count": 1,
        "compress": "lzw"
        })

    # Save VWC maps
    output_path_start = f"{path_VWC_start}/VWC_maps_10m_{band}_{pol}_{file_date}.tif"
    with rasterio.open(output_path_start, "w", **out_meta) as dest:
        dest.write(VWC_map_start_masked, 1)
    output_path_end = f"{path_VWC_end}/VWC_maps_10m_{band}_{pol}_{file_date}.tif"
    with rasterio.open(output_path_end, "w", **out_meta) as dest:
        dest.write(VWC_map_end, 1)


    # Save ALPHA2 map
    output_path_alpha = f"{path_alpha}/alpha2_maps_10m_{band}_{pol}_{file_date}.tif"
    with rasterio.open(output_path_alpha, "w", **out_meta) as dest:
        dest.write(alpha2, 1)


    print(f"Saved: {file_date}")
