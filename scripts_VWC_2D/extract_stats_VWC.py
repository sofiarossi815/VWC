import os
import re
import geopandas as gpd
import rasterio
import pandas as pd
import numpy as np
from datetime import datetime

############################################
# -------------- FUNCTIONS -----------------
############################################

def extract_stats_VWC(raster_VWC, row, col):
    field_val = raster_VWC[row, col]
    n_pix_inf = np.sum(np.isinf(field_val))

    #valid_mask = (field_val > 0) & (np.isfinite(field_val))
    valid_mask = (field_val >= 0) & np.isfinite(field_val)

    filtered_field_val = field_val[valid_mask]

    n_pix_valid = len(filtered_field_val)

    if n_pix_valid == 0:
        # Return NaN for stats, 0 for valid count, but still return the inf count
        return np.nan, np.nan, 0, n_pix_inf

    mean_field_valid = np.mean(filtered_field_val)
    std_field_valid = np.std(filtered_field_val)

    # Returns 4 values now
    return mean_field_valid, std_field_valid, n_pix_valid, n_pix_inf

'''def extract_stats(raster,row,col):
    field_val = raster[row, col]
    n_pix_tot = len(field_val)
    mean_field_valid = np.mean(field_val)
    std_field_valid = np.std(field_val)
    return mean_field_valid, std_field_valid'''

def extract_stats(raster, row, col, physical_max=None):
    field_val = raster[row, col]
    valid_mask = np.isfinite(field_val)
    if physical_max is not None:
        valid_mask &= (field_val <= physical_max)
    filtered = field_val[valid_mask]
    if len(filtered) == 0:
        return np.nan, np.nan
    return np.mean(filtered), np.std(filtered)

def open_raster(filename):
    with rasterio.open(filename, 'r') as src:
        raster = src.read(1)
    return raster



### ------------- PARAMETERS ----------------
band = 'C'
pol = 'VV'
label_run = 'N_4'
label_SSM = ''
label_VWC = '_C'
crop_to_id = {
    'barley':1,
    'rape': 2,
    'wheat': 3,
    'beet': 4,
    'maize': 5,
    'not cultivated':6
}

## ----------------INPUT FILES -----------------
# Input file crop map
crop_df = gpd.read_file('/home/rossi/VWC/AGRISAR/selected_base_map/Goermin_selected.shp')

path_crop = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_crop_map.tif'
crop_map = open_raster(path_crop)
path_field  = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_field_id_map.tif'
fieldinfo = open_raster(path_field)
path_crop_30m = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_crop_map_30m.tif'
crop_map_30m = open_raster(path_crop_30m)
path_field_30m  = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_field_id_map_30m.tif'
fieldinfo_30m = open_raster(path_field_30m)
path_mask = '/home/rossi/VWC/AGRISAR/selected_base_map/border_mask.tif'
mask_map = open_raster(path_mask)
path_mask_30m = '/home/rossi/VWC/AGRISAR/selected_base_map/border_mask_30m.tif'
mask_map_30m = open_raster(path_mask_30m)

# File di input sigma0
input_file_sigma0_C = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_C_{pol}.txt"
with open(input_file_sigma0_C, 'r') as f:
    file_lines_sigma0_C = [line.strip() for line in f if line.strip()]
input_file_sigma0_L = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_L_{pol}.txt"
with open(input_file_sigma0_L, 'r') as f:
    file_lines_sigma0_L = [line.strip() for line in f if line.strip()]

# File di input sigma0 VH
input_file_sigma0_C_VH = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_C_VH.txt"
with open(input_file_sigma0_C_VH, 'r') as f:
    file_lines_sigma0_C_VH = [line.strip() for line in f if line.strip()]
input_file_sigma0_L_VH = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_L_VH.txt"
with open(input_file_sigma0_L_VH, 'r') as f:
    file_lines_sigma0_L_VH = [line.strip() for line in f if line.strip()]

# File di input di theta [rad]
# Gestisci inc ang map mancanti per banda L e polarizzazione VV
if band == 'L' and pol == 'VV':
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_L_HH.txt"
else:
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_{band}_{pol}.txt"
with open(input_file_theta, 'r') as f:
    file_lines_theta = [line.strip() for line in f if line.strip()]

# File di input SSM C
input_file_SSM_C = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_C_{pol}_{label_run}.txt"
with open(input_file_SSM_C, 'r') as f:
    file_lines_SSM_C = [line.strip() for line in f if line.strip()]

# File di input SSM L
input_file_SSM_L = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_L_{pol}_{label_run}.txt"
with open(input_file_SSM_L, 'r') as f:
    file_lines_SSM_L = [line.strip() for line in f if line.strip()]

if label_VWC == '':
    # File input VWC start
    input_file_VWC_start = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_VWC_start_C_L_{pol}_{label_run}.txt"
    # File input VWC end
    input_file_VWC_end = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_VWC_end_C_L_{pol}_{label_run}.txt"
elif label_VWC == '_L' or label_VWC == '_C':
    # File input VWC start
    input_file_VWC_start = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_VWC_start_{pol}_{label_run}{label_VWC}.txt"
    # File input VWC end
    input_file_VWC_end = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_VWC_end_{pol}_{label_run}{label_VWC}.txt"
elif label_VWC == '_iterative':
    input_file_VWC_start = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_VWC_{band}_{pol}_{label_run}{label_VWC}.txt"

if label_VWC != '_iterative':
    with open(input_file_VWC_start, 'r') as f:
        file_lines_VWC_start = [line.strip() for line in f if line.strip()]
    with open(input_file_VWC_end, 'r') as f:
        file_lines_VWC_end = [line.strip() for line in f if line.strip()]
    # File input roughness start
    path_rough_start = f'/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/rough_start_{band}_{pol}.tif'
    rough_start_map = open_raster(path_rough_start)
    # File input roughness end
    path_rough_end = f'/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/rough_end_{band}_{pol}.tif'
    rough_end_map = open_raster(path_rough_end)
elif label_VWC == '_iterative':
    with open(input_file_VWC_start, 'r') as f:
        file_lines_VWC_start = [line.strip() for line in f if line.strip()]



## -------------- OUTPUT FILES -----------------
dir_out = f'/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/'
os.makedirs(dir_out, exist_ok = True)

############################################
# ----------------- LOOP -------------------
############################################
global_results_df = pd.DataFrame()

for line in file_lines_sigma0_C:
    # Elimina spazi e \n
    full_path_sigma0_C = line.strip()
    # estrai il nome del file
    filename_sigma0_C = os.path.basename(full_path_sigma0_C).strip()
    sigma0_map_C = open_raster(full_path_sigma0_C)

    # Isolate the date
    match = re.compile(r"(\d{8})").search(filename_sigma0_C)
    file_date = match.group(1)
    date_obj = datetime.strptime(file_date, "%Y%m%d")
    doy = date_obj.timetuple().tm_yday
    print(f"Date: {file_date}")

    filename_sigma0_L = next((f for f in file_lines_sigma0_L if re.search(file_date, f)), None).strip()
    #print(f"Matching file found: {filename_sigma0_L}")
    sigma0_map_L = open_raster(filename_sigma0_L)

    filename_sigma0_C_VH = next((f for f in file_lines_sigma0_C_VH if re.search(file_date, f)), None).strip()
    #print(f"Matching file found: {filename_sigma0_C_VH}")
    sigma0_map_C_VH = open_raster(filename_sigma0_C_VH)

    filename_sigma0_L_VH = next((f for f in file_lines_sigma0_L_VH if re.search(file_date, f)), None).strip()
    #print(f"Matching file found: {filename_sigma0_L_VH}")
    sigma0_map_L_VH = open_raster(filename_sigma0_L_VH)

    # Find the incidence angle file on the same date
    filename_theta = next((f for f in file_lines_theta if re.search(file_date, f)), None).strip()
    #print(f"Matching file found: {filename_theta}")
    theta_map = open_raster(filename_theta)


    # Find the VWC start file on the same date
    filename_VWC_start = next((f for f in file_lines_VWC_start if re.search(file_date, f)), None).strip()
    #print(f"Matchingfile found: {filename_VWC_start}")
    VWC_start_map = open_raster(filename_VWC_start)
    with rasterio.open(filename_VWC_start, 'r') as src:
        print("nodata VWC:", src.nodata)
    if label_VWC != '_iterative':
        # Find the VWC end file on the same date
        filename_VWC_end = next((f for f in file_lines_VWC_end if re.search(file_date, f)), None).strip()
        #print(f"Matching file found: {filename_VWC_end}")
        VWC_end_map = open_raster(filename_VWC_end)

    # Find the SSM file on the same date
    filename_SSM_C = next((f for f in file_lines_SSM_C if re.search(file_date, f)), None).strip()
    #print(f"Matching file found: {filename_SSM_C}")
    SSM_map_C = open_raster(filename_SSM_C)
    SSM_map_C = SSM_map_C/10000

    # Find the SSM file on the same date
    filename_SSM_L = next((f for f in file_lines_SSM_L if re.search(file_date, f)), None).strip()
    #print(f"Matching file found: {filename_SSM_L}")
    SSM_map_L = open_raster(filename_SSM_L)
    SSM_map_L = SSM_map_L/10000

    filename_alpha_C = f"/home/rossi/VWC/AGRISAR/run_{label_run}_C/alpha2_outputs/alpha2_maps_10m_C_{pol}_{file_date}.tif"
    alpha2_map_C = open_raster(filename_alpha_C)


    filename_alpha_L = f"/home/rossi/VWC/AGRISAR/run_{label_run}_L/alpha2_outputs/alpha2_maps_10m_L_{pol}_{file_date}.tif"
    alpha2_map_L = open_raster(filename_alpha_L)

    for field_id in crop_df['SCHLAG']:
        field_id = int(field_id)
        valid_pixels = (fieldinfo == field_id) & (mask_map == 1)
        coord = np.argwhere(valid_pixels)
        row = coord[:,0]
        col = coord[:,1]
        n_pix = len(row)

        valid_pixels_30m = (fieldinfo_30m == field_id) & (mask_map_30m == 1)
        coord_30m = np.argwhere(valid_pixels_30m)
        row_30m = coord_30m[:,0]
        col_30m = coord_30m[:,1]
        n_pix_30m = len(row_30m)

        # Extract stats from each raster
        mean_sigma0_C, std_sigma0_C = extract_stats(sigma0_map_C,row,col)
        mean_sigma0_L, std_sigma0_L = extract_stats(sigma0_map_L,row,col)
        mean_sigma0_C_VH, std_sigma0_C_VH = extract_stats(sigma0_map_C_VH,row,col)
        mean_sigma0_L_VH, std_sigma0_L_VH = extract_stats(sigma0_map_L_VH,row,col)


        mean_SSM_C, std_SSM_C = extract_stats(SSM_map_C,row,col)
        mean_SSM_L, std_SSM_L = extract_stats(SSM_map_L,row,col)

        mean_alpha2_C, std_alpha2_C = extract_stats(alpha2_map_C,row,col)
        mean_alpha2_L, std_alpha2_L = extract_stats(alpha2_map_L,row,col)


        mean_VWC_start, std_VWC_start, n_valid_pix_VWC_start,_ = extract_stats_VWC(VWC_start_map,row,col)
        if label_VWC != '_iterative':
            mean_VWC_end, std_VWC_end, n_valid_pix_VWC_end,_ = extract_stats_VWC(VWC_end_map,row,col)
            mean_rough_start, std_rough_start = extract_stats(rough_start_map,row,col)
            mean_rough_end, std_rough_end = extract_stats(rough_end_map,row,col)
        else:
            mean_VWC_end = np.zeros_like(mean_VWC_start)
            std_VWC_end = np.zeros_like(mean_VWC_start)
            mean_rough_start = np.zeros_like(mean_VWC_start)
            std_rough_start = np.zeros_like(mean_VWC_start)
            mean_rough_end = np.zeros_like(mean_VWC_start)
            std_rough_end = np.zeros_like(mean_VWC_start)
            n_valid_pix_VWC_end = np.zeros_like(n_valid_pix_VWC_start)

        mean_theta, std_theta = extract_stats(theta_map,row,col)
        mean_theta = np.rad2deg(mean_theta)
        st_theta = np.rad2deg(std_theta)
        mean_crop, std_crop = extract_stats(crop_map,row,col)
        crop_id_int = int(np.round(mean_crop))
        crop_name = next(key for key, value in crop_to_id.items() if value == crop_id_int)


        row_data = pd.DataFrame({"DOY": [doy],
                    "field_id": [field_id],
                    "crop": [crop_name],
                    f"mean_sigma0_C_{pol}": mean_sigma0_C,
                    f"std_sigma0_C_{pol}": std_sigma0_C,
                    f"mean_sigma0_L_{pol}": mean_sigma0_L,
                    f"std_sigma0_L_{pol}": std_sigma0_L,
                    f"mean_sigma0_C_VH": mean_sigma0_C_VH,
                    f"std_sigma0_C_VH": std_sigma0_C_VH,
                    f"mean_sigma0_L_VH": mean_sigma0_L_VH,
                    f"std_sigma0_L_VH": std_sigma0_L_VH,
                    "SSM_mean_C": [mean_SSM_C],
                    "SSM_std_C": [std_SSM_C],
                    "SSM_mean_L": [mean_SSM_L],
                    "SSM_std_L": [std_SSM_L],
                    "alpha2_mean_C": [mean_alpha2_C],
                    "alpha2_std_C": [std_alpha2_C],
                    "alpha2_mean_L": [mean_alpha2_L],
                    "alpha2_std_L": [std_alpha2_L],
                    "VWC_start_mean": [mean_VWC_start],
                    "VWC_start_std": [std_VWC_start],
                    "VWC_start_n_valid": [n_valid_pix_VWC_start],
                    "VWC_end_mean": [mean_VWC_end],
                    "VWC_end_std": [std_VWC_end],
                    "VWC_end_n_valid": [n_valid_pix_VWC_end],
                    "rough_start_mean": mean_rough_start,
                    "rough_start_std": std_rough_start,
                    "rough_end_mean": mean_rough_end,
                    "rough_end_std": std_rough_end,
                    "theta_mean": [mean_theta],
                    "theta_std": [st_theta],
                    "n_pix_field": [n_pix]
                })
        global_results_df = pd.concat([global_results_df, row_data], ignore_index = True)

if label_VWC == '':
    global_results_df.to_excel(f'{dir_out}/results_C_L_{pol}.xlsx')
elif label_VWC == '_L' or label_VWC == '_C':
    global_results_df.to_excel(f'{dir_out}/results{label_VWC}_{pol}.xlsx')
elif label_VWC == '_iterative':
    global_results_df.to_excel(f'{dir_out}/results{label_VWC}_{pol}_{band}.xlsx')


