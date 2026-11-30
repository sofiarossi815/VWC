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
    
    # 1. Count infinite values (positive or negative infinity)
    # np.isinf checks for infinity specifically (ignoring NaNs and finite numbers)
    n_pix_inf = np.sum(np.isinf(field_val))
    
    # 2. Create a mask for valid pixels: strictly positive AND finite (not inf, not NaN)
    valid_mask = (field_val > 0) & (field_val < 7)
    filtered_field_val = field_val[valid_mask]
    
    n_pix_valid = filtered_field_val.size
    
    # 3. Handle empty arrays to prevent RuntimeWarning
    if n_pix_valid == 0:
        # Return NaN for stats, 0 for valid count, but still return the inf count
        return np.nan, np.nan, 0, n_pix_inf
    
    mean_field_valid = np.mean(filtered_field_val)
    std_field_valid = np.std(filtered_field_val)
    
    # Returns 4 values now
    return mean_field_valid, std_field_valid, n_pix_valid, n_pix_inf

def extract_stats(raster,row,col):
    field_val = raster[row, col]
    n_pix_tot = len(field_val)
    mean_field_valid = np.mean(field_val)   
    std_field_valid = np.std(field_val)
    return mean_field_valid, std_field_valid

def open_raster(filename):
    with rasterio.open(filename, 'r') as src:
        raster = src.read(1)
    return raster



### ------------- PARAMETERS ----------------
band = 'C'
pol = 'HH'
label_run = '22012026'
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
field_map = open_raster(path_field)

with rasterio.open(path_field, 'r') as src_id:
    fieldinfo = src_id.read(1)

# File di input sigma0
input_file_sigma0 = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_sigma0_{band}_{pol}.txt"
with open(input_file_sigma0, 'r') as f:
    file_lines_sigma0 = [line.strip() for line in f if line.strip()]

# File di input di theta [rad]

    
# File di input SSM C
input_file_SSM_C = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_C_{pol}.txt"
with open(input_file_SSM_C, 'r') as f:
    file_lines_SSM_C = [line.strip() for line in f if line.strip()]
    
# File di input SSM L
input_file_SSM_L = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_L_{pol}.txt"
with open(input_file_SSM_L, 'r') as f:
    file_lines_SSM_L = [line.strip() for line in f if line.strip()]
    
#------Roughness----------------------------
# in questo caso i valori della roughenss sono costanti per tutta la mappa
roughness_df = pd.read_excel('/home/rossi/VWC/AGRISAR/run_22012026/roughness.xlsx')
df_pol_r_e = roughness_df.filter(like=f'_e_{pol}')
df_pol_r_s = roughness_df.filter(like=f'_s_{pol}')
        
############################################
# --------------- VWC LOOP -----------------
############################################
for key, roughness_end in df_pol_r_e.items():
    
    # 1. Identify the field_id from the key (useful for saving results later)
    # This splits 'mean_r_e_HH_123' and takes the last part
    current_field_id = key.split('_')[-1]
    
    # 2. Get the matching start value using the same field_id
    # We construct the matching key for the 'start' dataframe
    start_key = key.replace('_e_', '_s_')
    roughness_end = df_pol_r_e[key].item()
    roughness_start = df_pol_r_s[start_key].item()
    label_run = f'field_{current_field_id}'
    ## -------------- OUTPUT FILES ----------------- 
    dir_out = f'/home/rossi/VWC/AGRISAR/run_constant_roughness/run_{label_run}/'
    os.makedirs(dir_out, exist_ok = True)
    dir_VWC_start = f'/home/rossi/VWC/AGRISAR/run_constant_rough/run_{label_run}/VWC_outputs_start_C_L/'
    dir_VWC_end = f'/home/rossi/VWC/AGRISAR/run_constant_rough/run_{label_run}/VWC_outputs_end_C_L/'      

    global_results_df = pd.DataFrame()

    for line in file_lines_sigma0:
        # Elimina spazi e \n
        full_path_sigma0 = line.strip()    
        # estrai il nome del file
        filename_sigma0 = os.path.basename(full_path_sigma0).strip()
        sigma0_map = open_raster(full_path_sigma0)
        
        # Isolate the date 
        match = re.compile(r"(\d{8})").search(filename_sigma0)
        file_date = match.group(1)   
        date_obj = datetime.strptime(file_date, "%Y%m%d")
        doy = date_obj.timetuple().tm_yday
        print(f"Date: {file_date}")    
        
        filename_VWC_start = f'{dir_VWC_start}VWC_maps_10m_C_L_{pol}_{file_date}.tif'
        VWC_start_map = open_raster(filename_VWC_start)
        filename_VWC_end = f'{dir_VWC_end}VWC_maps_10m_C_L_{pol}_{file_date}.tif'
        VWC_end_map = open_raster(filename_VWC_end)
        
        # Find the SSM file on the same date
        filename_SSM_C = next((f for f in file_lines_SSM_C if re.search(file_date, f)), None).strip()
        print(f"Matching file found: {filename_SSM_C}")
        SSM_map_C = open_raster(filename_SSM_C)
        SSM_map_C = SSM_map_C/10000
        
        # Find the SSM file on the same date
        filename_SSM_L = next((f for f in file_lines_SSM_L if re.search(file_date, f)), None).strip()
        print(f"Matching file found: {filename_SSM_L}")
        SSM_map_L = open_raster(filename_SSM_L)
        SSM_map_L = SSM_map_L/10000
        
        
        for field_id in crop_df['SCHLAG']:
            field_id = int(field_id)
            coord = np.argwhere(fieldinfo == field_id)
            row = coord[:,0]
            col = coord[:,1]
            n_pix = len(row)
            
            # Extract stats from each raster      
            mean_SSM_C, std_SSM_C = extract_stats(SSM_map_C,row,col)  
            mean_SSM_L, std_SSM_L = extract_stats(SSM_map_L,row,col)
            mean_VWC_start, std_VWC_start, n_valid_pix_VWC_start, n_inf_pix_VWC_start = extract_stats_VWC(VWC_start_map,row,col)        
            mean_VWC_end, std_VWC_end, n_valid_pix_VWC_end, n_inf_pix_VWC_end = extract_stats_VWC(VWC_end_map,row,col)       
            mean_crop, std_crop = extract_stats(crop_map,row,col)
            crop_name = next(key for key, value in crop_to_id.items() if value == mean_crop)
            
            
            row_data = pd.DataFrame({"DOY": [doy],
                        "field_id": [field_id],
                        "crop": [crop_name],
                        "SSM_mean_C": [mean_SSM_C],
                        "SSM_std_C": [std_SSM_C],
                        "SSM_mean_L": [mean_SSM_L],
                        "SSM_std_L": [std_SSM_L],
                        "VWC_start_mean": [mean_VWC_start],
                        "VWC_start_std": [std_VWC_start],
                        "VWC_start_n_valid": [n_valid_pix_VWC_start],
                        "VWC_start_n_inf": [n_inf_pix_VWC_start],
                        "VWC_end_mean": [mean_VWC_end],
                        "VWC_end_std": [std_VWC_end],
                        "VWC_end_n_valid": [n_valid_pix_VWC_end],
                        "VWC_end_n_inf": [n_inf_pix_VWC_end],
                        "rough_start_mean": roughness_start,
                        "rough_end_mean": roughness_end,
                        "n_pix_field": [n_pix]
                    })
            global_results_df = pd.concat([global_results_df, row_data], ignore_index = True)

    global_results_df.to_excel(f'{dir_out}/results_C_L_{pol}.xlsx')
