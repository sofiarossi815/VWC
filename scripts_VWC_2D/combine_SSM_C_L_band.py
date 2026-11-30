import os
import re
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from Dobson import mv2alpha_Dobs
from scipy.ndimage import gaussian_filter
import pandas as pd
import geopandas as gpd
from datetime import datetime

############################################
# -------------- FUNCTIONS -----------------
############################################

import rasterio
import numpy as np
from scipy.ndimage import generic_filter

import numpy as np
from scipy.ndimage import uniform_filter

def smooth_ar_gaussian_nansafe(array, sigma=1):
    """
    Applies a Gaussian filter ignoring NaNs.
    Result is smooth and round (not square).
    
    Parameters:
    - array: 2D NumPy array with NaNs.
    - sigma: The 'spread' of the blur. 
             sigma=1 is roughly equivalent to a 3x3 mean window.
             sigma=2 is smoother (roughly 7x7).
    """
    # 1. Create mask (0 for NaN, 1 for Valid)
    mask = ~np.isnan(array)
    
    # 2. Replace NaNs with 0 for the calculation
    array_zeroed = np.where(mask, array, 0)
    
    # 3. Apply Gaussian filter to the Data
    #    mode='reflect' handles edges smoothly
    data_smooth = gaussian_filter(array_zeroed.astype(float), sigma=sigma, mode='reflect')
    
    # 4. Apply Gaussian filter to the Mask
    mask_smooth = gaussian_filter(mask.astype(float), sigma=sigma, mode='reflect')
    
    # 5. Normalize: Divide smoothed data by smoothed weight (mask)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = data_smooth / mask_smooth
    
    # 6. Clean up: If the mask weight is too small (meaning no data nearby), set to NaN
    result[mask_smooth < 1e-5] = np.nan
    
    return result
    
def smooth_ar_nansafe(array, size=3):
    """
    Applies a mean filter (box blur) ignoring NaNs.
    
    Parameters:
    - array: 2D NumPy array containing float values and NaNs.
    - size: Integer size of the window (e.g., 3 for 3x3).
    
    Returns:
    - Smoothed 2D array.
    """
    # 1. Create a mask of valid pixels (1 where valid, 0 where NaN)
    #    We assume the input array contains np.nan
    mask = ~np.isnan(array)
    
    # 2. Create a copy of the array where NaNs are replaced by 0
    #    (Strictly for the calculation sum)
    array_zeroed = np.where(mask, array, 0)
    
    # 3. Apply the filter to the data (zeros included)
    #    uniform_filter calculates the mean including the zeros.
    #    Result = (Sum of valid values) / (Total Window Size, e.g. 9)
    data_mean_raw = uniform_filter(array_zeroed.astype(float), size=size, mode='reflect')
    
    # 4. Apply the filter to the mask
    #    Result = (Count of valid pixels) / (Total Window Size, e.g. 9)
    mask_mean_raw = uniform_filter(mask.astype(float), size=size, mode='reflect')
    
    # 5. Divide to correct the mean
    #    (Sum / 9) / (Count / 9) = Sum / Count
    #    Use np.divide to handle division by zero (where no valid pixels exist)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = data_mean_raw / mask_mean_raw
    
    # 6. If a window was completely empty, the result is inf/nan. Set back to NaN.
    result[mask_mean_raw == 0] = np.nan
    
    return result


def open_raster(filename):
    with rasterio.open(filename, 'r') as src:
        raster = src.read(1)
    return raster

def extract_stats(raster_VWC, row, col):    
    field_val = raster_VWC[row, col]
    
    # 1. Count infinite values (positive or negative infinity)
    # np.isinf checks for infinity specifically (ignoring NaNs and finite numbers)
    n_pix_inf = np.sum(np.isinf(field_val))
    
    # 2. Create a mask for valid pixels: strictly positive AND finite (not inf, not NaN)
    valid_mask = (field_val > 0) & (np.isfinite(field_val))
    filtered_field_val = field_val[valid_mask]
    
    n_pix_valid = filtered_field_val.size
    
    # 3. Handle empty arrays to prevent RuntimeWarning
    if n_pix_valid == 0:
        # Return NaN for stats, 0 for valid count, but still return the inf count
        return np.nan, np.nan, 0, n_pix_inf
    
    mean_field_valid = np.mean(filtered_field_val)
    std_field_valid = np.std(filtered_field_val)
    
    # Returns 4 values now
    return mean_field_valid, std_field_valid

############################################
# ----------------- MAIN -------------------
############################################

## ------------- PARAMETERS ----------------

pol = 'VV'
global_results_df = pd.DataFrame()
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
path_crop = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_crop_map_30m.tif'
crop_map = open_raster(path_crop)
path_field  = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_field_id_map_30m.tif'
fieldinfo = open_raster(path_field)


# File di input SSM mediati su 3x3
input_file_SSM_L = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_L_{pol}_mean.txt"
with open(input_file_SSM_L, 'r') as f:
    file_lines_SSM_L = [line.strip() for line in f if line.strip()]
    
# File di input SSM in banda C
input_file_SSM_C = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_C_{pol}_mean.txt"
with open(input_file_SSM_C, 'r') as f:
    file_lines_SSM_C = [line.strip() for line in f if line.strip()]
        
input_file_SSM_L_std = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_L_{pol}_std.txt"
with open(input_file_SSM_L_std, 'r') as f:
    file_lines_SSM_L_std = [line.strip() for line in f if line.strip()]
    
# File di input SSM in banda C
input_file_SSM_C_std = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_C_{pol}_std.txt"
with open(input_file_SSM_C_std, 'r') as f:
    file_lines_SSM_C_std = [line.strip() for line in f if line.strip()]
    
    
    
## -------------- OUTPUT FILES -----------------  
output_path_smooth = "/home/rossi/VWC/AGRISAR/SSM_combined_C_L_smooth/"
os.makedirs(output_path_smooth,exist_ok=True)
output_path = "/home/rossi/VWC/AGRISAR/SSM_combined_C_L/"     
os.makedirs(output_path,exist_ok=True)
############################################
# ----------------- LOOP -------------------
############################################

for line in file_lines_SSM_C:
    # Elimina spazi e \n
    full_path_SSM_C = line.strip()    
    # estrai il nome del file
    filename_SSM_C = os.path.basename(full_path_SSM_C).strip()
    # Isolate the date 
    match = re.compile(r"(\d{8})").search(filename_SSM_C)
    file_date = match.group(1)    
    date_obj = datetime.strptime(file_date, "%Y%m%d")
    doy = date_obj.timetuple().tm_yday
    print(f"Date: {file_date}")    
   
            
    # Find the SSM map for the same date
    filename_SSM_L = next((f for f in file_lines_SSM_L if re.search(file_date, f)), None).strip()
    print(f"Matching SSM file found: {filename_SSM_L}")
    if os.path.exists(filename_SSM_L):
        print(f"File exists: {filename_SSM_L}")
    
    filename_SSM_L_std = next((f for f in file_lines_SSM_L_std if re.search(file_date, f)), None).strip()
    print(f"Matching SSM file found: {filename_SSM_L_std}")
    if os.path.exists(filename_SSM_L_std):
        print(f"File exists: {filename_SSM_L_std}")
    
    filename_SSM_C_std = next((f for f in file_lines_SSM_C_std if re.search(file_date, f)), None).strip()
    print(f"Matching SSM file found: {filename_SSM_C_std}")
    if os.path.exists(filename_SSM_C_std):
        print(f"File exists: {filename_SSM_C_std}")

    SSM_C_mean = open_raster(full_path_SSM_C)
    with rasterio.open(full_path_SSM_C, driver = 'ENVI') as src:
        out_meta = src.profile.copy()
    SSM_L_mean = open_raster(filename_SSM_L)
    SSM_C_std = open_raster(filename_SSM_C_std)
    SSM_L_std = open_raster(filename_SSM_L_std)

    k = SSM_C_std**2/(SSM_L_std**2+SSM_C_std**2)

    SSM_C_L_comb = k*SSM_L_mean + (1-k)*SSM_C_mean
    SSM_C_L_comb_smooth = smooth_ar_nansafe(SSM_C_L_comb, size=5)
    
    # Save VWC maps
    SSM_path_out_smooth = f"{output_path_smooth}/SSM_maps_30m_C_L_{pol}_{file_date}.tif"
    with rasterio.open(SSM_path_out_smooth, "w", **out_meta) as dest:
        dest.write(SSM_C_L_comb_smooth, 1)
    SSM_path_out = f"{output_path}/SSM_maps_30m_C_L_{pol}_{file_date}.tif"
    with rasterio.open(SSM_path_out, "w", **out_meta) as dest:
        dest.write(SSM_C_L_comb, 1)
    
        
    for field_id in crop_df['SCHLAG']:
        field_id = int(field_id)
        print(field_id)
        
        coord = np.argwhere(fieldinfo == field_id)
        row = coord[:,0]
        col = coord[:,1]
        n_pix = len(row)

        # Estrai le statistiche dalle mappe e salvale
        
        mean_SSM_C, std_SSM_C = extract_stats(SSM_C_mean,row,col)  
        mean_SSM_L, std_SSM_L = extract_stats(SSM_L_mean,row,col)
        mean_SSM_C_L_smooth, std_SSM_C_L_smooth = extract_stats(SSM_C_L_comb_smooth,row,col)
        mean_SSM_C_L, std_SSM_C_L = extract_stats(SSM_C_L_comb,row,col)
        mean_crop, std_crop = extract_stats(crop_map,row,col)
        crop_name = next(key for key, value in crop_to_id.items() if value == mean_crop)
        print(mean_SSM_C_L_smooth)
        
        row_data = pd.DataFrame({"DOY": [doy],
                    "field_id": [field_id],
                    "crop": [crop_name],
                    "SSM_mean_C": [mean_SSM_C/10000],
                    "SSM_std_C": [std_SSM_C/10000],
                    "SSM_mean_L": [mean_SSM_L/10000],
                    "SSM_std_L": [std_SSM_L/10000],
                    "SSM_mean_C_L": [mean_SSM_C_L/10000],
                    "SSM_std_C_L": [std_SSM_C_L/10000],
                    "SSM_mean_C_L_smooth": [mean_SSM_C_L_smooth/10000],
                    "SSM_std_C_L_smooth": [std_SSM_C_L_smooth/10000],
                    "n_pix_field": [n_pix]
                })
        
        global_results_df = pd.concat([global_results_df, row_data], ignore_index = True)

global_results_df.to_excel(f'{output_path}/combine_C_L_{pol}.xlsx')
    
