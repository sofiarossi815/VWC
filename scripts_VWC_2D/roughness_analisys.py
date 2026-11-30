import os
import re
import geopandas as gpd
import rasterio
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from scipy import stats

############################################
# -------------- FUNCTIONS -----------------
############################################

def plot_field_histogram(data_array, field_id, label, ax):
    """
    Plots a histogram on a specific axes (ax) and adds a text box with stats.
    """
    # 1. Handle NaNs (optional, but good practice for rasters)
    valid_data = data_array[~np.isnan(data_array)]
    
    if len(valid_data) == 0:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
        return

    # 2. Calculate Stats
    mu = np.mean(valid_data)
    sigma = np.std(valid_data)

    # 3. Plot Histogram
    # bins='auto' usually finds a good bin width, or use a fixed number like 30
    ax.hist(valid_data, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    
    # 4. Create Text String
    textstr = '\n'.join((
        f'$\mu={mu:.2f}$',
        f'$\sigma={sigma:.2f}$',
        f'N={len(valid_data)}'
    ))

    # 5. Place a text box in upper right in axes coords
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)

    ax.set_title(f"{label}")
    ax.set_xlabel('Roughness Value')
    ax.set_ylabel('Frequency')


def extract_stats(raster,row,col):
    field_val = raster[row, col]
    n_pix_tot = len(field_val)
    mean_field_valid = np.mean(field_val)   
    std_field_valid = np.std(field_val)
    mode_field_valid = stats.mode(field_val, keepdims=True)
    return mean_field_valid, std_field_valid, mode_field_valid, field_val

def open_raster(filename):
    with rasterio.open(filename, 'r') as src:
        raster = src.read(1)
    return raster
    


# Parameters
label_run = 22012026
band = 'C'



#-------------- INPUT FILES -------------------

# Input file crop map
crop_df = gpd.read_file('/home/rossi/VWC/AGRISAR/selected_base_map/Goermin_selected.shp')
path_crop = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_crop_map.tif'
crop_map = open_raster(path_crop)
path_field  = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_field_id_map.tif'
field_map = open_raster(path_field)

with rasterio.open(path_field, 'r') as src_id:
    fieldinfo = src_id.read(1)

# File input roughness start
path_rough_start_HH = f'/home/rossi/VWC/AGRISAR/run_{label_run}/rough_start_{band}_HH.tif'
rough_start_map_HH = open_raster(path_rough_start_HH)
path_rough_start_VV = f'/home/rossi/VWC/AGRISAR/run_{label_run}/rough_start_{band}_VV.tif'
rough_start_map_VV = open_raster(path_rough_start_VV)

# File input roughness end
path_rough_end_HH = f'/home/rossi/VWC/AGRISAR/run_{label_run}/rough_end_{band}_HH.tif'
rough_end_map_HH = open_raster(path_rough_end_HH)
path_rough_end_VV = f'/home/rossi/VWC/AGRISAR/run_{label_run}/rough_end_{band}_VV.tif'
rough_end_map_VV = open_raster(path_rough_end_VV)   


# Output files
output_dir = f'/home/rossi/VWC/AGRISAR/run_{label_run}/histograms_roughness'
os.makedirs(output_dir, exist_ok=True)

##############################################
#------------------ MAIN ---------------------
##############################################

stats_dict = {}
stats_dict_mode = {}
for field_id in crop_df['SCHLAG']:
    field_id = int(field_id)
    coord = np.argwhere(fieldinfo == field_id)
    row = coord[:,0]
    col = coord[:,1]
    n_pix = len(row)
    
    mean_r_s_HH, std_r_s_HH, mode_r_s_HH, vals_start_HH = extract_stats(rough_start_map_HH,row,col)
    mean_r_s_VV, std_r_s_VV, mode_r_s_VV, vals_start_VV = extract_stats(rough_start_map_VV,row,col)
    mean_r_e_HH, std_r_e_HH, mode_r_e_HH, vals_end_HH = extract_stats(rough_end_map_HH,row,col)
    mean_r_e_VV, std_r_e_VV, mode_r_e_VV, vals_end_VV = extract_stats(rough_end_map_VV,row,col)
    
    # Save variables for later
    stats_dict[f'mean_r_s_HH_{field_id}'] = mean_r_s_HH    
    stats_dict[f'mean_r_s_VV_{field_id}'] = mean_r_s_VV    
    stats_dict[f'mean_r_e_HH_{field_id}'] = mean_r_e_HH     
    stats_dict[f'mean_r_e_VV_{field_id}'] = mean_r_e_VV
  
    stats_dict_mode[f'mode_r_s_HH_{field_id}'] = mode_r_s_HH    
    stats_dict_mode[f'mode_r_s_VV_{field_id}'] = mode_r_s_VV    
    stats_dict_mode[f'mode_r_e_HH_{field_id}'] = mode_r_e_HH     
    stats_dict_mode[f'mode_r_e_VV_{field_id}'] = mode_r_e_VV   
    
    
    # Plot each variable
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Field ID: {field_id} - Roughness Distribution', fontsize=16)
    plot_field_histogram(vals_start_HH, field_id, "F() start HH", axes[0, 0])
    plot_field_histogram(vals_start_VV, field_id, "F() start VV", axes[0, 1])
    plot_field_histogram(vals_end_HH,   field_id, "F() end HH",   axes[1, 0])
    plot_field_histogram(vals_end_VV,   field_id, "F() end VV",   axes[1, 1])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust for main title
    save_path = os.path.join(output_dir, f'field_{field_id}_roughness.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

mode_rough_df = pd.DataFrame(stats_dict_mode)
rough_df = pd.DataFrame([stats_dict])
rough_df.to_excel('/home/rossi/VWC/AGRISAR/run_22012026/roughness.xlsx')
mode_rough_df.to_excel('/home/rossi/VWC/AGRISAR/run_22012026/roughness_mode.xlsx')
















    
