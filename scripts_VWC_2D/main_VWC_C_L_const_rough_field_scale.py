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
############################################
# -------------- FUNCTIONS -----------------
############################################

def open_raster(filename):
    with rasterio.open(filename, 'r') as src:
        raster = src.read(1)
    return raster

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
    
def plot_stretched_map(data, title="Map", cmap="viridis", percentiles=(2, 98)):
   
    data_clean = data[np.isfinite(data)]    
    vmin, vmax = np.percentile(data_clean, percentiles)
    
    plt.figure(figsize=(10, 8))
    img = plt.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    
    plt.colorbar(img, label='Values', extend='both')
    plt.title(f"{title}\n(Stretch: {percentiles[0]}% - {percentiles[1]}%)")
    plt.axis('off') # Hide pixel coordinates if preferred
    
    plt.show()
    
def roughness(sigma0, alpha2):
    roughness_map = sigma0/alpha2
    return roughness_map
    
def tau(sigma0, alpha2, roughness):
    tau2_map = np.sqrt(sigma0/(alpha2*roughness))
    return tau2_map
    
def VWC(tau,bb_pp,theta):
    VWC_map = np.log10(1/tau)/(bb_pp * 1/np.cos(theta))
    return VWC_map
    
def extract_stats(raster,row,col):
    field_val = raster[row, col]
    n_pix_tot = len(field_val)
    mean_field_valid = np.mean(field_val)   
    std_field_valid = np.std(field_val)
    return mean_field_valid, std_field_valid
        
############################################
# ----------------- MAIN -------------------
############################################

## ------------- PARAMETERS ----------------
band = 'C'
pol = 'VV'
label_run = '22012026'



# bb_pp coefficient
'''bb_df = pd.DataFrame({'bb_HH_C':[0.075],
                        'bb_VV_C':[0.1],                        
                        'bb_HH_L':[0.0],
                        'bb_VV_L':[0.05]})'''
bb_df = pd.DataFrame({'bb_HH_C':[0.05],
                        'bb_VV_C':[0.055],                        
                        'bb_HH_L':[0.0],
                        'bb_VV_L':[0.05]})       
bb_pp = bb_df[f'bb_{pol}_{band}'].iloc[0]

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
# Gestisci inc ang map mancanti per banda L e polarizzazione VV
if band == 'L' and pol == 'VV':
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_L_HH.txt"
else:
    input_file_theta = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_{band}_{pol}.txt"
with open(input_file_theta, 'r') as f:
    file_lines_theta = [line.strip() for line in f if line.strip()]
    
# File di input SSM in banda L per il calcolo di alpha2
input_file_SSM_L = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_L_{pol}.txt"
with open(input_file_SSM_L, 'r') as f:
    file_lines_SSM_L = [line.strip() for line in f if line.strip()]
    
# File di input SSM in banda C per il calcolo della roughness
input_file_SSM_C = f"/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_SSM_C_{pol}.txt"
with open(input_file_SSM_C, 'r') as f:
    file_lines_SSM_C = [line.strip() for line in f if line.strip()]
    
# Directories sand e clay maps
path_sand = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/sandgeo_const_10m.dat"
path_clay = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/claygeo_const_10m.dat"
# Importa mappe di sand e clay
with rasterio.open(path_sand, driver = 'ENVI') as src_sand:
    sand_map = src_sand.read(1).astype('float32')
    sand_map = sand_map/100    
with rasterio.open(path_clay, driver = 'ENVI') as src_clay:
    clay_map = src_clay.read(1).astype('float32')
    clay_map = clay_map/100


    



### ---------------- ROUGHNESS -----------------
# in questo caso i valori della roughenss sono costanti per tutta la mappa
roughness_df = pd.read_excel('/home/rossi/VWC/AGRISAR/run_22012026/roughness.xlsx')
df_pol_r_e = roughness_df.filter(like=f'_e_{pol}')
df_pol_r_s = roughness_df.filter(like=f'_s_{pol}')    

    
## -------------- OUTPUT FILES -----------------  
path_VWC_start = f'/home/rossi/VWC/AGRISAR/run_constant_rough_field_scale/VWC_outputs_start_C_L'
os.makedirs(path_VWC_start, exist_ok=True)
path_VWC_end = f'/home/rossi/VWC/AGRISAR/run_constant_rough_field_scale/VWC_outputs_end_C_L'
os.makedirs(path_VWC_end, exist_ok=True)
path_alpha = f'/home/rossi/VWC/AGRISAR/run_constant_rough_field_scale/alpha2_outputs_C_L'
os.makedirs(path_alpha, exist_ok=True)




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
    
    # Find the SSM map for the same date
    filename_SSM = next((f for f in file_lines_SSM_L if re.search(file_date, f)), None).strip()
    print(f"Matching SSM file found: {filename_SSM}")
    if os.path.exists(filename_SSM):
        print(f"File exists: {filename_SSM}")     

    # Open the rasters
    # SIGMA0
    with rasterio.open(full_path_sigma0, driver = 'ENVI') as src_sigma0:
        sigma0_map = src_sigma0.read(1).astype('float32')
        out_meta = src_sigma0.profile.copy()
        width = src_sigma0.width
        height = src_sigma0.height
        print(width,height)
    VWC_map_s = np.zeros([height,width])
    VWC_map_e = np.zeros([height,width])
        
    # THETA
    with rasterio.open(filename_theta, driver = 'ENVI') as src_theta:
        theta_map = src_theta.read(1).astype('float32')
    # SSM 
    with rasterio.open(filename_SSM, driver = 'ENVI') as src_SSM:
        SSM_map = src_SSM.read(1).astype('float32')
        SSM_map = SSM_map/1000
        
        
    # --------- field LOOP -----------
    for field_id in crop_df['SCHLAG']:
        field_id = int(field_id)
        coord = np.argwhere(fieldinfo == field_id)
        row = coord[:,0]
        col = coord[:,1]
        
        mean_crop, std_crop = extract_stats(crop_map,row,col)
        crop_name = next(key for key, value in crop_to_id.items() if value == mean_crop)
        if crop_name == 'wheat' or crop_name == 'barley' :
            roughness_s = df_pol_r_s[f'mean_r_s_{pol}_{field_id}'].values
            roughness_e = df_pol_r_e[f'mean_r_e_{pol}_{field_id}'].values

            SSM_field = SSM_map[row,col]
            theta_field = theta_map[row,col]
            sigma0_field = sigma0_map[row,col]
            sand_map_field = sand_map[row,col]
            clay_map_field = clay_map[row,col]
            # Retrieval of alpha2 from SSM map
            alpha2 = ssm2alpha2_L(SSM_field, band, pol, sand_map_field, clay_map_field, theta_field)
            # evaluate tau2_start
            tau_map_start = tau(sigma0_field, alpha2, roughness_s)
            # Evaluate tau2_end
            tau_map_end = tau(sigma0_field, alpha2, roughness_e)
            # Derive VWC_start
            VWC_field_start = np.log10(1/tau_map_start)/(bb_pp * 1/np.cos(theta_field))
            # Derive VWC_end
            VWC_field_end = np.log10(1/tau_map_end)/(bb_pp * 1/np.cos(theta_field))
           
            VWC_map_s[row,col] = VWC_field_start
            VWC_map_e[row,col] = VWC_field_end
        
         
        
            
    
    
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
        dest.write(VWC_map_s, 1)
    output_path_end = f"{path_VWC_end}/VWC_maps_10m_{band}_L_{pol}_{file_date}.tif"
    with rasterio.open(output_path_end, "w", **out_meta) as dest:
        dest.write(VWC_map_e, 1)
    output_path_start = f"{path_VWC_start}/VWC_maps_10m_{band}_L_{pol}_{file_date}.tif"
    
    # Save ALPHA2 map
    '''output_path_alpha = f"{path_alpha}/alpha2_maps_10m_{band}_L_{pol}_{file_date}.tif"
    with rasterio.open(output_path_alpha, "w", **out_meta) as dest:
        dest.write(alpha2, 1)'''

    
    print(f"Saved: {file_date}")
