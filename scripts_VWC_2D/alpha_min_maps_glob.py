import pandas as pd
import os, re
import rasterio
import numpy as np
from Halli import mv2alpha_Halli
from Dobson import mv2alpha_Dobs
import matplotlib.pyplot as plt

#######################################
#-----------FUNCTIONS------------------
#######################################

def ssm2alpha2(ssm_map, band, pol, sand_map, clay_map, theta_map):
    # Converts SSM to alpha^2
    # Depending on the band selects a model
    # - C -> Hallikainen
    # - L -> Dobson
    if band == 'C':
        freq = 5.3e9
        if pol == 'VV':
            alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[3]
        elif pol == 'HH':
            alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[2]
    elif band == 'L':
        freq = 1.3e9
        if pol == 'VV':
            alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[3]
        elif pol == 'HH':
            alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def open_raster(raster_path):
    with rasterio.open(raster_path, driver = 'ENVI') as src:
        raster = src.read(1).astype('float32')
    return raster

############################################


folder_path = '/home/rossi/VWC/AGRISAR/ground'
files_list = os.listdir(folder_path)

temp_dfs = []

for file in files_list:
    if file.endswith('.xlsx') or file.endswith('.xls'):
        path = os.path.join(folder_path, file)
        df = pd.read_excel(path)
        df['source_file'] = file
        temp_dfs.append(df)


if temp_dfs:
    mv_df = pd.concat(temp_dfs, ignore_index=True)
    print(mv_df)
else:
    print("No Excel files found.")

mv_pos_df = mv_df[mv_df['0_5_cm']>5].copy()


print(mv_pos_df[mv_pos_df['0_5_cm']==mv_pos_df['0_5_cm'].min()])
print(mv_pos_df[mv_pos_df['0_5_cm']==mv_pos_df['0_5_cm'].max()])
print(mv_pos_df.sort_values(by='0_5_cm').head()[:10])

mv_min_df = mv_pos_df[mv_pos_df['0_5_cm']==mv_pos_df['0_5_cm'].min()].copy()
date_min_str = pd.to_datetime(mv_min_df['date'].iloc[0]).strftime('%Y%m%d')
mv = mv_min_df['0_5_cm'].values/100
print(mv)

band = 'C'
pol = 'VV'

#Create alpha2_min maps
# Directories sand and clay maps
path_sand = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/sandgeo_const_10m.dat"
path_clay = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/claygeo_const_10m.dat"

sand_map = open_raster(path_sand)/100
clay_map = open_raster(path_clay)/100

if band == 'L' and pol == 'VV':
    with open(f'/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_L_HH.txt', 'r') as f:
        file_lines = [line.strip() for line in f if line.strip()]
else:
    with open(f'/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_{band}_{pol}.txt', 'r') as f:
        file_lines = [line.strip() for line in f if line.strip()]

filename_theta_min = next((f for f in file_lines if re.search(date_min_str, f)), None).strip()

with rasterio.open(filename_theta_min) as src_theta:
    theta_map = src_theta.read(1)
    out_profile = src_theta.profile.copy()

alpha2_map = ssm2alpha2(mv, band, pol, sand_map, clay_map, theta_map)

out_profile.update(
    driver='ENVI',       # Forces .dat + .hdr generation
    dtype='float32',     # Ensure data type matches your array
    count=1              # Number of bands
)

output_dir = f"/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_Fields/DEMMIN_{band}_Band/"
out_name = f"alpha2{pol.lower()}_Band_{band}_globalmin.dat"
out_path = os.path.join(output_dir, out_name)
with rasterio.open(out_path, 'w', **out_profile) as dst:
    dst.write(alpha2_map.astype('float32'), 1)

print(f"Saved: {out_path}")

