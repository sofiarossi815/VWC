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


band = 'L'
pol = 'HH'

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

mv_pos_df = mv_df[mv_df['0_5_cm']>0].copy()



path_sand = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/sandgeo_const_10m.dat"
path_clay = "/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_SoilTexture/claygeo_const_10m.dat"

sand_map = open_raster(path_sand)/100
clay_map = open_raster(path_clay)/100

mv_df = mv_pos_df.sort_values(by='DOY')

# 2. Get the unique list of DOYs to iterate over
# We use unique() because multiple files might share the same DOY
unique_doys = sorted(mv_df['DOY'].unique())

results = []

# 3. Iterate through the unique DOYs
# We stop 3 steps before the end because we need groups of 4
for i in range(len(unique_doys) - 3):

    # Define the "1st" and the "4th" DOY in this sequence
    start_doy = unique_doys[i]      # The 1st DOY
    end_doy   = unique_doys[i + 3]  # The 4th DOY (indices: i, i+1, i+2, i+3)

    # Select ALL rows where DOY is between these two values
    window_df = mv_df[(mv_df['DOY'] >= start_doy) &
        (mv_df['DOY'] <= end_doy) &
        (mv_df['0_5_cm'] > 0)]

    # Find the minimum 0_5_cm in this specific slice
    if not window_df.empty:
        min_idx = window_df['0_5_cm'].idxmin()
        min_row = window_df.loc[min_idx]

        results.append({
            'Start_DOY': start_doy,
            'End_DOY': end_doy,
            'Min_0_5_cm': min_row['0_5_cm'],
            'Source_File': min_row['source_file'],

        })

# 4. View the results
result_df = pd.DataFrame(results)
print(result_df)


# 1. Map the date as before
doy_date_map = mv_df[['DOY', 'date']].drop_duplicates().set_index('DOY')['date']
result_df['start_date_obj'] = result_df['Start_DOY'].map(doy_date_map)

# 2. FIX: Force pandas to see this column as Datetime objects
result_df['start_date_obj'] = pd.to_datetime(result_df['start_date_obj'])

# 3. Now the .dt accessor will work
result_df['doy_formatted'] = result_df['start_date_obj'].dt.strftime('%Y%m%d')



if band == 'L' and pol == 'VV':
    with open(f'/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_L_HH.txt', 'r') as f:
        file_lines = [line.strip() for line in f if line.strip()]
else:
    with open(f'/home/rossi/VWC/scripts_VWC_2D/input_files/file_list_inc_ang_rad_{band}_{pol}.txt', 'r') as f:
        file_lines = [line.strip() for line in f if line.strip()]

# 2. Create a dictionary mapping: Date_String -> Full_File_Path
# We assume the date is the first 8 characters of the filename (e.g., "20060419")
date_to_file_map = {}

for filepath in file_lines:
    # Extract just the filename (e.g., "20060419_HH_incmap....dat")
    filename = os.path.basename(filepath)

    # Extract the date part (first 8 characters: "20060419")
    date_key = filename[:8]

    # Add to dictionary
    date_to_file_map[date_key] = filepath

# 3. Map this dictionary to your DataFrame using the 'doy_formatted' column
# This looks up the date in the dictionary and puts the matching filepath in a new column
result_df['Matched_Image_File'] = result_df['doy_formatted'].map(date_to_file_map)

# 4. Check the results
# Note: Dates that don't exist in the text file (like 20060510) will result in NaN (Not a Number)
print(result_df[['doy_formatted', 'Matched_Image_File']])

result_df = result_df.dropna(subset=['Matched_Image_File'])
print(result_df)

output_dir = f"/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Maps_Fields/DEMMIN_{band}_Band/"


for i in range(result_df.shape[0]):
    file_theta = result_df['Matched_Image_File'].iloc[i]
    date = result_df['doy_formatted'].iloc[i]
    mv = result_df['Min_0_5_cm'].iloc[i] / 100

    print(f"Processing: {date} | File: {os.path.basename(file_theta)}")

    # Open the Theta Map
    with rasterio.open(file_theta) as src_theta:
        theta_map = src_theta.read(1)

        # Copy the metadata from the source ---
        out_profile = src_theta.profile.copy()

    # Calculate Alpha2
    alpha2_map = ssm2alpha2(mv, band, pol, sand_map, clay_map, theta_map)

    # --- KEY STEP 2: Update metadata for the new file ---
    out_profile.update(
        driver='ENVI',       # Forces .dat + .hdr generation
        dtype='float32',     # Ensure data type matches your array
        count=1              # Number of bands
    )

    # Define output filename (e.g., alpha2_20060419.dat)
    out_name = f"alpha2{pol.lower()}_Band_{band}_{date}.dat"
    out_path = os.path.join(output_dir, out_name)

    # --- KEY STEP 3: Write the file ---
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(alpha2_map.astype('float32'), 1)

    print(f"Saved: {out_path}")



