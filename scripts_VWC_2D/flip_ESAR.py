import os
import rasterio
import numpy as np
from rasterio.transform import from_origin

band = 'C'
# Your target coordinates for where the image SHOULD END (the bottom-left)
target_bottom_northing = 5982280.0
target_left_easting = 382938.0
pixel_size = 2.0

#raster_dir = f'/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Images_ESAR/Demmin_{band}_band_new'
#output_dir = f'/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Images_ESAR/Demmin_{band}_band_new_flipped'

raster_dir = f'/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Images_ESAR/Demmin_{band}_band_inc_ang'
output_dir = f'/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06/Images_ESAR/Demmin_{band}_band_inc_ang_flipped'

os.makedirs(output_dir, exist_ok=True)

for raster in os.listdir(raster_dir):
    if not raster.endswith('.dat'):
        continue
        
    path_raster = os.path.join(raster_dir, raster)
    path_out = os.path.join(output_dir, raster)
    
    with rasterio.open(path_raster) as src:
        # 1. Flip the array vertically so it isn't upside down in ENVI
        data = src.read(1)
        flipped_data = np.flipud(data)
        
        # 2. Shift the Origin by the height of the image
        # This moves the 'starting' point up so the 'end' point hits 5982280
        image_height_meters = src.height * pixel_size
        shifted_top_northing = target_bottom_northing + image_height_meters
        
        profile = src.profile.copy()
        new_transform = from_origin(target_left_easting, shifted_top_northing, pixel_size, pixel_size)
        
        profile.update({
            'driver': 'ENVI',
            'transform': new_transform,
            'height': flipped_data.shape[0],
            'width': flipped_data.shape[1]
        })

        # 3. Write and update the ENVI header
        with rasterio.open(path_out, 'w', **profile) as dst:
            dst.write(flipped_data, 1)
            
            # Map info now points to the SHIFTED top-left
            custom_tags = {
                'map_info': f'{{UTM, 1.0, 1.0, {target_left_easting}, {shifted_top_northing}, {pixel_size}, {pixel_size}, 33, North, WGS-84, units=Meters}}',
                'description': 'Height-shifted and vertically flipped for alignment'
            }
            dst.update_tags(ns='ENVI', **custom_tags)

    print(f"Shifted and saved: {path_out} (New Top: {shifted_top_northing})")
