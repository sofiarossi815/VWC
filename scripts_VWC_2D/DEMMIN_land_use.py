import geopandas as gpd
import pandas as pd
import rasterio
from rasterio import features


DEMMIN_df = gpd.read_file('/home/rossi/VWC/AGRISAR/selected_base_map/Goermin_selected.shp')

print(DEMMIN_df)

crops = DEMMIN_df['KULTURART'].unique()

crop_map = {'440':'barley',
            '430':'barley',
            '450':'barley',    
            '130':'rape',
            '140':'rape',
            '110':'rape',                        
            '101':'rape',
            '103':'rape',
            '292':'wheat',
            '230':'wheat',
            '310':'wheat',
            '291':'wheat',
            '391':'wheat',
            '250':'wheat',
            '160':'wheat',
            '221':'wheat',
            '222':'maize',
            '102':'beet',
            '460':'beet',
            '280':'not cultivated'}
                        
DEMMIN_df['crop'] = DEMMIN_df['SCHLAG'].map(crop_map)

crop_to_id = {
    'barley': 1,
    'rape': 2,
    'wheat': 3,
    'beet': 4,
    'maize': 5,
    'not cultivated':6
}

# Apply the mapping to your English crop column
DEMMIN_df['CROP_ID'] = DEMMIN_df['crop'].map(crop_to_id).fillna(0).astype(int)


with rasterio.open('/home/rossi/VWC/AGRISAR/run_22012026/VWC_outputs_end/VWC_maps_10m_C_VV_20060419.tif') as ref:
    meta = ref.meta.copy()
    ref_transform = ref.transform
    ref_width = ref.width
    ref_height = ref.height
    ref_crs = ref.crs

if DEMMIN_df.crs != ref_crs:
    DEMMIN_df = DEMMIN_df.to_crs(ref_crs)

# 3. Create a generator of (geometry, value) pairs
# Using the CROP_ID column we created earlier
shapes = ((geom, value) for geom, value in zip(DEMMIN_df.geometry, DEMMIN_df.CROP_ID))

# 4. Burn the shapes into a numpy array using the reference metadata
crop_raster = features.rasterize(
    shapes=shapes,
    out_shape=(ref_height, ref_width),
    transform=ref_transform,
    fill=0,
    all_touched=True,
    dtype='uint16'
)

# 5. Save the output using the reference's metadata
meta.update(dtype='uint16', count=1, nodata=0)

with rasterio.open('/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_crop_map.tif', 'w', **meta) as dst:
    dst.write(crop_raster, 1)
DEMMIN_df['SCHLAG_INT'] = pd.to_numeric(DEMMIN_df['SCHLAG'], errors='coerce').fillna(0).astype(int)
shapes = ((geom, value) for geom, value in zip(DEMMIN_df.geometry, DEMMIN_df.SCHLAG_INT))

# 4. Burn the shapes into a numpy array using the reference metadata
crop_raster = features.rasterize(
    shapes=shapes,
    out_shape=(ref_height, ref_width),
    transform=ref_transform,
    fill=0,
    all_touched=True,
    dtype='uint16'
)

# 5. Save the output using the reference's metadata
meta.update(dtype='uint16', count=1, nodata=0)

with rasterio.open('/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_field_id_map.tif', 'w', **meta) as dst:
    dst.write(crop_raster, 1)


