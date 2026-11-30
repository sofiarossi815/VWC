import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np

# Ricordati di inserire il nome reale del tuo file maschera in input
path_mask_in = '/home/rossi/VWC/AGRISAR/selected_base_map/border_mask.tif'
path_ref = '/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_field_id_map_30m.tif'
path_mask_out = '/home/rossi/VWC/AGRISAR/selected_base_map/border_mask_30m.tif'

# 1. Leggiamo i metadati del riferimento (quello a 30m)
with rasterio.open(path_ref) as ref:
    ref_meta = ref.meta.copy()
    out_shape = (ref.height, ref.width)

# 2. Riproiettiamo usando gli array Numpy
with rasterio.open(path_mask_in) as src:
    src_array = src.read(1)
    dst_array = np.zeros(out_shape, dtype=src_array.dtype)

    # GESTIONE ERRORE CRS: Se src.crs è None, forziamo il CRS di ref_meta
    source_crs = src.crs if src.crs else ref_meta['crs']

    reproject(
        source=src_array,
        destination=dst_array,
        src_transform=src.transform,
        src_crs=source_crs,  # Usiamo la variabile sicura
        dst_transform=ref_meta['transform'],
        dst_crs=ref_meta['crs'],
        resampling=Resampling.nearest
    )

# 3. Aggiorniamo i metadati e salviamo
ref_meta.update(dtype=dst_array.dtype, nodata=0)

with rasterio.open(path_mask_out, 'w', **ref_meta) as dst:
    dst.write(dst_array, 1)

print("Valori unici nel nuovo raster a 30m:", np.unique(dst_array))
print(f"Dimensioni del nuovo raster: {dst_array.shape}")
