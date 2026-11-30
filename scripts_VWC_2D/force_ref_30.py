from osgeo import gdal

def match_reference_raster(input_path, reference_path, output_path):
    # 1. Open the Reference Raster to get its properties
    ref_ds = gdal.Open(reference_path)
    if ref_ds is None: return
    
    # Get Projection
    ref_proj = ref_ds.GetProjection()
    # Get GeoTransform (Location)
    ref_gt = ref_ds.GetGeoTransform()
    # Get Dimensions
    ref_width = ref_ds.RasterXSize
    ref_height = ref_ds.RasterYSize
    
    # Calculate exact bounds from GeoTransform
    min_x = ref_gt[0]
    max_y = ref_gt[3]
    max_x = min_x + (ref_gt[1] * ref_width)
    min_y = max_y + (ref_gt[5] * ref_height)
    
    output_bounds = (min_x, min_y, max_x, max_y)

    # 2. Warp the Input Raster to match the Reference exactly
    options = gdal.WarpOptions(
        width=ref_width,
        height=ref_height,
        outputBounds=output_bounds, # Ensures exact overlap
        dstSRS=ref_proj,            # Ensures same projection
        resampleAlg=gdal.GRA_NearestNeighbour, # Use 'near' for integers
        outputType=gdal.GDT_Int16
    )
    
    gdal.Warp(output_path, input_path, options=options)
    print(f"Matched raster saved to: {output_path}")

# Usage: Make 'my_new_map.tif' match 'base_map.tif' exactly
match_reference_raster("/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_crop_map.tif", "/home/rossi/VWC/AGRISAR/SSM_combined_C_L/SSM_maps_30m_C_L_VV_20060607.tif", "/home/rossi/VWC/AGRISAR/selected_base_map/DEMMIN_crop_map_30m.tif")
