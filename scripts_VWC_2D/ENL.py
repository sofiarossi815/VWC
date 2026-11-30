import sys
import numpy as np
from osgeo import gdal

def calculate_enl(file_path):
    # Open the dataset
    ds = gdal.Open(file_path)
    if ds is None:
        print(f"Error: Could not open {file_path}")
        return

    band = ds.GetRasterBand(1)
    
    # Read array
    data = band.ReadAsArray().astype(float)
    
    # Filter out NoData (Background)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        valid_pixels = data[data != nodata]
    else:
        # If no nodata set, assume -9999 or 0 is nodata based on your previous scripts
        valid_pixels = data[data > 0.0000001] 

    if valid_pixels.size == 0:
        print("Error: No valid pixels found.")
        return

    # Calculate Stats
    mu = np.mean(valid_pixels)
    sigma = np.std(valid_pixels)
    
    # Calculate ENL
    # Formula: (Mean / StdDev)^2
    enl = (mu / sigma) ** 2
    
    print("-" * 30)
    print(f"File:   {file_path}")
    print(f"Pixels: {valid_pixels.size}")
    print(f"Mean:   {mu:.6f}")
    print(f"StdDev: {sigma:.6f}")
    print("-" * 30)
    print(f"ENL:    {enl:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python calculate_enl.py <image_file.dat>")
    else:
        calculate_enl(sys.argv[1])
