import pandas as pd
import geopandas as gpd
import numpy as np
import zipfile
import os
import matplotlib.pyplot as plt


for ANNO in [2021,2022,2023,2024,2025]:
    shape_dir = f"/ocean/work/data_SR/Cologne/shapefiles/landuse_upd_{ANNO}.shp"
    crop_shp = gpd.read_file(shape_dir)
    count_crop = crop_shp['CROP'].value_counts()
    print(count_crop)
    def autopct_format(values, threshold=10):
        def my_format(pct):
            if pct < threshold:
                return ''  # Nasconde l'etichetta per spicchi sotto soglia
            total = sum(values)
            val = int(round(pct * total / 100.0))
            return '{:.1f}%\n({v:d})'.format(pct, v=val)
        return my_format

    # Separa i valori sopra e sotto soglia
    threshold = 3
    total = sum(count_crop)
    labels = [label if (val/total*100) >= threshold else ''
          for label, val in zip(count_crop.index, count_crop)]
    plt.figure()
    plt.pie(count_crop, labels=labels, autopct=autopct_format(count_crop, threshold=threshold),
            textprops={'fontsize': 14}, pctdistance=0.85, labeldistance=1.1)
    plt.title(f'Percentage of field cultivated with the main crops {ANNO}', fontsize = 18, fontweight = 'bold')
    plt.show()

    plt.figure()
    plt.hist(crop_shp['AREA_HA'].values, 200)
    plt.xticks(fontsize=14, fontweight = 'bold')
    plt.yticks(fontsize=14, fontweight = 'bold')
    plt.xlim([0, 20])
    plt.xlabel('Area [ha]', fontsize = 16, fontweight = 'bold')
    plt.axvline(x=crop_shp['AREA_HA'].mean(), color='red', linestyle='--', linewidth=2, label = f"Area Media = {crop_shp['AREA_HA'].mean():.2f} ")
    plt.ylabel('Count', fontsize = 16, fontweight = 'bold')
    plt.legend(fontsize = 14)
    plt.title(f'Area of the fields {ANNO}', fontsize = 18, fontweight = 'bold')
    #plt.show()
    for crop in ['Spring soft wheat', 'Winter soft wheat', 'Sugar beet', 'Winter barley']:
        crop_shp_filt = crop_shp[crop_shp['CROP']==crop]
        plt.figure()
        plt.hist(crop_shp_filt['AREA_HA'].values, 200)
        plt.xticks(fontsize=14, fontweight = 'bold')
        plt.yticks(fontsize=14, fontweight = 'bold')
        plt.xlim([0, 20])
        plt.xlabel('Area [ha]', fontsize = 16, fontweight = 'bold')
        plt.axvline(x=crop_shp_filt['AREA_HA'].mean(), color='red', linestyle='--', linewidth=2, label = f"Area Media = {crop_shp_filt['AREA_HA'].mean():.2f}\n N fields = {crop_shp_filt.shape[0]:.0f}")
        plt.ylabel('Count', fontsize = 16, fontweight = 'bold')
        plt.legend(fontsize = 14)
        plt.title(f'Area of the {crop.lower()} fields {ANNO}', fontsize = 18, fontweight = 'bold')
        plt.show()

