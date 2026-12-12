"""
Ritaglia sul bacino del Rur (shapefile rur_ezg_wgs84_d) le mappe VWC a 250 m
('250m_sm_avg' e '250m_sm_std') registrate nel DB (tabella VWC_clipped) e le salva,
per tutti gli anni, in una cartella comune per orbita:

    {OUT_DIR}/{SENS}_{ORBITA}{TRACK}_{bpp}/VWC_250m_sm_avg_YYYYMMDD.tif
                                          /VWC_250m_sm_std_YYYYMMDD.tif

Ritaglia anche le medie annuali/stagionali di postproc_VWC.py (non sono nel DB), con
gli stessi nomi file, in cartelle parallele a OUT_DIR:

    AVG_YEAR_DIR  (medie per anno)       -> OUT_AVG_YEAR_DIR
    AVG_GLOB_DIR  (medie 2016-2025)      -> OUT_AVG_GLOB_DIR

I valori non vengono modificati: solo ritaglio (crop all'estensione del bacino)
e mascheramento dei pixel fuori dal poligono con il nodata del raster (NaN se assente).
Pixel parzialmente dentro il bordo: all_touched=True (tenuti).
"""
import os
import re
import sqlite3

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SHP = "/home/rossi/mnt/ocean/processings/processing_sites/shapefiles_sites/Germany_Cologne_Rur/rur_ezg_wgs84_d.shp"

SITO = "Cologne"
SENS = "S1"
RONs = ["D37", "A88", "D139"]
ANNI = list(range(2015, 2026))
bpp = 0.12
V = 18
TYPES = ["250m_sm_avg", "250m_sm_std"]
ALL_TOUCHED = True

OUT_ROOT = "/home/rossi/mnt/hav/soil/work/data_SR/VWC"
OUT_DIR = f"{OUT_ROOT}/output_VWC_V{V}_250m_Rur/{SITO}"

# medie annuali/stagionali scritte da postproc_VWC.py
AVG_YEAR_DIR = f"/home/rossi/output_VWC_V{V}_avg_250m/{SITO}"
AVG_GLOB_DIR = f"/home/rossi/output_VWC_V{V}_avg_250m_2016-2025/{SITO}"
OUT_AVG_YEAR_DIR = f"{OUT_ROOT}/output_VWC_V{V}_avg_250m_Rur/{SITO}"
OUT_AVG_GLOB_DIR = f"{OUT_ROOT}/output_VWC_V{V}_avg_250m_2016-2025_Rur/{SITO}"

############################################
# ---------------- LOOP --------------------
############################################
def clip_raster(fp, out_fp, shapes, shp_crs):
    """Ritaglia fp sui poligoni (stesso CRS, nessuna riproiezione) e salva in out_fp."""
    with rasterio.open(fp) as src:
        if src.crs != shp_crs:
            raise ValueError(f"CRS diverso: raster {src.crs} vs shapefile {shp_crs} ({fp})")
        nodata = src.nodata
        if nodata is None and np.issubdtype(np.dtype(src.dtypes[0]), np.floating):
            nodata = np.nan
        out_img, out_transform = mask(src, shapes, crop=True, nodata=nodata,
                                      all_touched=ALL_TOUCHED)
        profile = src.profile.copy()
        profile.update(height=out_img.shape[1], width=out_img.shape[2],
                       transform=out_transform, nodata=nodata, compress="lzw")
        tags = src.tags()

    with rasterio.open(out_fp, "w", **profile) as dst:
        dst.write(out_img)
        dst.update_tags(**tags)


basin = gpd.read_file(SHP)
shapes = basin.geometry.tolist()   # nessuna riproiezione: shapefile e mappe sono in WGS84
conn = sqlite3.connect(DB_NAME)

query = f'''
    SELECT DISTINCT date, year, type, filepath
    FROM VWC_clipped
    WHERE site = ? AND orbit = ? AND track = ? AND bpp = ? AND sens = ? AND vers = ?
      AND type IN ({",".join("?" * len(TYPES))})
      AND year IN ({",".join("?" * len(ANNI))})
    ORDER BY date ASC
'''

for RON in RONs:
    ORBITA, TRACK = re.match(r"([AD])(\d+)", RON).groups()
    out_dir = os.path.join(OUT_DIR, f"{SENS}_{ORBITA}{TRACK}_{bpp}")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_sql_query(query, conn,
                           params=[SITO, ORBITA, TRACK, bpp, SENS, V, *TYPES, *ANNI])
    print(f"{RON}: {len(df)} mappe -> {out_dir}")
    if df.empty:
        continue

    n_ok, n_miss = 0, 0
    for fp in df["filepath"]:
        if not os.path.exists(fp):
            print(f"  [MISSING] {fp}")
            n_miss += 1
            continue
        clip_raster(fp, os.path.join(out_dir, os.path.basename(fp)), shapes, basin.crs)
        n_ok += 1

    print(f"  salvate {n_ok}, mancanti {n_miss}")

conn.close()

# --- Medie annuali/stagionali (per anno e 2016-2025), solo le orbite in RONs ---
for in_dir, out_dir in [(AVG_YEAR_DIR, OUT_AVG_YEAR_DIR), (AVG_GLOB_DIR, OUT_AVG_GLOB_DIR)]:
    os.makedirs(out_dir, exist_ok=True)
    tags_orb = tuple(f"_{SENS}_{RON}_{bpp}_" for RON in RONs)
    files = sorted(f for f in os.listdir(in_dir)
                   if f.endswith(".tif") and any(t in f for t in tags_orb))
    print(f"{in_dir}: {len(files)} mappe -> {out_dir}")
    for f in files:
        clip_raster(os.path.join(in_dir, f), os.path.join(out_dir, f), shapes, basin.crs)
