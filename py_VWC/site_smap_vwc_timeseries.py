#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SMAP Zonal Statistics - DCA Enhanced Version
Target: Extract SM, Quality Flag, Opacity, and VWC from DCA PM layers.
Structure: YYYY/MM/DD
"""

import os
import glob
import sys
import logging
from datetime import datetime, timedelta

import fiona
import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from shapely.geometry import shape, Point
from shapely.strtree import STRtree
from pyproj import Transformer

# =====================================================
# CONFIGURAZIONE
# =====================================================
GRID_SHP = "/ocean/processings/processing_sites/shapefiles_sites/Germany_Cologne_Rur/germany_rur_grid_9km.shp"

#GRID_SHP = "/ocean/processings/processing_sites/shapefiles_sites/Italy_Apulia/apulian_tavoliere_grid_9km.shp"


SMAP_DIR = "/ocean/queue/SMAPL3/nsidc_h5/"
SITO = 'Cologne'
OUT_CSV  = f"/ocean/work/data_SR/{SITO}/C_PM_SMAP_DCA_vwc_2018-2022.csv"

SAND_TIF = "/ocean/data/texture_250m/sand_250m_europe.tif"
#CLAY_TIF = "/home/roseto/Documenti/calibration/texture_output/clay_250m_europe.tif"

YEARS  = list(range(2021, 2022))
PERIOD = "PM"  # Forzato su PM per i layer DCA richiesti

# =====================================================
# LOGGING
# =====================================================
LOG_FILE = "C_PM_SMAP_DCA_extraction.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger()

# =====================================================
# CARICAMENTO GRIGLIA (SHP)
# =====================================================
with fiona.open(GRID_SHP, "r") as shp:
    polygons = [shape(feat["geometry"]) for feat in shp]
    cats     = [int(feat["properties"]["cat"]) for feat in shp]

logger.info(f"Caricata griglia con {len(polygons)} poligoni")
tree = STRtree(polygons)

# =====================================================
# SMAP HELPERS (DCA LAYERS)
# =====================================================
def find_smap_file(root, date):
    """Cerca file .h5 nel percorso root/YYYY/MM/DD/"""
    date_path = date.strftime("%Y/%m/%d")
    target_dir = os.path.join(root, date_path)

    if not os.path.isdir(target_dir):
        return None

    files = sorted(glob.glob(os.path.join(target_dir, "*.h5")))
    return files[0] if files else None

def read_smap_dca_data(smap_file):
    """Estrae i layer DCA specifici dal gruppo PM"""
    try:
        with h5py.File(smap_file, "r") as h5f:
            # Accesso al gruppo PM
            group_name = "Soil_Moisture_Retrieval_Data_PM"
            if group_name not in h5f:
                logger.warning(f"Gruppo {group_name} non trovato in {smap_file}")
                return None

            g = h5f[group_name]

            # Lettura Dataset
            lat  = np.array(g["latitude_pm"])
            lon  = np.array(g["longitude_pm"])
            sm   = np.array(g["soil_moisture_dca_pm"])
            qf   = np.array(g["retrieval_qual_flag_dca_pm"])
            vo   = np.array(g["vegetation_opacity_dca_pm"])
            vwc  = np.array(g["vegetation_water_content_pm"])

            # Maschera per escludere i fill values (-9999)
            mask = (lat != -9999) & (lon != -9999) & (sm != -9999)

            if not np.any(mask):
                return None

            return {
                "lon": lon[mask],
                "lat": lat[mask],
                "sm":  sm[mask],
                "qf":  qf[mask],
                "vo":  vo[mask],
                "vwc": vwc[mask]
            }
    except Exception as e:
        logger.error(f"Errore nella lettura di {smap_file}: {e}")
        return None

# =====================================================
# TEXTURE (ZONAL MEAN STATICA)
# =====================================================
def get_texture_means(tif_path, polygons, cats):
    with rasterio.open(tif_path) as src:
        data = src.read(1).astype("float32")
        nodata = src.nodata
        if nodata is not None:
            data[data == nodata] = np.nan

        # Rasterizzazione dei poligoni sulla maschera del TIF
        shapes = [(p.__geo_interface__, c) for p, c in zip(polygons, cats)]
        out_shape = (src.height, src.width)
        raster_cats = rasterize(shapes, out_shape=out_shape, transform=src.transform, fill=0, dtype="int32")

        means = {}
        for c in cats:
            vals = data[raster_cats == c]
            vals = vals[~np.isnan(vals)]
            means[c] = float(np.mean(vals)) if vals.size > 0 else np.nan
        return means

logger.info("Calcolo medie statiche Sand e Clay...")
sand_means = get_texture_means(SAND_TIF, polygons, cats)
#clay_means = get_texture_means(CLAY_TIF, polygons, cats)

# =====================================================
# COORDINATE TRANSFORM (WGS84 -> CRS della griglia)
# =====================================================
with rasterio.open(SAND_TIF) as ref:
    dst_crs = ref.crs
transformer = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)

# =====================================================
# LOOP PRINCIPALE
# =====================================================
results = []

for year in YEARS:
    curr_date = datetime(year, 1, 1)
    while curr_date.year == year:
        date_str = curr_date.strftime("%Y-%m-%d")

        smap_file = find_smap_file(SMAP_DIR, curr_date)
        if not smap_file:
            curr_date += timedelta(days=1)
            continue

        logger.info(f"Processando {date_str} | File: {os.path.basename(smap_file)}")

        data = read_smap_dca_data(smap_file)
        if data is None:
            print('no Data')
            curr_date += timedelta(days=1)
            continue

        # Trasforma coordinate SMAP
        x, y = transformer.transform(data["lon"], data["lat"])

        # Accumulatori per media spaziale per ogni poligono della griglia
        poly_data = {c: {"sm": [], "vo": [], "vwc": [], "qf": []} for c in cats}

        for xi, yi, smi, qfi, voi, vwci in zip(x, y, data["sm"], data["qf"], data["vo"], data["vwc"]):
            pt = Point(xi, yi)
            # Query spaziale rapida
            for idx in tree.query(pt):
                if polygons[idx].contains(pt):
                    c = cats[idx]
                    poly_data[c]["sm"].append(smi)
                    poly_data[c]["vo"].append(voi)
                    poly_data[c]["vwc"].append(vwci)
                    poly_data[c]["qf"].append(qfi)
                    break

        # Calcola medie e salva
        for c in cats:
            if not poly_data[c]["sm"]:
                continue

            results.append({
                "cat": c,
                "smap_date": date_str,
                "SM_dca": np.mean(poly_data[c]["sm"]),
                "QF_dca": int(np.max(poly_data[c]["qf"])),
                "VO_dca": np.mean(poly_data[c]["vo"]),
                "VWC":    np.mean(poly_data[c]["vwc"])
                #"sand":   sand_means[c],
                #"clay":   clay_means[c]
            })

        curr_date += timedelta(days=1)

# =====================================================
# SALVATAGGIO FINALE
# =====================================================
if results:
    df = pd.DataFrame(results)
    df.to_csv(OUT_CSV, index=False)
    logger.info(f"Finito! Salvate {len(df)} righe in {OUT_CSV}")
else:
    logger.warning("Nessun dato estratto. Controlla i percorsi e i flag di qualità.")
