import os
import re
from datetime import datetime
import geopandas as gpd
import pandas as pd
import fiona
import rasterio
from rasterio import features
import numpy as np
from shapely.geometry import box
from shapely.validation import make_valid
from rasterstats import zonal_stats
from rasterio.enums import ColorInterp
from rasterio.features import rasterize
import matplotlib.pyplot as plt

############################################
# -------------- FUNCTIONS ----------------
############################################

def rasterize_func(gdf, output_raster_path, feature, transform, raster_crs, out_shape,
                   all_touched=False):
    """
    Rasterizza gdf[feature] sulla griglia del raster di riferimento.
    Riproietta le geometrie nel CRS del raster e controlla la sovrapposizione.
    """
    if gdf.crs is None:
        raise ValueError(f'{os.path.basename(output_raster_path)}: lo shapefile non ha CRS '
                         f'(assegnalo con set_crs prima di rasterizzare)')

    # 1) Stesso CRS del raster di riferimento
    if gdf.crs != raster_crs:
        gdf = gdf.to_crs(raster_crs)

    # 2) Geometrie valide e non vuote
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf['geometry'] = gdf.geometry.apply(make_valid)

    # 3) Controllo sovrapposizione con l'estensione del raster
    rast_bounds = rasterio.transform.array_bounds(out_shape[0], out_shape[1], transform)
    # array_bounds restituisce (west, south, east, north) = (minx, miny, maxx, maxy)
    rast_box = box(*rast_bounds)
    n_dentro = gdf.intersects(rast_box).sum()
    if n_dentro == 0:
        print(f'ATTENZIONE {os.path.basename(output_raster_path)}: nessun poligono '
              f'ricade nel raster di riferimento\n'
              f'  bounds shp   : {gdf.total_bounds}\n'
              f'  bounds raster: {rast_box.bounds}')

    shapes = [(geom, int(value)) for geom, value in zip(gdf.geometry, gdf[feature])]

    rasterized = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        all_touched=all_touched,
        dtype='int32'
    )

    n_pix = np.count_nonzero(rasterized)
    n_id = len(np.unique(rasterized[rasterized > 0]))
    print(f'{os.path.basename(output_raster_path)}: poligoni nel raster {n_dentro}/{len(gdf)} | '
          f'pixel != 0: {n_pix} | ID presenti: {n_id}')
    if n_id < n_dentro:
        print(f'  ATTENZIONE: {n_dentro - n_id} campi non hanno pixel '
              f'(troppo piccoli rispetto al pixel? prova all_touched=True)')

    # Save output raster
    with rasterio.open(
        output_raster_path,
        'w',
        driver='GTiff',
        height=out_shape[0],
        width=out_shape[1],
        count=1,
        dtype='int32',
        crs=raster_crs,
        transform=transform,
        nodata=0,
        compress='lzw'
    ) as dst:
        dst.write(rasterized, 1)


def esu_per_anno(df_ESU, campi, anno):
    """
    Filtra le ESU per l'anno, aggiunge la colonna DATA (da anno + DOY)
    e la colonna RASTER_ID del campo in cui ricade ciascuna ESU.
    """
    # 1) Filtro per anno (cast a int per sicurezza: la colonna può essere str)
    esu = df_ESU[pd.to_numeric(df_ESU['year'], errors='coerce') == anno].copy()
    if esu.empty:
        print(f'[{anno}] Nessuna ESU per questo anno')
        return esu

    # 2) Data da anno + DOY  (formato %Y%j -> es. 2023125)
    doy = pd.to_numeric(esu['doy_campai'], errors='coerce').astype('Int64')
    esu['DATA'] = pd.to_datetime(
        anno * 1000 + doy, format='%Y%j', errors='coerce'
    ).dt.strftime('%Y-%m-%d')   # stringa: lo shapefile non gestisce bene i datetime

    n_bad_doy = esu['DATA'].isna().sum()
    if n_bad_doy:
        print(f'[{anno}] ATTENZIONE: {n_bad_doy} ESU con DOY non valido')

    # 3) Stesso CRS dei campi
    if esu.crs != campi.crs:
        esu = esu.to_crs(campi.crs)

    # 4) Spatial join punto-in-poligono
    campi_join = campi[['RASTER_ID', 'geometry']].copy()
    campi_join['geometry'] = campi_join.geometry.apply(make_valid)

    esu = gpd.sjoin(esu, campi_join, how='left', predicate='within')

    # Se i poligoni si sovrappongono una ESU può comparire più volte
    dup = esu.index.duplicated(keep='first')
    if dup.any():
        print(f'[{anno}] ATTENZIONE: {dup.sum()} ESU ricadono in più campi '
              f'(tengo il primo): {esu.loc[dup, "ESU_ID"].tolist()}')
    esu = esu[~dup].drop(columns='index_right')

    # ESU fuori da tutti i campi -> RASTER_ID = 0 (come il fill del raster)
    fuori = esu['RASTER_ID'].isna()
    if fuori.any():
        print(f'[{anno}] ATTENZIONE: {fuori.sum()} ESU fuori dai campi: '
              f'{esu.loc[fuori, "ESU_ID"].tolist()}')
    esu['RASTER_ID'] = esu['RASTER_ID'].fillna(0).astype('int32')

    print(f'[{anno}] ESU: {len(esu)} | in campo: {(~fuori).sum()} | fuori: {fuori.sum()}')
    return esu


def media_esu_per_campo(esu, campi):
    """
    Media di VWC per (DATA, RASTER_ID), con la geometria del campo.
    Le ESU fuori dai campi (RASTER_ID = 0) sono escluse.
    """
    avg = (
        esu[esu['RASTER_ID'] > 0]
        .groupby(['DATA', 'RASTER_ID'], as_index=False)
        .agg(VWC_mean=('VWC_kg_m2', 'mean'),
             VWC_std=('VWC_kg_m2', 'std'),
             N_ESU=('ESU_ID', 'count'),
             crop=('crop', 'first'))
    )
    avg = campi[['RASTER_ID', 'geometry']].merge(avg, on='RASTER_ID', how='inner')
    return gpd.GeoDataFrame(avg, geometry='geometry', crs=campi.crs)


############################################
# ------- DIZIONARIO COLTURE IT -> EN -------
############################################
# Chiavi già normalizzate (maiuscolo, spazi singoli, senza '?' finale):
# vedi normalizza_coltura()
CROP_IT_EN = {
    # Cereali
    'GRANO DURO':               'DURUM WHEAT',
    'G.DURO':                   'DURUM WHEAT',
    'GRANO TENERO':             'SOFT WHEAT',
    'G.TENERO':                 'SOFT WHEAT',
    'GRANO TENERO FORAGGERO':   'FORAGE SOFT WHEAT',
    'GRANO DA SEME':            'SEED WHEAT',
    'FARRO':                    'EMMER',
    'FARRO SPELTA':             'SPELT',
    'ORZO':                     'BARLEY',
    'MAIS':                     'MAIZE',
    'MAIS PASTONE':             'MAIZE EARLAGE',
    'SORGO':                    'SORGHUM',
    'SORGO CER':                'GRAIN SORGHUM',
    'SORGO GRANELLA':           'GRAIN SORGHUM',
    'RISO':                     'RICE',
    'RISAIA':                   'RICE',
    # Leguminose
    'SOIA':                     'SOYBEAN',
    'SOIA GRANELLA':            'SOYBEAN GRAIN',
    'SOIA TRINCIATO':           'SOYBEAN SILAGE',
    'FAVINO':                   'FABA BEAN',
    'FAVINO DA SEME':           'FABA BEAN SEED',
    'FAVINO GRANELLA':          'FABA BEAN GRAIN',
    'PISELLO':                  'PEA',
    'PISELLO DA SEME':          'SEED PEA',
    'PISELLO PROTEICO':         'PROTEIN PEA',
    'FAGIOLO SECCO':            'DRY BEAN',
    'ARACHIDE':                 'PEANUT',
    'MEDICA':                   'ALFALFA',      # tutte le "MEDICA <anno>" -> vedi sotto
    # Oleaginose / industriali
    'GIRASOLE':                 'SUNFLOWER',
    'COLZA':                    'RAPESEED',
    'BRASSICA':                 'BRASSICA',
    'BRASSICA CARINATA':        'ETHIOPIAN MUSTARD',
    'COTONE':                   'COTTON',
    'POMODORO':                 'TOMATO',
    # Foraggere / prati
    'MIX FORAGGERO':            'FORAGE MIX',
    'MIX FORAGGERO/SORGO':      'FORAGE MIX/SORGHUM',
    'PRATO FIORITO':            'FLOWER MEADOW',
    'PRATO POLIENNALE':         'PERENNIAL GRASSLAND',
    'SOVESCIO(FAVINO)':         'GREEN MANURE (FABA BEAN)',
    # Arboree
    'FRUTTETO':                 'ORCHARD',
    'FRUTTETO N.I.':            'ORCHARD',
    'MELO':                     'APPLE',
    'MELA':                     'APPLE',
    'PERO':                     'PEAR',
    'PERA':                     'PEAR',
    'ALBERATURA NESTLÈ':        'TREE ROW',
    # Prove / altro
    'PROVE SPERIMENTALI':       'EXPERIMENTAL TRIAL',
    'B.F. TRIAL GT':            'EXPERIMENTAL TRIAL',
    'ESA-PRIN':                 'EXPERIMENTAL TRIAL',
    'PROVA CECE-SOIA':          'CHICKPEA-SOYBEAN TRIAL',
    'SET ASIDE':                'SET ASIDE',
    'DA DECIDERE':              'UNDEFINED',
    'DA DECIDERE - PICCOLI FRUTTI': 'SMALL FRUITS',
    'NON INSERITA':             'NO DATA',
}


def normalizza_coltura(x):
    """Uniforma la scrittura: maiuscolo, spazi singoli, refusi e varianti note."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = re.sub(r'\s+', ' ', str(x)).strip().upper()
    s = s.rstrip('?').strip()                          # 'PERA ?' -> 'PERA'
    s = s.replace('FORAGGGERO', 'FORAGGERO')           # refuso
    s = s.replace('MIX-FORAGGERO', 'MIX FORAGGERO')
    s = re.sub(r'^MEDICA\b.*', 'MEDICA', s)            # 'MEDICA 2019', 'Medica 23' -> 'MEDICA'
    return s


def traduci_coltura(serie, anno=None):
    """Restituisce la Serie tradotta in inglese; segnala le colture non presenti nel dizionario."""
    norm = serie.apply(normalizza_coltura)
    crop = norm.map(CROP_IT_EN)
    mancanti = sorted(set(serie[crop.isna() & norm.notna()].astype(str)))
    if mancanti:
        print(f'[{anno}] ATTENZIONE: colture non nel dizionario -> {mancanti}')
    return crop.fillna('NO DATA')


############################################
# ----------------- INPUTS -----------------
############################################

ANNI = [2021, 2022, 2023, 2024, 2025]
dir_shp = '/home/rossi/VWC/JDS/piani_colturali_JDS/'
df_ESU = gpd.read_file('/home/rossi/VWC/JDS/piani_colturali_JDS/ESU/ESU.shp')
print(df_ESU.columns)

# raster di riferimento
with rasterio.open('/home/rossi/mnt/hav/soil/work/data_SR/JDS/S1_clipped_D95/clipped_VHVV_20251201.tif') as src:
    meta = src.meta.copy()
    transform = src.transform
    out_shape = (src.height, src.width)
    raster_crs = src.crs
print('CRS raster di riferimento:', raster_crs)


############################################
# ----------------- OUTPUTS -----------------
############################################
dir_out_shp = '/home/rossi/mnt/hav/soil/work/data_SR/JDS/shapefiles/'
os.makedirs(dir_out_shp, exist_ok=True)
dir_out_rast = '/home/rossi/mnt/hav/soil/work/data_SR/JDS/rasters/'
os.makedirs(dir_out_rast, exist_ok=True)


############################################
# -------------- PROCESSING ----------------
############################################

lista_esu = []
df_crops = []
for ANNO in ANNI:
    if ANNO == 2021 or ANNO == 2022:
        filename_shp_in = f'bf_jol_pianocolt_{ANNO}_1r.shp'
    elif ANNO == 2023 or ANNO == 2025:
        filename_shp_in = f'piano_colturale_{ANNO}.shp'
    else:
        filename_shp_in = f'Piano_colturale_{ANNO}.shp'
    filename_shp = f'landuse_upd_{ANNO}.shp'
    filename_rast = f'landuse_upd_{ANNO}.tif'
    filename_esu = f'ESU_{ANNO}.shp'

    total_df = gpd.read_file(os.path.join(dir_shp, str(ANNO), filename_shp_in))
    print(f'\n[{ANNO}] {filename_shp_in} | CRS: {total_df.crs} | campi: {len(total_df)}')

    # Aggiungo l'ID (indice ripartito da 0 per sicurezza)
    total_df = total_df.reset_index(drop=True)
    total_df['RASTER_ID'] = total_df.index + 1

    # Coltura tradotta in inglese
    total_df['CROP'] = traduci_coltura(total_df['coltura'], ANNO)

    # Tabella di controllo: coltura originale -> CROP, con numero di campi
    tab = (total_df.groupby(['coltura', 'CROP'], dropna=False)
                   .size().reset_index(name='n_campi'))
    tab.insert(0, 'ANNO', ANNO)
    df_crops.append(tab)


    # --- ESU dell'anno con data e RASTER_ID del campo ---
    esu_anno = esu_per_anno(df_ESU, total_df, ANNO)

    if not esu_anno.empty:
        esu_anno['VWC_kg_m2'] = pd.to_numeric(esu_anno['VWC_kg_m2'], errors='coerce')
        esu_anno.to_file(os.path.join(dir_out_shp, filename_esu))
        lista_esu.append(esu_anno)

        esu_anno_avg = media_esu_per_campo(esu_anno, total_df)
        esu_anno_avg.to_file(os.path.join(dir_out_shp, f'test_{filename_esu}'))

    # --- Rasterizzazione dei campi sulla griglia S1 ---
    rasterize_func(total_df, os.path.join(dir_out_rast, filename_rast), 'RASTER_ID',
                   transform, raster_crs, out_shape)
    total_df.to_file(os.path.join(dir_out_shp, filename_shp))
df_crops = pd.concat(df_crops, ignore_index=True)
df_crops.to_excel(os.path.join(dir_out_shp, 'crops_all_years.xlsx'), index=False)
# Tutte le ESU di tutti gli anni in un'unica tabella
if lista_esu:
    esu_all = pd.concat(lista_esu, ignore_index=True)
    esu_all.drop(columns='geometry').to_csv(
        os.path.join(dir_out_shp, 'ESU_all_years.csv'), index=False
    )
