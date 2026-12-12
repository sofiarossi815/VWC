import os, json
import re
import sys
import time
import logging
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
from scripts_VWC_2D.Mironov import mv2alpha_Mir
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
import sqlite3
import geopandas as gpd
import statistics
from affine import Affine
import rioxarray
from utils_SQLite_quaries import *
from utils_VWC_calc import *
from utils_phentracking import *
from utils_postprocess import *
from shapely.geometry import box
from distinctipy import distinctipy
from pathlib import Path
'''
Funzioni per la lettura e scrittura di raster, stack, dataframe ecc..
'''


'''
Funzione per l'apertura di un raster a partire dal suo path assoluto
'''
def open_raster(raster_path):
    fallback_nodata=-9999
    with rasterio.open(raster_path) as src:
        raster = src.read(1).astype('float32')
        nodata = src.nodata if src.nodata is not None else fallback_nodata
        raster[raster == nodata] = np.nan
    return raster


_CROP_GRID_CACHE = {}   # (raster campi, griglia) -> (indici sulla griglia, purezza): stesso risultato per ogni RON/bpp


def _purity_block(fine, coarse, ids, f_tr, c_tr, f_crs, c_crs):
    """
    Purezza vettoriale quando la griglia grossa è un multiplo intero k della fine con la stessa origine
    (250 m = 3x3 a 100 m) e nessuna rotazione: per ogni pixel grosso, quota dei sottopixel interni al raster
    fine uguali al suo indice. Equivale a Resampling.average dell'indicatore del campo (bordi compresi:
    la media è sui soli sottopixel presenti). Ritorna None se le griglie non sono allineate a blocchi.
    """
    if c_crs != f_crs or f_tr.b != 0 or f_tr.d != 0 or c_tr.b != 0 or c_tr.d != 0:
        return None
    kx, ky = c_tr.a / f_tr.a, c_tr.e / f_tr.e
    k = int(round(kx))
    if k < 1 or abs(kx - k) > 1e-6 or abs(ky - k) > 1e-6:
        return None
    ox, oy = (c_tr.c - f_tr.c) / f_tr.a, (c_tr.f - f_tr.f) / f_tr.e
    if abs(ox) > 1e-6 or abs(oy) > 1e-6:
        return None
    H, W = coarse.shape
    pad = np.zeros((H * k, W * k), np.int32)
    inside = np.zeros((H * k, W * k), bool)
    h, w = min(fine.shape[0], H * k), min(fine.shape[1], W * k)
    pad[:h, :w] = fine[:h, :w]
    inside[:h, :w] = True
    blocks = pad.reshape(H, k, W, k)
    same = (blocks == coarse[:, None, :, None]).sum(axis=(1, 3))
    n_in = inside.reshape(H, k, W, k).sum(axis=(1, 3))
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = np.where(n_in > 0, same / n_in, np.nan)
    sel = coarse > 0
    d = pd.DataFrame({'id': coarse[sel], 'frac': frac[sel]})
    g = d.groupby('id')['frac'].agg(['size', 'mean', 'min'])
    n_fine = pd.Series(np.bincount(fine.ravel()) if fine.size else [], dtype='int64')
    info = pd.DataFrame({'id': ids})
    info['n_pixels_fine'] = info['id'].map(n_fine).fillna(0).astype(int)
    info['n_pixels'] = info['id'].map(g['size']).fillna(0).astype(int)
    info['purezza_media'] = info['id'].map(g['mean']).astype(float)
    info['purezza_min'] = info['id'].map(g['min']).astype(float)
    return info


def crop_raster_to_grid(crop_raster_path, ref_path):
    """
    Porta il raster degli indici dei campi sulla griglia di ref_path (es. VWC a 250 m)
    con nearest neighbour. Sulla griglia 250 m (passo 3 volte quello a 100 m, stessa origine)
    ogni pixel grosso prende l'indice del suo sottopixel centrale.
    Se le griglie coincidono il raster è restituito com'è (come open_raster).

    Ritorna: (raster con NaN fuori dai campi, DataFrame per campo con
              id, n_pixels_fine, n_pixels, purezza_media, purezza_min)
    purezza = quota dei sottopixel del pixel grosso che appartengono al campo
              (1 = pixel tutto dentro il campo; a 100 m vale sempre 1).
    """
    from rasterio.warp import reproject
    with rasterio.open(crop_raster_path) as src:
        fine = src.read(1).astype('float32')
        f_tr, f_crs, nodata = src.transform, src.crs, src.nodata
    if nodata is not None:
        fine[fine == nodata] = np.nan
    fine = np.where(np.isfinite(fine), fine, 0).astype(np.int32)
    with rasterio.open(ref_path) as ref:
        c_tr, c_crs, c_shape = ref.transform, ref.crs, (ref.height, ref.width)

    ids = np.unique(fine)
    ids = ids[ids != 0]
    if c_shape == fine.shape and c_tr.almost_equals(f_tr) and c_crs == f_crs:
        n = [int((fine == i).sum()) for i in ids]
        info = pd.DataFrame({'id': ids, 'n_pixels_fine': n, 'n_pixels': n,
                             'purezza_media': 1.0, 'purezza_min': 1.0})
        return np.where(fine == 0, np.nan, fine).astype('float32'), info

    key = (os.path.abspath(crop_raster_path), tuple(c_tr), c_shape, str(c_crs))
    if key in _CROP_GRID_CACHE:
        coarse_out, info = _CROP_GRID_CACHE[key]
        return coarse_out.copy(), info.copy()

    coarse = np.zeros(c_shape, np.int32)
    reproject(fine, coarse, src_transform=f_tr, src_crs=f_crs, dst_transform=c_tr, dst_crs=c_crs,
              resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)

    info = _purity_block(fine, coarse, ids, f_tr, c_tr, f_crs, c_crs)
    if info is not None:
        persi = info.loc[info['n_pixels'] == 0, 'id'].tolist()
        print(f"Indici dei campi ricampionati (nearest) su {c_shape}: {len(ids) - len(persi)}/{len(ids)} campi "
              f"con almeno un pixel, purezza media {info['purezza_media'].mean():.2f}"
              + (f"; senza pixel {len(persi)} campi (es. {persi[:10]})" if persi else ""))
        coarse_out = np.where(coarse == 0, np.nan, coarse).astype('float32')
        _CROP_GRID_CACHE[key] = (coarse_out, info)
        return coarse_out.copy(), info.copy()

    # Griglie non allineate a blocchi interi: calcolo campo per campo (lento con molti campi)
    rows = []
    for i in ids:
        sel = coarse == i
        frac = np.zeros(c_shape, np.float32)
        if sel.any():
            # quota del pixel grosso occupata dal campo i (media dell'indicatore sui sottopixel)
            reproject((fine == i).astype(np.float32), frac, src_transform=f_tr, src_crs=f_crs,
                      dst_transform=c_tr, dst_crs=c_crs, resampling=Resampling.average)
        rows.append({'id': i, 'n_pixels_fine': int((fine == i).sum()), 'n_pixels': int(sel.sum()),
                     'purezza_media': float(frac[sel].mean()) if sel.any() else np.nan,
                     'purezza_min': float(frac[sel].min()) if sel.any() else np.nan})
    info = pd.DataFrame(rows)
    persi = info.loc[info['n_pixels'] == 0, 'id'].tolist()
    print(f"Indici dei campi ricampionati (nearest) su {c_shape}: {len(ids) - len(persi)}/{len(ids)} campi "
          f"con almeno un pixel, purezza media {info['purezza_media'].mean():.2f}"
          + (f"; senza pixel {len(persi)} campi (es. {persi[:10]})" if persi else ""))
    return np.where(coarse == 0, np.nan, coarse).astype('float32'), info

def add_purity(df, key_col, pix, key_to_id=None):
    """
    Aggiunge a df (coppie SAR - in situ per campo) la purezza dei pixel del campo sulla griglia
    del VWC (file _pixels_ di crop_raster_to_grid o del poligono): colonne purezza_media,
    purezza_min e n_pixels_grid. key_to_id porta la chiave del campo di df (es. Field_ID, Ref)
    all'id del raster dei campi; se None la chiave è già l'id. Solo informativo: nessun filtro.
    """
    out = df.copy()
    cols = ['purezza_media', 'purezza_min', 'n_pixels_grid']
    if pix is None or out.empty or key_col not in out.columns:
        for c in cols:
            out[c] = np.nan
        return out
    p = pix.copy()
    p['id'] = pd.to_numeric(p['id'], errors='coerce')
    p = p.rename(columns={'n_pixels': 'n_pixels_grid'}).set_index('id')
    key = out[key_col].astype(str).str.strip().str.lower()
    if key_to_id is not None:
        m = {str(k).strip().lower(): v for k, v in key_to_id.items()}
        ids = pd.to_numeric(key.map(m), errors='coerce')
    else:
        ids = pd.to_numeric(key, errors='coerce')
    for c in cols:
        out[c] = ids.map(p[c]) if c in p.columns else np.nan
    n_miss = int(out['purezza_media'].isna().sum())
    if n_miss:
        print(f"  [purezza] {n_miss}/{len(out)} coppie senza purezza (campo non trovato sulla griglia)")
    return out

def stack_to_vwc_grid(stack, ref_path, valid_th=3):
    """
    Porta uno stack a 100 m (es. CWC da S2) sulla griglia del VWC SAR in ref_path.
    Se le griglie coincidono lo restituisce com'è. Se ref è un multiplo intero con la stessa
    origine (250m_sm_avg = 3x3) usa la stessa media a blocchi del SAR (downsampling_stack:
    media dei sottopixel validi, NaN se meno di valid_th validi).
    Ritorna (stack, aggregato: bool).
    """
    with rasterio.open(ref_path) as ref:
        r_tr, r_shape = ref.transform, (ref.height, ref.width)
    s_tr = stack.rio.transform()
    f = r_tr.a / s_tr.a
    if abs(f - 1) < 1e-6:
        return stack, False
    fi = int(round(f))
    if abs(f - fi) > 1e-6 or not (np.isclose(r_tr.c, s_tr.c) and np.isclose(r_tr.f, s_tr.f)):
        raise ValueError(f"Griglia di {ref_path} non multipla intera di quella dello stack: aggregazione non prevista")
    mean, _ = downsampling_stack(stack, down_fact=fi, valist_th=valid_th)
    if tuple(mean.shape[-2:]) != r_shape:
        raise ValueError(f"Stack aggregato {mean.shape[-2:]} diverso dalla griglia del VWC {r_shape}")
    return mean, True

'''
Funzione per la deduplicazione e l'eventuale join tra dataframe
'''

def concat_and_dedup(df_prec = None, df_curr = None):
    """Antepone i dati precedenti a quelli correnti, rimuove duplicati su 'date'."""
    if df_prec is not None:
        df = pd.concat([df_prec, df_curr], ignore_index=True)
    else:
        df = df_curr

    df = df.drop_duplicates(subset=['date'], keep='first')
    df = df.sort_values('date').reset_index(drop=True)

    return df


'''
Funzione per la creazione di uno stack temporale della stessa dimensione del datafreme ottenuto con la quary du DB
'''
def load_stack_from_df(df, name="Stack", chunks="auto", ref_path=None, required=False, context=""):
    """Carica i GeoTIFF dal DataFrame e valida i metadati.
    Se ref_path è indicato, ogni immagine viene riportata sulla sua griglia.
    required=True: un dataframe vuoto solleva un ValueError esplicito invece di restituire None
    (default False per compatibilità con gli script che gestiscono il None)."""
    if df is None or df.empty:
        msg = (f"{name}: nessun file restituito dalla query sul DB"
               f"{' (' + context + ')' if context else ''}. "
               f"Controllare sito/orbita/traccia/intervallo di date e il flag 'masked' nella tabella.")
        if required:
            raise ValueError(msg)
        logging.warning(msg)
        return None

    df = df.copy()
    # stesso file registrato più volte nel DB: si tiene una sola riga (dati identici)
    n_dupf = int(df['filepath'].duplicated().sum()) if 'filepath' in df.columns else 0
    if n_dupf:
        logging.warning(f"{name}: {n_dupf} righe del DB con filepath ripetuto, tenuta una sola riga per file")
        print(f"ATTENZIONE {name}: {n_dupf} righe del DB con filepath ripetuto (registrazione doppia), tenuta una per file")
        df = df.drop_duplicates('filepath')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    n_nat = df['date'].isna().sum()
    if n_nat:
        logging.warning(f"{name}: {n_nat} righe con data non valida, scartate.")
        df = df.dropna(subset=['date'])

    if df['date'].duplicated().any():
        dup = df.loc[df['date'].duplicated(keep=False), 'filepath'].tolist()
        raise ValueError(f"{name}: date duplicate per i file {dup}")

    df = df.sort_values('date').reset_index(drop=True)
    logging.info(f"Caricamento {name}: {len(df)} file individuati.")

    arrays = [
        xr.open_dataset(p, engine="rasterio", chunks=chunks, mask_and_scale=True)
          .band_data.isel(band=0, drop=True)
        for p in df['filepath']
    ]

    # Riporta tutte le immagini sulla griglia di riferimento (NaN dove manca il dato)
    if ref_path is not None:
        ref_grid = xr.open_dataset(ref_path, engine="rasterio", chunks=chunks) \
                     .band_data.isel(band=0, drop=True)
        arrays = [
            a.rio.reproject_match(ref_grid, resampling=Resampling.nearest)
            for a in arrays
        ]
        # reproject_match può lasciare coordinate con micro-differenze: le allineo
        arrays = [a.assign_coords(x=ref_grid.x, y=ref_grid.y) for a in arrays]

    ref = arrays[0]
    ref_crs = ref.rio.crs
    for p, a in zip(df['filepath'], arrays):
        if a.rio.crs != ref_crs:
            raise ValueError(f"{name}: CRS diverso in {p} ({a.rio.crs} vs {ref_crs})")

    stack = xr.concat(
        arrays,
        dim=pd.Index(df['date'], name='time'),
        join="exact",
    )
    stack.name = name
    return stack
'''def load_stack_from_df(df, name="Stack", chunks="auto"):
    """Carica i GeoTIFF dal DataFrame e valida i metadati."""
    if df.empty:
        logging.warning(f"{name} è vuoto! Controlla la query SQL.")
        return None

    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    n_nat = df['date'].isna().sum()
    if n_nat:
        logging.warning(f"{name}: {n_nat} righe con data non valida, scartate.")
        df = df.dropna(subset=['date'])

    if df['date'].duplicated().any():
        dup = df.loc[df['date'].duplicated(keep=False), 'filepath'].tolist()
        raise ValueError(f"{name}: date duplicate per i file {dup}")

    df = df.sort_values('date').reset_index(drop=True)
    logging.info(f"Caricamento {name}: {len(df)} file individuati.")

    arrays = [
        xr.open_dataset(p, engine="rasterio", chunks=chunks, mask_and_scale=True)
          .band_data.isel(band=0, drop=True)
        for p in df['filepath']
    ]

    # Validazione: stessa griglia e stesso CRS per tutti i file
    ref = arrays[0]
    ref_crs = ref.rio.crs
    for p, a in zip(df['filepath'], arrays):
        if a.rio.crs != ref_crs:
            raise ValueError(f"{name}: CRS diverso in {p} ({a.rio.crs} vs {ref_crs})")

    stack = xr.concat(
        arrays,
        dim=pd.Index(df['date'], name='time'),
        join="exact",      # errore se x/y non coincidono
    )
    stack.name = name
    return stack'''

'''
Funzione per la creazione di uno stack temporale da una lista di file
'''

def load_stack_from_pathlist(pathlist, name="Stack", chunks="auto"):
    df = pd.DataFrame({'filepath': pathlist})
    df['date'] = pd.to_datetime(
        df['filepath'].astype(str).str.extract(r'(\d{8})')[0],
        format='%Y%m%d', errors='coerce'
    )

    n_nat = df['date'].isna().sum()
    if n_nat:
        logging.warning(f"{name}: {n_nat} file senza data valida, scartati.")
        df = df.dropna(subset=['date'])

    if df['date'].duplicated().any():
        dup = df.loc[df['date'].duplicated(keep=False), 'filepath'].tolist()
        raise ValueError(f"{name}: date duplicate per i file {dup}")

    df = df.sort_values('date').reset_index(drop=True)
    logging.info(f"Caricamento {name}: {len(df)} file.")

    arrays = [
        xr.open_dataset(p, engine="rasterio", chunks=chunks, mask_and_scale=True)
          .band_data.isel(band=0, drop=True)
        for p in df['filepath']
    ]
    stack = xr.concat(arrays, dim=pd.Index(df['date'], name='time'))
    stack.name = name
    return stack


'''
Funzione per creare il dataframe a partire dalla lista di file
'''

def load_df_from_pathlist(pathlist):
    df = pd.DataFrame({'filepath': pathlist})
    df['date'] = pd.to_datetime(df['filepath'].str.extract(r'(\d{8})')[0], format='%Y%m%d',errors='coerce')
    return df

'''
Funzioni di conversione tra mappe di indici temporali (posizione nello stack) e date.
Gli indici dipendono dallo stack su cui sono calcolati (cambiano dopo ogni taglio);
le date no. Si usano per:
- passare le mappe di transizione da un ciclo colturale all'altro (via date)
- salvare le mappe di transizione in DOY
'''
def _valid_index_mask(idx):
    return np.isfinite(idx) & (idx != -9999)


def index_map_to_dates(idx_map, times):
    """Mappa di indici -> array datetime64[ns] (NaT dove l'indice non è valido)."""
    idx = np.asarray(getattr(idx_map, "values", idx_map), dtype=np.float64)
    times = pd.DatetimeIndex(np.asarray(getattr(times, "values", times)))
    valid = _valid_index_mask(idx)
    valid &= (idx >= 0) & (idx < len(times))
    out = np.full(idx.shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    out[valid] = times.values[idx[valid].astype(int)]
    return out


def dates_to_index_map(date_arr, times, like):
    """Array datetime64 -> mappa di indici (float32, NaN se la data non è nello stack).
    'like' è una DataArray 2D che fornisce coordinate e dimensioni."""
    times = pd.DatetimeIndex(np.asarray(getattr(times, "values", times)))
    dates = np.asarray(date_arr, dtype="datetime64[ns]")
    valid = ~np.isnat(dates)
    out = np.full(dates.shape, np.nan, dtype=np.float32)
    if valid.any():
        pos = times.get_indexer(pd.DatetimeIndex(dates[valid]))
        n_miss = int(np.sum(pos < 0))
        if n_miss:
            logging.warning(f"dates_to_index_map: {n_miss} pixel con data non presente nello stack (-> NaN)")
        out_valid = np.where(pos >= 0, pos, np.nan).astype(np.float32)
        out[valid] = out_valid
    return xr.DataArray(out, coords=like.coords, dims=like.dims)


def index_map_to_doy(idx_map, times, ref_year, nodata=-9999):
    """Mappa di indici -> DOY relativo al 1 gennaio di ref_year (int16).
    1 = 1 gennaio ref_year; valori <= 0 = anno precedente (es. 31/12 -> 0, 1/11 -> -60);
    valori > 365/366 = anno successivo. Così le differenze tra mappe sono in giorni anche
    a cavallo d'anno. nodata = -9999."""
    dates = index_map_to_dates(idx_map, times)
    valid = ~np.isnat(dates)
    ref = np.datetime64(f"{int(ref_year)}-01-01", "D")
    doy = np.full(dates.shape, nodata, dtype=np.int16)
    doy[valid] = ((dates[valid].astype("datetime64[D]") - ref).astype(int) + 1).astype(np.int16)
    coords = idx_map.coords if hasattr(idx_map, "coords") else None
    dims = idx_map.dims if hasattr(idx_map, "dims") else ("y", "x")
    return xr.DataArray(doy, coords=coords, dims=dims, name="DOY")


def values_at_index(stack, idx_map, offset=0):
    """Per ogni pixel estrae il valore dello stack al frame idx_map + offset (NaN se non valido).
    Lavora frame per frame per non caricare l'intero stack in memoria."""
    idx = np.asarray(getattr(idx_map, "values", idx_map), dtype=np.float64)
    valid = _valid_index_mask(idx)
    tgt = np.where(valid, idx + offset, -1)
    valid &= (tgt >= 0) & (tgt < stack.sizes["time"])
    out = np.full(idx.shape, np.nan, dtype=np.float32)
    for t in np.unique(tgt[valid]).astype(int):
        m = valid & (tgt == t)
        out[m] = np.asarray(stack.isel(time=t).values)[m]
    return out


'''
Funzione per applicare lo smoothing lineare agli stack
'''

def smooth_time_linear(stack, window=3, center=True):
    """Media mobile temporale in scala lineare"""
    stack = stack.chunk({"time": -1})
    if not window or window <= 1:
        return stack
    stack = stack.rolling(time=window, center=center, min_periods=1).mean()
    return stack




# Funzione per lettura tabella indice -> data dal file "Date Sentinel" ---------------
# Riconosce righe del tipo "       0   2021-11-13" (indice + data ISO),
# ignorando intestazioni, separatori e righe non pertinenti.
DATE_LINE_RE = re.compile(r"^\s*(\d+)\s+(\d{4}-\d{2}-\d{2})\s*$")


def parse_dates_file(path: str) -> dict:
    """Estrae {indice: 'YYYY-MM-DD'} da un file di corrispondenza."""
    mapping = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = DATE_LINE_RE.match(line)
            if m:
                idx, date_str = int(m.group(1)), m.group(2)
                mapping[idx] = date_str

    if not mapping:
        raise ValueError(
            f"Nessuna riga 'indice  data' riconosciuta in '{path}'. "
            "Controlla che il file segua il formato atteso "
            "(es. '       0   2021-11-13')."
        )
    return mapping

# TODO modifica per mappare le date SAO a date sentinel
def build_lookup(index_to_date: dict, nodata_value: int,
                  year: int | None = None) -> np.ndarray:
    """Costruisce una lookup table LUT[codice] = DOY, per remapping veloce.

    Se 'year' e' specificato, solo i codici la cui data cade in quell'anno
    vengono rimappati; gli altri restano a nodata_value (cosi' si evita
    l'accavallamento di DOY provenienti da annate diverse).
    """
    max_code = max(index_to_date.keys())
    lut = np.full(max_code + 1, nodata_value, dtype=np.int16)
    kept, skipped = [], []
    for idx, date_str in index_to_date.items():
        d = datetime.strptime(date_str, "%Y-%m-%d")
        if year is not None and d.year != year:
            skipped.append((idx, date_str))
            continue
        lut[idx] = d.timetuple().tm_yday  # DOY 1-366
        kept.append((idx, date_str))

    if year is not None:
        print(f"Filtro anno={year}: {len(kept)} codici mantenuti, "
              f"{len(skipped)} esclusi (-> nodata).")
        if skipped:
            skipped_str = ", ".join(f"{i}({d})" for i, d in skipped)
            print(f"  Esclusi: {skipped_str}")

    return lut


'''
Funzione per l'estrazione degli indici di ogni campo
'''
def get_field_idx(crop_raster):
    crop_raster = np.asarray(crop_raster)
    flat = crop_raster.ravel()
    order = np.argsort(flat, kind="stable")
    ids, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)

    field_indices, pixel_counts_dict = {}, {}
    for id_, s, c in zip(ids, starts, counts):
        if id_ == 0 or (np.issubdtype(ids.dtype, np.floating) and np.isnan(id_)):
            continue
        field_indices[id_] = np.unravel_index(order[s:s + c], crop_raster.shape)
        pixel_counts_dict[id_] = int(c)
    return field_indices, pixel_counts_dict


'''
Funzione per salvare in un file .npz le informazioni circa le posizioni nel raster di ogni RASTER_ID
'''
def save_field_indices(field_indices, path, shape, transform=None, crs=None):
    """
    Salva gli indici dei campi in un unico file .npz compresso.

    field_indices: dict {id: (righe, colonne)} come restituito da get_field_idx
    shape:         forma del raster dei campi (crop_raster.shape), serve per rileggere
    transform/crs: facoltativi, utili per ricordare a quale griglia si riferiscono
                   (es. src.transform e src.crs da rasterio)

    Esempio:
        field_indices, pixel_counts = get_field_idx(df_vh, crop_shape, crop_raster)
        save_field_indices(field_indices, "indici_campi_2024.npz", crop_raster.shape,
                           transform=src.transform, crs=src.crs)
    """
    ids = np.array(list(field_indices.keys()))
    counts = np.array([len(field_indices[i][0]) for i in field_indices], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    rows = np.concatenate([field_indices[i][0] for i in field_indices]).astype(np.int32)
    cols = np.concatenate([field_indices[i][1] for i in field_indices]).astype(np.int32)

    extra = {}
    if transform is not None:
        extra["transform"] = np.array(tuple(transform)[:6], dtype=np.float64)
    if crs is not None:
        extra["crs"] = np.array(crs.to_wkt() if hasattr(crs, "to_wkt") else str(crs))

    np.savez_compressed(path, ids=ids, offsets=offsets, rows=rows, cols=cols,
                        shape=np.array(shape, dtype=np.int64), **extra)
    return Path(path)

'''
Funzione per leggere da un file .npz le informazioni circa le posizioni nel raster di ogni RASTER_ID
'''
def load_field_indices(path):
    """
    Rilegge il file salvato da save_field_indices.

    Restituisce:
        field_indices      dict {id: (righe, colonne)}  -> uguale all'originale
        pixel_counts_dict  dict {id: n_pixel}
        meta               dict con 'shape' e, se salvati, 'transform' e 'crs'

    Esempio:
        field_indices, pixel_counts, meta = load_field_indices("indici_campi_2024.npz")
    """
    with np.load(path, allow_pickle=False) as z:
        ids, offsets, rows, cols = z["ids"], z["offsets"], z["rows"], z["cols"]
        meta = {"shape": tuple(int(v) for v in z["shape"])}
        if "transform" in z:
            meta["transform"] = tuple(float(v) for v in z["transform"])
        if "crs" in z:
            meta["crs"] = str(z["crs"])

    field_indices, pixel_counts_dict = {}, {}
    for k, id_ in enumerate(ids):
        s, e = offsets[k], offsets[k + 1]
        field_indices[id_] = (rows[s:e].astype(np.intp), cols[s:e].astype(np.intp))
        pixel_counts_dict[id_] = int(e - s)
    return field_indices, pixel_counts_dict, meta

'''
Funzione di estrazione dei valori a scala di campo (ottimizzata)
'''
def get_field_scale_info_fast(field_indices, pixel_counts_dict, crop_shape, stack, out_dir, param, ANNO, ORBITA, TRACK,
                              vwc_max=10, vwc_filter=True):
    """
    Medie/std/mode per campo e data, conteggi NaN e non validi (negativi, infiniti).
    Solo per i parametri VWC ('VWC' nel nome):
      vwc_max    soglia [kg/m2]; i pixel sopra soglia sono contati per campo e data nel file
                 {param}_overmax_fieldscale_... (sempre, anche se non filtrati).
      vwc_filter True (default, comportamento storico): i pixel > vwc_max sono esclusi da media,
                 std e mode; False: restano nelle statistiche.
    """

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': [], 'mode':[], 'overmax': []}
    is_vwc = 'VWC' in param
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv, d_modes, d_over = [], [], [], [], [], []

        for id_ in crop_shape['RASTER_ID']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv, d_modes, d_over]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            if 'NDVI' in param:
                # NDVI valido: da -1 a 1 (valori negativi ammessi)
                is_invalid = np.isinf(field_vals) | (field_vals < -1) | (field_vals > 1)
            else:
                is_invalid = np.isinf(field_vals) | (field_vals < 0)

            valid_mask = ~(is_nan | is_invalid)

            if is_vwc and vwc_max is not None:
                over = valid_mask & (field_vals > vwc_max)
                d_over.append(int(over.sum()))
                if vwc_filter:
                    valid_mask = valid_mask & ~over
            else:
                d_over.append(np.nan)


            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
                d_modes.append(statistics.mode(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)
                d_modes.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)
        results['mode'].append(d_modes)
        results['overmax'].append(d_over)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['FIELD_NAME', 'RASTER_ID', 'CROP'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series),
        'mode': finalize_df(results['mode'], base_info, total_pixels_series)
    }
    if is_vwc and vwc_max is not None:
        dfs['overmax'] = finalize_df(results['overmax'], base_info, total_pixels_series)

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)

'''
Funzione per l'estrazione delle medie a scala di campo per un singolo raster (ottimizzata)
'''
def get_field_scale_info_fast_raster(field_indices, pixel_counts_dict, crop_shape, raster_in, out_dir, param, ANNO, ORBITA, TRACK):


    # Inizializzazione liste per le metriche (scalari)
    d_means, d_stds, d_nan, d_inv, d_modes = [], [], [], [], []

    # 2. Calcolo metriche per ogni campo
    for id_ in crop_shape['RASTER_ID']:
        idx = field_indices.get(id_)

        if idx is None:
            d_means.append(np.nan); d_stds.append(np.nan)
            d_nan.append(0); d_inv.append(0); d_modes.append(np.nan)
            continue

        field_vals = raster_in[idx]
        is_nan = np.isnan(field_vals)
        is_invalid = np.isinf(field_vals) | (field_vals < 0)
        valid_mask = ~(is_nan | is_invalid)

        pos_field_vals = field_vals[valid_mask]

        if pos_field_vals.size > 0:
            d_means.append(np.mean(pos_field_vals))
            d_stds.append(np.std(pos_field_vals))

            d_modes.append(statistics.mode(pos_field_vals))
        else:
            d_means.append(np.nan)
            d_stds.append(np.nan)
            d_modes.append(np.nan)

        d_nan.append(np.sum(is_nan))
        d_inv.append(np.sum(is_invalid))

    # 3. Finalizzazione DataFrame
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(metric_data, name_cols, n_pixels, col_name):
        df_res = name_cols.copy()
        df_res['n_pixels'] = n_pixels.values
        df_res[col_name] = metric_data
        return df_res

    cols_read = crop_shape.columns.intersection(['FIELD_NAME', 'RASTER_ID', 'CROP'])
    base_info = crop_shape[cols_read]

    metrics = {
        'mean': d_means,
        'stds': d_stds,
        'nan': d_nan,
        'invalid': d_inv,
        'mode': d_modes
    }

    # Generazione file
    for key, data in metrics.items():
        df = finalize_df(data, base_info, total_pixels_series, key)
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)



'''
Funzione di estrazione dei valori a scala di campo nel caso del dataset di SENSAGRI
'''

def SENSAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]


    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            # Salviamo qui il conteggio totale una volta per tutte
            pixel_counts_dict[id_] = len(idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': []}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv = [], [], [], []

        for id_ in crop_shape['id']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['id'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['id', 'Ref', 'CROP'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)


'''
Funzione di estrazione dei valori a scala di campo nel caso del dataset di SARAGRI
'''
def SARAGRI_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]


    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            # Salviamo qui il conteggio totale una volta per tutte
            pixel_counts_dict[id_] = len(idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': []}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv = [], [], [], []

        for id_ in crop_shape['id']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['id'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['id'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)


'''
Creazione di uno stack in cui i pixel di ogni campo sono valorizzari come la loro media
'''
def _label_image(field_indices, shape, ids=None):
    """Immagine (appiattita) con, per ogni pixel, la posizione del suo campo (-1 = fuori)."""
    if ids is None:
        ids = list(field_indices.keys())
    else:
        ids = [i for i in ids if i in field_indices]  # come nella tua funzione: campi assenti saltati
    # Crea un array lungo righe x colonne tutto valorizzaro a -1 (assenza di parcel border)
    lab = np.full(int(np.prod(shape)), -1, dtype=np.int64)
    # Itera sulla posizione k dell'ID nel dataframe field_indices
    for k, id_ in enumerate(ids):
        # ravel_multi_index trasforma gli indici di righe e colonne in indici lineari e mette quei valori pari al'ordine k
        lab[np.ravel_multi_index(field_indices[id_], shape)] = k
    return lab, ids

def stack_from_mean_df(df_mean, field_indices, stack, id_col="RASTER_ID"):
    """
    costruisce lo stack dal DataFrame/Excel 'mean' che
    produci già con get_field_scale_info_fast (colonne data 'YYYYMMDD').

    Esempio:
        df_mean = pd.read_excel("out/VWC_mean_fieldscale_2024_A117.xlsx")
        mean_stack = stack_from_mean_df(df_mean, field_indices, stack)
    """
    df = df_mean.copy()
    # Legge le colonne del df che corrispondono alle date della media
    df.columns = [str(c) for c in df.columns]
    # Formatta allo stesso modo le date delle immagini nello stack
    dates = [pd.to_datetime(t).strftime("%Y%m%d") for t in stack.time.values]
    # Cerca eventuali date mancanti
    missing = [d for d in dates if d not in df.columns]
    if missing:
        raise ValueError(f"Date dello stack assenti nel DataFrame: {missing[:5]}...")
    # Seleziona solo le righe del dataframe che contengono degli id di cui si conosce la posizione
    df = df[df[id_col].isin(field_indices.keys())].drop_duplicates(id_col)
    # Crea l'array piatto con i valori pari all'ordine in cui si trovano gli id in ids
    lab, ids = _label_image(field_indices, stack.shape[1:], df[id_col].tolist())
    # Indici dei valori corrispondendi a un campo
    inside = lab >= 0
    # Array 2D con righe = campi e colonne = date
    values = df.set_index(id_col).loc[ids, dates].to_numpy(dtype=np.float32)  # campi x date
    # Creo un array di NaN con righe = date e colonne = lunghezza di lab
    out = np.full((len(dates), lab.size), np.nan, dtype=np.float32)
    # lab[inside] seleziona da solo i valori di ordine degli id positivo, poi questi indici vengono usati per estrarre i valori corrispondenti dalle righe di tutte le colonne, poi il tutto viene trasposto per avere in ogni riga una data e valorizzare solo i pixel in cui c'è un campo
    out[:, inside] = values[lab[inside], :].T
    out = out.reshape(stack.shape)
    fieldscale_stack = xr.DataArray(
        out,
        coords=stack.coords,
        dims=stack.dims,
        name="fieldscale"
    )

    return fieldscale_stack


'''
Funzione di estrazione dei valori a scala di campo nel caso del dataset di SARSense
'''
def SARSense_get_field_scale_info_fast(df_vh, crop_shape, crop_raster, stack, out_dir, param, ANNO, ORBITA, TRACK):

    # Sincronizzazione CRS
    with rasterio.open(df_vh['filepath'].iloc[0]) as src:
        if crop_shape.crs != src.crs:
            crop_shape = crop_shape.to_crs(src.crs)

    # 1. Pre-calcolo indici e conteggio pixel (una sola volta)
    print("Pre-calcolo degli indici dei campi...")
    field_indices = {}
    pixel_counts_dict = {}
    unique_ids = np.unique(crop_raster)
    unique_ids = unique_ids[unique_ids != 0]


    for id_ in unique_ids:
        idx = np.where(crop_raster == id_)
        if idx[0].size > 0:
            field_indices[id_] = idx
            # Salviamo qui il conteggio totale una volta per tutte
            pixel_counts_dict[id_] = len(idx[0])

    results = {'mean': [], 'std': [], 'nan': [], 'invalid': []}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_means, d_stds, d_nan, d_inv = [], [], [], []

        for id_ in crop_shape['RASTER_ID']:
            idx = field_indices.get(id_)

            # Se il campo non esiste nel raster, appendiamo NaN e saltiamo
            if idx is None:
                for l in [d_means, d_stds, d_nan, d_inv]: l.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)
            is_invalid = np.isinf(field_vals) | (field_vals < 0)
            valid_mask = ~(is_nan | is_invalid)

            pos_field_vals = field_vals[valid_mask]

            if pos_field_vals.size > 0:
                d_means.append(np.mean(pos_field_vals))
                d_stds.append(np.std(pos_field_vals))
            else:
                d_means.append(np.nan)
                d_stds.append(np.nan)

            d_nan.append(np.sum(is_nan))
            d_inv.append(np.sum(is_invalid))

        results['mean'].append(d_means)
        results['std'].append(d_stds)
        results['nan'].append(d_nan)
        results['invalid'].append(d_inv)

    # 3. Creazione colonna pixel e finalizzazione DataFrame
    # Usiamo il map per associare i conteggi pre-calcolati a ogni riga di crop_shape
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    def finalize_df(data_list, name_cols, n_pixels):
        df_times = pd.DataFrame(np.array(data_list).T, columns=dates)
        res = pd.concat([name_cols.reset_index(drop=True), df_times], axis=1)
        # Inserimento della colonna pixel in posizione strategica (dopo i metadati)
        res.insert(len(name_cols.columns), 'n_pixels', n_pixels.values)
        return res

    cols_read = crop_shape.columns.intersection(['RASTER_ID', 'Field_ID', 'CROP'])
    base_info = crop_shape[cols_read]

    # Generazione dei file finali
    dfs = {
        'mean': finalize_df(results['mean'], base_info, total_pixels_series),
        'stds': finalize_df(results['std'], base_info, total_pixels_series),
        'nan': finalize_df(results['nan'], base_info, total_pixels_series),
        'invalid': finalize_df(results['invalid'], base_info, total_pixels_series)
    }

    for key, df in dfs.items():
        filename = f'{out_dir}/{param}_{key}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
        df.to_excel(filename, index=False)


'''
Funzione per riprovare il salvataggio del raster
'''
_MOUNT_ERRORS = ("Transport endpoint", "Input/output error")


def to_raster_with_retry(frame, path, local_fallback_dir, max_retries=10, delay=5):
    """Scrive frame in path (di solito sulla share /hav).
    - errore di mount (Transport endpoint / Input/output error): ritenta fino a max_retries volte
    - altro errore di I/O (cartella non creabile, permessi, share non montata): nessun retry
    In entrambi i casi, se la scrittura non riesce, scrive in local_fallback_dir con lo stesso nome.
    Gli errori che non sono di I/O (es. dtype non supportato) vengono rilanciati."""
    reason = f"mount non disponibile dopo {max_retries} tentativi"
    for attempt in range(max_retries):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            frame.rio.to_raster(path)
            return
        except Exception as e:
            if any(s in str(e) for s in _MOUNT_ERRORS):
                print(f"Mount issue on attempt {attempt+1}, retrying in {delay}s...")
                time.sleep(delay)
            elif isinstance(e, (OSError, rasterio.errors.RasterioIOError)):
                reason = f"errore di I/O: {e}"
                break
            else:
                raise
    os.makedirs(local_fallback_dir, exist_ok=True)
    local_path = os.path.join(local_fallback_dir, os.path.basename(path))
    logging.warning(f"Scrittura su {path} non riuscita ({reason}): salvo in locale {local_path}")
    frame.rio.to_raster(local_path)


'''
Funzione per convertire uno stack di raster in geotiff
'''

def save_stack_as_geotiffs(vwc_stack, output_folder="folder", folder_fallback="folder_fallback", param="VWC"):
    # La cartella principale può essere sulla share /hav: se non è creabile, i file
    # vanno in folder_fallback (gestito da to_raster_with_retry)
    try:
        os.makedirs(output_folder, exist_ok=True)
    except OSError as e:
        logging.warning(f"Cartella {output_folder} non creabile ({e}): uso {folder_fallback}")
    os.makedirs(folder_fallback, exist_ok=True)

    for t in range(len(vwc_stack.time)):
        date_str   = str(vwc_stack.time.values[t])[:10]
        date_clean = date_str.replace("-", "")
        frame      = vwc_stack.isel(time=t)
        # Dichiara NaN come nodata nei GeoTIFF float (NaN = valore non valutato)
        if np.issubdtype(frame.dtype, np.floating):
            frame = frame.rio.write_nodata(np.nan, encoded=False)

        # Path completo con nome file e estensione
        output_path   = os.path.join(output_folder,   f"{param}_{date_clean}.tif")
        fallback_path = os.path.join(folder_fallback, f"{param}_{date_clean}.tif")

        print(output_path)
        to_raster_with_retry(frame, output_path, folder_fallback)


'''
Funzione per salvare un raster sulla base di un raster di riferimento
'''
def save_raster(result_dataarray, reference_path, output_filename, local_fallback_dir=None,
                fill_nan=False, nodata=-9999):
    """Salva una mappa 2D con il CRS del raster di riferimento; nodata dichiarato = -9999.
    fill_nan=True: nei float i NaN vengono scritti come nodata, così NaN e -9999 hanno lo
    stesso significato nel file (QGIS/GDAL e open_raster li riconoscono entrambi come nodata).
    Con fill_nan=True l'array in ingresso non viene modificato.
    Default False per compatibilità con gli script precedenti (i NaN restano NaN nel file)."""
    if fill_nan:
        result_dataarray = result_dataarray.copy()
        if np.issubdtype(result_dataarray.dtype, np.floating):
            result_dataarray = result_dataarray.fillna(nodata)

    with xr.open_dataset(reference_path, engine="rasterio") as ref_ds:
        result_dataarray.rio.write_crs(ref_ds.rio.crs, inplace=True)
        result_dataarray.rio.set_spatial_dims(x_dim='x', y_dim='y', inplace=True)
        result_dataarray = result_dataarray.rio.write_nodata(nodata, inplace=True)
    max_retries=10
    delay=5
    if local_fallback_dir is not None:
        to_raster_with_retry(result_dataarray, output_filename,
                             local_fallback_dir, max_retries, delay)
    else:
        result_dataarray.rio.to_raster(output_filename)
        print(f"Raster salvato: {output_filename}")

#############################################
#-------------- POSTPROCESSING -------------#
#############################################


'''
Funzione per la regressione lineare
'''
def calc_stats_std(x, y):
    """
    Calculates regression stats filtering outliers > 2 Standard Deviations.
    Includes Bias and ubRMSE.
    """
    x = np.array(x).flatten()
    y = np.array(y).flatten()
    maschera_valida = ~np.isnan(x) & ~np.isnan(y)

    x = x[maschera_valida]
    y = y[maschera_valida]
    empty_arr = np.array([])
    if len(x) < 2:
        return empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, ""
    if np.unique(x).size < 2:
        # tutti gli x uguali (es. una sola misura in situ): regressione non definita
        print(f"calc_stats_std: {len(x)} punti con x tutti uguali ({x[0]:.3f}), regressione non calcolata")
        return empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, ""

    # 1. First pass: Simple Linear Regression to identify outliers
    slope, intercept, _, _, _ = linregress(x, y)

    # Calculate residuals relative to the regression line for outlier filtering
    # (Note: This is different from the retrieval error)
    reg_residuals = y - (slope * x + intercept)
    std_resid = np.std(reg_residuals)
    mean_resid = np.mean(reg_residuals)

    # 2. Filter data (Keep points within +/- 3 std devs of the regression line)
    # You had 3*std_resid in your code despite the comment saying 2. Keeping it consistent.
    mask = np.abs(reg_residuals - mean_resid) <= (3 * std_resid)

    if np.sum(mask) < 2:
        return empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, "Not enough data"

    x_clean = x[mask]
    y_clean = y[mask]
    x_outliers = x[~mask]
    y_outliers = y[~mask]

    # 3. Second pass: Calculate Metrics on clean data

    # A. Linear Regression (Trend)
    slope, intercept, r_value, p_value, std_err = linregress(x_clean, y_clean)
    r2 = r_value**2

    # B. Error Metrics (Retrieval Accuracy)
    # Error = Retrieved (y) - Measured (x)
    error = y_clean - x_clean
    y_mean = np.mean(y_clean)
    x_mean = np.mean(x_clean)
    bias = y_mean - x_mean

    rmse = np.sqrt(np.mean((y_clean-x_clean)**2))


    ubrmse = np.sqrt(np.mean(((y_clean-y_mean)-(x_clean-x_mean))**2))

    abs_bias = np.sqrt(rmse**2-ubrmse**2)
    # 4. Generate Plotting Data
    x_range = np.linspace(min(x), max(x), 100)
    y_pred = slope * x_range + intercept

    sign = "+" if intercept >= 0 else "-"
    slope_val = float(slope)
    intercept_val = float(intercept)
    r2_val = float(r2)
    rmse_val = float(rmse)
    ubrmse_val = float(ubrmse)
    bias_val = float(bias)
    # Updated Text Box
    stats_text = (f"y = {slope:.2f}x {sign} {abs(intercept):.2f}\n"
                  #f"R² = {r2:.2f}\n"
                  f"R = {(np.sqrt(r2)):.2f}\n"
                  #f"RMSE = {rmse:.2f}\n"
                  f"ubRMSE = {ubrmse:.2f} kg/m²\n"
                  #f"Bias abs = {abs_bias:.2f}\n"
                  f"n = {len(x_clean)}\n"
                  f"<y> = {y_mean:.2f} kg/m²\n"
                  f"<x> = {x_mean:.2f} kg/m²\n"
                  )

    return x_clean, y_clean, x_outliers, y_outliers, x_range, y_pred, stats_text
