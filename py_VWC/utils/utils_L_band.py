import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
from rasterio.enums import Resampling
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
from utils_VWC_calc import calc_roughness_alpha2

'''
Funzioni per l'uso in banda L (SAOCOM) delle mappe di transizione calcolate in banda C (S1):
- lettura delle mappe S1 e riproiezione sulla griglia SAOCOM
- rimappatura degli indici temporali S1 -> indici dello stack SAOCOM tramite le date
- calcolo della roughness alle date di calibrazione fornite da una mappa esterna
'''


'''
Funzione per costruire la lookup table indice S1 -> indice dello stack SAOCOM
'''
def build_index_lut_S1_to_target(idx2date_S1, target_dates, mode="before", max_gap_days=None):
    """
    idx2date_S1  : dict {indice S1: 'YYYY-MM-DD'} (output di parse_dates_file)
    target_dates : date dello stack di destinazione (es. stack_vv_curr.time.values)
    mode:
      'before'  -> ultima data SAOCOM <= data S1  (usato per bare2veg: ultima data sicuramente nuda)
      'after'   -> prima data SAOCOM >= data S1   (usato per veg2bare: prima data sicuramente nuda)
      'nearest' -> data SAOCOM più vicina
    max_gap_days : se indicato, scarta (NaN) gli abbinamenti con distanza > max_gap_days giorni

    Restituisce LUT[indice S1] = indice SAOCOM (float, NaN se non abbinabile).
    """
    target = pd.DatetimeIndex(pd.to_datetime(target_dates)).normalize()
    lut = np.full(max(idx2date_S1.keys()) + 1, np.nan, dtype=np.float32)

    for idx, date_str in idx2date_S1.items():
        d = pd.Timestamp(date_str).normalize()

        if mode == "before":
            pos = target.searchsorted(d, side="right") - 1
            ok = pos >= 0
        elif mode == "after":
            pos = target.searchsorted(d, side="left")
            ok = pos < len(target)
        elif mode == "nearest":
            pos = int(np.argmin(np.abs((target - d).days)))
            ok = True
        else:
            raise ValueError(f"mode non riconosciuto: {mode}")

        if ok and max_gap_days is not None:
            ok = abs((target[pos] - d).days) <= max_gap_days

        if ok:
            lut[idx] = pos

    return lut


'''
Funzione per leggere una mappa di transizione S1 e riportarla sulla griglia SAOCOM
'''
def load_transition_map_on_grid(path_map, ref_path):
    """
    path_map : GeoTIFF della mappa di transizione S1 (indici dello stack S1)
    ref_path : un GeoTIFF SAOCOM qualsiasi dello stack (definisce la griglia di arrivo)
    Riproiezione nearest (i valori sono indici, non vanno interpolati).
    NaN dove il dato manca (nodata e -9999).
    """
    da = rioxarray.open_rasterio(path_map).squeeze("band", drop=True).astype("float32")
    nd = da.rio.nodata
    if nd is not None and np.isfinite(nd):
        da = da.where(da != nd)
    da = da.where(da != -9999)
    da = da.rio.write_nodata(np.nan)

    ref = rioxarray.open_rasterio(ref_path).squeeze("band", drop=True)
    da = da.rio.reproject_match(ref, resampling=Resampling.nearest)
    # reproject_match può lasciare micro-differenze nelle coordinate: le allineo al riferimento
    da = da.assign_coords(x=ref.x, y=ref.y)
    return da.astype("float32").compute()


'''
Funzione per rimappare i valori (indici S1) di una mappa di transizione sugli indici SAOCOM
'''
def remap_transition_map(map_S1, lut, name="transition"):
    vals = map_S1.values.astype(np.float32)
    valid = np.isfinite(vals) & (vals != -9999) & (vals >= 0) & (vals < len(lut))

    out = np.full(vals.shape, np.nan, dtype=np.float32)
    out[valid] = lut[np.rint(vals[valid]).astype(int)]

    n_in = int(valid.sum())
    n_out = int(np.isfinite(out).sum())
    print(f"Rimappatura {name}: {n_in} pixel validi in S1 -> {n_out} validi in banda L "
          f"({n_in - n_out} senza data L corrispondente)")

    return xr.DataArray(out, coords=map_S1.coords, dims=map_S1.dims, name=name)


'''
Funzione per il calcolo della roughness (da alpha2 decorrelato) alle date indicate da una mappa di calibrazione esterna.
Replica la seconda parte di run_dynamic_roughness_alpha2: t1 = calib, t2 = calib-1, t3 = calib-2
'''
def roughness_from_calib_map_alpha2(stack_vv, stack_alpha2, calib_t_map):
    t1 = calib_t_map.values
    if t1.shape != stack_vv.shape[1:]:
        raise ValueError(f"Mappa di calibrazione {t1.shape} e stack {stack_vv.shape[1:]} su griglie diverse")

    lags = (0, 1, 2)
    vv_l = {l: np.full(t1.shape, np.nan, dtype=np.float32) for l in lags}
    a2_l = {l: np.full(t1.shape, np.nan, dtype=np.float32) for l in lags}

    for t in range(len(stack_vv.time)):
        masks = {l: (t1 - l) == t for l in lags}       # NaN == t -> False
        if not any(m.any() for m in masks.values()):
            continue
        vv_t = stack_vv.isel(time=t).values
        a2_t = stack_alpha2.isel(time=t).values
        for l, m in masks.items():
            if m.any():
                vv_l[l][m] = vv_t[m]
                a2_l[l][m] = a2_t[m]

    out = []
    for l in lags:
        r = calc_roughness_alpha2(vv_l[l], a2_l[l])
        out.append(xr.DataArray(r, coords=calib_t_map.coords, dims=calib_t_map.dims, name=f"roughness_t{l+1}"))
    return out
