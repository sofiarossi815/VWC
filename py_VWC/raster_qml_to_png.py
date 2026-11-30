"""
raster_qml_to_png.py
--------------------
Funzioni d'esempio per convertire raster (GeoTIFF / ENVI) in PNG georeferenziati,
applicando uno stile esportato da QGIS (.qml).

Output per ogni raster:
    nome.png          immagine RGBA con lo stile applicato
    nome.pgw          world file (georeferenziazione)
    nome.png.aux.xml  sistema di riferimento (letto da QGIS/GDAL)
    nome.prj          sistema di riferimento in WKT (per altri software)

Renderer QGIS supportati:
    - singlebandpseudocolor (Falsi colori)   -> INTERPOLATED / DISCRETE / EXACT
    - paletted              (Valori univoci / paletted)
    - singlebandgray        (Banda singola grigia, stretch min/max)
    - multibandcolor        (Multibanda RGB, stretch min/max per banda)
"""


import xml.etree.ElementTree as ET
from pathlib import Path
import os
import re
import sys
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import numpy as np
from osgeo import gdal
import rasterio
import geopandas as gpd
import pandas as pd
from utils import *

gdal.UseExceptions()


# ---------------------------------------------------------------------------
# 1. Lettura dello stile QML
# ---------------------------------------------------------------------------

def _parse_color(hex_color, alpha=None):
    """'#rrggbb' o '#rrggbbaa' -> (r, g, b, a)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = int(h[6:8], 16) if len(h) == 8 else 255
    if alpha is not None:
        a = int(alpha)
    return r, g, b, a


def _min_max(elem):
    """Legge <minValue>/<maxValue> da un contrastEnhancement."""
    if elem is None:
        return None, None
    mn, mx = elem.findtext("minValue"), elem.findtext("maxValue")
    return (float(mn) if mn else None), (float(mx) if mx else None)


def read_qml_style(qml_path):
    """
    Legge un file .qml di QGIS e restituisce un dizionario con lo stile.

    Esempio:
        style = read_qml_style("stile_ndvi.qml")
        print(style["type"], len(style.get("entries", [])))
    """
    root = ET.parse(qml_path).getroot()
    renderer = root.find(".//rasterrenderer")
    if renderer is None:
        raise ValueError(f"{qml_path}: nessun <rasterrenderer> trovato (è uno stile raster?)")

    rtype = renderer.get("type")
    style = {"type": rtype, "opacity": float(renderer.get("opacity", 1))}

    if rtype == "singlebandpseudocolor":
        shader = renderer.find(".//colorrampshader")
        style["band"] = int(renderer.get("band", 1))
        style["ramp_type"] = shader.get("colorRampType", "INTERPOLATED")
        style["clip"] = shader.get("clip", "0") == "1"
        style["entries"] = sorted(
            [(float(it.get("value")), _parse_color(it.get("color"), it.get("alpha")))
             for it in shader.findall("item")],
            key=lambda e: e[0],
        )

    elif rtype == "paletted":
        style["band"] = int(renderer.get("band", 1))
        style["entries"] = [
            (float(pe.get("value")), _parse_color(pe.get("color"), pe.get("alpha")))
            for pe in renderer.findall(".//paletteEntry")
        ]

    elif rtype == "singlebandgray":
        style["band"] = int(renderer.get("grayBand", 1))
        style["gradient"] = renderer.get("gradient", "BlackToWhite")
        style["min"], style["max"] = _min_max(renderer.find("contrastEnhancement"))

    elif rtype == "multibandcolor":
        style["bands"] = []
        for col in ("red", "green", "blue"):
            b = int(renderer.get(f"{col}Band", -1))
            mn, mx = _min_max(renderer.find(f"{col}ContrastEnhancement"))
            style["bands"].append({"band": b, "min": mn, "max": mx})

    else:
        raise NotImplementedError(f"Renderer QGIS '{rtype}' non supportato")

    return style


# ---------------------------------------------------------------------------
# 2. Applicazione dello stile a un array
# ---------------------------------------------------------------------------

def _stretch(arr, mn, mx):
    """Stretch lineare min/max -> 0..255 (se min/max mancano usa i valori dei dati)."""
    valid = arr[np.isfinite(arr)]
    if mn is None:
        mn = float(valid.min()) if valid.size else 0.0
    if mx is None:
        mx = float(valid.max()) if valid.size else 1.0
    if mx == mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = (arr - mn) / (mx - mn) * 255.0
    return np.clip(np.nan_to_num(out), 0, 255).astype(np.uint8)


def apply_pseudocolor(data, style):
    """Banda singola a falsi colori (rampa QGIS)."""
    values = np.array([e[0] for e in style["entries"]])
    colors = np.array([e[1] for e in style["entries"]], dtype=np.float64)  # N x 4
    rgba = np.zeros(data.shape + (4,), dtype=np.uint8)
    valid = np.isfinite(data)
    ramp = style["ramp_type"]

    if ramp == "INTERPOLATED":
        for c in range(4):
            rgba[..., c] = np.nan_to_num(np.interp(data, values, colors[:, c])).astype(np.uint8)
        if style["clip"]:  # fuori dal range della rampa -> trasparente
            valid &= (data >= values[0]) & (data <= values[-1])

    elif ramp == "DISCRETE":
        # QGIS: il pixel prende il colore della prima classe con valore >= pixel
        idx = np.searchsorted(values, data, side="left")
        inside = idx < len(values)
        idx = np.clip(idx, 0, len(values) - 1)
        rgba[:] = colors[idx].astype(np.uint8)
        valid &= inside

    elif ramp == "EXACT":
        matched = np.zeros(data.shape, dtype=bool)
        for v, col in style["entries"]:
            m = data == v
            rgba[m] = col
            matched |= m
        valid &= matched

    rgba[~valid] = 0
    return rgba


def apply_paletted(data, style):

    vals = np.array([e[0] for e in style["entries"]], dtype=np.float64)
    cols = np.array([e[1] for e in style["entries"]], dtype=np.uint8)
    order = np.argsort(vals, kind="stable")
    vals, cols = vals[order], cols[order]

    rgba = np.zeros(data.shape + (4,), dtype=np.uint8)
    finite = np.isfinite(data)
    d = data[finite]
    if style.get("round_float", True) and np.all(vals == np.round(vals)):
        d = np.rint(d)

    pos = np.clip(np.searchsorted(vals, d), 0, len(vals) - 1)
    hit = vals[pos] == d
    out = np.zeros((d.size, 4), dtype=np.uint8)
    out[hit] = cols[pos[hit]]
    rgba[finite] = out
    return rgba


def apply_gray(data, style):
    """Banda singola in scala di grigi con stretch min/max."""
    g = _stretch(data, style["min"], style["max"])
    if style["gradient"] == "WhiteToBlack":
        g = 255 - g
    alpha = np.where(np.isfinite(data), 255, 0).astype(np.uint8)
    return np.dstack([g, g, g, alpha])


def apply_multiband(bands_data, style):
    """Composizione RGB da più bande (es. ENVI multispettrale)."""
    channels, valid = [], None
    for arr, cfg in zip(bands_data, style["bands"]):
        channels.append(_stretch(arr, cfg["min"], cfg["max"]))
        v = np.isfinite(arr)
        valid = v if valid is None else (valid & v)
    alpha = np.where(valid, 255, 0).astype(np.uint8)
    return np.dstack(channels + [alpha])


def read_band(ds, band_number):
    """Legge una banda come float con NoData -> NaN."""
    band = ds.GetRasterBand(band_number)
    arr = band.ReadAsArray().astype(np.float64)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def render_with_style(ds, style):
    """Applica lo stile al dataset GDAL e restituisce un array RGBA (righe x colonne x 4)."""
    t = style["type"]
    if t == "multibandcolor":
        rgba = apply_multiband([read_band(ds, b["band"]) for b in style["bands"]], style)
    else:
        data = read_band(ds, style["band"])
        rgba = {"singlebandpseudocolor": apply_pseudocolor,
                "paletted": apply_paletted,
                "singlebandgray": apply_gray}[t](data, style)

    if style["opacity"] < 1:
        rgba[..., 3] = (rgba[..., 3] * style["opacity"]).astype(np.uint8)
    return rgba


# ---------------------------------------------------------------------------
# 3. Scrittura PNG georeferenziato
# ---------------------------------------------------------------------------

def save_georeferenced_png(rgba, geotransform, projection_wkt, out_png):
    """
    Salva un array RGBA come PNG + world file (.pgw) + .aux.xml + .prj.

    Usa il driver PNG di GDAL con WORLDFILE=YES, così la georeferenziazione
    viene scritta in modo coerente con quello che QGIS si aspetta.
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    rows, cols, _ = rgba.shape

    mem = gdal.GetDriverByName("MEM").Create("", cols, rows, 4, gdal.GDT_Byte)
    mem.SetGeoTransform(geotransform)
    if projection_wkt:
        mem.SetProjection(projection_wkt)
    for i in range(4):
        mem.GetRasterBand(i + 1).WriteArray(rgba[..., i])
    mem.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)

    gdal.GetDriverByName("PNG").CreateCopy(str(out_png), mem, options=["WORLDFILE=YES"])
    mem = None

    # GDAL scrive il world file come .wld: lo rinominiamo nel classico .pgw
    wld = out_png.with_suffix(".wld")
    if wld.exists():
        wld.replace(out_png.with_suffix(".pgw"))

    if projection_wkt:
        out_png.with_suffix(".prj").write_text(projection_wkt)
    return out_png


# ---------------------------------------------------------------------------
# 4. Conversione di un file e di una cartella
# ---------------------------------------------------------------------------

def convert_raster(input_path, qml_path, output_dir=None):
    """
    Converte un singolo raster (GeoTIFF o ENVI) in PNG georeferenziato con stile QGIS.

    Per ENVI passa il file dati (es. 'scena.dat' o 'scena'), non il '.hdr':
    GDAL trova da solo l'header accanto.

    Esempio:
        convert_raster("dem.tif", "stile_dem.qml", "output/")
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir) if output_dir else input_path.parent

    ds = gdal.Open(str(input_path))
    gt = ds.GetGeoTransform(can_return_null=True)
    if gt is None:
        raise ValueError(f"{input_path.name}: raster senza georeferenziazione")

    style = read_qml_style(qml_path)
    rgba = render_with_style(ds, style)
    out = save_georeferenced_png(rgba, gt, ds.GetProjection(),
                                 output_dir / f"{input_path.stem}.png")
    ds = None
    return out


def batch_convert_matching_qml(file_list, output_folder, default_qml=None):
    qml = default_qml
    for raster in map(Path, file_list):
        try:
            convert_raster(raster, qml, output_folder)
            print(f"OK      {raster.name}  (stile: {Path(qml).name})")
        except Exception as e:
            print(f"ERRORE  {raster.name}: {e}")




# ---------------------------------------------------------------------------
# Esempio d'uso
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    shp = gpd.read_file(f"/home/rossi/mnt/hav/soil/ancillary_data/mappe_catastali/ApulianTav/FG/FG.gpkg")
    with rasterio.open(f"/home/rossi/mnt/hav/soil/ancillary_data/mappe_catastali/ApulianTav/FG/FG.tif") as src:
        raster_parcel = src.read(1).astype('int64')
        crs = src.crs
        trsf = src.transform
    shp = shp.to_crs(crs)
    field_indices, pixel_counts_dict = get_field_idx(raster_parcel)
    save_field_indices(field_indices, f"/home/rossi/mnt/hav/soil/ancillary_data/mappe_catastali/ApulianTav/FG/FG_idx.npz", raster_parcel.shape, transform=trsf, crs=crs)

    ANNO = 2025
    RON = 'A146'
    match = re.search(r'([AD])(\d{3})', RON)
    ORBITA = match.group(1)
    TRACK = match.group(2)
    # Tutta una cartella con lo stesso stile
    for flag in [ 'VWC', 'rough']:
        if flag == 'VWC':
            raster_in = f"/home/rossi/mnt/hav/soil/work/data_SR/VWC/output_VWC_V11/ApulianTav/output_VWC_S1_{RON}_0.1_{ANNO}_merged/"
            print(os.listdir(raster_in))
            file_list = [os.path.join(raster_in, f) for f in os.listdir(raster_in) if re.search('VWC_sm_\d{8}.tif$', f)]
            stile = f"/home/rossi/etc/etc/VWC_style.qml"
            fieldscale_out = f"/home/rossi/mnt/hav/soil/work/data_SR/VWC/output_VWC_V11/ApulianTav/output_VWC_S1_{RON}_0.1_{ANNO}_merged_fieldscale/"
            png_out = f"/home/rossi/mnt/hav/soil/work/data_SR/VWC/output_VWC_V11/ApulianTav/output_VWC_S1_{RON}_0.1_{ANNO}_merged_png/"
        elif flag == 'SSM':
            raster_in = f"/home/rossi/mnt/hav/soil/work/data_SR/ApulianTav/S1_SSM_clipped_{RON}/"
            file_list = [os.path.join(raster_in, f) for f in os.listdir(raster_in) if re.search(f'clipped_SSM_P_{ANNO}', f)]
            print(file_list)
            stile = f"/home/rossi/etc/etc/colors-4.qml"
            fieldscale_out = f"/home/rossi/mnt/hav/soil/work/data_SR/ApulianTav/S1_SSM_clipped_{RON}_fieldscale/"
            png_out = f"/home/rossi/mnt/hav/soil/work/data_SR/ApulianTav/S1_SSM_clipped_{RON}_png/"
        elif flag == 'rough':
            raster_in = f"/home/rossi/mnt/hav/soil/work/data_SR/VWC/roughness_V11/ApulianTav/bare_roughness_{ANNO}_S1_{RON}/output_roughness_S1_{RON}_{ANNO}_cycle1/"
            stile = f"/home/rossi/etc/etc/Rough_style.qml"
            file_list = [os.path.join(raster_in, f) for f in os.listdir(raster_in) if re.search('roughness_preveg_\d{8}.tif$', f)]
            fieldscale_out =  f"/home/rossi/mnt/hav/soil/work/data_SR/VWC/roughness_V11/ApulianTav/bare_roughness_{ANNO}_S1_{RON}_fieldscale/"
            png_out = f"/home/rossi/mnt/hav/soil/work/data_SR/VWC/roughness_V11/ApulianTav/bare_roughness_{ANNO}_S1_{RON}_png/"


        # Creo i percorsi in uscita
        os.makedirs(fieldscale_out, exist_ok = True)
        os.makedirs(png_out, exist_ok = True)

        stack = load_stack_from_pathlist(file_list, name="stack", chunks="auto")

        get_field_scale_info_fast(field_indices, pixel_counts_dict, shp, stack, fieldscale_out, flag, ANNO, ORBITA, TRACK)
        df_mean = pd.read_excel(f"{fieldscale_out}/{flag}_mean_fieldscale_{str(ANNO)}_{RON}.xlsx")
        stack_fieldscale_mean = stack_from_mean_df(df_mean, field_indices, stack, id_col="RASTER_ID")

        save_stack_as_geotiffs(stack_fieldscale_mean, output_folder=fieldscale_out, folder_fallback=fieldscale_out, param=flag)
        file_list_fieldscale = [os.path.join(fieldscale_out, f) for f in os.listdir(fieldscale_out) if re.search('.tif$', f)]



        batch_convert_matching_qml(file_list_fieldscale, png_out, default_qml = stile)

    pass
