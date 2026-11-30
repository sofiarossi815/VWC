import re
import sys
import subprocess

from datetime import datetime
import numpy as np
import rasterio


#########################
# ------ FUNCTIONS ------
#########################

# --- lettura tabella indice -> data dal file "Date Sentinel" ---------------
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


def remap_raster(input_path: str, output_path: str, dates_file: str,
                  nodata_value: int, year: int | None = None):
    index_to_date = parse_dates_file(dates_file)
    lut = build_lookup(index_to_date, nodata_value, year)

    with rasterio.open(input_path) as src:
        profile = src.profile.copy()
        data = src.read(1)
        src_nodata = src.nodata

        # maschera dei pixel validi (codici noti 0..37)
        valid = (data >= 0) & (data < len(lut))
        if src_nodata is not None:
            valid &= (data != src_nodata)

        out = np.full(data.shape, nodata_value, dtype=np.int16)
        out[valid] = lut[data[valid].astype(np.intp)]

        profile.update(dtype=rasterio.int16, nodata=nodata_value, count=1)

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(out, 1)

    n_valid = int(valid.sum())
    n_total = data.size
    print(f"Fatto: {output_path}")
    print(f"Pixel rimappati: {n_valid}/{n_total} "
          f"({100 * n_valid / n_total:.1f}%)")
    print(f"Pixel non validi impostati a nodata={nodata_value}: "
          f"{n_total - n_valid}")

#########################
# ------- INP/OUTP ------
#########################


ANNO = 2022
SITO = "ApulianTav"

RON = "A146"
type = "att2vol"
cycle = '1'
V = '11'
SENS = 'S1'

input_map = f"/home/rossi/mnt/kai/soil/work/data_SR/VWC/roughness_V{V}/{SITO}/mappe_per_VWC_{ANNO}_SENS_{RON}/mappa_{type}_ApulianTav_12_cycle{cycle}.tif"
ouput_map = f"/home/rossi/mnt/kai/soil/work/data_SR/VWC/roughness_V{V}/{SITO}/mappe_per_VWC_{ANNO}_S1_{RON}/mappa_{type}_ApulianTav_12_cycle{cycle}_DOY.tif"
date_file = f"/home/rossi/mnt/kai/soil/work/data_SR/VWC/roughness_V{V}/{SITO}/mappe_per_VWC_{ANNO}_S1_{RON}/date_run_ApulianTav_{ANNO}_{RON}_cycle{cycle}.txt"



#########################
# --------- MAIN --------
#########################



remap_raster(input_map, ouput_map, date_file, -9999, ANNO)


