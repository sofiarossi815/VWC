# VWC

Vegetation water content (VWC) retrieval from Sentinel-1 SAR time series, with phenological tracking (bare→veg, att→vol, vol→att, veg→bare) and up to two crop cycles per year.

## Layout

| Folder | Content |
|---|---|
| `py_VWC/main_VWC/` | Main pipeline scripts (current version: `main_VWC_V11.py`) |
| `py_VWC/utils/` | Shared functions: DB queries, VWC models, phenological tracking, checks, post-processing |
| `py_VWC/` | Analysis, plotting and pre/post-processing scripts |
| `scripts_VWC_2D/` | Dielectric models (Hallikainen, Dobson, Mironov), 2D C/L-band scripts, input file lists |
| `scripts/` | Early 1D experiments and plots |

Data and outputs (site folders, `output_VWC*`, `roughness*`, …) are **not** in the repository.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

GDAL and QGIS Python bindings come from the system (`apt install python3-gdal qgis`).

The scripts import `py_VWC.*` and `scripts_VWC_2D.*`, so the repository root must be on `PYTHONPATH`:

```bash
export PYTHONPATH=/home/rossi/VWC:$PYTHONPATH
python py_VWC/main_VWC/main_VWC_V11.py
```

## External dependencies

- SQLite metadata DB: `/home/rossi/PySQLite/sentinel1_metadata.db`
- Input/output share: `/hav/soil/work/data_SR/VWC/`
