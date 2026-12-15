"""Serie VWC per campo del frumento SENSAGRI 2018 (Tavoliere): V18 contro V19.

Per ogni orbita (A146, D124, A44) e campo: media di campo VWC merged V18 e V19 (bpp 0.1),
biomassa fresca in situ (kg/m2), data att2vol (mediana dei pixel del campo, ciclo 1 e 2)
con quota di pixel da ripiego (mappa_att2vol_source: 0 standard, 1 ripiego).
Uscite in /home/rossi/VWC/analysis_insitu_versions/serie_frumento_2018_V18_V19.png e .csv
"""
import sys
import numpy as np, pandas as pd, rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import glob, re, types
import geopandas as gpd
from rasterio.features import geometry_mask

H = "/hav/soil/work/data_SR/VWC"
# funzioni copiate da analysis_insitu_versions.py (che non si può importare senza rieseguirlo)
def merged_files(V, site, ron, bpp, y):
    fs = sorted(glob.glob(f"{H}/output_VWC_{V}/{site}/output_VWC_S1_{ron}_{bpp}_{y}_merged/VWC_merged_*.tif"))
    return {pd.Timestamp(re.search(r"(\d{8})\.tif$", f).group(1)): f for f in fs}


def grid(f):
    with rasterio.open(f) as s: return s.transform, (s.height, s.width), s.crs


def poly_masks(shp, namecol, tr, sh, crs, min_px=3):
    g = shp.to_crs(crs); out = {}
    for n, geo in zip(g[namecol], g.geometry):
        if geo is None or geo.is_empty: continue
        m = geometry_mask([geo], out_shape=sh, transform=tr, invert=True)
        if m.sum() < min_px: m = geometry_mask([geo], out_shape=sh, transform=tr, invert=True, all_touched=True)
        if m.sum(): out[str(n).strip()] = m
    return out


def field_means(files, masks):
    rows = []
    for d, f in files.items():
        with rasterio.open(f) as s: a = s.read(1).astype(float); nd = s.nodata
        if nd is not None and not np.isnan(nd): a[a == nd] = np.nan
        for n, m in masks.items():
            v = a[m]; ok = v[np.isfinite(v) & (v >= 0)]
            rows.append(dict(field=n, date=d, VWC=ok.mean() if ok.size else np.nan,
                             frac_zero=(ok == 0).mean() if ok.size else np.nan))
    return pd.DataFrame(rows)



IV = types.SimpleNamespace(H=H, merged_files=merged_files, grid=grid, poly_masks=poly_masks, field_means=field_means)

Y, BPP, SITE = 2018, "0.1", "ApulianTav"
RONS = ["A146", "D124", "A44"]
VERS = {"V18": "10", "V19": "12"}          # M_FINE nel nome delle mappe
COL = {"V18": "#4C72B0", "V19": "#DD5143"}
OUT = "/home/rossi/VWC/analysis_insitu_versions"

shp = gpd.read_file(f"/home/rossi/VWC/SENSAGRI/boundaries_{Y}/boundaries_{Y}.shp")
shp = shp[shp.Ref.notna() & (shp.CROP == "Wheat")].copy(); shp["Ref"] = shp.Ref.astype(str).str.strip()
bio = pd.read_excel("/home/rossi/VWC/SENSAGRI/JC_ITALY_BIOM&YIELD_2018_Fresh_Biomass_ord.xlsx")
rows = []
for ref in shp.Ref:
    rr = bio[bio.Ref_N.astype(str).str.strip().str.lower().str.contains(re.escape(ref.lower()), na=False)]
    lg = rr.melt(id_vars=["Unnamed: 0", "Ref_N"], var_name="date", value_name="biom").dropna(subset=["biom"])
    lg["date"] = pd.to_datetime(lg.date, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    lg["biom"] = pd.to_numeric(lg.biom, errors="coerce")
    rows += [dict(field=ref, date=d, biom=v) for d, v in zip(lg.date, lg.biom) if pd.notna(d) and pd.notna(v)]
ins = pd.DataFrame(rows).groupby(["field", "date"], as_index=False).biom.mean()


def att2vol_campo(V, ron, masks):
    """Data att2vol mediana per campo e quota ripiego, per ciclo."""
    out = []
    d = f"{IV.H}/roughness_{V}/{SITE}/mappe_per_VWC_{Y}_S1_{ron}"
    for c in ["cycle1", "cycle2"]:
        with rasterio.open(f"{d}/mappa_att2vol_DOY_{SITE}_{VERS[V]}_{c}.tif") as s: doy = s.read(1).astype(float)
        with rasterio.open(f"{d}/mappa_att2vol_source_{SITE}_{VERS[V]}_{c}.tif") as s: src = s.read(1).astype(float)
        for n, m in masks.items():
            v = doy[m]; ok = np.isfinite(v) & (v > -9000)
            sr = src[m][ok]
            out.append(dict(ver=V, RON=ron, field=n, cycle=c, frac_att2vol=ok.mean(),
                            date_att2vol=(pd.Timestamp(f"{Y}-01-01") + pd.Timedelta(days=np.median(v[ok]) - 1)) if ok.any() else pd.NaT,
                            frac_ripiego=(sr == 1).mean() if sr.size else np.nan))
    return out


series, a2v = [], []
for ron in RONS:
    for V in VERS:
        files = IV.merged_files(V, SITE, ron, BPP, Y)
        tr, sh, crs = IV.grid(next(iter(files.values())))
        masks = IV.poly_masks(shp, "Ref", tr, sh, crs)
        series.append(IV.field_means(files, masks).assign(ver=V, RON=ron))
        a2v += att2vol_campo(V, ron, masks)
S = pd.concat(series); A = pd.DataFrame(a2v)
S.to_csv(f"{OUT}/serie_frumento_{Y}_V18_V19.csv", index=False)
A.to_csv(f"{OUT}/att2vol_frumento_{Y}_V18_V19.csv", index=False)
print(A[A.frac_att2vol > 0.2].sort_values(["RON", "field", "cycle", "ver"]).to_string())

fields = sorted(shp.Ref.unique())
fig, axs = plt.subplots(len(fields), len(RONS), figsize=(13, 2.1 * len(fields)), sharex=True, sharey=True)
x0, x1 = pd.Timestamp(f"{Y-1}-11-01"), pd.Timestamp(f"{Y}-07-31")
for j, ron in enumerate(RONS):
    for i, f in enumerate(fields):
        ax = axs[i, j]
        for V in VERS:
            s = S[(S.RON == ron) & (S.field == f) & (S.ver == V)].sort_values("date")
            s = s[(s.date >= x0) & (s.date <= x1)]
            ax.plot(s.date, s.VWC, "-o", ms=2.5, lw=1.2, color=COL[V], label=V)
            for _, r in A[(A.RON == ron) & (A.field == f) & (A.ver == V) & (A.frac_att2vol > 0.2)].iterrows():
                if x0 <= r.date_att2vol <= x1:
                    ax.axvline(r.date_att2vol, color=COL[V], ls="--" if r.frac_ripiego < 0.5 else ":", lw=1)
        b = ins[(ins.field == f) & (ins.date >= x0) & (ins.date <= x1)]
        ax.plot(b.date, b.biom, "k^", ms=5, label="in situ")
        ax.grid(alpha=0.3)
        if i == 0: ax.set_title(f"{ron} (bpp {BPP})")
        if j == 0: ax.set_ylabel(f"{f}\nVWC (kg/m²)")
axs[0, 0].legend(fontsize=7, loc="upper left")
fig.autofmt_xdate()
fig.suptitle(f"Frumento SENSAGRI {Y}: VWC media di campo V18 e V19 e biomassa fresca in situ", y=0.995)
fig.text(0.01, 0.003, "Linee verticali: data att2vol mediana del campo (solo se >20% dei pixel); "
         "tratteggio = regola standard prevalente, puntini = ripiego prevalente.", fontsize=8)
fig.tight_layout(rect=(0, 0.015, 1, 0.99))
fig.savefig(f"{OUT}/serie_frumento_{Y}_V18_V19.png", dpi=130)
print("salvato", f"{OUT}/serie_frumento_{Y}_V18_V19.png")
