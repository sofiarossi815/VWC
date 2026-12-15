"""
Confronto tra versioni del VWC merged (es. V11 / V17 / V18 / V19) e le misure in situ.
(V19, 14/12/2026) versioni da riga di comando (default V18,V19), orbite A44 e A15, campi SARSense 2019.

Siti: SARAGRI 2022 (frumento, ESU1-3), ISAFORM 2021-2022 (pomodoro), SENSAGRI 2017-2018
(tutti i campi con biomassa), ICOS Selhausen 2015-2017 (Cologne).
Stessa logica degli explore_*: media di campo dei pixel >= 0, abbinamento alla data SAR più
vicina entro TOL, ogni misura in situ usata una sola volta.
Differenza: per SENSAGRI e ICOS i pixel vengono dai poligoni (centro nel poligono, all_touched
se < 3 pixel) e non dai raster delle colture; il confronto tra versioni resta omogeneo.

Output (OUT):
  coppie_insitu_<versioni>.csv   una riga per coppia SAR - in situ e versione
  stats_<versioni>.txt           r, bias, RMSE, zeri, max per sito/anno/RON/bpp e per sito/bpp,
                                 su tutte le coppie e sulle sole coppie comuni a tutte le versioni
RECALC = False rilegge il CSV senza riestrarre le medie dalle mappe (l'estrazione richiede ~15 min).
"""
import glob, os, re, sys, warnings
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import geometry_mask
from scipy.stats import pearsonr
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)

H = "/hav/soil/work/data_SR/VWC"
# versioni da confrontare (cartelle output_VWC_<V>); da riga di comando: python analysis_insitu_versions.py V18,V19
VERS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["V18", "V19"]
TOL = pd.Timedelta("5 days")       # tolleranza SAR - in situ (t_days degli explore)
OUT = "/home/rossi/VWC/analysis_insitu_versions"
TAG = "_".join(VERS)
CSV = f"{OUT}/coppie_insitu_{TAG}.csv"
RECALC = False
os.makedirs(OUT, exist_ok=True)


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


def match(fm, ins):
    """fm: field,date,VWC ; ins: field,date,biom -> coppie (misura in situ usata una volta)."""
    out = []
    for n, b in ins.groupby("field"):
        v = fm[(fm.field == n)].dropna(subset=["VWC"]).sort_values("date")
        if v.empty: continue
        b = b.sort_values("date").assign(date_biom=lambda x: x.date)
        m = pd.merge_asof(v, b[["date", "date_biom", "biom"]], on="date", direction="nearest", tolerance=TOL).dropna(subset=["biom"])
        out.append(m)
    if not out: return pd.DataFrame(columns=["field", "date", "VWC", "date_biom", "biom", "dd"])
    m = pd.concat(out); m["dd"] = (m.date - m.date_biom).dt.days.abs()
    return m.sort_values("dd").drop_duplicates(["field", "date_biom"]).sort_values(["field", "date"])


def stats(x, y):
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) == 0: r = p = np.nan
    else: r, p = pearsonr(x, y)
    return dict(n=len(x), r=r, p=p, bias=np.mean(x - y) if len(x) else np.nan,
                RMSE=np.sqrt(np.mean((x - y) ** 2)) if len(x) else np.nan, n_zero=int((x == 0).sum()))


def estrai():
    # ------------------------------------------------------------------ casi: (sito, anno, RON, bpp, masks_fn, insitu)
    CASES = []

    # SARAGRI 2022 (frumento, ESU1..3 = id del raster SARAGRI_2022_wheat.tif)
    b = pd.read_excel("/home/rossi/VWC/SARAGRI/Dataset_SARAGRI_CREA_Durum Wheat & Mustard_2022.xlsx")
    b = b.rename(columns={c: ("Ref_N" if "Ref_N" in c else "Date" if "Date" in c else c) for c in b.columns})
    b.columns = b.columns.str.strip(); b = b[b.Ref_N.str.startswith("FRU", na=False)]
    rows = []
    for i in [1, 2, 3]:
        s = b[b.Ref_N.str.contains(rf"ESU{i}(?!\d)", regex=True, na=False)]
        s = s.assign(date=pd.to_datetime(s.Date)).groupby("date", as_index=False).VWC_avg.mean()
        rows += [dict(field=str(i), date=d, biom=v) for d, v in zip(s.date, s.VWC_avg)]
    ins_sar = pd.DataFrame(rows).dropna()
    with rasterio.open("/home/rossi/VWC/SARAGRI/SARAGRI_2022_wheat.tif") as s: crop = s.read(1)
    for ron in ["A146", "D124", "A44"]:
        for bpp in ["0.1", "0.12"]:
            CASES.append(("SARAGRI", 2022, ron, bpp, lambda tr, sh, crs: {str(i): crop == i for i in [1, 2, 3]}, ins_sar))

    # ISAFORM pomodoro 2021 (STR, WW) e 2022 (avg_field)
    shp_isa = gpd.read_file("/home/rossi/VWC/ISAFORM_2021_2022/Pomodoro_ISAFORM/Pomodoro_ISAFORM.shp")
    shp_isa["name"] = shp_isa.name.astype(str).str.strip(); shp_isa["ANNO"] = shp_isa.ANNO.astype(int)
    for y, flds in [(2021, ["STR", "WW"]), (2022, ["avg_field"])]:
        d = pd.read_excel(f"/home/rossi/VWC/ISAFORM_2021_2022/SMARTIES_{y}.xlsx"); d.columns = d.columns.str.strip()
        d = d[d.Plant_Weat_Biomass_Avg_kg_m2.notna()]
        ins = pd.DataFrame(dict(field=d.field.astype(str).str.strip(), date=pd.to_datetime(d.data).dt.normalize(),
                                biom=pd.to_numeric(d.Plant_VWC_Avg_kg_m2, errors="coerce"))).dropna()
        sh_y = shp_isa[(shp_isa.ANNO == y) & shp_isa.name.isin(flds)]
        for ron in ["A146", "D124", "A44"]:
            for bpp in ["0.1", "0.12"]:
                CASES.append(("ISAFORM", y, ron, bpp, (lambda s: lambda tr, sh, crs: poly_masks(s, "name", tr, sh, crs))(sh_y), ins))

    # SENSAGRI 2017/2018 (boundaries con Ref; biomassa fresca: Ref_N + colonne data)
    BIOM = {2017: "ITALY_BIOM&YIELD_2017_Fresh_Biomass_ord.xlsx", 2018: "JC_ITALY_BIOM&YIELD_2018_Fresh_Biomass_ord.xlsx"}
    CROPS_SENS = {}
    for y in [2017, 2018]:
        shp = gpd.read_file(f"/home/rossi/VWC/SENSAGRI/boundaries_{y}/boundaries_{y}.shp"); shp = shp[shp.Ref.notna()].copy()
        shp["Ref"] = shp.Ref.astype(str).str.strip()
        CROPS_SENS.update({(y, r.lower()): c for r, c in zip(shp.Ref, shp.CROP)})
        bio = pd.read_excel(f"/home/rossi/VWC/SENSAGRI/{BIOM[y]}")
        rows = []
        for ref in shp.Ref:
            rr = bio[bio.Ref_N.astype(str).str.strip().str.lower().str.contains(re.escape(ref.lower()), na=False)]
            if rr.empty: continue
            lg = rr.melt(id_vars=["Unnamed: 0", "Ref_N"], var_name="date", value_name="biom").dropna(subset=["biom"])
            lg["date"] = pd.to_datetime(lg.date, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            lg = lg.dropna(subset=["date"]); lg["biom"] = pd.to_numeric(lg.biom, errors="coerce")
            # come explore_SENSAGRI_v2: merge_asof sulla serie completa del Ref (più righe Ref_N -> tutte)
            rows += [dict(field=ref, date=d, biom=v) for d, v in zip(lg.date, lg.biom)]
        ins = pd.DataFrame(rows).dropna().drop_duplicates(["field", "date"])
        for ron in ["A146", "D124", "A44"]:
            for bpp in ["0.1", "0.12"]:
                CASES.append(("SENSAGRI", y, ron, bpp, (lambda s: lambda tr, sh, crs: poly_masks(s, "Ref", tr, sh, crs))(shp), ins))

    # ICOS (Selhausen) 2015-2017: VWC_ICOS_avg.xlsx, poligono 'ICOS field'
    lu = gpd.read_file("/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp")
    icos_shp = lu[lu.LUSE_NOTES.astype(str).str.strip() == "ICOS field"].assign(nm="ICOS")
    ic = pd.read_excel("/home/rossi/VWC/ICOS_field/VWC_ICOS_avg.xlsx"); ic["Date"] = pd.to_datetime(ic.Date)
    for y in [2015, 2016, 2017]:
        s = ic[ic.Date.dt.year == y]
        ins = s.groupby("Date", as_index=False).VWC_kg_m2_avg.mean().rename(columns={"Date": "date", "VWC_kg_m2_avg": "biom"}).assign(field="ICOS")
        crop_y = ",".join(s.CROP.dropna().astype(str).str.strip().unique())
        for ron in ["D37", "A88", "D139", "A15"]:
            for bpp in ["0.12", "0.14"]:
                CASES.append((f"ICOS ({crop_y})", y, ron, bpp, lambda tr, sh, crs: poly_masks(icos_shp, "nm", tr, sh, crs), ins))

    # SARSense 2019 (barbabietola F01, F04, F47 e altri campi): SARSENSE_VWC_org_agg.xlsx (FID + una colonna
    # per data), poligoni Field_ID del land use SARSense 2019, come explore_SARSENSE_ICOS_rur.py
    sb = pd.read_excel("/home/rossi/VWC/SARSense/SARSENSE_VWC_org_agg.xlsx")
    sb["FID"] = sb.FID.astype(str).str.strip()
    CROPS_SARS = dict(zip(sb.FID.str.lower(), sb.CROP.astype(str).str.strip()))
    ins = sb.drop(columns="CROP").melt(id_vars="FID", var_name="date", value_name="biom")
    ins = ins.assign(field=ins.FID, date=pd.to_datetime(ins.date, errors="coerce"),
                     biom=pd.to_numeric(ins.biom, errors="coerce"))[["field", "date", "biom"]].dropna()
    sars_shp = gpd.read_file("/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp")
    sars_shp = sars_shp[sars_shp.Field_ID.astype(str).str.strip().isin(sb.FID)].assign(
        nm=lambda g: g.Field_ID.astype(str).str.strip())
    for ron in ["D37", "A88", "D139", "A15"]:
        for bpp in ["0.12", "0.14"]:
            CASES.append(("SARSense", 2019, ron, bpp, lambda tr, sh, crs: poly_masks(sars_shp, "nm", tr, sh, crs), ins))

    # ------------------------------------------------------------------ calcolo
    ALL = []
    for site, y, ron, bpp, mfn, ins in CASES:
        sitedir = "Cologne" if site.startswith(("ICOS", "SARSense")) else "ApulianTav"
        files = {V: merged_files(V, sitedir, ron, bpp, y) for V in VERS}
        ref = next((f for V in VERS for f in files[V].values()), None)
        if ref is None: continue
        tr, sh, crs = grid(ref); masks = mfn(tr, sh, crs)
        for V in VERS:
            if not files[V]: continue
            fm = field_means(files[V], masks)
            m = match(fm, ins)
            m = m.assign(site=site, year=y, RON=ron, bpp=bpp, ver=V)
            ALL.append(m)
        print(f"{site} {y} {ron} {bpp}: campi {len(masks)}, " + ", ".join(f"{V} {len(files[V])} date" for V in VERS))

    A = pd.concat(ALL, ignore_index=True)
    A["crop"] = [CROPS_SENS.get((y, f.lower()), "") if s == "SENSAGRI" else
                 CROPS_SARS.get(f.lower(), "") if s == "SARSense" else "" for s, y, f in zip(A.site, A.year, A.field)]
    A.to_csv(CSV, index=False)
    print("salvato", CSV, len(A))


# ------------------------------------------------------------------ statistiche
if RECALC or not os.path.exists(CSV):
    estrai()
A = pd.read_csv(CSV, parse_dates=["date", "date_biom"])
A["site0"] = A.site.str.replace(r" \(.*", "", regex=True)
A.loc[A.site0 == "SENSAGRI", "site0"] = "SENSAGRI " + A.crop.fillna("")
A.loc[A.site0 == "SARSense", "site0"] = "SARSense " + A.crop.fillna("")


def st(g):
    x, y = g.VWC.values, g.biom.values
    r = pearsonr(x, y)[0] if len(x) > 2 and np.std(x) > 0 else np.nan
    return pd.Series(dict(n=len(x), r=r, bias=np.mean(x - y), RMSE=np.sqrt(np.mean((x - y) ** 2)),
                          zeri=int((x == 0).sum()), max=x.max()))


key = ["site0", "year", "RON", "bpp"]
# coppie comuni alle tre versioni (stessa misura in situ, stessa data SAR)
k = key + ["field", "date_biom"]
cnt = A.groupby(k).ver.nunique()
common = cnt[cnt == A.groupby(key).ver.nunique().reindex(cnt.index.droplevel(["field", "date_biom"])).values].index
C = A.set_index(k).loc[common].reset_index()

out_txt = []
for lab, D in [("TUTTE LE COPPIE", A), ("COPPIE COMUNI A TUTTE LE VERSIONI", C)]:
    print(f"\n==================== {lab}: per sito/anno/RON/bpp")
    t = D.groupby(key + ["ver"]).apply(st).unstack("ver")
    t = t[[(m, v) for m in ["n", "r", "bias", "RMSE", "zeri", "max"] for v in VERS if (m, v) in t.columns]]
    print(t.round(2).to_string()); out_txt.append(t.round(2).to_string())
    print(f"\n==================== {lab}: per sito e bpp (anni e tracce insieme)")
    t = D.groupby(["site0", "bpp", "ver"]).apply(st).unstack("ver")
    t = t[[(m, v) for m in ["n", "r", "bias", "RMSE", "zeri", "max"] for v in VERS if (m, v) in t.columns]]
    print(t.round(2).to_string()); out_txt.append(t.round(2).to_string())

with open(f"{OUT}/stats_{TAG}.txt", "w") as f:
    f.write("\n\n".join(out_txt))
print("salvato", f"{OUT}/stats_{TAG}.txt")

# ------------------------------------------------------------------ scatter
# Una riga per sito, una colonna per versione; coppie comuni a tutte le versioni (C).
# I punti oltre AX_MAX (es. le anomalie V17 su SENSAGRI D124 2018) sono disegnati sul bordo
# come triangoli, con il valore scritto accanto; r, bias e RMSE sono calcolati su tutti i punti.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BPP_PLOT = {"SARAGRI": 0.1, "ISAFORM": 0.1, "SENSAGRI Wheat": 0.1, "ICOS": 0.12, "SARSense Sugar beet": 0.12}   # Tavoliere bpp 0.1, Rur 0.12
SITE_LABEL = {"SARAGRI": "SARAGRI 2022 – frumento", "ISAFORM": "ISAFORM 2021-22 – pomodoro",
              "SENSAGRI Wheat": "SENSAGRI 2017-18 – frumento", "ICOS": "ICOS 2015-17 – cereali, barbabietola",
              "SARSense Sugar beet": "SARSense 2019 – barbabietola"}
VER_COLOR = dict(zip(VERS, ["#257de0", "#f47230", "#00b894", "#7a5af8"]))
RON_MARKER = {"A146": "o", "D124": "s", "A44": "^", "D37": "o", "A88": "s", "D139": "D", "A15": "^"}
AX_MAX = 5.0
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]


def panel(ax, d, V, show_legend):
    x, y = d.biom.values, d.VWC.values
    s = stats(y, x)
    ax.plot([0, AX_MAX], [0, AX_MAX], color="0.6", lw=1, ls="--", zorder=1)
    for ron, g in d.groupby("RON"):
        inside = g.VWC <= AX_MAX
        ax.scatter(g.biom[inside], g.VWC[inside], s=36, marker=RON_MARKER.get(ron, "o"),
                   facecolor=VER_COLOR[V], edgecolor="white", linewidth=0.8, alpha=0.85, zorder=3,
                   label=ron)
        for xb, yv in zip(g.biom[~inside], g.VWC[~inside]):
            ax.scatter(xb, AX_MAX * 0.98, marker="^", s=50, facecolor=VER_COLOR[V], edgecolor="black",
                       linewidth=0.6, zorder=4, clip_on=False)
            ax.annotate(f"{yv:.1f}", (xb, AX_MAX * 0.98), xytext=(7, -3), textcoords="offset points",
                        fontsize=8, color="0.2", ha="left", va="center")
    ax.set_xlim(-0.1, AX_MAX); ax.set_ylim(-0.1, AX_MAX); ax.set_aspect("equal")
    ax.grid(color="0.9", lw=0.6); [sp.set_color("0.75") for sp in ax.spines.values()]
    ax.tick_params(colors="0.3", labelsize=9)
    ax.text(0.03, 0.97, f"n = {s['n']}\nr = {s['r']:.2f}\nbias = {s['bias']:.2f}\nRMSE = {s['RMSE']:.2f}",
            transform=ax.transAxes, va="top", fontsize=9, color="0.15",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.85", alpha=0.9))
    if show_legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False,
                  title="traccia", title_fontsize=8)


def scatter_grid(sites, out_path):
    fig, axes = plt.subplots(len(sites), len(VERS), figsize=(3.6 * len(VERS), 3.6 * len(sites)), squeeze=False)
    for i, site in enumerate(sites):
        d0 = C[(C.site0 == site) & (np.isclose(C.bpp.astype(float), BPP_PLOT[site]))]
        for j, V in enumerate(VERS):
            ax = axes[i, j]
            panel(ax, d0[d0.ver == V], V, show_legend=(j == len(VERS) - 1))
            if i == 0: ax.set_title(V, fontsize=12, fontweight="bold", color=VER_COLOR[V])
            if j == 0: ax.set_ylabel(f"{SITE_LABEL[site]}\nbpp {BPP_PLOT[site]}\nVWC SAR [kg/m²]", fontsize=9)
            if i == len(sites) - 1: ax.set_xlabel("VWC in situ [kg/m²]", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print("salvato", out_path)


SITES = [s for s in BPP_PLOT if s in set(C.site0)]
scatter_grid(SITES, f"{OUT}/scatter_{TAG}_tutti_i_siti.png")
for s in SITES:
    scatter_grid([s], f"{OUT}/scatter_{TAG}_{s.replace(' ', '_')}.png")
