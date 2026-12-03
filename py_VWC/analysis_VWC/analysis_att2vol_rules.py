"""
Analisi delle regole att2vol (soglia sul salto di VH, frame nodata, durata del suolo attenuato).

Contesto (02/12/2026): nei campi di frumento SENSAGRI D124 2018 il VWC arriva a 15-40 kg/m2. Causa:
nei pixel con att2vol il suolo attenuato è invertito con b = bpp * BPP_VOL_RATIO (1/5) in TUTTI i
frame; nel frumento la fase di suolo attenuato dura mesi con forte attenuazione del VV, quindi il VWC
risulta circa 5 volte più alto. Nel frumento l'att2vol nasce da un salto brusco del VH (+8/+10 dB in
una data), nel pomodoro e nella barbabietola da una salita graduale.

Lo script NON modifica gli output: rifà la regola att2vol (3 frame non volume + 3 di volume, poi
ripiego con 2 su 3) sui pixel dei campi di prova e confronta:
  V17         regola attuale (riproduce le mappe V17)
  combinata   + salto VH(t) - ultimo VH valido prima di t <= J_MAX dB
              + frame con classe nodata (0 o mancante) non contati come "non volume"
  durata_D    combinata + att2vol entro D giorni dal bare2veg (D in DUR_MAX_LIST). Scartata: la
              barbabietola ha durate simili al frumento (mediana 48 giorni); resta solo nel CSV.
  varianteB   combinata + nessun "ingresso brusco" in volume prima dell'att2vol nello stesso ciclo:
              ingresso brusco = frame t dopo il bare2veg in classe volume, con ultimo frame di classe
              valida (1 o 2) prima di t non volume e salto VH(t) - ultimo VH valido > J_MAX dB.
              Se il pixel ha avuto un ingresso brusco, gli att2vol successivi non valgono.

Grafici per campo: VH, frazione in classe volume, SSM (prodotto SMOSAR, mediana del campo; 0 = dato
mancante), VWC medio del campo.

Stima del VWC: nei pixel che perdono l'att2vol, il VWC di suolo attenuato è VWC_V17 * BPP_VOL_RATIO
(il VWC è proporzionale a 1/b). La stima è esatta solo nei frame di suolo attenuato, cioè fino
all'att2vol V17 del pixel; dopo non è calcolabile senza rieseguire il main (nel grafico la curva si
ferma lì). I pixel che cambiano solo la data di att2vol non sono ricalcolati.

Output in OUT_DIR: grafici per campo, grafici di sintesi e CSV per pixel.
"""
import os
import re
import sys
import glob
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)   # medie su colonne tutte NaN
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from py_VWC.utils.utils_SQLite_quaries import get_filtered_data, get_masking_data

############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
BASE = "/hav/soil/work/data_SR/VWC"
V = 17
version = f"_V{V}"
BPP = {"ApulianTav": 0.1, "Cologne": 0.12}
BPP_VOL_RATIO = 1 / 5          # come nel run V17
VH_CLASS_THRESH = -14.0        # soglia delle mappe di classe (solo per il grafico)
J_MAX = 5.0                    # salto massimo di VH (dB) al primo frame di volume
DUR_MAX_LIST = [30, 45, 60, 90]   # giorni massimi tra bare2veg e att2vol
OUT_DIR = f"/home/rossi/VWC/analysis_att2vol_rules{version}"

SARAGRI_SHP = ("/home/rossi/mnt/ocean/projects/ASI_SARAGRI_multimission_multifrequency/ground_data/"
               "ApulianTavoliere/SARAGRI_campagna2022/2022_FRUMENTO/FRUMENTO.shp")

# colori: primi tre slot della palette categoriale di riferimento (ordine fisso)
COL = {"V17": "#257de0", "combinata": "#f47230", "varianteB": "#00b894"}
# regole mostrate nei grafici: V17 e regola V18 (salto + nodata, implementata nel main _V18).
# La variante B e la durata restano solo nel CSV; per mostrarle aggiungere "varianteB" a PLOT_RULES.
PLOT_RULES = ["V17", "combinata"]
PLOT_LABELS = {"V17": "V17", "combinata": f"V18 (salto ≤{J_MAX:.0f} dB + nodata)", "varianteB": "variante B"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False})


############################################
# ------------- CAMPI DI PROVA -------------
############################################
def shp_sensagri(y):
    g = gpd.read_file(f"/home/rossi/VWC/SENSAGRI/boundaries_{y}/boundaries_{y}.shp")
    g = g[g.Ref.notna()].copy()
    g["nome"] = g.Ref.astype(str)
    g["gruppo"] = np.where(g.CROP == "Wheat", "frumento SENSAGRI", "altre colture")
    return g


def shp_isaform(y):
    g = gpd.read_file("/home/rossi/VWC/ISAFORM_2021_2022/Pomodoro_ISAFORM/Pomodoro_ISAFORM.shp")
    g["name"] = g["name"].astype(str).str.strip()
    g = g[(g.ANNO.astype(int) == y) & g.name.isin(["STR", "WW"] if y == 2021 else ["avg_field"])].copy()
    g["nome"] = g.name
    g["gruppo"] = "pomodoro"
    return g


def shp_icos():
    g = gpd.read_file("/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp")
    g = g[g["LUSE_NOTES"].astype(str).str.strip() == "ICOS field"].copy()
    g["nome"] = "ICOS"
    g["gruppo"] = "barbabietola"
    return g


def shp_saragri():
    g = gpd.read_file(SARAGRI_SHP)
    g["nome"] = [f"SARAGRI_{i + 1}" for i in range(len(g))]
    g["gruppo"] = "frumento SARAGRI"
    return g


# (sito, anno, traccia, shapefile, all_touched): all_touched per i campi molto piccoli (pomodoro)
CASES = [("ApulianTav", 2017, "A146", shp_sensagri(2017), False),
         ("ApulianTav", 2017, "D124", shp_sensagri(2017), False),
         ("ApulianTav", 2018, "A146", shp_sensagri(2018), False),
         ("ApulianTav", 2018, "D124", shp_sensagri(2018), False),
         ("ApulianTav", 2022, "A146", shp_saragri(), False),
         ("ApulianTav", 2022, "D124", shp_saragri(), False),
         ("ApulianTav", 2021, "A146", shp_isaform(2021), True),
         ("ApulianTav", 2021, "D124", shp_isaform(2021), True),
         ("ApulianTav", 2022, "A146", shp_isaform(2022), True),
         ("ApulianTav", 2022, "D124", shp_isaform(2022), True),
         ("Cologne", 2017, "A88", shp_icos(), False),
         ("Cologne", 2017, "D139", shp_icos(), False),
         ("Cologne", 2017, "D37", shp_icos(), False)]
GROUPS = ["pomodoro", "barbabietola", "frumento SENSAGRI", "frumento SARAGRI", "altre colture"]


############################################
# --------------- FUNZIONI -----------------
############################################
def db_by_date(fn, site, orbit, track, d0, d1, *args, which=1):
    """File del DB per data (primo file per data, come concat_and_dedup nel main).
    which: elemento della tupla di get_filtered_data (1 = VH, 4 = SSM)."""
    out = []
    for y in range(d0.year, d1.year + 1):
        df = fn(DB_NAME, site, y, 1, 12, orbit, track, *args)
        if isinstance(df, tuple):
            df = df[which]
        out.append(df)
    df = pd.concat(out)
    df["d"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.drop_duplicates("d", keep="first").set_index("d")["filepath"]


def run_dates(maps_dir, site, y, trk, cyc):
    txt = open(f"{maps_dir}/date_run_{site}_{y}_{trk}_{cyc}.txt").read()
    return pd.DatetimeIndex(pd.to_datetime(re.findall(r"^\s*\d+\s+(\d{4}-\d{2}-\d{2})\s*$", txt, re.M)))


def doy_to_index(doy_vals, doy_axis):
    lut = {int(d): i for i, d in enumerate(doy_axis)}
    return np.array([lut.get(int(v), -1) if np.isfinite(v) and v > -9999 else -1 for v in doy_vals])


def att2vol_rule(is_vol, not_vol, vhdb, last_vh, b2i, jmax=None):
    """Regola att2vol del main (standard 3+3, poi ripiego 2 su 3) sui pixel (colonne).
    Restituisce l'indice dell'ultimo frame non volume (t-1), -1 se assente.
    jmax: scarta le finestre con VH(t) - ultimo VH valido prima di t > jmax (NaN non scarta)."""
    T, n = is_vol.shape
    res = np.full(n, -1)
    for passata in (0, 1):
        for t in range(3, T - 3 + 1):
            after = is_vol[t:t + 3].all(0)
            before = not_vol[t - 3:t].all(0) if passata == 0 else (not_vol[t - 3:t].sum(0) >= 2)
            ok = after & before & (res < 0) & (b2i >= 0) & (t > b2i)
            if jmax is not None:
                ok &= ~((vhdb[t] - last_vh[t]) > jmax)
            res[ok] = t - 1
    return res


def field_case(site, y, trk, shp, all_touched, cyc):
    """Carica i dati dei pixel dei campi per un ciclo e applica le regole."""
    orbit, track = trk[0], trk[1:]
    maps_dir = f"{BASE}/roughness{version}/{site}/mappe_per_VWC_{y}_S1_{trk}"
    dates = run_dates(maps_dir, site, y, trk, cyc)
    a2p = glob.glob(f"{maps_dir}/mappa_att2vol_DOY_{site}_*_{cyc}.tif")[0]
    b2p = glob.glob(f"{maps_dir}/mappa_bare2veg_DOY_{site}_*_{cyc}.tif")[0]
    with rasterio.open(a2p) as r:
        tr, sh, crs = r.transform, r.shape, r.crs
    g = shp.to_crs(crs).reset_index(drop=True)
    lab = rasterize([(geom, i + 1) for i, geom in enumerate(g.geometry)], out_shape=sh, transform=tr,
                    fill=0, all_touched=all_touched)
    rr, cc = np.where(lab > 0)
    if rr.size == 0:
        return None
    win = Window(cc.min(), rr.min(), cc.max() - cc.min() + 1, rr.max() - rr.min() + 1)
    lab = lab[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
    m = lab > 0
    pid = lab[m] - 1

    def rd(f):
        with rasterio.open(f) as src:
            return src.read(1, window=win).astype(float)[m]

    n = int(m.sum())
    nan_px = np.full(n, np.nan)
    cls_f = db_by_date(get_masking_data, site, orbit, track, dates.min(), dates.max(), 2, "S1")
    vh_f = db_by_date(get_filtered_data, site, orbit, track, dates.min(), dates.max(), 0, "S1")
    cls = np.stack([rd(cls_f[d]) if d in cls_f.index else nan_px for d in dates])
    vh = np.stack([rd(vh_f[d]) if d in vh_f.index else nan_px for d in dates])
    ssm_f = db_by_date(get_filtered_data, site, orbit, track, dates.min(), dates.max(), 0, "S1", which=4)
    ssm = np.stack([rd(ssm_f[d]) if d in ssm_f.index else nan_px for d in dates])
    ssm = np.where(ssm > 0, ssm, np.nan)          # 0 = acquisizione mancante, non suolo secco
    vhdb = 10 * np.log10(np.where(vh > 0, vh, np.nan))
    last_vh = np.full_like(vhdb, np.nan)
    cur = np.full(n, np.nan)
    for k in range(len(dates)):
        last_vh[k] = cur
        cur = np.where(np.isfinite(vhdb[k]), vhdb[k], cur)

    doy = np.array([(d - pd.Timestamp(f"{y}-01-01")).days + 1 for d in dates])
    b2i = doy_to_index(rd(b2p), doy)
    a2i_v17 = doy_to_index(rd(a2p), doy)
    is_vol = cls == 2
    rules = {"V17": att2vol_rule(is_vol, ~is_vol, vhdb, last_vh, b2i),
             "combinata": att2vol_rule(is_vol, cls == 1, vhdb, last_vh, b2i, jmax=J_MAX)}
    agree = float(np.mean(rules["V17"] == a2i_v17))

    # variante B: primo ingresso brusco in volume dopo il bare2veg
    T = len(dates)
    last_cls = np.full_like(cls, np.nan)
    cur_c = np.full(n, np.nan)
    for k in range(T):
        last_cls[k] = cur_c
        cur_c = np.where(np.isin(cls[k], [1, 2]), cls[k], cur_c)
    entry = is_vol & (last_cls == 1) & ((vhdb - last_vh) > J_MAX)
    entry &= (np.arange(T)[:, None] > b2i[None, :]) & (b2i[None, :] >= 0)
    first_entry = np.where(entry.any(0), entry.argmax(0), T + 1)
    comb = rules["combinata"]
    rules["varianteB"] = np.where((comb >= 0) & (comb + 1 > first_entry), -1, comb)

    def days(idx):
        ok = (idx >= 0) & (b2i >= 0)
        out = np.full(n, np.nan)
        out[ok] = (dates[idx[ok]] - dates[b2i[ok]]).days
        return out
    dur_comb = days(rules["combinata"])
    for D in DUR_MAX_LIST:
        rules[f"durata_{D}"] = np.where(dur_comb <= D, rules["combinata"], -1)

    # salto all'att2vol V17 (ultimo VH valido)
    a = rules["V17"]
    jump = np.full(n, np.nan)
    ok = a >= 0
    jump[ok] = vhdb[a[ok] + 1, np.where(ok)[0]] - last_vh[a[ok] + 1, np.where(ok)[0]]

    # VWC del ciclo (output V17 del main, prima del merge)
    bpp = BPP[site]
    vwc_files = sorted(glob.glob(f"{BASE}/output_VWC{version}/{site}/output_VWC_S1_{trk}_{bpp}_{y}_{cyc}/VWC_joinsen_*.tif"))
    vwc_dates = pd.DatetimeIndex([pd.Timestamp(re.search(r"(\d{8})\.tif$", f).group(1)) for f in vwc_files])
    vwc = np.stack([rd(f) for f in vwc_files]) if vwc_files else np.empty((0, n))

    px = pd.DataFrame({"sito": site, "anno": y, "traccia": trk, "ciclo": cyc,
                       "campo": g.nome.values[pid], "gruppo": g.gruppo.values[pid],
                       "bare2veg": [dates[i].date() if i >= 0 else None for i in b2i],
                       "salto_VH_att2vol_V17": jump,
                       "durata_V17": days(rules["V17"]), "durata_combinata": dur_comb})
    for k, v in rules.items():
        px[f"att2vol_{k}"] = [dates[i].date() if i >= 0 else None for i in v]
    px["ingresso_brusco"] = [dates[i].date() if i < T else None for i in first_entry]
    return dict(px=px, dates=dates, vhdb=vhdb, cls=cls, ssm=ssm, rules=rules, b2i=b2i, pid=pid, g=g,
                vwc=vwc, vwc_dates=vwc_dates, agree=agree)


def vwc_estimate(case, keep_rule):
    """VWC stimato: pixel che perdono l'att2vol -> VWC_V17 * BPP_VOL_RATIO nei frame fino al loro
    att2vol V17 (suolo attenuato); dopo NaN (non stimabile). Altri pixel: VWC V17."""
    vwc = case["vwc"].copy()
    a17 = case["rules"]["V17"]
    lose = (a17 >= 0) & (case["rules"][keep_rule] < 0)
    dv = case["dates"].values
    a17_dates = np.array([dv[i] if i >= 0 else np.datetime64("NaT") for i in a17], dtype="datetime64[ns]")
    for j in np.where(lose)[0]:
        soil = case["vwc_dates"].values <= a17_dates[j]
        vwc[soil, j] = vwc[soil, j] * BPP_VOL_RATIO
        vwc[~soil, j] = np.nan
    return vwc, lose


def plot_field(case, k_field, title, path):
    """VH (mediana e p10-p90), frazione di pixel in classe volume, VWC medio del campo."""
    m = case["pid"] == k_field
    dates = case["dates"]
    vh = case["vhdb"][:, m]
    frac = np.nanmean(np.where(np.isnan(case["cls"][:, m]), np.nan, case["cls"][:, m] == 2), axis=1)
    fig, ax = plt.subplots(4, 1, figsize=(10, 11.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 2, 3]})
    with np.errstate(all="ignore"):
        med = np.nanmedian(vh, 1); p10 = np.nanpercentile(vh, 10, 1); p90 = np.nanpercentile(vh, 90, 1)
    ax[0].fill_between(dates, p10, p90, color=TXT2, alpha=0.15, linewidth=0, label="VH p10-p90")
    ax[0].plot(dates, med, color=TXT, lw=2, marker="o", ms=4, label="VH mediana")
    ax[0].axhline(VH_CLASS_THRESH, color=TXT2, lw=1, ls=":", label=f"soglia classe {VH_CLASS_THRESH:.0f} dB")
    ax[0].set_ylabel("VH [dB]")
    ax[1].bar(dates, frac, width=4, color=TXT2)
    ax[1].set_ylim(0, 1); ax[1].set_ylabel("frazione\nclasse volume")
    s_ = case["ssm"][:, m]
    s_med = np.nanmedian(s_, 1)
    ax[2].fill_between(dates, np.nanpercentile(s_, 10, 1), np.nanpercentile(s_, 90, 1), color=TXT2, alpha=0.15, linewidth=0)
    ax[2].plot(dates, s_med, color=TXT, lw=2, marker="o", ms=4)
    ax[2].set_ylabel("SSM stimata\n(SMOSAR, mediana)")

    b2 = case["b2i"][m]
    if (b2 >= 0).any():
        d_b2 = dates[int(np.median(b2[b2 >= 0]))]
        for a_ in ax:
            a_.axvline(d_b2, color=TXT2, lw=1.5, ls="--")
        ax[0].text(d_b2, ax[0].get_ylim()[1], " bare2veg (mediana)", color=TXT2, va="top", fontsize=9)

    rule_lbl = {k: v for k, v in PLOT_LABELS.items() if k in PLOT_RULES}
    rule_col = {k: COL[k] for k in rule_lbl}
    rule_ls = {"V17": "-", "combinata": "--", "varianteB": ":"}
    for k, lbl in rule_lbl.items():
        a = case["rules"][k][m]
        n_a = int((a >= 0).sum())
        if n_a:
            d = dates[int(np.median(a[a >= 0]))]
            for a_ in ax:
                a_.axvline(d, color=rule_col[k], lw=2.5, ls=rule_ls[k], alpha=0.9)
        ax[0].plot([], [], color=rule_col[k], lw=2.5, ls=rule_ls[k], label=f"att2vol {lbl} (mediana): {n_a}/{m.sum()} pixel")

    if case["vwc"].size:
        vd = case["vwc_dates"]
        with np.errstate(all="ignore"):
            v17 = np.nanmean(np.where(case["vwc"][:, m] >= 0, case["vwc"][:, m], np.nan), 1)
        ax[3].plot(vd, v17, color=COL["V17"], lw=2, marker="o", ms=4, label="V17")
        for k in [r for r in PLOT_RULES if r != "V17"]:
            est, lose = vwc_estimate(case, k)
            if not lose[m].any():
                continue
            e = np.where(est[:, m] >= 0, est[:, m], np.nan)
            with np.errstate(all="ignore"):
                mean_e = np.nanmean(e, 1)
            # la media del campo è valida solo finché tutti i pixel hanno un valore stimabile
            ref_ok = np.isfinite(np.where(case["vwc"][:, m] >= 0, case["vwc"][:, m], np.nan)).sum(1)
            complete = np.isfinite(e).sum(1) >= ref_ok
            mean_e[~complete] = np.nan
            ax[3].plot(vd, mean_e, color=rule_col[k], lw=2, ls=rule_ls[k], marker="o", ms=4,
                       label=f"stima {rule_lbl[k]} (solo suolo attenuato)")
        ax[3].set_ylabel("VWC medio campo [kg/m²]")
        ax[3].legend(loc="upper left", frameon=False, fontsize=9)
    ax[0].legend(loc="lower left", frameon=False, fontsize=8, ncol=2)
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.suptitle(title, color=TXT, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


############################################
# ----------------- LOOP -------------------
############################################
os.makedirs(f"{OUT_DIR}/campi", exist_ok=True)
all_px = []
for site, y, trk, shp, at in CASES:
    for cyc in ["cycle1", "cycle2"]:
        case = field_case(site, y, trk, shp, at, cyc)
        if case is None:
            continue
        print(f"{site} {y} {trk} {cyc}: {len(case['pid'])} pixel, accordo regola simulata / mappe V17 = {case['agree']:.3f}")
        all_px.append(case["px"])
        for k_field, name in enumerate(case["g"].nome):
            m = case["pid"] == k_field
            if not (case["rules"]["V17"][m] >= 0).any():
                continue                       # grafico solo per i campi con att2vol in V17
            grp = case["g"].gruppo.iloc[k_field]
            plot_field(case, k_field, f"{name} ({grp}) - {site} {trk} {y} {cyc}",
                       f"{OUT_DIR}/campi/{grp.replace(' ', '_')}_{name}_{site}_{trk}_{y}_{cyc}.png")

PX = pd.concat(all_px, ignore_index=True)
PX.to_csv(f"{OUT_DIR}/pixel_att2vol_regole.csv", index=False)

# --- sintesi per gruppo di colture ---
rule_cols = ["V17", "combinata", "varianteB"] + [f"durata_{D}" for D in DUR_MAX_LIST]
summ = PX.groupby("gruppo").apply(lambda d: pd.Series(
    {"pixel": len(d), **{r: int(d[f"att2vol_{r}"].notna().sum()) for r in rule_cols},
     "salto_mediano_V17": d.salto_VH_att2vol_V17.median(),
     "durata_mediana_V17": d.durata_V17.median()}), include_groups=False).reindex(GROUPS).dropna(how="all")
summ.to_csv(f"{OUT_DIR}/sintesi_gruppi.csv")
print(summ.round(1).to_string())

groups = [g for g in GROUPS if g in summ.index]
# --- grafico: salto di VH e durata del suolo attenuato all'att2vol V17, per gruppo ---
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a_, col, lbl, thr in [(ax[0], "salto_VH_att2vol_V17", "salto VH al primo frame di volume [dB]", [J_MAX]),
                          (ax[1], "durata_V17", "giorni tra bare2veg e att2vol", DUR_MAX_LIST)]:
    data = [PX.loc[(PX.gruppo == g) & PX[col].notna(), col].values for g in groups]
    bp = a_.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=True,
                    medianprops=dict(color=TXT, lw=2), boxprops=dict(facecolor="#d9e6f7", edgecolor=TXT2),
                    whiskerprops=dict(color=TXT2), capprops=dict(color=TXT2),
                    flierprops=dict(marker="o", ms=3, markerfacecolor=TXT2, markeredgecolor="none", alpha=0.5))
    a_.set_yticks(range(1, len(groups) + 1), [f"{g}\n(n={len(d)})" for g, d in zip(groups, data)])
    for t in thr:
        a_.axvline(t, color=COL["combinata"] if col.startswith("salto") else TXT2, lw=1.2, ls="--")
    a_.set_xlabel(lbl)
ax[0].set_title(f"Salto di VH all'att2vol V17 (soglia {J_MAX:.0f} dB)", color=TXT)
ax[1].set_title("Durata del suolo attenuato in V17 (linee: " + ", ".join(map(str, DUR_MAX_LIST)) + " gg)", color=TXT)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/salto_e_durata_per_coltura.png", dpi=150); plt.close(fig)

# --- grafico: quota di pixel con att2vol per regola, per gruppo ---
show = PLOT_RULES
labels = PLOT_LABELS
colors = [COL[k] for k in show]
x = np.arange(len(groups)); w = 0.8 / len(show)
fig, a_ = plt.subplots(figsize=(11, 5))
for i, (r, c) in enumerate(zip(show, colors)):
    vals = summ.loc[groups, r].values
    bars = a_.bar(x + (i - (len(show) - 1) / 2) * w, vals, w - 0.03, color=c, label=labels[r])
    for b, v in zip(bars, vals):
        a_.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(v)}", ha="center", va="bottom", fontsize=8, color=TXT2)
a_.set_xticks(x, groups)
a_.set_ylabel("pixel con att2vol (somma su tracce e cicli)")
a_.legend(frameon=False)
a_.set_title("Pixel con att2vol per regola", color=TXT)
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/pixel_att2vol_per_regola.png", dpi=150); plt.close(fig)
print(f"Output in {OUT_DIR}")
