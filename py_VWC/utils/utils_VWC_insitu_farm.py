import os
import re
import sys
import traceback
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import rioxarray  # noqa: F401  (accessor .rio)
import shapely
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geopandas as gpd
from utils import *
from utils_SQLite_quaries import *
from utils_VWC_calc import *
from utils_phentracking import *
from utils_postprocess import *
from utils_VWC_insitu_v2 import *


############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
ANNI = list(range(2016, 2025))     # 2016 ... 2025 inclusi
M_INIZIO = 1
M_FINE = 10

SENS = 'S1'
POL = 'VV'
flag = 'down+smth'

RONs = ['A146', 'D124']
bpp_list = [0.12, 0.1]
dir_insitu = "/home/rossi/mnt/ocean/data/insitu_data/calibration/AT_c_temp/"

dict_acq_time = {'A146': pd.Timedelta(hours=17, minutes=0),
                 'D124': pd.Timedelta(hours=5, minutes=0),
                 'D37':  pd.Timedelta(hours=5, minutes=0),
                 'A88':  pd.Timedelta(hours=17, minutes=30),
                 'D139': pd.Timedelta(hours=5, minutes=40)
                 }

# --- FARM ---
FARM_SHP  = "/home/rossi/ApulianTav/SEGEZIA/SEGEZIA_GRANO_FARM/SEGEZIA_GRANO_FARM.shp"
FARM_NAME = "Segezia"
ALL_TOUCHED = False      # True: include anche i pixel solo toccati dal bordo della farm

# --- STAZIONI IN SITU ---
STAZ_PREFIX  = "sg"      # si usano i file <dir_insitu>/sg*.csv
STAZ_ESCLUSE = {6, 9}    # numeri di stazione esclusi (sg6/sg06/sg_6 ...)
MIN_STAZ     = 1         # numero minimo di stazioni valide per avere la media in situ a una data

plt.rcParams.update({
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
smooth_wind = "12D"
DOWNSAMP_LIST = ["12h", "24h", "36h", "48h"]

version_out = '_insitu_farm'
V = 11
version_in = f'_V{V}'

# --- PARAMETRI CICLI COLTURALI ---
max_cycles      = 1
months_extend   = 6  # mesi da aggiungere ad ogni ciclo

NODATA_FEN = -9999   # nodata delle mappe fenologiche
# Frazione minima di pixel della farm con transizione valida perché la mediana
# della mappa fenologica sia considerata affidabile (altrimenti -> NaT)
MIN_FRAC_FEN = 0.5

# Roughness di riferimento: se non è calcolabile dalla SSM in situ, usa la media della mappa S1 sulla farm
USE_ROUGH_S1 = True

# VV smoothed o no
vv_choice = 'vv_sm'
sfx = "_sm" if vv_choice.endswith("_sm") else ""

# --- CORRELAZIONI ---
CORR_PAIRS = {
    "vh_vv":         ("vh_dB",     "vv_dB"),
    "vhvv_1/vv":     ("vhvv_dB",   "inv_vv_dB"),
    "VWC_ins_S1":    ("VWC",       "VWC_S1"),
}
CORR_PHASES = ["bare", "att"]

PANEL_CORR = {
    "vv":        ["vh_vv"],
    "vhvv":      ["vhvv_1/vv"],
    "VWC":       ["VWC_ins_S1"],
}
mancanti = [c for v in PANEL_CORR.values() for c in v if c not in CORR_PAIRS]
assert not mancanti, f"PANEL_CORR contiene coppie non definite in CORR_PAIRS: {mancanti}"

# --- SCATTER (per anno e cumulato) ---
# nome -> (colonna x, colonna y, etichetta x, etichetta y, dipende da bpp, fasi, solo valori >= 0)
SCATTER_VARS = {
    "SSM":       ("sm_insitu",     "SSM_S1_m3m3",  "SSM in situ (media stazioni) [m3/m3]", "SSM S1 (media farm) [m3/m3]", False, ["tutte", "bare", "att"], False),
    "alpha2":    ("alpha2_insitu", "alpha2_S1",    "alpha2 da SSM in situ",                "alpha2 da S1 (media farm)",    False, ["tutte", "bare", "att"], False),
    "alpha2_sm": ("alpha2_insitu", "alpha2_S1_sm", "alpha2 da SSM in situ",                "alpha2 da S1 smoothed (media farm)", False, ["tutte", "bare", "att"], False),
    "VWC":       ("VWC",           "VWC_S1",       "VWC da in situ",                       "VWC da S1 (media farm)",       True,  ["att"], True),
}

# Se True non rifà i calcoli: rilegge la tabella delle serie già salvata e produce solo gli scatter
SOLO_SCATTER = False

# --- OUTPUT ---
OUT_BASE    = f'/home/rossi/VWC/VWC_from_insitu_data_farm/{FARM_NAME}_{flag}_smooth_{smooth_wind}/'
RIEP_DIR    = os.path.join(OUT_BASE, "riepilogo")
SCATTER_DIR = os.path.join(OUT_BASE, "scatter")
riep_tag    = f"{SITO}_{FARM_NAME}_{ANNI[0]}-{ANNI[-1]}_{flag}_smooth_{smooth_wind}".replace("+", "_")
SERIE_CSV   = os.path.join(RIEP_DIR, f"serie_farm_{riep_tag}.csv")


############################################
# ---------- FUNZIONI DI SUPPORTO ----------
############################################

def stazioni_insitu(dir_insitu, prefix, escluse):
    """Stazioni = file <prefix>*.csv in dir_insitu, esclusi i numeri in `escluse`."""
    nomi = []
    for f in sorted(os.listdir(dir_insitu)):
        if not (f.lower().startswith(prefix.lower()) and f.lower().endswith(".csv")):
            continue
        nome = f[:-4]
        m = re.match(rf"{prefix}\D*0*(\d+)", nome, flags=re.IGNORECASE)
        num = int(m.group(1)) if m else None
        if num in escluse:
            print(f"Stazione {nome} esclusa (numero {num})")
            continue
        nomi.append(nome)
    if not nomi:
        raise FileNotFoundError(f"Nessun file {prefix}*.csv valido in {dir_insitu}")
    return pd.DataFrame({"station": nomi})


def clip_farm(da, farm, margin_px=2):
    """Ritaglia il raster sul poligono della farm (pixel esterni -> NaN) e lo carica in RAM."""
    f = farm.to_crs(da.rio.crs)
    rx, ry = map(abs, da.rio.resolution())
    xmin, ymin, xmax, ymax = f.total_bounds
    da = da.rio.clip_box(xmin - margin_px * rx, ymin - margin_px * ry,
                         xmax + margin_px * rx, ymax + margin_px * ry)
    return da.rio.clip(f.geometry, all_touched=ALL_TOUCHED, drop=True).load()


def farm_mean(da):
    """Media spaziale sulla farm: Series per data (stack) o scalare (mappa statica)."""
    m = da.mean(dim=["x", "y"], skipna=True)
    return m.to_series() if "time" in da.dims else float(m)


def farm_median(da, n_px_farm):
    """Mediana sulla farm dei pixel validi + frazione di pixel della farm con valore valido."""
    v = np.asarray(da.values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, 0.0
    return float(np.median(v)), v.size / max(n_px_farm, 1)


def vuoto(df):
    return df is None or len(df) == 0


def carica_periodo(anno, m0, m1, ORBITA, TRACK):
    """DataFrame dei file (dal DB) per un anno e un intervallo di mesi."""
    df_vv, df_vh, _, _, df_SSM, df_inc, df_text = get_filtered_data(
        DB_NAME, SITO, anno, m0, m1, ORBITA, TRACK, MASKED, SENS)
    dfs = {
        "VV":     df_vv,
        "VH":     df_vh,
        "SSM":    df_SSM,
        "alpha2": get_alpha2_decorr_data(DB_NAME, SITO, anno, m0, m1, ORBITA, TRACK, SENS),
        "VHVV":   get_VHVV_data(DB_NAME, SITO, anno, m0, m1, ORBITA, TRACK, 0, SENS),
    }
    return dfs, df_inc, df_text


def unisci(a, b):
    return {k: concat_and_dedup(a[k], b[k]) for k in a}


def periodi(start, end):
    """Lista (anno, mese_inizio, mese_fine) che copre i mesi da start a end inclusi."""
    out = []
    for y in range(start.year, end.year + 1):
        out.append((y, start.month if y == start.year else 1, end.month if y == end.year else 12))
    return out


def plot_ssm_farm(df_insitu, sm_farm, n_staz, titolo, path):
    """SSM in situ processata delle singole stazioni (grigio) e media sulla farm (rosso)."""
    fig, ax = plt.subplots(figsize=(14, 5))
    for st, s in df_insitu.iterrows():
        ax.plot(s.index, s.values, marker=".", color="lightgrey", lw=1)
    ax.plot(sm_farm.index, sm_farm.values, marker="o", color="tab:red", lw=2, label="media stazioni")
    ax2 = ax.twinx()
    ax2.bar(n_staz.index, n_staz.values, width=2, color="tab:blue", alpha=0.25)
    ax2.set_ylabel("n stazioni valide")
    ax.set_ylabel("SSM in situ [m3/m3]")
    ax.set_title(titolo)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_serie_farm(serie, date_fen, titolo, path):
    """Serie S1 medie sulla farm con le date fenologiche (mediana delle mappe)."""
    pannelli = [("VV / VH [dB]", [("vv", "VV"), ("vh", "VH")], True),
                ("VH/VV [dB]",   [("vhvv", "VH/VV"), ("vhvv_sm", "VH/VV sm")], True),
                ("alpha2 S1",    [("alpha2", "alpha2"), ("alpha2_sm", "alpha2 sm")], False),
                ("SSM S1",       [("SSM_S1", "SSM S1")], False)]
    stili = {"bare2veg": "tab:brown", "veg2bare": "tab:orange", "att2vol": "tab:green", "vol2att": "tab:olive"}
    fig, axes = plt.subplots(len(pannelli), 1, figsize=(14, 12), sharex=True)
    for ax, (ylabel, curve, db) in zip(axes, pannelli):
        for k, lab in curve:
            y = 10 * np.log10(serie[k]) if db else serie[k]
            ax.plot(y.index, y.values, marker=".", label=lab)
        for nome, d in date_fen.items():
            if pd.notna(d):
                ax.axvline(d, color=stili[nome], ls="--", lw=1.5, label=nome)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=9, ncol=3)
    axes[0].set_title(titolo)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


############################################
# ------------- ACCUMULATORI ---------------
############################################

rows_serie = []   # serie temporali della farm (formato lungo) -> base per gli scatter
rows_stats = []   # statistiche SSM in situ originale vs processata, per stazione
rows_corr  = []   # correlazioni per fase
rows_fen   = []   # date fenologiche della farm
rows_esito = []   # esito / motivo di esclusione di ogni caso


def salva_riepiloghi():
    """Salva (sovrascrivendo) le tabelle riepilogative con quanto accumulato finora."""
    os.makedirs(RIEP_DIR, exist_ok=True)
    if rows_serie:
        df = pd.concat(rows_serie, ignore_index=True)
        df.to_csv(SERIE_CSV, index=False)                        # checkpoint per SOLO_SCATTER
        save_table_excel(df.round(5).set_index("time"), RIEP_DIR, "serie_farm", riep_tag)
    if rows_stats:
        save_table_excel(pd.concat(rows_stats, ignore_index=True).round(4).set_index("station"),
                         RIEP_DIR, "stat_SSM_insitu", riep_tag)
    if rows_corr:
        save_table_excel(pd.DataFrame(rows_corr).round(3).set_index("anno"), RIEP_DIR, "correlazioni", riep_tag)
    if rows_fen:
        save_table_excel(pd.DataFrame(rows_fen).set_index("anno"), RIEP_DIR, "fenologia_farm", riep_tag)
    if rows_esito:
        save_table_excel(pd.DataFrame(rows_esito).set_index("anno"), RIEP_DIR, "esito_casi", riep_tag)


############################################
# ---------- ELABORAZIONE ANNO/RON ---------
############################################

def processa(anno, RON, farm, stations):
    ORBITA, TRACK = re.match(r"([a-zA-Z])(\d+)", RON).groups()
    print(f"\n{'#'*60}\n# {anno} - {RON} -> ORB : {ORBITA}, TRACK : {TRACK}\n{'#'*60}")

    dir_rough_in = f'/hav/soil/work/data_SR//VWC/roughness{version_in}/{SITO}/mappe_per_VWC_{anno}_{SENS}_{ORBITA}{TRACK}'
    dfs_curr = df_inc = df_text = None

    for cycle_count in range(1, max_cycles + 1):
        print(f"\n{'='*60}\nCICLO COLTURALE {cycle_count}/{max_cycles}\n{'='*60}")
        cycle_suffix = f"cycle{cycle_count}"
        base = dict(anno=anno, RON=RON, cycle=cycle_count)

        date_run_path = os.path.join(dir_rough_in, f"date_run_{SITO}_{anno}_{ORBITA}{TRACK}_{cycle_suffix}.txt")
        df_dates_cycle = pd.read_csv(date_run_path, skiprows=5, sep=r"\s+", header=None,
                                     names=["stack_idx", "date"], parse_dates=["date"])

        # =============================================================
        # STEP 1: CARICAMENTO / ESTENSIONE DATI
        # =============================================================
        if cycle_count == 1:
            dfs_curr, df_inc, df_text = carica_periodo(anno, M_INIZIO, M_FINE, ORBITA, TRACK)
            if vuoto(dfs_curr["VV"]):
                raise RuntimeError(f"nessun dato VV nel DB per {anno} {RON}")
            # nov-dic dell'anno precedente
            try:
                dfs_prec, _, _ = carica_periodo(anno - 1, 11, 12, ORBITA, TRACK)
                if not vuoto(dfs_prec["VV"]):
                    dfs_curr = unisci(dfs_prec, dfs_curr)
            except Exception as err:
                print(f"ATTENZIONE: nov-dic {anno - 1} non caricato ({err})")
        else:
            last_date = pd.Timestamp(dfs_curr["VV"]["date"].max())
            new_start = last_date + pd.DateOffset(days=1)
            new_end   = last_date + pd.DateOffset(months=months_extend)
            print(f"Estensione: {new_start:%Y-%m} -> {new_end:%Y-%m}")
            for y, m0, m1 in periodi(new_start, new_end):
                dfs_new, _, _ = carica_periodo(y, m0, m1, ORBITA, TRACK)
                dfs_curr = unisci(dfs_curr, dfs_new)

        # Stack (lazy), allineati alle date VV, ritagliati sulla farm e caricati in RAM
        stacks = {k: load_stack_from_df(df, k) for k, df in dfs_curr.items()}
        for k in stacks:
            if k != "VV":
                stacks[k] = stacks[k].reindex_like(stacks["VV"], method="nearest")
        stacks = {k: clip_farm(da, farm) for k, da in stacks.items()}

        # Smoothing temporale (come nello script per stazione)
        for k in ["VV", "VH", "VHVV", "alpha2"]:
            stacks[f"{k}_sm"] = smooth_time_linear(stacks[k], window=3, center=True)

        print(f"Stack: {len(stacks['VV'].time)} frame, "
              f"{str(stacks['VV'].time.values[0])[:10]} -> {str(stacks['VV'].time.values[-1])[:10]}")

        # Mappe statiche (nodata -> NaN)
        map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0],
                                   engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)
        map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0],
                                   engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)
        map_inc = xr.open_dataset(df_inc['filepath'].iloc[0],
                                  engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)

        # Mappe fenologiche e roughness S1 (griglia di map_sand)
        file_fen = {
            "bare2veg": f"mappa_bare2veg_{SITO}_{M_FINE}_{cycle_suffix}.tif",
            "veg2bare": f"mappa_veg2bare_{SITO}_{M_FINE}_{cycle_suffix}.tif",
            "att2vol":  f"mappa_att2vol_filtered_{SITO}_{M_FINE}_{cycle_suffix}.tif",
            "vol2att":  f"mappa_vol2att_{SITO}_{M_FINE}_{cycle_suffix}.tif",
        }
        rough_s1 = open_raster(os.path.join(dir_rough_in, f"mappa_mean_roughness_2d_{SITO}_{M_FINE}_{cycle_suffix}.tif"))
        da_rough_s1 = map_sand.copy(data=rough_s1).where(lambda a: (a != NODATA_FEN) & np.isfinite(a))

        # numero di pixel dentro la farm (per la frazione di pixel validi)
        n_px_farm = int(np.isfinite(clip_farm(map_sand.copy(data=np.ones(map_sand.shape, dtype="float32")), farm)).sum())

        clay     = farm_mean(clip_farm(map_clay, farm))
        inc      = farm_mean(clip_farm(map_inc, farm))
        rough_s1_farm = farm_mean(clip_farm(da_rough_s1, farm))

        # Fenologia: mediana degli indici sui pixel della farm
        fen, fen_frac, date_fen = {}, {}, {}
        for nome, fname in file_fen.items():
            arr = open_raster(os.path.join(dir_rough_in, fname))
            da = map_sand.copy(data=arr).where(lambda a: a != NODATA_FEN)
            val, frac = farm_median(clip_farm(da, farm), n_px_farm)
            fen_frac[nome] = frac
            fen[nome] = val if frac >= MIN_FRAC_FEN else np.nan
            date_fen[nome] = idx_to_date(fen[nome], df_dates_cycle)
            print(f"{nome}: mediana indice = {val}, pixel validi = {100 * frac:.1f}% -> {date_fen[nome]}")
        rows_fen.append({**base, "n_px_farm": n_px_farm,
                         **{f"idx_{k}": v for k, v in fen.items()},
                         **{f"frac_{k}": round(v, 3) for k, v in fen_frac.items()},
                         **{f"date_{k}": v for k, v in date_fen.items()}})

        # Serie medie sulla farm
        serie = {
            "vv": farm_mean(stacks["VV"]),         "vv_sm": farm_mean(stacks["VV_sm"]),
            "vh": farm_mean(stacks["VH"]),         "vh_sm": farm_mean(stacks["VH_sm"]),
            "vhvv": farm_mean(stacks["VHVV"]),     "vhvv_sm": farm_mean(stacks["VHVV_sm"]),
            "alpha2": farm_mean(stacks["alpha2"]), "alpha2_sm": farm_mean(stacks["alpha2_sm"]),
            "SSM_S1": farm_mean(stacks["SSM"]),
        }
        dates = serie["vv"].index
        serie = {k: s.reindex(dates) for k, s in serie.items()}

        stack_plot_dir = os.path.join(OUT_BASE, "serie_S1", f"{anno}_{RON}_{cycle_suffix}")
        os.makedirs(stack_plot_dir, exist_ok=True)
        plot_serie_farm(serie, date_fen, f"{FARM_NAME} - medie S1 sulla farm - {RON} - {anno}",
                        os.path.join(stack_plot_dir, f"serie_S1_farm_{anno}_{RON}.png"))

        # VWC da S1 (dipende da bpp) mediato sulla farm
        vwc_s1 = {}
        for bpp in bpp_list:
            try:
                df_VWC = get_VWC_data(DB_NAME, SITO, anno, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, 'merged')
                vwc_s1[bpp] = farm_mean(clip_farm(load_stack_from_df(df_VWC, "VWC"), farm)).reindex(dates)
            except Exception as err:
                print(f"ATTENZIONE: VWC S1 non disponibile per bpp={bpp} ({err})")
                vwc_s1[bpp] = pd.Series(np.nan, index=dates)

        # Fasi (stesse convenzioni dello script per stazione)
        b2v, v2b = date_fen["bare2veg"], date_fen["veg2bare"]
        a2v, v2a = date_fen["att2vol"], date_fen["vol2att"]
        ok_fen = pd.notna(b2v) and pd.notna(v2b)
        if ok_fen:
            bare = (dates <= b2v) | (dates > v2b)
            if pd.isna(a2v) or pd.isna(v2a):
                volume = np.zeros(len(dates), dtype=bool)
            else:
                volume = (dates > a2v) & (dates < v2a)
            att = ~bare & ~volume
            phase = np.select([bare, volume, att], ["bare", "volume", "att"], default="?")
        else:
            bare = volume = att = np.zeros(len(dates), dtype=bool)
            phase = np.full(len(dates), "?", dtype=object)

        # =============================================================
        # SSM IN SITU: processing per stazione, poi media sulla farm
        # =============================================================
        for downsamp_wind in DOWNSAMP_LIST:
            plot_dir = os.path.join(OUT_BASE, f"downsamp_{downsamp_wind}", f"{anno}_{RON}_{cycle_suffix}")
            insitu_dir = os.path.join(plot_dir, "SSM_insitu_stazioni")
            os.makedirs(insitu_dir, exist_ok=True)

            if flag == 'down+smth':
                df_insitu, df_stats = downsamp_smooth_SSM_for_RON(
                    stacks["VV"], dir_insitu, stations, dict_acq_time, RON, hour_pos=1, hour_neg=1,
                    downsamp_step=downsamp_wind, smooth_wind=smooth_wind, path_plot=insitu_dir, return_stats=True)
            elif flag == 'smth+down':
                df_insitu, df_stats = smooth_downsamp_SSM_for_RON(
                    stacks["VV"], dir_insitu, stations, dict_acq_time, RON, hour_pos=1, hour_neg=1,
                    downsamp_step=downsamp_wind, smooth_wind=smooth_wind, path_plot=insitu_dir, return_stats=True)
            plt.close("all")

            for pos, (col, val) in enumerate([("anno", anno), ("RON", RON), ("smoothing_wind", smooth_wind),
                                              ("downsamp_wind", downsamp_wind)], start=1):
                df_stats.insert(pos, col, val)
            rows_stats.append(df_stats)

            # Media sulle stazioni alle date di passaggio
            df_insitu = df_insitu.reindex(columns=dates)
            n_staz = df_insitu.notna().sum(axis=0)
            sm_farm = df_insitu.mean(axis=0, skipna=True).where(n_staz >= MIN_STAZ)
            plot_ssm_farm(df_insitu, sm_farm, n_staz,
                          f"SSM in situ - {len(df_insitu)} stazioni {STAZ_PREFIX} - {RON} - {anno} - downsamp {downsamp_wind}",
                          os.path.join(plot_dir, f"SSM_insitu_media_farm_{anno}_{RON}.png"))

            # alpha2 da SSM in situ e roughness implicita (non dipendono da bpp)
            alpha2_ins = pd.Series(np.asarray(ssm2alpha2_MIR(sm_farm, SENS, POL, clay / 100, inc), dtype=float), index=dates)
            rough = pd.Series(np.asarray(calc_roughness_alpha2(serie[vv_choice], alpha2_ins), dtype=float), index=dates)

            # Roughness di riferimento
            rough_bare2veg, rough_fonte = np.nan, None
            if not ok_fen:
                mancano = [k for k in ("bare2veg", "veg2bare") if pd.isna(date_fen[k])]
                motivo = (f"fenologia: {'/'.join(mancano)} mancante "
                          f"(frazione pixel validi: " + ", ".join(f"{k}={100 * fen_frac[k]:.0f}%" for k in mancano) + ")")
            else:
                rough_bare = rough.where(bare)
                rough_bare2veg = rough_bare.loc[rough_bare.index <= b2v].tail(2).mean()
                if pd.notna(rough_bare2veg):
                    rough_fonte = "in situ"
                    motivo = f"ok (date bare valide: {int(rough_bare.loc[rough_bare.index <= b2v].notna().sum())})"
                else:
                    pre = np.asarray(bare) & np.asarray(dates <= b2v)
                    motivo = (f"roughness rif. NaN: date bare <= bare2veg ({b2v:%Y-%m-%d}) = {int(pre.sum())}, "
                              f"con SSM in situ = {int((sm_farm.notna().to_numpy() & pre).sum())}")
                    if USE_ROUGH_S1 and pd.notna(rough_s1_farm):
                        rough_bare2veg, rough_fonte = rough_s1_farm, "S1"
                        motivo = f"ok (roughness da mappa S1 = {rough_s1_farm:.4g}; {motivo})"
                    elif USE_ROUGH_S1:
                        motivo += "; roughness della mappa S1 non disponibile"
            print(f"{anno} {RON} {downsamp_wind}: {motivo}")
            ok_vwc = pd.notna(rough_bare2veg)

            if ok_vwc:
                tau = pd.Series(np.asarray(compute_tau_alpha2(serie[vv_choice].where(att), alpha2_ins.where(att),
                                                              rough_bare2veg), dtype=float), index=dates)
            else:
                tau = pd.Series(np.nan, index=dates)

            for bpp in bpp_list:
                if ok_vwc:
                    VWC = pd.Series(np.asarray(compute_VWC_alpha2(serie[vv_choice].where(att), alpha2_ins.where(att),
                                                                  inc, rough_bare2veg, bpp), dtype=float), index=dates)
                else:
                    VWC = pd.Series(np.nan, index=dates)

                rows_esito.append({**base, "downsamp_wind": downsamp_wind, "b_pp": bpp,
                                   "n_stazioni": len(df_insitu), "rough_fonte": rough_fonte, "motivo": motivo})

                # Tabella della farm (stesse colonne usate da plot_diag_station)
                diag = pd.DataFrame({
                    "vv": serie[vv_choice], "vh": serie[f"vh{sfx}"], "vhvv": serie[f"vhvv{sfx}"],
                    "sm_insitu": sm_farm, "n_staz": n_staz,
                    "SSM_S1": serie["SSM_S1"], "SSM_S1_m3m3": serie["SSM_S1"] / 10000,
                    "alpha2": alpha2_ins, "alpha2_insitu": alpha2_ins,
                    "alpha2_S1": serie["alpha2"], "alpha2_S1_sm": serie["alpha2_sm"],
                    "rough_implied": rough, "tau": tau, "VWC": VWC, "VWC_S1": vwc_s1[bpp],
                }, index=dates).rename_axis("time").reset_index()
                diag["station"] = "farm"
                diag["phase"] = phase
                diag["nonfis"] = diag["tau"] > 1
                diag["rough_bare2veg"] = rough_bare2veg
                diag["rough_s1"] = rough_s1_farm
                diag["rough_fonte"] = rough_fonte
                diag["clay"], diag["inc"] = clay, inc

                # Correlazioni per fase
                grand = {
                    "vv_dB":     10 * np.log10(serie[f"vv{sfx}"]),
                    "vh_dB":     10 * np.log10(serie[f"vh{sfx}"]),
                    "vhvv_dB":   10 * np.log10(serie[f"vhvv{sfx}"]),
                    "inv_vv_dB": -10 * np.log10(serie[f"vv{sfx}"]),
                    "VWC":       VWC,
                    "VWC_S1":    vwc_s1[bpp],
                }
                maschere = {"bare": pd.Series(bare, index=dates), "att": pd.Series(att, index=dates),
                            "volume": pd.Series(volume, index=dates)}
                corr = {fase: {nome: corr_att(grand[x].where(maschere[fase]), grand[y].where(maschere[fase]))
                               for nome, (x, y) in CORR_PAIRS.items()}
                        for fase in CORR_PHASES}
                for fase, coppie in corr.items():
                    for nome, c in coppie.items():
                        rows_corr.append({**base, "downsamp_wind": downsamp_wind, "b_pp": bpp,
                                          "fase": fase, "coppia": nome, **c})

                nota = None if motivo.startswith("ok (date") else motivo
                plot_diag_station(diag, "farm", corr=corr, panel_corr=PANEL_CORR, nota=nota,
                                  out_path=os.path.join(plot_dir, f"diagnostic_farm_{anno}_{RON}_bpp{bpp}.png"))

                tab = diag.drop(columns=["station", "alpha2"])
                for pos, (col, val) in enumerate([("anno", anno), ("RON", RON), ("cycle", cycle_count),
                                                  ("downsamp_wind", downsamp_wind), ("b_pp", bpp)], start=1):
                    tab.insert(pos, col, val)
                rows_serie.append(tab)
            plt.close("all")


############################################
# --------------- SCATTER ------------------
############################################

def produci_scatter(df):
    """Scatter per ogni anno e cumulato (colori = anno), per ogni RON / downsamp_wind (/ bpp)."""
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    anni = sorted(df["anno"].unique())
    cmap = plt.get_cmap("tab10")
    colori = {str(a): cmap(i % 10) for i, a in enumerate(anni)}
    rows_metr = []

    for var, (xc, yc, xl, yl, usa_bpp, fasi, solo_pos) in SCATTER_VARS.items():
        d = df if usa_bpp else df.drop_duplicates(subset=["anno", "RON", "cycle", "downsamp_wind", "time"])
        keys = ["RON", "downsamp_wind"] + (["b_pp"] if usa_bpp else [])
        for chiave, g in d.groupby(keys):
            chiave = dict(zip(keys, chiave if isinstance(chiave, tuple) else (chiave,)))
            tag = "_".join(f"{v}" if k == "RON" else f"{k}{v}" for k, v in chiave.items())
            for fase in fasi:
                gf = g if fase == "tutte" else g[g["phase"] == fase]
                gf = gf[["anno", "time", xc, yc]].copy()
                if solo_pos:
                    gf[xc] = gf[xc].where(gf[xc] >= 0)
                    gf[yc] = gf[yc].where(gf[yc] >= 0)
                if gf[[xc, yc]].dropna().empty:
                    continue
                wx = gf.pivot_table(index="anno", columns="time", values=xc, aggfunc="mean")
                wy = gf.pivot_table(index="anno", columns="time", values=yc, aggfunc="mean")
                wx.index, wy.index = wx.index.astype(str), wy.index.astype(str)
                out_dir = os.path.join(SCATTER_DIR, var, fase)

                casi = [(a, wx.loc[[a]], wy.reindex(index=[a])) for a in wx.index] + [("cumulato", wx, wy)]
                for etich, x, y in casi:
                    titolo = f"{var} - {FARM_NAME} - {' '.join(map(str, chiave.values()))} - fase {fase} - {etich}"
                    _, metr = scatter_compare(x, y, xl, yl, titolo,
                                              out_path=os.path.join(out_dir, f"scatter_{var}_{fase}_{tag}_{etich}.png"),
                                              color_map=colori)
                    if metr is not None:
                        rows_metr.append({"variabile": var, "fase": fase, **chiave, "anno": etich, **metr.to_dict()})
                plt.close("all")

    if rows_metr:
        save_table_excel(pd.DataFrame(rows_metr).round(4).set_index("variabile"),
                         RIEP_DIR, "metriche_scatter", riep_tag)


############################################
# ----------------- LOOP -------------------
############################################

if SOLO_SCATTER:
    produci_scatter(pd.read_csv(SERIE_CSV))
    sys.exit(0)

farm = gpd.read_file(FARM_SHP)
farm["geometry"] = shapely.force_2d(farm.geometry.values)    # lo shapefile ha coordinate Z
if farm.crs is None:
    raise ValueError(f"{FARM_SHP}: CRS mancante")
print(farm)

stations = stazioni_insitu(dir_insitu, STAZ_PREFIX, STAZ_ESCLUSE)
print(f"Stazioni usate ({len(stations)}): {list(stations['station'])}")

for anno in ANNI:
    for RON in RONs:
        try:
            processa(anno, RON, farm, stations)
        except Exception as err:
            print(f"ERRORE {anno} {RON}: {err}")
            traceback.print_exc()
            rows_esito.append({"anno": anno, "RON": RON, "cycle": np.nan, "downsamp_wind": None,
                               "b_pp": np.nan, "n_stazioni": len(stations), "rough_fonte": None,
                               "motivo": f"ERRORE: {type(err).__name__}: {err}"})
        plt.close("all")
    # salvataggio a fine anno: se lo script si interrompe restano gli anni completati
    salva_riepiloghi()

if rows_serie:
    produci_scatter(pd.concat(rows_serie, ignore_index=True))
else:
    print("Nessuna serie calcolata: scatter non prodotti")
