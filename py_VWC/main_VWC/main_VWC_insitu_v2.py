import os
import re
import sys
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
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
from utils import *
from utils_SQLite_quaries import *
from utils_VWC_calc import *
from utils_phentracking import *
from utils_postprocess import *
from utils_VWC_insitu_v2 import *
from dateutil.relativedelta import relativedelta
import xvec


############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
ANNI = list(range(2025,2026))     # [MOD] loop sugli anni (2016 ... 2025 inclusi)
M_INIZIO = 1

# [MOD] Stazioni escluse (confronto senza maiuscole, spazi, "_" e zeri iniziali: "fg 8" = "fg8" = "FG_08")
STAZ_ESCLUSE = ["fg4", "fg8"]
# [MOD] Scatter distinti per gruppo di stazioni (prefisso dell'ID), oltre a quello con tutte le stazioni
GRUPPI_SCATTER = ["sg", "fg"]

SENS = 'S1'
POL = 'VV'
flag = 'down+smth'

if SITO == 'ApulianTav':
    RONs = ['A146', 'D124']
    bpp_list = [0.12, 0.1]
    dir_insitu = "/home/rossi/mnt/ocean/data/insitu_data/calibration/AT_c_temp/"
    stat_coord = f"{dir_insitu}AT_coords/AT_coords.shp"
    M_FINE = 10
if SITO == 'Cologne':
    RONs = ['D37', 'A88', 'D139']
    bpp_list = [0.1, 0.12, 0.14]
    dir_insitu = "/home/rossi/mnt/ocean/data/insitu_data/calibration/rur_calibration/"
    stat_coord = f"{dir_insitu}rur_coords/rur_coords.shp"
    M_FINE = 10
dict_acq_time = {'A146': pd.Timedelta(hours=17, minutes=0),
                 'D124': pd.Timedelta(hours=5, minutes=0),
                 'D37':  pd.Timedelta(hours=5, minutes=0),
                 'A88':  pd.Timedelta(hours=17, minutes=30),
                 'D139': pd.Timedelta(hours=5, minutes=40)
                 }

plt.rcParams.update({
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
smooth_wind = "12D"
DOWNSAMP_LIST = ["12h", "24h", "36h", "48h"]

version_out = '_insitu_downsamp'
V = 11
version_in = f'_V{V}'

# --- PARAMETRI CICLI COLTURALI ---
max_cycles      = 1
months_extend   = 6  # mesi da aggiungere ad ogni ciclo

# --- FINESTRE DI ESTRAZIONE (pixel per lato) ---
N_LIST = [1, 3, 5]
N_MAX  = max(N_LIST)

NODATA_FEN = -9999   # nodata delle mappe fenologiche

# [MOD] Roughness di riferimento: se non è calcolabile dalla SSM in situ (nessun dato in situ
# sulle date di suolo nudo prima di bare2veg), usa il valore estratto dalla mappa S1
USE_ROUGH_S1 = True

# --- CORRELAZIONI ---
# nome coppia -> (grandezza x, grandezza y); i nomi sono le chiavi di `grand` nel loop
CORR_PAIRS = {
    "vh_vv":         ("vh_dB",     "vv_dB"),
    "vhvv_1/vv":    ("vhvv_dB",   "inv_vv_dB"),
    "VWC_ins_S1":    ("VWC",       "VWC_S1"),
}
CORR_PHASES = ["bare", "att"]    # fasi su cui calcolarle

PANEL_CORR = {
    "vv":        ["vh_vv"],
    "vhvv":      ["vhvv_1/vv"],
    "VWC":       ["VWC_ins_S1"],
}

mancanti = [c for v in PANEL_CORR.values() for c in v if c not in CORR_PAIRS]
assert not mancanti, f"PANEL_CORR contiene coppie non definite in CORR_PAIRS: {mancanti}"


############################################
# ---------- FUNZIONI DI SUPPORTO ----------
############################################



############################################
# ----------------- LOOP -------------------
############################################
def norm_id(s):
    """[MOD] ID normalizzato per il confronto con STAZ_ESCLUSE: minuscolo, senza spazi/'_'/'-' e zeri iniziali."""
    s = re.sub(r"[\s_\-]", "", str(s).lower())
    return re.sub(r"(\D)0+(\d)", r"\1\2", s)


def carica_stazioni(ANNO_INIZIO):
    """[MOD] Lettura delle stazioni spostata in una funzione: dipende dall'anno (stazioni temporanee 2022)."""
    stations = gpd.read_file(stat_coord)
    print(stations.head())

    if SITO == "ApulianTav" and ANNO_INIZIO == 2022:
        stations_temp = gpd.read_file(f"{dir_insitu}AT_temp_stat_coord/AT_temp_stat_coord.shp")
        # [MOD] Controlli prima di unire i due shapefile
        if "station" not in stations_temp.columns:
            raise KeyError(f"AT_temp_stat_coord non ha la colonna 'station': colonne {list(stations_temp.columns)}")
        if stations.crs is None or stations_temp.crs is None:
            print(f"ATTENZIONE: CRS mancante (stazioni: {stations.crs}, nuove stazioni: {stations_temp.crs}); "
                  "le coordinate potrebbero essere interpretate male")
        elif stations_temp.crs != stations.crs:
            print(f"Nuove stazioni riproiettate da {stations_temp.crs} a {stations.crs}")
            stations_temp = stations_temp.to_crs(stations.crs)
        stations = gpd.GeoDataFrame(pd.concat([stations, stations_temp[["station", "geometry"]]], ignore_index=True),
                                    crs=stations.crs)

    # [MOD] ID come testo (evita mescolare numeri e stringhe) e senza duplicati
    stations["station"] = stations["station"].astype(str).str.strip()
    dup = stations["station"][stations["station"].duplicated()].unique()
    if len(dup):
        print(f"ATTENZIONE: stazioni duplicate, tengo la prima occorrenza: {list(dup)}")
        stations = stations.drop_duplicates("station").reset_index(drop=True)

    # [MOD] Esclusione delle stazioni in STAZ_ESCLUSE
    escl = stations["station"].map(norm_id).isin({norm_id(s) for s in STAZ_ESCLUSE})
    if escl.any():
        print(f"Stazioni escluse: {list(stations.loc[escl, 'station'])}")
    stations = stations[~escl].reset_index(drop=True)
    print(stations)
    return stations


def scatter_gruppi(df_x, df_y, xlabel, ylabel, title, out_path=None, color_map=None, **kw):
    """
    [MOD] scatter_compare su tutte le stazioni e poi, separatamente, per ogni gruppo di GRUPPI_SCATTER
    (stazioni il cui ID inizia con il prefisso). I grafici dei gruppi hanno il suffisso _<gruppo>.
    Restituisce (tabella allineata, metriche) di tutte le stazioni e {gruppo: metriche}.
    """
    m, metr = scatter_compare(df_x, df_y, xlabel, ylabel, title, out_path=out_path, color_map=color_map, **kw)
    metr_gr = {}
    for g in GRUPPI_SCATTER:
        sel = df_x.index.astype(str).str.lower().str.startswith(g.lower())
        if not sel.any():
            continue
        out_g = None
        if out_path:
            root, ext = os.path.splitext(out_path)
            out_g = f"{root}_{g}{ext}"
        _, metr_g = scatter_compare(df_x[sel], df_y, xlabel, ylabel, f"{title} - stazioni {g}",
                                    out_path=out_g, color_map=color_map, **kw)
        if metr_g is not None:
            metr_gr[g] = metr_g
    return m, metr, metr_gr


# =============================================================
# [MOD] TABELLE RIEPILOGATIVE (accumulate su tutti gli anni e i RON)
# =============================================================
RIEPILOGO_DIR = f'/home/rossi/VWC/VWC_from_insitu_data/riepilogo_{flag}_smooth_{smooth_wind}/{SITO}/'
riep_tag = f"{SITO}_{ANNI[0]}-{ANNI[-1]}_{flag}_smooth_{smooth_wind}".replace("+", "_")
COPPIE_CSV = os.path.join(RIEPILOGO_DIR, f"coppie_insitu_vs_S1_{riep_tag}.csv")   # [MOD]


def gruppo_di(station):
    """[MOD] Gruppo della stazione = primo prefisso di GRUPPI_SCATTER con cui inizia l'ID ("altro" se nessuno)."""
    s = str(station).lower()
    return next((g for g in GRUPPI_SCATTER if s.startswith(g.lower())), "altro")

rows_stats = []   # 1) statistiche serie SSM in situ originale vs processata
rows_corr  = []   # 2) correlazione VH/VV vs 1/VV in fase attenuata
rows_vwc   = []   # 3) stime di VWC per stazione (formato largo, una colonna per data)
rows_escl  = []   # 4) motivo di esclusione di ogni stazione, per ogni caso
color_map_all = {}  # [MOD] colori di tutte le stazioni viste negli anni (per plot_stat_SSM)
rows_coppie = []    # [MOD] 5) coppie in situ / S1 per stazione e data (base dei grafici riepilogativi)

COL_CORR = "vhvv_1/vv"   # coppia di CORR_PAIRS da riportare nella tabella 2


def salva_riepiloghi():
    """Salva (sovrascrivendo) le tre tabelle riepilogative con quanto accumulato finora."""
    if rows_stats:
        df = pd.concat(rows_stats, ignore_index=True)
        cols = ["station", "anno", "RON", "smoothing_wind", "downsamp_wind",
                "mu_serie_originale", "std_serie_originale",
                f"mu_serie_{flag}", f"std_serie_{flag}"]
        save_table_excel(df[cols].round(4).set_index("station"), RIEPILOGO_DIR, "stat_SSM_insitu", riep_tag)
        # [MOD] Grafico della tabella: effetto di smoothing/downsampling su media e deviazione standard (uno per anno)
        for a, df_a in df.groupby("anno"):
            plot_stat_SSM(df_a, flag, color_map_all, DOWNSAMP_LIST,
                          out_path=os.path.join(RIEPILOGO_DIR, f"stat_SSM_insitu_{riep_tag}_{a}.png"))

    if rows_corr:
        # la correlazione VH/VV-1/VV non dipende né da bpp né dal downsampling: una riga per stazione/anno/n_pix/RON
        df = (pd.DataFrame(rows_corr)
                .drop_duplicates(subset=["station", "anno", "n_pix", "RON"])
                .sort_values(["anno", "RON", "n_pix", "station"]))
        save_table_excel(df.round(3).set_index("station"), RIEPILOGO_DIR, "corr_VHVV_invVV_att", riep_tag)

    if rows_vwc:
        df = pd.concat(rows_vwc, ignore_index=True)
        meta = ["station", "anno", "RON", "n_pix", "b_pp", "flag", "smoothing_wind", "downsamp_wind", "rough_fonte"]
        date_cols = sorted(c for c in df.columns if c not in meta)
        save_table_excel(df[meta + date_cols].round(4).set_index("station"), RIEPILOGO_DIR, "VWC_insitu_stazioni", riep_tag)

    if rows_coppie:
        # [MOD] CSV (non Excel): con tutti gli anni/RON/n_pix/bpp/downsamp le righe possono essere centinaia di migliaia
        os.makedirs(RIEPILOGO_DIR, exist_ok=True)
        pd.concat(rows_coppie, ignore_index=True).to_csv(COPPIE_CSV, index=False)
        print(f"Salvato: {COPPIE_CSV}")

    if rows_escl:
        # [MOD] Motivo di esclusione: una riga per stazione/anno/RON/n_pix/bpp/downsamp_wind
        df = pd.DataFrame(rows_escl).sort_values(["station", "anno", "RON", "n_pix", "b_pp", "downsamp_wind"])
        save_table_excel(df.set_index("station"), RIEPILOGO_DIR, "esclusioni_stazioni", riep_tag)

# [MOD] Ritaglio attorno alle stazioni + caricamento in RAM.
# Evita che ogni .compute() in extract_windows_from_raster rilegga tutti i file dello stack.
def crop_to_stations(da, stations, n_max, margin_px=2):
    """Ritaglia il raster al bounding box delle stazioni (+ mezza finestra + margine) e lo carica in memoria."""
    st = stations.to_crs(da.rio.crs)
    rx, ry = map(abs, da.rio.resolution())
    k = n_max // 2 + margin_px
    xmin, ymin, xmax, ymax = st.total_bounds
    return da.rio.clip_box(xmin - k * rx, ymin - k * ry,
                           xmax + k * rx, ymax + k * ry).load()

def diag_stazione_esclusa(stat_dict, station, vv_choice, sfx,
                          date_b2v=pd.NaT, date_v2b=pd.NaT, date_a2v=pd.NaT, date_v2a=pd.NaT):
    """
    [MOD] Tabella diagnostica di una stazione esclusa, nello stesso formato di diag:
    contiene tutto ciò che si può calcolare (dati S1, SSM in situ, e se possibile alpha2 e
    roughness implicita); tau e VWC da in situ restano NaN.
    Le fasi sono colorate solo dove le date fenologiche sono disponibili ("?" altrove).
    """
    dates = stat_dict["vv"].index
    nan = pd.Series(np.nan, index=dates)
    get = lambda k: stat_dict[k].reindex(dates) if k in stat_dict else nan
    sm = get("sm_insitu")

    # alpha2 e roughness implicita dalla SSM in situ, se ci sono tessitura e angolo di incidenza
    alpha2, rough = nan, nan
    clay, inc = stat_dict.get("clay", np.nan), stat_dict.get("inc", np.nan)
    if pd.notna(clay) and pd.notna(inc) and sm.notna().any():
        try:
            alpha2 = pd.Series(np.asarray(ssm2alpha2_MIR(sm, SENS, POL, clay / 100, inc)), index=dates)
            rough = pd.Series(np.asarray(calc_roughness_alpha2(get(vv_choice), alpha2)), index=dates)
        except Exception as err:
            print(f"{station}: alpha2/roughness non calcolabili ({err})")

    # Fasi, con le stesse convenzioni del ciclo principale
    phase = pd.Series("?", index=dates, dtype=object)
    if pd.notna(date_b2v):
        phase[dates <= date_b2v] = "bare"
        if pd.notna(date_v2b):
            phase[dates > date_v2b] = "bare"
            veg = (dates > date_b2v) & (dates <= date_v2b)
            phase[veg] = "att"
            if pd.notna(date_a2v) and pd.notna(date_v2a):
                phase[veg & (dates > date_a2v) & (dates < date_v2a)] = "volume"

    d = pd.DataFrame({"vv": get(vv_choice), "vhvv": get(f"vhvv{sfx}"), "sm_insitu": sm,
                      "vh": get(f"vh{sfx}"), "alpha2": alpha2, "rough_implied": rough,
                      "tau": nan, "VWC": nan, "VWC_S1": get("VWC_S1"), "SSM_S1": get("SSM_S1")})
    d["station"] = station
    d["phase"] = phase.to_numpy()
    d["rough_bare2veg"] = np.nan
    d["rough_s1"] = stat_dict.get("rough_s1", np.nan)
    d["nonfis"] = False
    return d.rename_axis("time").reset_index()


for ANNO_INIZIO in ANNI:     # [MOD] loop sugli anni
    print(f"\n{'#'*60}\n# ANNO {ANNO_INIZIO}\n{'#'*60}")
    stations = carica_stazioni(ANNO_INIZIO)
    palette_file = f'{SITO}_palette.json'
    color_map = get_color_map(stations["station"], palette_file)
    color_map_all.update(color_map)

    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK  = match.group(2)
        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

        # --- DIRECTORY ---
        dir_rough = f'/hav/soil/work/data_SR//VWC/roughness{version_out}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_in = f'/hav/soil/work/data_SR//VWC/roughness{version_in}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_vwc   = f'/hav/soil/work/data_SR//VWC/output_VWC{version_out}/{SITO}'


        for d in [dir_rough, dir_vwc]:
            os.makedirs(d, exist_ok=True)

        # --- PARAMETRI CICLI ---
        prev_veg2bare = None
        df_vv_curr = df_vh_curr = df_SSM_curr = df_alpha2_curr = df_vhvv_curr = df_vh_masked_curr = None

        for cycle_count in range(1, max_cycles + 1):


            print(f"\n{'='*60}")
            print(f"CICLO COLTURALE {cycle_count}/{max_cycles}")
            print(f"{'='*60}")
            cycle_suffix = f"cycle{cycle_count}"
            date_run_path = os.path.join(dir_rough_in, f"date_run_{SITO}_{ANNO_INIZIO}_{ORBITA}{TRACK}_{cycle_suffix}.txt")
            # [MOD] con il loop sugli anni: se per questo anno/RON non ci sono le mappe, si passa oltre
            if not os.path.exists(date_run_path):
                print(f"ATTENZIONE: {date_run_path} non trovato, {ANNO_INIZIO} {RON} saltato")
                break
            df_dates_cycle = pd.read_csv(
                                        date_run_path,
                                        skiprows=5,              # salta le 5 righe iniziali
                                        sep=r"\s+",              # uno o più spazi
                                        header=None,
                                        names=["stack_idx", "date"],
                                        parse_dates=["date"])
            print(df_dates_cycle)

            # =============================================================
            # STEP 1: CARICAMENTO / ESTENSIONE DATI
            # =============================================================
            if cycle_count == 1:
                # Caricamento iniziale: anno corrente + nov-dic anno precedente
                df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
                    DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
                df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
                df_vh_masked = get_masking_data(
                    DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, 1, SENS)
                df_vhvv = get_VHVV_data(
                    DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)

                df_vv_prec, df_vh_prec, _, _, df_SSM_prec, _, _ = get_filtered_data(
                    DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, MASKED, SENS)
                df_alpha2_prec = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, SENS)
                df_vh_masked_prec = get_masking_data(
                    DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, 1, SENS)
                df_vhvv_prec = get_VHVV_data(
                    DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, 0, SENS)

                df_vv_curr        = concat_and_dedup(df_vv_prec,        df_vv)
                df_vh_curr        = concat_and_dedup(df_vh_prec,        df_vh)
                df_SSM_curr       = concat_and_dedup(df_SSM_prec,       df_SSM)
                df_alpha2_curr    = concat_and_dedup(df_alpha2_prec,    df_alpha2)
                df_vh_masked_curr = concat_and_dedup(df_vh_masked_prec, df_vh_masked)
                df_vhvv_curr      = concat_and_dedup(df_vhvv_prec,      df_vhvv)

            else:
                # Estensione: aggiungi i prossimi months_extend mesi
                last_date       = pd.Timestamp(df_vv_curr['date'].max())
                new_start       = last_date + pd.DateOffset(days=1)
                new_end         = last_date + pd.DateOffset(months=months_extend)
                new_year_start  = new_start.year
                new_month_start = new_start.month
                new_year_end    = new_end.year
                new_month_end   = new_end.month

                print(f"Estensione: {new_start.strftime('%Y-%m')} -> {new_end.strftime('%Y-%m')}")

                if new_year_start == new_year_end:
                    df_vv_new, df_vh_new, _, _, df_SSM_new, _, _ = get_filtered_data(
                        DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                        ORBITA, TRACK, MASKED, SENS)
                    df_alpha2_new = get_alpha2_decorr_data(
                        DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                        ORBITA, TRACK, SENS)
                    df_vh_masked_new = get_masking_data(
                        DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                        ORBITA, TRACK, 1, SENS)
                    df_vhvv_new = get_VHVV_data(
                        DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                        ORBITA, TRACK, 0, SENS)
                else:
                    df_vv_a, df_vh_a, _, _, df_SSM_a, _, _ = get_filtered_data(
                        DB_NAME, SITO, new_year_start, new_month_start, 12,
                        ORBITA, TRACK, MASKED, SENS)
                    df_alpha2_a = get_alpha2_decorr_data(
                        DB_NAME, SITO, new_year_start, new_month_start, 12,
                        ORBITA, TRACK, SENS)
                    df_vh_masked_a = get_masking_data(
                        DB_NAME, SITO, new_year_start, new_month_start, 12,
                        ORBITA, TRACK, 1, SENS)
                    df_vhvv_a = get_VHVV_data(
                        DB_NAME, SITO, new_year_start, new_month_start, 12,
                        ORBITA, TRACK, 0, SENS)

                    df_vv_b, df_vh_b, _, _, df_SSM_b, _, _ = get_filtered_data(
                        DB_NAME, SITO, new_year_end, 1, new_month_end,
                        ORBITA, TRACK, MASKED, SENS)
                    df_alpha2_b = get_alpha2_decorr_data(
                        DB_NAME, SITO, new_year_end, 1, new_month_end,
                        ORBITA, TRACK, SENS)
                    df_vh_masked_b = get_masking_data(
                        DB_NAME, SITO, new_year_end, 1, new_month_end,
                        ORBITA, TRACK, 1, SENS)
                    df_vhvv_b = get_VHVV_data(
                        DB_NAME, SITO, new_year_end, 1, new_month_end,
                        ORBITA, TRACK, 0, SENS)

                    df_vv_new        = concat_and_dedup(df_vv_a,        df_vv_b)
                    df_vh_new        = concat_and_dedup(df_vh_a,        df_vh_b)
                    df_SSM_new       = concat_and_dedup(df_SSM_a,       df_SSM_b)
                    df_alpha2_new    = concat_and_dedup(df_alpha2_a,    df_alpha2_b)
                    df_vh_masked_new = concat_and_dedup(df_vh_masked_a, df_vh_masked_b)
                    df_vhvv_new      = concat_and_dedup(df_vhvv_a,      df_vhvv_b)

                df_vv_curr        = concat_and_dedup(df_vv_curr,        df_vv_new)
                df_vh_curr        = concat_and_dedup(df_vh_curr,        df_vh_new)
                df_SSM_curr       = concat_and_dedup(df_SSM_curr,       df_SSM_new)
                df_alpha2_curr    = concat_and_dedup(df_alpha2_curr,    df_alpha2_new)
                df_vh_masked_curr = concat_and_dedup(df_vh_masked_curr, df_vh_masked_new)
                df_vhvv_curr      = concat_and_dedup(df_vhvv_curr,      df_vhvv_new)


            # Carica gli stack dai dataframe aggiornati (lazy)
            stack_vv_curr        = load_stack_from_df(df_vv_curr,        "VV")
            stack_vh_curr        = load_stack_from_df(df_vh_curr,        "VH")
            stack_ssm_curr       = load_stack_from_df(df_SSM_curr,       "SSM")
            stack_alpha2_curr    = load_stack_from_df(df_alpha2_curr,    "alpha2")
            stack_vhvv_curr      = load_stack_from_df(df_vhvv_curr,      "VHVV")
            stack_vh_masked_curr = load_stack_from_df(df_vh_masked_curr, "VH_m")

            # Allineamento alle date dello stack VV
            stack_vh_curr        = stack_vh_curr.reindex_like(stack_vv_curr,        method="nearest")
            stack_ssm_curr       = stack_ssm_curr.reindex_like(stack_vv_curr,       method="nearest")
            stack_alpha2_curr    = stack_alpha2_curr.reindex_like(stack_vv_curr,    method="nearest")
            stack_vhvv_curr      = stack_vhvv_curr.reindex_like(stack_vv_curr,      method="nearest")
            stack_vh_masked_curr = stack_vh_masked_curr.reindex_like(stack_vv_curr, method="nearest")

            # [MOD] Ritaglio attorno alle stazioni e caricamento in RAM, UNA volta sola.
            # Da qui in poi gli stack sono array numpy piccoli: lo smoothing e le estrazioni non rileggono più i file.
            stack_vv_curr        = crop_to_stations(stack_vv_curr,        stations, N_MAX)
            stack_vh_curr        = crop_to_stations(stack_vh_curr,        stations, N_MAX)
            stack_ssm_curr       = crop_to_stations(stack_ssm_curr,       stations, N_MAX)
            stack_alpha2_curr    = crop_to_stations(stack_alpha2_curr,    stations, N_MAX)
            stack_vhvv_curr      = crop_to_stations(stack_vhvv_curr,      stations, N_MAX)
            stack_vh_masked_curr = crop_to_stations(stack_vh_masked_curr, stations, N_MAX)

            # Smoothing temporale DOPO l'allineamento e il ritaglio (stesse date dello stack VV)
            stack_vv_sm_curr     = smooth_time_linear(stack_vv_curr,     window=3, center=True)
            stack_alpha2_sm_curr = smooth_time_linear(stack_alpha2_curr, window=3, center=True)
            stack_vh_sm_curr     = smooth_time_linear(stack_vh_curr,     window=3, center=True)
            stack_vhvv_sm_curr   = smooth_time_linear(stack_vhvv_curr,   window=3, center=True)

            # Importo le mappe statiche (nodata -> NaN)
            map_sand = xr.open_dataset(df_text[df_text['texture_class'] == 'sand']['filepath'].iloc[0],
                                       engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)
            map_clay = xr.open_dataset(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0],
                                       engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)
            map_inc = xr.open_dataset(df_inc['filepath'].iloc[0],
                                      engine="rasterio", mask_and_scale=True).band_data.isel(band=0, drop=True)

            # Importo le mappe per il tracking fenologico
            bare2veg = open_raster(os.path.join(dir_rough_in, f"mappa_bare2veg_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
            veg2bare = open_raster(os.path.join(dir_rough_in, f"mappa_veg2bare_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
            att2vol = open_raster(os.path.join(dir_rough_in, f"mappa_att2vol_filtered_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
            vol2att = open_raster(os.path.join(dir_rough_in, f"mappa_vol2att_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))
            rough_s1 = open_raster(os.path.join(dir_rough_in, f"mappa_mean_roughness_2d_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif"))

            # Le trasformo in DataArray (coordinate di map_sand, quindi PRIMA del ritaglio di map_sand)
            # e maschero il nodata -9999, altrimenti con finestre n > 1 verrebbe mediato con gli indici validi
            da_bare2veg = map_sand.copy(data=bare2veg).where(lambda a: a != NODATA_FEN)
            da_veg2bare = map_sand.copy(data=veg2bare).where(lambda a: a != NODATA_FEN)
            da_att2vol  = map_sand.copy(data=att2vol).where(lambda a: a != NODATA_FEN)
            da_vol2att  = map_sand.copy(data=vol2att).where(lambda a: a != NODATA_FEN)
            da_rough_s1 = map_sand.copy(data=rough_s1).where(lambda a: (a != NODATA_FEN) & np.isfinite(a))

            # [MOD] Ritaglio e caricamento anche delle mappe statiche
            map_sand    = crop_to_stations(map_sand,    stations, N_MAX)
            map_clay    = crop_to_stations(map_clay,    stations, N_MAX)
            map_inc     = crop_to_stations(map_inc,     stations, N_MAX)
            da_bare2veg = crop_to_stations(da_bare2veg, stations, N_MAX)
            da_veg2bare = crop_to_stations(da_veg2bare, stations, N_MAX)
            da_att2vol  = crop_to_stations(da_att2vol,  stations, N_MAX)
            da_vol2att  = crop_to_stations(da_vol2att,  stations, N_MAX)
            da_rough_s1 = crop_to_stations(da_rough_s1, stations, N_MAX)   # [MOD]

            print(f"Stack: {len(stack_vv_curr.time)} frame")
            print(f"  Da: {str(stack_vv_curr.time.values[0])[:10]}")
            print(f"  A:  {str(stack_vv_curr.time.values[-1])[:10]}")

            # =============================================================
            # [MOD] ESTRAZIONE DAGLI STACK: una volta per finestra n,
            # fuori dal loop su downsamp_wind (non dipende dal downsampling)
            # =============================================================
            # chiavi = nomi usati poi in stat_dict
            sorgenti = {
                "sand": map_sand, "clay": map_clay, "inc": map_inc,
                # NB: per le mappe di indici, con n > 1 si ottiene la media degli indici della finestra
                "bare2veg": da_bare2veg, "veg2bare": da_veg2bare,
                "att2vol": da_att2vol, "vol2att": da_vol2att,
                "rough_s1": da_rough_s1,          # [MOD] roughness media da S1 (media della finestra se n > 1)
                "vv": stack_vv_curr, "vv_sm": stack_vv_sm_curr,
                "vhvv": stack_vhvv_curr, "vhvv_sm": stack_vhvv_sm_curr,
                "vh": stack_vh_curr, "vh_sm": stack_vh_sm_curr,
                "vh_mask": stack_vh_masked_curr,
                "alpha2": stack_alpha2_curr, "alpha2_sm": stack_alpha2_sm_curr,
                "SSM_S1": stack_ssm_curr,
            }

            # Cartella per i grafici che non dipendono dal downsampling della SSM in situ
            stack_plot_dir = f'/home/rossi/VWC/VWC_from_insitu_data/VWC_from_insitu_data_{flag}_stack_plots/{SITO}/VWC_{RON}_{ANNO_INIZIO}/plots_cycle{cycle_count}/'
            os.makedirs(stack_plot_dir, exist_ok=True)

            extr = {}          # extr[n][nome] -> DataFrame (stazioni x date) o Series (statiche)
            win_gdf_all = {}   # finestre per eventuale plot_insieme
            for n in N_LIST:
                print(f"Estrazione finestre {n}x{n} px...")
                extr[n] = {}
                for nome, da in sorgenti.items():
                    df_e, win_gdf, _ = extract_windows_from_raster(da, stations, id_col="station", n=n)
                    extr[n][nome] = df_e
                    if nome == "vv":
                        win_gdf_all[n] = win_gdf
                extr[n]["vh_mask"] = extr[n]["vh_mask"].round().clip(1, 2)   # classe a maggioranza (1 att, 2 vol)

                # Plot dei valori estratti dagli stack (colori legati all'ID della stazione)
                e = extr[n]
                plot_extr_stack(e["vv"],        colori_per(e["vv"], color_map),        ylabel=stack_vv_curr.name,     path=f"{stack_plot_dir}/plot_VV_stations_{n}_pixel.png")
                plot_extr_stack(e["vv_sm"],     colori_per(e["vv_sm"], color_map),     ylabel='VV smoothed',          path=f"{stack_plot_dir}/plot_VV_sm_stations_{n}_pixel.png")
                plot_extr_stack(e["vhvv"],      colori_per(e["vhvv"], color_map),      ylabel=stack_vhvv_curr.name,   path=f"{stack_plot_dir}/plot_VHVV_stations_{n}_pixel.png")
                plot_extr_stack(e["alpha2"],    colori_per(e["alpha2"], color_map),    ylabel=stack_alpha2_curr.name, path=f"{stack_plot_dir}/plot_alpha2_stations_{n}_pixel.png")
                plot_extr_stack(e["alpha2_sm"], colori_per(e["alpha2_sm"], color_map), ylabel='alpha2 smoothed',      path=f"{stack_plot_dir}/plot_alpha2_sm_stations_{n}_pixel.png")
                plot_extr_stack(e["vh_mask"],   colori_per(e["vh_mask"], color_map),   ylabel='att/volume mask',      path=f"{stack_plot_dir}/plot_vh_masked_stations_{n}_pixel.png")
                plt.close("all")

                # scatter VV vs VV smoothed: non dipende né dal downsampling né da bpp
                scatter_gruppi(                                   # [MOD] anche per gruppo di stazioni
                    e["vv"], e["vv_sm"], "VV", "VV smoothed",
                    f"VV vs VV smoothed - {RON} - {n}x{n} px",
                    out_path=f"{stack_plot_dir}/scatter_VV_vs_VVsm_{n}px.png",
                    color_map=color_map)

                #plot_insieme(stack_vv_curr, stations, win_gdf_all[n], id_col="station", t=0, margin=0.01, n=n)

            # [MOD] VWC da S1: dipende solo da bpp (e da n) -> caricato e ritagliato una volta per bpp
            extr_VWC = {}      # extr_VWC[(n, bpp)] -> DataFrame stazioni x date
            for bpp in bpp_list:
                df_VWC = get_VWC_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, bpp, SENS, V, 'merged')
                stack_VWC = crop_to_stations(load_stack_from_df(df_VWC, "VWC"), stations, N_MAX)
                for n in N_LIST:
                    df_e, _, _ = extract_windows_from_raster(stack_VWC, stations, id_col="station", n=n)
                    extr_VWC[(n, bpp)] = df_e
                    plot_extr_stack(df_e, colori_per(df_e, color_map), ylabel='VWC from S1',
                                    path=f"{stack_plot_dir}/plot_VWC_S1_stations_{n}_pixel_{bpp}.png")
                del stack_VWC
                plt.close("all")

            # =============================================================
            # SSM IN SITU processata con smoothing e downsampling
            # =============================================================

            for downsamp_wind in DOWNSAMP_LIST:
                plot_dir = f'/home/rossi/VWC/VWC_from_insitu_data/VWC_from_insitu_data_{flag}_downsamp_{downsamp_wind}_smooth_{smooth_wind}/{SITO}/VWC_{RON}_{ANNO_INIZIO}/plots_cycle{cycle_count}/'
                table_dir = os.path.join(plot_dir, "diagnostica_xlsx")
                for d in [plot_dir, table_dir]:
                    os.makedirs(d, exist_ok=True)

                if flag == 'down+smth':
                    df_insitu_mean, df_stats = downsamp_smooth_SSM_for_RON(stack_vv_curr, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = downsamp_wind, smooth_wind = smooth_wind, path_plot = plot_dir, return_stats=True)
                elif flag == 'smth+down':
                    df_insitu_mean, df_stats = smooth_downsamp_SSM_for_RON(stack_vv_curr, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = downsamp_wind, smooth_wind = smooth_wind, path_plot= plot_dir, return_stats=True)
                plt.close("all")

                # [MOD] Tabella 1: statistiche serie originale vs processata
                df_stats.insert(1, "anno", ANNO_INIZIO)          # [MOD]
                df_stats.insert(2, "RON", RON)
                df_stats.insert(3, "smoothing_wind", smooth_wind)
                df_stats.insert(4, "downsamp_wind", downsamp_wind)
                rows_stats.append(df_stats)
                print(df_insitu_mean.columns)
                salva_plot_tabella(df_insitu_mean, "mean SSM in situ",
                               f"{plot_dir}/plot_SSM_insitu_stations_{cycle_suffix}.png", color_map)

                # =============================================================
                # LOOP SULLE FINESTRE DI ESTRAZIONE (dati già estratti)
                # =============================================================
                for n in N_LIST:
                    case_tag = f"{SITO}_{ANNO_INIZIO}_{RON}_{cycle_suffix}_{n}px"
                    print(f"\n----- Finestra {n}x{n} pixel -----")

                    e = extr[n]
                    df_extr_vv_curr        = e["vv"]
                    df_extr_alpha2_curr    = e["alpha2"]
                    df_extr_alpha2_sm_curr = e["alpha2_sm"]

                    for bpp in bpp_list:
                        df_extr_VWC_S1 = extr_VWC[(n, bpp)]

                        # tabelle da cui prendere i valori della stazione (nome -> tabella)
                        sorgenti_staz = {**e, "sm_insitu": df_insitu_mean, "VWC_S1": df_extr_VWC_S1}

                        VWC_res = {}
                        tau_res = {}
                        flag_hi = {}
                        alpha2_veg = {}
                        alpha2_insitu_all = {}
                        esclusioni = {}
                        rough_all = {}
                        corr_res = {}
                        diag_rows = []
                        rough_fonte_all = {}  # [MOD] stazione -> "in situ" / "S1" (origine della roughness di riferimento)
                        escluse_diag = []    # [MOD] (tabella diagnostica parziale, motivo) delle stazioni escluse
                        # tipo di VV: può essere smoothed o no
                        vv_choice = 'vv_sm'
                        # suffisso coerente per VV, VH e VH/VV usati nelle correlazioni
                        sfx = "_sm" if vv_choice.endswith("_sm") else ""

                        for station in stations['station']:
                            print(f"------{station}------")

                            # Stazione assente da qualche tabella (es. fuori raster): saltata
                            mancanti = [nm for nm, df in sorgenti_staz.items() if station not in df.index]
                            if mancanti:
                                print(f"{station}: assente in {mancanti}, saltata")
                                esclusioni[station] = f"assente in {mancanti}"
                                # [MOD] grafico con i dati disponibili (se c'è almeno il VV)
                                parz = {nm: df.loc[station] for nm, df in sorgenti_staz.items() if station in df.index}
                                if "vv" in parz:
                                    escluse_diag.append((diag_stazione_esclusa(parz, station, vv_choice, sfx),
                                                         esclusioni[station]))

                                continue
                            stat_dict = {nm: df.loc[station] for nm, df in sorgenti_staz.items()}

                            date_bare2veg = idx_to_date(stat_dict["bare2veg"], df_dates_cycle)
                            date_veg2bare = idx_to_date(stat_dict["veg2bare"], df_dates_cycle)
                            date_att2vol  = idx_to_date(stat_dict["att2vol"],  df_dates_cycle)
                            date_vol2att  = idx_to_date(stat_dict["vol2att"],  df_dates_cycle)

                            # Controlliamo che ci siano i passaggi suolo nudo <-> vegetato
                            if pd.isna(date_bare2veg) or pd.isna(date_veg2bare):
                                # [MOD] Dice quale transizione manca e il valore letto dalla mappa
                                # (NaN = nodata/transizione non trovata; un numero = indice non presente in date_run)
                                mancano = [nm for nm, d in [("bare2veg", date_bare2veg), ("veg2bare", date_veg2bare)]
                                           if pd.isna(d)]
                                motivo = (f"fenologia: {'/'.join(mancano)} mancante "
                                          f"(valore mappa bare2veg={stat_dict['bare2veg']}, "
                                          f"veg2bare={stat_dict['veg2bare']})")
                                print(f"{station}: {motivo}, saltata")
                                esclusioni[station] = motivo
                                escluse_diag.append((diag_stazione_esclusa(stat_dict, station, vv_choice, sfx,
                                                                           date_bare2veg, date_veg2bare,
                                                                           date_att2vol, date_vol2att), motivo))

                                continue

                            dates = stat_dict['vv'].index
                            # alpha2 da SSM in situ
                            df_alpha2 = ssm2alpha2_MIR(stat_dict['sm_insitu'], SENS, POL, stat_dict['clay'] / 100, stat_dict['inc'])
                            df_alpha2 = pd.Series(np.asarray(df_alpha2), index=dates)
                            alpha2_insitu_all[station] = df_alpha2

                            # Maschera suolo nudo.
                            # Le mappe salvano t-1 = ULTIMA data di suolo nudo, quindi va inclusa (<=)
                            bare = (dates <= date_bare2veg) | (dates > date_veg2bare)

                            # Maschera volume: esiste solo se entrambe le date sono presenti.
                            # att2vol salva t-1 = ultima data NON in volume, quindi il volume inizia dopo (>).
                            # Verificare la convenzione di vol2att: se salva l'ultima data in volume, usare <=
                            if pd.isna(date_att2vol) or pd.isna(date_vol2att):
                                volume = np.zeros(len(dates), dtype=bool)      # nessuna fase a volume
                            else:
                                volume = (dates > date_att2vol) & (dates < date_vol2att)

                            # Maschera vegetato attenuato
                            att = ~bare & ~volume

                            # Filtri sulla fase attenuata
                            df_alpha_veg_att = df_alpha2.where(att)
                            df_vv_veg_att    = stat_dict[vv_choice].where(att)

                            # Roughness su tutte le date e filtrata sul suolo nudo
                            df_rough = calc_roughness_alpha2(stat_dict[vv_choice], df_alpha2)
                            df_rough_bare = df_rough.where(bare)

                            # Roughness di riferimento: ultime 2 date di suolo nudo fino a bare2veg incluso
                            rough_bare2veg = df_rough_bare.loc[df_rough_bare.index <= date_bare2veg].tail(2).mean()
                            if pd.isna(rough_bare2veg):
                                # [MOD] Conta, sulle date di suolo nudo fino a bare2veg, quali ingressi mancano
                                pre = np.asarray(bare) & np.asarray(dates <= date_bare2veg)
                                sm = stat_dict["sm_insitu"]
                                primo_sm = sm.first_valid_index()
                                motivo = (f"roughness rif. NaN: date bare <= bare2veg ({date_bare2veg:%Y-%m-%d}) = {int(pre.sum())}, "
                                          f"con SSM in situ = {int((sm.notna().to_numpy() & pre).sum())}, "
                                          f"con VV = {int((stat_dict[vv_choice].notna().to_numpy() & pre).sum())}, "
                                          f"con alpha2 = {int((df_alpha2.notna().to_numpy() & pre).sum())}; "
                                          f"prima SSM in situ: {primo_sm:%Y-%m-%d}" if primo_sm is not None else
                                          f"roughness rif. NaN: nessun valore di SSM in situ alle date dello stack")
                                if pd.isna(stat_dict["clay"]) or pd.isna(stat_dict["inc"]):
                                    motivo += f" (clay={stat_dict['clay']}, inc={stat_dict['inc']})"

                                # [MOD] Valore di riserva: roughness dalla mappa S1
                                rough_s1_st = stat_dict["rough_s1"]
                                if USE_ROUGH_S1 and pd.notna(rough_s1_st):
                                    rough_bare2veg = float(rough_s1_st)
                                    rough_fonte = "S1"
                                    print(f"{station}: {motivo} -> uso la roughness della mappa S1 ({rough_bare2veg:.4g})")
                                    esclusioni[station] = f"ok (roughness da mappa S1 = {rough_bare2veg:.4g}; {motivo})"
                                else:
                                    if USE_ROUGH_S1:
                                        motivo += "; roughness della mappa S1 non disponibile (nodata)"
                                    print(f"{station}: {motivo}, saltata")
                                    esclusioni[station] = motivo
                                    escluse_diag.append((diag_stazione_esclusa(stat_dict, station, vv_choice, sfx,
                                                                               date_bare2veg, date_veg2bare,
                                                                               date_att2vol, date_vol2att), motivo))

                                    continue
                            else:
                                rough_fonte = "in situ"
                                n_bare_valid = df_rough_bare.loc[df_rough_bare.index <= date_bare2veg].notna().sum()
                                esclusioni[station] = f"ok (date bare valide: {n_bare_valid})"
                            rough_fonte_all[station] = rough_fonte

                            # tau e VWC
                            tau = compute_tau_alpha2(df_vv_veg_att, df_alpha_veg_att, rough_bare2veg)
                            df_tau = pd.Series(np.asarray(tau), index=dates)
                            VWC = compute_VWC_alpha2(df_vv_veg_att, df_alpha_veg_att, stat_dict['inc'], rough_bare2veg, bpp)
                            df_VWC_st = pd.Series(np.asarray(VWC), index=dates, name=station)

                            # Correlazioni per fase (VV, VH e VH/VV tutti smoothed o tutti grezzi, secondo vv_choice)
                            grand = {
                                "vv_dB":     10 * np.log10(stat_dict[f"vv{sfx}"]),
                                "vh_dB":     10 * np.log10(stat_dict[f"vh{sfx}"]),
                                "vhvv_dB":   10 * np.log10(stat_dict[f"vhvv{sfx}"]),
                                "inv_vv_dB": -10 * np.log10(stat_dict[f"vv{sfx}"]),
                                "sm_insitu": stat_dict["sm_insitu"],
                                "SSM_S1":    stat_dict["SSM_S1"].reindex(dates) / 10000,
                                "alpha2":    df_alpha2,
                                "alpha2_S1": stat_dict["alpha2"],
                                "VWC":       df_VWC_st,
                                "VWC_S1":    stat_dict["VWC_S1"].reindex(dates),
                            }
                            maschere = {"bare":   pd.Series(bare,   index=dates),
                                        "att":    pd.Series(att,    index=dates),
                                        "volume": pd.Series(volume, index=dates)}

                            corr_res[station] = {
                                fase: {nome: corr_att(grand[x].where(maschere[fase]), grand[y].where(maschere[fase]))
                                       for nome, (x, y) in CORR_PAIRS.items()}
                                for fase in CORR_PHASES
                            }

                            VWC_res[station] = df_VWC_st
                            tau_res[station] = df_tau
                            flag_hi[station] = df_tau > 1
                            alpha2_veg[station] = df_alpha_veg_att
                            rough_all[station] = df_rough

                            # Scatter per singola stazione (opzionale: genera molti file)
                            # scatter_compare(df_VWC_st, stat_dict['VWC_S1'], 'VWC in situ', 'VWC S1',
                            #                 f'VWC in situ vs S1 - {station} - {n}x{n} px',
                            #                 out_path=f"{plot_dir}/scatter_VWC_{station}_{n}px.png",
                            #                 color_map=color_map)

                            # Diagnostica delle stime non fisiche
                            df_diag = pd.DataFrame({
                                "vv": stat_dict[vv_choice],
                                "vhvv": stat_dict[f"vhvv{sfx}"],
                                "sm_insitu": stat_dict["sm_insitu"],
                                "vh" : stat_dict[f"vh{sfx}"],
                                "alpha2": df_alpha2,
                                "rough_implied": df_rough,      # roughness che otterresti trattando la data come suolo nudo
                                "tau": df_tau,
                                "VWC": df_VWC_st,
                                "VWC_S1": stat_dict["VWC_S1"].reindex(dates),
                                "SSM_S1": stat_dict["SSM_S1"].reindex(dates)
                            })
                            df_diag["station"] = station
                            df_diag["phase"] = np.select([bare, volume, att], ["bare", "volume", "att"], default="?")
                            df_diag["rough_bare2veg"] = rough_bare2veg
                            df_diag["rough_s1"] = stat_dict["rough_s1"]        # [MOD] per confronto con la mappa
                            df_diag["rough_fonte"] = rough_fonte              # [MOD] "in situ" o "S1"
                            df_diag["clay"] = stat_dict["clay"]
                            df_diag["inc"] = stat_dict["inc"]
                            df_diag["days_from_bare2veg"] = (dates - date_bare2veg).days
                            diag_rows.append(df_diag)

                        # [MOD] Tabella 2: correlazione VH/VV vs 1/VV in fase attenuata
                        for st, per_fase in corr_res.items():
                            c = per_fase["att"][COL_CORR]
                            rows_corr.append({"station": st, "anno": ANNO_INIZIO, "n_pix": n, "RON": RON,   # [MOD] anno
                                              "N_punti": c["n"],
                                              "pearson_VHVV_1/VV_att": c["pearson"],
                                              "spearman_VHVV_1/VV_att": c["spearman"]})

                        # [MOD] Tabella 4: motivi di esclusione, salvati PRIMA del controllo seguente
                        # (prima, se tutte le stazioni erano escluse, la tabella esclusioni non veniva salvata)
                        for st, motivo in esclusioni.items():
                            rows_escl.append({"station": st, "anno": ANNO_INIZIO, "RON": RON, "n_pix": n, "b_pp": bpp,   # [MOD] anno
                                              "downsamp_wind": downsamp_wind, "motivo": motivo})

                        # [MOD] Grafici diagnostici delle stazioni escluse (senza stima da in situ),
                        # in una sottocartella, con il motivo di esclusione nel titolo
                        if escluse_diag:
                            escl_dir = os.path.join(plot_dir, "stazioni_escluse")
                            os.makedirs(escl_dir, exist_ok=True)
                            for d_escl, motivo in escluse_diag:
                                st = d_escl["station"].iloc[0]
                                plot_diag_station(d_escl, st, panel_corr=PANEL_CORR, nota=f"ESCLUSA: {motivo}",
                                                  out_path=f"{escl_dir}/diagnostic_station_{st}_{n}px_{bpp}.png")

                        if not VWC_res:
                            print(f"Nessuna stazione valida per n={n}, bpp={bpp}, saltata")
                            continue

                        # =============================================================
                        # TABELLE E GRAFICI
                        # =============================================================
                        df_escl = pd.Series(esclusioni, name="motivo").rename_axis("station").to_frame()
                        print(df_escl)
                        df_flag_hi      = pd.DataFrame(flag_hi).T.fillna(False).astype(bool)
                        df_VWC_table    = tabella(VWC_res)
                        df_tau_table    = tabella(tau_res)
                        df_alpha2_table = tabella(alpha2_veg)
                        df_rough_table  = tabella(rough_all)
                        df_alpha2_insitu_table = tabella(alpha2_insitu_all)

                        # [MOD] Tabella 3: stime di VWC per stazione (una colonna per data)
                        t_vwc = df_VWC_table.copy()
                        t_vwc.columns = [f"{pd.Timestamp(c):%Y-%m-%d}_VWC" for c in t_vwc.columns]
                        t_vwc = t_vwc.reset_index()
                        for pos, (col, val) in enumerate([("anno", ANNO_INIZIO),          # [MOD] anno
                                                          ("RON", RON), ("n_pix", n), ("b_pp", bpp), ("flag", flag),
                                                          ("smoothing_wind", smooth_wind), ("downsamp_wind", downsamp_wind)],
                                                         start=1):
                            t_vwc.insert(pos, col, val)
                        t_vwc.insert(8, "rough_fonte", t_vwc["station"].map(rough_fonte_all))   # [MOD]
                        rows_vwc.append(t_vwc)
                        salva_plot_tabella(df_VWC_table,    "VWC",                 f"{plot_dir}/plot_VWC_stations_{n}_pixel_{bpp}.png", color_map, hline=0)
                        salva_plot_tabella(df_tau_table,    "tau",                 f"{plot_dir}/plot_tau_stations_{n}_pixel_{bpp}.png", color_map, hline=1)
                        salva_plot_tabella(df_alpha2_table, "alpha2 (attenuato)",  f"{plot_dir}/plot_alpha2_att_stations_{n}_pixel.png", color_map)
                        salva_plot_tabella(df_rough_table,  "Roughness implicita", f"{plot_dir}/plot_rough_stations_{n}_pixel.png", color_map)

                        # Punti non fisici (tau > 1) evidenziati
                        plot_with_flags(df_extr_vv_curr, "VV",     color_map, df_flag_hi, out_path=f"{plot_dir}/flags_VV_{n}px_{bpp}.png")
                        plot_with_flags(df_alpha2_table, "alpha2", color_map, df_flag_hi, out_path=f"{plot_dir}/flags_alpha2_{n}px_{bpp}.png")
                        plot_with_flags(df_tau_table,    "tau",    color_map, df_flag_hi, hline=1, out_path=f"{plot_dir}/flags_tau_{n}px_{bpp}.png")
                        plot_with_flags(df_VWC_table,    "VWC",    color_map, df_flag_hi, hline=0, out_path=f"{plot_dir}/flags_VWC_{n}px_{bpp}.png")

                        # Confronti complessivi (tutte le stazioni, colori per stazione)
                        # [MOD] scatter_gruppi: stesso grafico + uno per ogni gruppo di GRUPPI_SCATTER
                        m_a2, metr_a2, metr_a2_gr = scatter_gruppi(
                            df_alpha2_insitu_table, df_extr_alpha2_curr,
                            "alpha2 da SSM in situ", "alpha2 da Sentinel-1",
                            f"alpha2 in situ vs S1 - {RON} - {n}x{n} px",
                            out_path=f"{plot_dir}/scatter_alpha2_insitu_vs_S1_{n}px.png",
                            color_map=color_map)

                        m_a2s, metr_a2s, metr_a2s_gr = scatter_gruppi(
                            df_alpha2_insitu_table, df_extr_alpha2_sm_curr,
                            "alpha2 da SSM in situ", "alpha2 da Sentinel-1 (smoothed)",
                            f"alpha2 in situ vs S1 smoothed - {RON} - {n}x{n} px",
                            out_path=f"{plot_dir}/scatter_alpha2_insitu_vs_S1sm_{n}px.png",
                            color_map=color_map)
                        df_VWC_table_filt = df_VWC_table.where(df_VWC_table >= 0)
                        df_extr_VWC_S1_filt = df_extr_VWC_S1.where(df_extr_VWC_S1 >= 0)
                        m_vwc, metr_vwc, metr_vwc_gr = scatter_gruppi(
                            df_VWC_table_filt, df_extr_VWC_S1_filt, "VWC da in situ", "VWC da S1",
                            f"VWC in situ vs S1 - {RON} - {n}x{n} px - bpp {bpp}",
                            out_path=f"{plot_dir}/scatter_VWC_insitu_vs_S1_{n}px_{bpp}.png",
                            color_map=color_map)

                        if metr_vwc is not None:
                            print("Metriche VWC in situ vs S1:\n", metr_vwc.round(3))

                        # =============================================================
                        # DIAGNOSTICA DEI VALORI NON FISICI
                        # =============================================================
                        diag = pd.concat(diag_rows).rename_axis("time").reset_index()
                        diag["nonfis"] = diag["tau"] > 1
                        diag["rough_ratio"] = diag["rough_implied"] / diag["rough_bare2veg"]

                        # [MOD] Tabella 5: coppie in situ / S1 per stazione e data (per i grafici riepilogativi)
                        coppie = (diag[["time", "station", "phase", "sm_insitu", "SSM_S1", "alpha2", "VWC", "VWC_S1"]]
                                  .rename(columns={"alpha2": "alpha2_insitu"}).copy())
                        coppie["SSM_S1"] = coppie["SSM_S1"] / 10000
                        chiave = pd.MultiIndex.from_arrays([coppie["station"], coppie["time"]])
                        coppie["alpha2_S1"] = df_extr_alpha2_curr.stack().reindex(chiave).to_numpy()
                        coppie["alpha2_S1_sm"] = df_extr_alpha2_sm_curr.stack().reindex(chiave).to_numpy()
                        for pos, (col, val) in enumerate([("anno", ANNO_INIZIO), ("RON", RON), ("n_pix", n),
                                                          ("b_pp", bpp), ("downsamp_wind", downsamp_wind)]):
                            coppie.insert(pos, col, val)
                        coppie.insert(5, "gruppo", coppie["station"].map(gruppo_di))
                        rows_coppie.append(coppie)

                        att_diag = diag[diag["phase"] == "att"].copy()
                        att_diag["giorni_bin"] = pd.cut(att_diag["days_from_bare2veg"], bins=range(0, 400, 30))

                        # Analisi per data e per stazione
                        per_data = att_diag.groupby("time")["nonfis"].agg(n_nonfis="sum", n_tot="count")
                        per_staz = att_diag.groupby("station")["nonfis"].agg(n_nonfis="sum", n_tot="count")
                        per_staz["perc"] = (100 * per_staz["n_nonfis"] / per_staz["n_tot"]).round(1)
                        print(per_data[per_data.n_nonfis > 0])
                        print(per_staz)

                        # Analisi per fase del ciclo colturale
                        per_giorni = att_diag.groupby("giorni_bin", observed=True)["nonfis"].agg(["mean", "count"]).round(2)
                        print(per_giorni)

                        # Caratterizzazione dei punti spuri
                        cols = ["vv", "sm_insitu", "alpha2", "rough_ratio", "days_from_bare2veg"]
                        mediane = att_diag.groupby("nonfis")[cols].median().T
                        print(mediane)

                        # Riepilogo per stazione
                        staz = diag.groupby("station").agg(
                            rough_bare2veg=("rough_bare2veg", "first"),
                            rough_fonte=("rough_fonte", "first"),         # [MOD]
                            rough_s1=("rough_s1", "first"),               # [MOD]
                            clay=("clay", "first"),
                            inc=("inc", "first"),
                            n_att=("phase", lambda s: (s == "att").sum()),
                            n_vol=("phase", lambda s: (s == "volume").sum()),
                        )
                        staz["rough_bare_med"] = (diag[diag["phase"] == "bare"]
                                                .groupby("station")["rough_implied"].median())
                        staz["rif/mediana_bare"] = staz["rough_bare2veg"] / staz["rough_bare_med"]
                        # [MOD] Accordo tra roughness da in situ e da mappa S1 (solo stazioni con fonte in situ)
                        staz["rif_insitu/rough_S1"] = (staz["rough_bare2veg"] / staz["rough_s1"]).where(
                            staz["rough_fonte"] == "in situ")
                        staz["perc_nonfis"] = 100 * per_staz["n_nonfis"] / per_staz["n_tot"]
                        staz["gruppo"] = staz.index.str[:2]

                        # Salvataggio tabelle: un file Excel per tabella, con il caso nel nome
                        tables = {
                            "esclusioni":            df_escl,
                            "nonfis_per_data":       per_data[per_data.n_nonfis > 0],
                            "nonfis_per_stazione":   per_staz,
                            "nonfis_per_giorni":     per_giorni,
                            "mediane_fis_vs_nonfis": mediane,
                            "riepilogo_stazioni":    staz.sort_values("perc_nonfis", ascending=False).round(3),
                            "diagnostica_att":       att_diag,
                            "VWC_insitu":            df_VWC_table,
                            "tau_insitu":            df_tau_table,
                        }
                        if metr_vwc is not None:
                            tables["metriche_VWC_insitu_vs_S1"] = metr_vwc.to_frame("valore")
                            tables["coppie_VWC_insitu_vs_S1"] = m_vwc
                        if metr_a2 is not None:
                            tables["metriche_alpha2_insitu_vs_S1"] = metr_a2.to_frame("valore")
                        if metr_a2s is not None:
                            tables["metriche_alpha2_insitu_vs_S1sm"] = metr_a2s.to_frame("valore")
                        # [MOD] metriche per gruppo di stazioni
                        for nome_tab, gr in [("metriche_VWC_insitu_vs_S1", metr_vwc_gr),
                                             ("metriche_alpha2_insitu_vs_S1", metr_a2_gr),
                                             ("metriche_alpha2_insitu_vs_S1sm", metr_a2s_gr)]:
                            for g, metr_g in gr.items():
                                tables[f"{nome_tab}_{g}"] = metr_g.to_frame("valore")

                        # Tabella delle correlazioni (formato lungo: stazione x fase x coppia)
                        df_corr = pd.DataFrame([
                            {"station": st, "fase": fase, "coppia": nome, **c}
                            for st, per_fase in corr_res.items()
                            for fase, coppie in per_fase.items()
                            for nome, c in coppie.items()
                        ]).set_index(["station", "fase", "coppia"]).round(3)
                        tables["correlazioni"] = df_corr

                        case_tag_bpp = f"{case_tag}_bpp{bpp}"
                        for nome, tab in tables.items():
                            save_table_excel(tab, table_dir, nome, case_tag_bpp)

                        # Grafici diagnostici
                        plot_tau_vs_rough(att_diag, out_path=f"{plot_dir}/diagnostic_tau_vs_rough_{n}px_{bpp}.png")
                        for station in diag["station"].unique():
                            nota = ("roughness di riferimento dalla mappa S1 (nessuna SSM in situ sulle date di suolo nudo)"
                                    if rough_fonte_all.get(station) == "S1" else None)       # [MOD]
                            plot_diag_station(diag, station, corr=corr_res.get(station), panel_corr=PANEL_CORR, nota=nota,
                                              out_path=f"{plot_dir}/diagnostic_station_{station}_{n}px_{bpp}.png")

                        fase = diag.pivot(index="station", columns="time", values="phase")

                        for nome_fase in ["bare", "att"]:
                            maschera = (fase == nome_fase).reindex(index=df_alpha2_insitu_table.index,
                                                                columns=df_alpha2_insitu_table.columns,
                                                                fill_value=False)
                            a_ins = df_alpha2_insitu_table.where(maschera)
                            for df_sat, etichetta, suff in [(df_extr_alpha2_curr, "S1", "S1"),
                                                            (df_extr_alpha2_sm_curr, "S1 smoothed", "S1sm")]:
                                _, metr, metr_gr = scatter_gruppi(           # [MOD] anche per gruppo
                                    a_ins, df_sat,
                                    "alpha2 da SSM in situ", f"alpha2 da {etichetta}",
                                    f"alpha2 in situ vs {etichetta} - {nome_fase} - {RON} - {n}x{n} px",
                                    out_path=f"{plot_dir}/scatter_alpha2_insitu_vs_{suff}_{nome_fase}_{n}px.png",
                                    color_map=color_map)
                                if metr is not None:
                                    save_table_excel(metr.to_frame("valore"), table_dir,
                                                    f"metriche_alpha2_insitu_vs_{suff}_{nome_fase}", case_tag)
                                for g, metr_g in metr_gr.items():                # [MOD]
                                    save_table_excel(metr_g.to_frame("valore"), table_dir,
                                                    f"metriche_alpha2_insitu_vs_{suff}_{nome_fase}_{g}", case_tag)

                        plt.close("all")

        # [MOD] Salvataggio delle tabelle riepilogative a fine RON (sovrascritte: se lo script si
        # interrompe, restano comunque i risultati dei RON già completati)
        salva_riepiloghi()

# [MOD] Grafici riepilogativi su tutti gli anni (per gruppo di stazioni, n_pix, RON, bpp).
# Si possono rifare anche da soli:  python plot_riepilogo_anni.py <COPPIE_CSV>
if rows_coppie:
    from plot_riepilogo_anni import plot_riepilogo
    plot_riepilogo(COPPIE_CSV, os.path.join(RIEPILOGO_DIR, f"grafici_riepilogo_anni_{riep_tag}"))
