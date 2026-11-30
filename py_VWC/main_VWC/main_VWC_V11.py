"""
main_VWC_V11.py  (derivato da main_VWC_V10.py, revisione del 27/11/2026)

Modifiche rispetto a V10 (riferimenti al documento Review_main_VWC_V10.docx):
- S2  volume: b = bpp_vol = bpp * BPP_VOL_RATIO al posto di 0.8 fisso
- S3  roughness (bare2veg, R1/R2/R3, roughness pre-vegetazione) calcolata su sigma0 e alpha2 NON smoothati;
      lo smoothing (3 frame) resta per il calcolo del VWC. alpha2 ora è allineato a VV prima dello smoothing.
- S5  output VWC: 0 dove non c'è vegetazione (t <= bare2veg, t > veg2bare), NaN dove non valutato (niente fillna(0))
- S6  flag e conteggi su roughness non plausibili / alpha2 basso e su VWC non validi; fallback del VWC
      iniziale = mediana sui pixel con fase di volume e valori fisici (>= 0.3), con log del valore usato
- S8  mappe di transizione salvate anche in DOY; passaggio tra cicli tramite date (non indici)
- S9  ciclo 2: transizione ammessa anche nei pixel senza ciclo precedente rilevato
- S10 finestra minima di volume unica (MIN_VOLUME_WINDOW = 3) per vol2att e per la fase di volume
- S4  rilevatori di transizione a tre stati: un frame NaN è "sconosciuto" e una transizione è
      accettata solo se tutti i frame della finestra sono validi (NAN_AS_UNKNOWN = True)
- R1  log dei controlli salvato sempre (finally), anche per l'ultimo ciclo e in caso di errore
- R2  check_inputs eseguito anche nel ciclo 1 (e una sola volta per ciclo, dopo il merge)
- R4  errore esplicito se una query restituisce zero file
- R5  logging configurato (console + file per anno/traccia)
- R7  log degli errori scritto nella cartella delle mappe di roughness
- R8  M_FINE definito una sola volta

Revisione del 30/11/2026 (report di revisione di V11):
- H1  share /hav non disponibile: le cartelle su /hav sono create solo se possibile; mappe, stack,
      file delle date e log di esecuzione ricadono sulle cartelle locali (*_f), compresa la
      roughness pre-vegetazione (prima il fallback puntava di nuovo a /hav)
- H2  ciclo 2: mappa "bare2veg_no_prev_cycle" (1 = bare2veg trovato in un pixel senza ciclo 1,
      0 = con ciclo 1, -9999 = nessun bare2veg) e conteggio nel log dei controlli
- H3  nodata unico nelle mappe salvate: -9999 dichiarato, NaN scritti come -9999 (save_map)
- H4  bpp_map costante nel tempo: scelta voluta, documentata allo STEP 7
- Inversione suolo attenuato (compute_VWC_alpha2): VWC = ln(1/gamma) / (b secθ), con
      gamma = sqrt(sigma0 / (alpha2 R)) trasmissività one-way (WCM, tau = b VWC). Prima il
      denominatore era 2 b secθ (fattore 2 contato due volte, VWC dimezzato): i risultati
      precedenti con b equivalgono a quelli attuali con 2b.
- M1  mappa_roughness_flags a etichette (solo segnalazione, R e VWC invariati): 0 ok, 1 R anomala
      (|z| robusto log10 > ROUGH_Z_THRESH), 2 SSM al minimo (<= SSM_FLOOR) in t-1/t-2, 3 entrambe,
      4 R non calcolabile, -9999 senza bare2veg. Sostituisce il flag su alpha2 basso (soglia
      non significativa: alpha2 deriva da SSM, che ha minimo 0.015)
- M4  LOAD_IN_MEMORY: stack caricati in RAM dopo allineamento e smoothing (to_memory, con log di
      dimensione e tempo). Prima gli stack lazy (dask) venivano riletti da /hav a ogni .any()
- M2  VWC iniziale della fase di volume (fill_vwc_start), catena senza landuse: valore proprio a
      att->vol -> mediana locale START_WINDOW x START_WINDOW dei valori propri -> mediana di scena
      dei valori propri (solo pixel con att->vol) -> NaN (prima: fallback fisso 1.0). Soglia
      VWC_START_MIN = 0 (prima 0.3). Mappa mappa_VWC_start_source: 0 proprio, 1 mediana locale,
      2 mediana scena, 3 nessun valore (NaN), -9999 senza att->vol
- Query VH di classe (get_masking_data): nell'estensione dei cicli il flag era masked = 1, ma nel DB
      le mappe *.vh.GTC.ScattClass.img hanno masked = 2 (masked = 1 non esiste per vh): la query
      tornava vuota, lo stack VH_m restava NaN nei mesi aggiunti e run_dynamic_masking annullava
      il VWC di suolo attenuato in quei frame. Ora un solo flag MASKED_VH_CLASS = 2 (e MASKED_VHVV = 0)
- Parametri b come V10 (validati con dati in situ): B_VOLUME = 0.8 solo nel modello di volume
      VH (Taylor); BPP_VOL_RATIO = 1/3 nei pixel con att2vol (suolo attenuato e VWC iniziale);
      bpp_list invariati (con la formula corretta il VWC di suolo è il doppio di V10 a parità di bpp)
      dei rilevatori di transizione (~T²/2 letture invece di T). Stack non smoothati liberati
      dopo lo STEP 3. Risultati identici.
- bpp_list ripristinate ai valori testati; BPP_VOL_RATIO = 1 (stesso b in fase di suolo
      attenuato e di volume, prima 1/3)
"""
import os
import re
import sys
import logging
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
from py_VWC.utils.utils import *
from py_VWC.utils.utils_SQLite_quaries import *
from py_VWC.utils.utils_VWC_calc import *
from py_VWC.utils.utils_phentracking import *
from py_VWC.utils.utils_postprocess import *
from py_VWC.utils.utils_check import *
from py_VWC.utils.utils_check import _report   # i nomi con "_" non sono esportati da import *
from dateutil.relativedelta import relativedelta
import datetime
import traceback, gc, time

############################################
# -------------- PARAMETERS ----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"

SENS = 'S1'
POL = 'VV'

if SITO == 'ApulianTav':
    RONs = [ 'D124', 'A146']
    bpp_list = [0.12, 0.1]

    #ANNI = [2015, 2016, 2017, 2018, 2019, 2020,2021, 2022, 2023, 2024, 2025, 2026]
    ANNI = [2021, 2022]
if SITO == 'Cologne':
    RONs = [ 'D37', 'A88', 'D139']
    ANNI = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
    ANNI = [2017]
    bpp_list = [ 0.1, 0.12, 0.14]

if SITO == 'JDS':
    RONs = [ 'D95', 'A117']
    ANNI = [ 2021]
    bpp_list = [ 0.1, 0.12, 0.14]

MASKED = 0      # 0 per file GTC originali, 1 per file già mascherati
MASKED_VH_CLASS = 2   # flag 'masked' nel DB delle mappe di classe VH (*.vh.GTC.ScattClass.img: 0 nodata, 1, 2 = volume)
MASKED_VHVV     = 0   # flag 'masked' dei rapporti VH/VV usati

version = '_V13'
M_INIZIO = 1
M_FINE = 10     # (R8) definito una sola volta

# --- PARAMETRI CICLI COLTURALI ---
max_cycles      = 2
months_extend   = 6  # mesi da aggiungere ad ogni ciclo

# --- SOGLIE (fisse) ---
SOGLIA_BARE       = 10**(-7.7/10)   # VH/VV lineare: sotto = suolo nudo
SMOOTH_WINDOW     = 3               # frame, media mobile centrata usata per il VWC
MIN_VOLUME_WINDOW = 3               # (S10) frame minimi tra att2vol e vol2att, usato in vol2att e nel merge
BPP_VOL_RATIO     = 1/3             # b nei pixel con att2vol (suolo attenuato e VWC iniziale) = bpp * BPP_VOL_RATIO (come V10)
B_VOLUME          = 0.8             # b del modello di volume VH (Taylor), fisso come in V10; None = bpp * BPP_VOL_RATIO
VWC_START_MIN     = 0.0             # (M2) VWC iniziale minimo accettato (per ora nessuna soglia: >0 già in get_vwc_att2vol)
START_WINDOW      = 5               # (M2) finestra (pixel) della mediana locale del VWC iniziale (5x5 = 200 m a 40 m)
START_MIN_PX      = 3               # (M2) vicini validi minimi nella finestra per usare la mediana locale
DT_INCOHERENT     = -3              # frame: att2vol - bare2veg < DT_INCOHERENT -> transizione impossibile
NAN_AS_UNKNOWN    = True            # (S4) frame NaN = stato sconosciuto nei rilevatori di transizione
LOAD_IN_MEMORY    = True            # (M4) stack caricati in RAM dopo allineamento e smoothing: ogni file
                                    # letto una sola volta (con False gli stack restano lazy/dask e
                                    # vengono riletti a ogni calcolo; ApulianTav ~50 GB di picco)

# --- FLAG SULLA ROUGHNESS (M1, solo segnalazione: R e VWC non vengono modificati) ---
SSM_FLOOR         = 150             # minimo del prodotto SSM (150 = 0.015): SSM <= SSM_FLOOR in t-1/t-2 -> flag
ROUGH_Z_THRESH    = 4.0             # R anomala se |z| robusto (log10, scena) > soglia -> flag

############################################
# ---------------- LOGGING -----------------
############################################
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)
logger = logging.getLogger("main_VWC")

############################################
# ----------------- LOOP -------------------
############################################

def align_to(stack, ref, tol=pd.Timedelta("1D")):
    out = stack.reindex(time=ref.time, method="nearest", tolerance=tol)
    spatial = {d: ref[d] for d in ref.dims if d != "time"}
    return out.reindex(spatial, method="nearest")


def to_memory(stack, name):
    """(M4) Carica lo stack in RAM (se LOAD_IN_MEMORY) e ne riporta dimensione e tempo di lettura."""
    if not LOAD_IN_MEMORY:
        return stack
    t0 = time.time()
    stack = stack.load()
    logger.info(f"In memoria: {name:<10} {stack.sizes.get('time', 1):>4} frame, "
                f"{stack.nbytes / 1e9:6.2f} GB, {time.time() - t0:6.1f} s")
    return stack


def shift_map(m, offset):
    m_new = m.copy()
    valid = np.isfinite(m_new.values) & (m_new.values != -9999)
    m_new.values[valid] = m_new.values[valid] - offset
    m_new.values[valid & (m_new.values < 0)] = -9999
    return m_new


for ANNO_INIZIO in ANNI:
    logger.info(f"\n{'#'*60}\nANNO {ANNO_INIZIO}\n{'#'*60}")
    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK  = match.group(2)
        other_tracks = [re.match(r"[A-Za-z](\d+)", r).group(1) for r in RONs if r != RON]

        # --- DIRECTORY ---
        dir_rough = f'/hav/soil/work/data_SR//VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_preveg = f'/hav/soil/work/data_SR//VWC/roughness{version}/{SITO}/bare_roughness_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_f = f'/home/rossi/VWC/roughness{version}/{SITO}/mappe_per_VWC_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_rough_preveg_f = f'/home/rossi/VWC/roughness{version}/{SITO}/bare_roughness_{ANNO_INIZIO}_{SENS}_{ORBITA}{TRACK}'
        dir_vwc   = f'/hav/soil/work/data_SR//VWC/output_VWC{version}/{SITO}'
        dir_vwc_f = f'/home/rossi/VWC/output_VWC{version}/{SITO}'

        # --- FILE DI LOG (R1, R5, R7): tutti nella cartella delle mappe di roughness ---
        check_log_name = f"check_{SITO}_{ANNO_INIZIO}_{RON}{version}.log"
        run_log_name   = f"run_{SITO}_{ANNO_INIZIO}_{RON}{version}.log"
        error_log_name = f"errori_{SITO}_{ANNO_INIZIO}_{RON}{version}.log"

        reset_log()
        file_handler = None
        logger.info(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")

        try:
            # (H1) cartelle locali obbligatorie; quelle su /hav solo se la share è disponibile
            # (in caso contrario le funzioni di salvataggio scrivono nelle cartelle locali)
            for d in [dir_rough_f, dir_rough_preveg_f, dir_vwc_f]:
                os.makedirs(d, exist_ok=True)
            for d in [dir_rough, dir_rough_preveg, dir_vwc]:
                try:
                    os.makedirs(d, exist_ok=True)
                except OSError as e:
                    logger.warning(f"Cartella {d} non creabile ({e}): uso le cartelle locali")

            # (H1) log di esecuzione su /hav, altrimenti in locale
            for d in (dir_rough, dir_rough_f):
                try:
                    file_handler = logging.FileHandler(os.path.join(d, run_log_name), mode="w")
                    break
                except OSError:
                    continue
            file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
            logging.getLogger().addHandler(file_handler)

            # --- PARAMETRI CICLI ---
            prev_veg2bare_dates = None   # (S8) date (datetime64 per pixel) del ciclo precedente
            prev_bare2veg_dates = None
            df_vv_curr = df_vh_curr = df_SSM_curr = df_alpha2_curr = df_vhvv_curr = df_vh_masked_curr = None

            for cycle_count in range(1, max_cycles + 1):
                logger.info(f"\n{'='*60}\nCICLO COLTURALE {cycle_count}/{max_cycles}\n{'='*60}")
                cycle_suffix = f"cycle{cycle_count}"

                # =============================================================
                # STEP 1: CARICAMENTO / ESTENSIONE DATI
                # =============================================================
                if cycle_count == 1:
                    query_range = f"{ANNO_INIZIO-1}-11 -> {ANNO_INIZIO}-{M_FINE:02d}"
                    # Caricamento iniziale: anno corrente + nov-dic anno precedente
                    df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
                        DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
                    df_alpha2 = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
                    df_vh_masked = get_masking_data(
                        DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED_VH_CLASS, SENS)
                    df_vhvv = get_VHVV_data(
                        DB_NAME, SITO, ANNO_INIZIO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED_VHVV, SENS)

                    df_vv_prec, df_vh_prec, _, _, df_SSM_prec, _, _ = get_filtered_data(
                        DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, MASKED, SENS)
                    df_alpha2_prec = get_alpha2_decorr_data(DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, SENS)
                    df_vh_masked_prec = get_masking_data(
                        DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, MASKED_VH_CLASS, SENS)
                    df_vhvv_prec = get_VHVV_data(
                        DB_NAME, SITO, ANNO_INIZIO-1, 11, 12, ORBITA, TRACK, MASKED_VHVV, SENS)

                    df_vv_curr        = concat_and_dedup(df_vv_prec,        df_vv)
                    df_vh_curr        = concat_and_dedup(df_vh_prec,        df_vh)
                    df_SSM_curr       = concat_and_dedup(df_SSM_prec,       df_SSM)
                    df_alpha2_curr    = concat_and_dedup(df_alpha2_prec, df_alpha2)
                    df_vh_masked_curr = concat_and_dedup(df_vh_masked_prec, df_vh_masked)
                    df_vhvv_curr      = concat_and_dedup(df_vhvv_prec,      df_vhvv)

                    # (R2) controlli sugli input anche nel ciclo 1
                    check_anno, check_m_start, check_m_end = ANNO_INIZIO, M_INIZIO, M_FINE

                else:
                    # Estensione: aggiungi i prossimi months_extend mesi
                    last_date       = pd.Timestamp(df_vv_curr['date'].max())
                    new_start       = last_date + pd.DateOffset(days=1)
                    new_end         = last_date + pd.DateOffset(months=months_extend)
                    new_year_start  = new_start.year
                    new_month_start = new_start.month
                    new_year_end    = new_end.year
                    new_month_end   = new_end.month
                    query_range = f"{new_start.strftime('%Y-%m')} -> {new_end.strftime('%Y-%m')}"

                    logger.info(f"Estensione: {query_range}")

                    if new_year_start == new_year_end:
                        df_vv_new, df_vh_new, _, _, df_SSM_new, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_new = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, SENS)
                        df_vh_masked_new = get_masking_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, MASKED_VH_CLASS, SENS)
                        df_vhvv_new = get_VHVV_data(
                            DB_NAME, SITO, new_year_start, new_month_start, new_month_end,
                            ORBITA, TRACK, MASKED_VHVV, SENS)
                    else:
                        df_vv_a, df_vh_a, _, _, df_SSM_a, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_a = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, SENS)
                        df_vh_masked_a = get_masking_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, MASKED_VH_CLASS, SENS)
                        df_vhvv_a = get_VHVV_data(
                            DB_NAME, SITO, new_year_start, new_month_start, 12,
                            ORBITA, TRACK, MASKED_VHVV, SENS)

                        df_vv_b, df_vh_b, _, _, df_SSM_b, _, _ = get_filtered_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, MASKED, SENS)
                        df_alpha2_b = get_alpha2_decorr_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, SENS)
                        df_vh_masked_b = get_masking_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, MASKED_VH_CLASS, SENS)
                        df_vhvv_b = get_VHVV_data(
                            DB_NAME, SITO, new_year_end, 1, new_month_end,
                            ORBITA, TRACK, MASKED_VHVV, SENS)

                        df_vv_new        = concat_and_dedup(df_vv_a,        df_vv_b)
                        df_vh_new        = concat_and_dedup(df_vh_a,        df_vh_b)
                        df_SSM_new       = concat_and_dedup(df_SSM_a,       df_SSM_b)
                        df_alpha2_new    = concat_and_dedup(df_alpha2_a, df_alpha2_b)
                        df_vh_masked_new = concat_and_dedup(df_vh_masked_a, df_vh_masked_b)
                        df_vhvv_new      = concat_and_dedup(df_vhvv_a,      df_vhvv_b)

                    if df_vv_new.empty:
                        logger.warning(f"Nessun nuovo dato VV per l'estensione {query_range}")

                    df_vv_curr        = concat_and_dedup(df_vv_curr,        df_vv_new)
                    df_vh_curr        = concat_and_dedup(df_vh_curr,        df_vh_new)
                    df_SSM_curr       = concat_and_dedup(df_SSM_curr,       df_SSM_new)
                    df_alpha2_curr    = concat_and_dedup(df_alpha2_curr,    df_alpha2_new)
                    df_vh_masked_curr = concat_and_dedup(df_vh_masked_curr, df_vh_masked_new)
                    df_vhvv_curr      = concat_and_dedup(df_vhvv_curr,      df_vhvv_new)

                    # l'intervallo non è più un singolo anno: niente controllo di copertura attesa
                    check_anno, check_m_start, check_m_end = None, None, None

                # (R2) un solo controllo per ciclo, sui dataframe finali
                check_inputs({"VV": df_vv_curr, "VH": df_vh_curr, "SSM": df_SSM_curr,
                              "alpha2": df_alpha2_curr, "VH_m": df_vh_masked_curr, "VHVV": df_vhvv_curr},
                             ORBITA, TRACK, other_tracks=other_tracks, anno=check_anno,
                             m_start=check_m_start, m_end=check_m_end, strict=False)

                # Carica gli stack dai dataframe aggiornati (R4: errore esplicito se vuoti)
                ctx = f"{SITO} {ORBITA}{TRACK} {query_range}, {cycle_suffix}"
                stack_vv_raw         = load_stack_from_df(df_vv_curr,        "VV",     required=True, context=ctx)
                stack_vh_curr        = load_stack_from_df(df_vh_curr,        "VH",     required=True, context=ctx)
                stack_ssm_curr       = load_stack_from_df(df_SSM_curr,       "SSM",    required=True, context=ctx)
                stack_alpha2_raw     = load_stack_from_df(df_alpha2_curr,    "alpha2", required=True, context=ctx)
                stack_vhvv_curr      = load_stack_from_df(df_vhvv_curr,      "VHVV",   required=True, context=ctx)
                stack_vh_masked_curr = load_stack_from_df(df_vh_masked_curr, "VH_m",   required=True, context=ctx)
                for nm, st in [("VV", stack_vv_raw), ("VH", stack_vh_curr), ("SSM", stack_ssm_curr),
                    ("alpha2", stack_alpha2_raw), ("VHVV", stack_vhvv_curr), ("VH_m", stack_vh_masked_curr)]:
                    check_stack(st, nm, strict=False)
                    if nm != "VV":
                        check_same_grid(st, stack_vv_raw, nm, strict=False)

                # Allineamento a VV (dati non smoothati)
                stack_vh_curr        = align_to(stack_vh_curr,        stack_vv_raw)
                check_alignment(stack_vh_curr, stack_vv_raw, "vh")
                stack_ssm_curr       = align_to(stack_ssm_curr,       stack_vv_raw)
                check_alignment(stack_ssm_curr, stack_vv_raw, "ssm")
                stack_alpha2_raw     = align_to(stack_alpha2_raw,     stack_vv_raw)
                check_alignment(stack_alpha2_raw, stack_vv_raw, "alpha2")
                stack_vhvv_curr      = align_to(stack_vhvv_curr,      stack_vv_raw)
                check_alignment(stack_vhvv_curr, stack_vv_raw, "vhvv")
                stack_vh_masked_curr = align_to(stack_vh_masked_curr, stack_vv_raw)
                check_alignment(stack_vh_masked_curr, stack_vv_raw, "vh_m")

                # (M4) lettura unica dei file: da qui in poi tutti i calcoli lavorano in RAM
                stack_vv_raw         = to_memory(stack_vv_raw,         "VV")
                stack_vh_curr        = to_memory(stack_vh_curr,        "VH")
                stack_ssm_curr       = to_memory(stack_ssm_curr,       "SSM")
                stack_alpha2_raw     = to_memory(stack_alpha2_raw,     "alpha2")
                stack_vhvv_curr      = to_memory(stack_vhvv_curr,      "VHVV")
                stack_vh_masked_curr = to_memory(stack_vh_masked_curr, "VH_m")

                # (S3) Smoothing solo per il calcolo del VWC; la roughness usa i dati *_raw
                stack_vv_curr     = to_memory(smooth_time_linear(stack_vv_raw,     window=SMOOTH_WINDOW, center=True), "VV smooth")
                stack_alpha2_curr = to_memory(smooth_time_linear(stack_alpha2_raw, window=SMOOTH_WINDOW, center=True), "alpha2 sm")

                logger.info(f"Stack: {len(stack_vv_curr.time)} frame, "
                            f"da {str(stack_vv_curr.time.values[0])[:10]} a {str(stack_vv_curr.time.values[-1])[:10]}")

                # =============================================================
                # STEP 2: BARE -> VEG  (S3: su dati non smoothati)
                # =============================================================
                if cycle_count == 1:
                    bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness_alpha2(
                        stack_vv_raw, stack_vhvv_curr, stack_alpha2_raw, df_inc,
                        SENS, POL, soglia_bare=SOGLIA_BARE, nan_as_unknown=NAN_AS_UNKNOWN)
                    pre_veg_rough_stack = run_pre_vegetation_roughness_alpha2(stack_vv_raw, stack_alpha2_raw, bare2veg)
                    no_prev_flag = None
                else:
                    # (S8) mappe del ciclo precedente riportate sugli indici dello stack attuale tramite le date
                    template = stack_vv_raw.isel(time=0, drop=True)
                    prev_veg2bare = dates_to_index_map(prev_veg2bare_dates, stack_vv_raw.time, like=template)
                    prev_bare2veg = dates_to_index_map(prev_bare2veg_dates, stack_vv_raw.time, like=template)
                    template = None   # (M4) è una vista sullo stack VV: non tenerlo in memoria

                    # (S9) ammessi anche i pixel senza ciclo precedente rilevato
                    bare2veg, roughness_map1, roughness_map2, roughness_map3 = run_dynamic_roughness_second_crop_alpha2(
                        stack_vv_raw, stack_vhvv_curr, stack_alpha2_raw, df_inc,
                        SENS, POL, soglia_bare=SOGLIA_BARE,
                        calib_t_harvest=prev_veg2bare, calib_t_prev_start=prev_bare2veg,
                        nan_as_unknown=NAN_AS_UNKNOWN)
                    pre_veg_rough_stack = run_pre_vegetation_roughness_second_crop_alpha2(
                        stack_vv_raw, stack_alpha2_raw, bare2veg, prev_veg2bare, allow_no_prev=True)

                    # (H2) pixel del ciclo 2 senza ciclo 1 rilevato: lo stack del ciclo 2 contiene ancora
                    # la prima stagione, quindi il bare2veg trovato può essere la prima coltura non
                    # rilevata nel ciclo 1. Si mantengono, ma vengono segnalati per il post-processing.
                    b2v_ok_c2  = np.isfinite(bare2veg.values) & (bare2veg.values != -9999)
                    prev_ok    = np.isfinite(prev_bare2veg.values) & (prev_bare2veg.values != -9999)
                    no_prev_flag = np.full(bare2veg.shape, -9999, dtype=np.int16)
                    no_prev_flag[b2v_ok_c2 & prev_ok]  = 0
                    no_prev_flag[b2v_ok_c2 & ~prev_ok] = 1
                    n_no_prev = int(np.sum(no_prev_flag == 1))
                    msg = (f"bare2veg {cycle_suffix}: {int(b2v_ok_c2.sum())} pixel, di cui {n_no_prev} "
                           f"senza ciclo 1 rilevato (possibile prima coltura mancata nel ciclo 1)")
                    if n_no_prev:
                        first_no_prev = int(bare2veg.values[no_prev_flag == 1].min())
                        msg += f"; il primo è al frame {first_no_prev} ({str(stack_vv_raw.time.values[first_no_prev])[:10]})"
                    _report("WARN" if n_no_prev else "OK", msg)

                save_stack_as_geotiffs(pre_veg_rough_stack, output_folder=f"{dir_rough_preveg}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
                    folder_fallback=f"{dir_rough_preveg_f}/output_roughness_{SENS}_{ORBITA}{TRACK}_{ANNO_INIZIO}_{cycle_suffix}",
                    param="roughness_preveg")

                n_valid = np.sum(np.isfinite(bare2veg.values) & (bare2veg.values != -9999))
                logger.info(f"Pixel con bare->veg: {n_valid}")
                if n_valid == 0:
                    logger.warning("Nessun pixel valido, stop.")
                    break

                # (S7) media di R in t-1 e t-2: si assume che le lavorazioni del suolo siano
                # concluse almeno 12 giorni prima che il SAR rilevi la vegetazione
                mean_roughness_2d = (roughness_map1 + roughness_map2) / 2

                # (M1) flag sulla roughness, solo segnalazione (il VWC è calcolato comunque):
                # 0 ok, 1 R anomala, 2 SSM al minimo in t-1/t-2, 3 entrambe, 4 R non calcolabile,
                # -9999 senza bare2veg
                b2v_valid = np.isfinite(bare2veg.values) & (bare2veg.values != -9999)
                ssm_t1 = values_at_index(stack_ssm_curr, bare2veg, offset=0)    # t-1
                ssm_t2 = values_at_index(stack_ssm_curr, bare2veg, offset=-1)   # t-2
                rough_flags, rough_summary = flag_roughness(
                    roughness_map1, roughness_map2, ssm_t1, ssm_t2, b2v_valid,
                    ssm_floor=SSM_FLOOR, z_thresh=ROUGH_Z_THRESH)
                n_flagged = rough_summary["calibrati"] - rough_summary["ok"]
                _report("WARN" if n_flagged else "OK",
                        f"roughness {cycle_suffix}: " + ", ".join(f"{k}={v}" for k, v in rough_summary.items()))

                # =============================================================
                # STEP 3: TAGLIO STACK + SALVATAGGIO DATE
                # =============================================================
                bare2veg_vals = bare2veg.values
                valid_b2v     = bare2veg_vals[np.isfinite(bare2veg_vals) & (bare2veg_vals != -9999)]
                t_min_next    = int(valid_b2v.min())
                t_cut_date    = pd.Timestamp(stack_vv_curr.time.values[t_min_next])

                logger.info(f"Taglio stack: t={t_min_next} ({t_cut_date.strftime('%Y-%m-%d')})")

                # Taglia dataframe
                df_vv_curr        = df_vv_curr[df_vv_curr['date']               >= t_cut_date].reset_index(drop=True)
                df_vh_curr        = df_vh_curr[df_vh_curr['date']               >= t_cut_date].reset_index(drop=True)
                df_SSM_curr       = df_SSM_curr[df_SSM_curr['date']             >= t_cut_date].reset_index(drop=True)
                df_alpha2_curr    = df_alpha2_curr[df_alpha2_curr['date']       >= t_cut_date].reset_index(drop=True)
                df_vh_masked_curr = df_vh_masked_curr[df_vh_masked_curr['date'] >= t_cut_date].reset_index(drop=True)
                df_vhvv_curr      = df_vhvv_curr[df_vhvv_curr['date']          >= t_cut_date].reset_index(drop=True)

                # Taglia stack
                stack_vv_curr        = stack_vv_curr.sel(        time=stack_vv_curr.time        >= t_cut_date)
                stack_vh_curr        = stack_vh_curr.sel(        time=stack_vh_curr.time        >= t_cut_date)
                stack_alpha2_curr    = stack_alpha2_curr.sel(    time=stack_alpha2_curr.time    >= t_cut_date)
                stack_ssm_curr       = stack_ssm_curr.sel(       time=stack_ssm_curr.time       >= t_cut_date)
                stack_vhvv_curr      = stack_vhvv_curr.sel(      time=stack_vhvv_curr.time      >= t_cut_date)
                stack_vh_masked_curr = stack_vh_masked_curr.sel( time=stack_vh_masked_curr.time >= t_cut_date)

                # (M4) gli stack non smoothati servono solo fino allo STEP 2 (roughness e flag)
                del stack_vv_raw, stack_alpha2_raw
                gc.collect()

                # Shift degli indici di bare2veg sul nuovo stack tagliato
                bare2veg = shift_map(bare2veg, t_min_next)

                logger.info(f"Stack tagliato: {len(stack_vv_curr.time)} frame rimanenti")
                times_cut = stack_vv_curr.time

                # Salvataggio date del ciclo corrente (H1: su /hav, altrimenti in locale)
                date_lines = [f"Date Sentinel - {SITO} {ANNO_INIZIO} {ORBITA}{TRACK} - {cycle_suffix}",
                              f"Stack: {str(stack_vv_curr.time.values[0])[:10]} -> {str(stack_vv_curr.time.values[-1])[:10]}",
                              f"{'='*40}",
                              f"{'Indice':>8} {'Data':>12}",
                              f"{'-'*22}"]
                date_lines += [f"{idx:>8} {str(t)[:10]:>12}" for idx, t in enumerate(stack_vv_curr.time.values)]
                date_run_name = f"date_run_{SITO}_{ANNO_INIZIO}_{ORBITA}{TRACK}_{cycle_suffix}.txt"
                for d in (dir_rough, dir_rough_f):
                    date_run_path = os.path.join(d, date_run_name)
                    try:
                        with open(date_run_path, 'w') as f_date:
                            f_date.write("\n".join(date_lines) + "\n")
                        break
                    except OSError as e:
                        logger.warning(f"Date non salvate in {d} ({e})")
                else:
                    date_run_path = None
                    logger.error(f"File delle date {date_run_name} non salvato")
                if date_run_path:
                    logger.info(f"Date salvate in: {date_run_path}")

                # =============================================================
                # STEP 4: ATT -> VOL
                # =============================================================
                att2vol, att2vol_2, att2vol_3 = run_dynamic_att2vol_V2(
                    stack_vh_masked_curr, bare2veg=bare2veg,
                    min_frames_before=3, min_frames_after=3, nan_as_unknown=NAN_AS_UNKNOWN)

                # =============================================================
                # STEP 5: VEG -> BARE
                # =============================================================
                veg2bare = run_dynamic_roughness_post_harvest_V2(
                    stack_vv_curr, stack_vhvv_curr, stack_ssm_curr, df_text, df_inc,
                    SENS, POL, calib_start_map=bare2veg, soglia_bare=SOGLIA_BARE,
                    nan_as_unknown=NAN_AS_UNKNOWN)

                # =============================================================
                # SALVATAGGIO MAPPE DI TRANSIZIONE
                # =============================================================
                path_riferimento = df_vv_curr.iloc[0]['filepath']

                def out_path(nome):
                    return os.path.join(dir_rough, f"{nome}_{SITO}_{str(M_FINE)}_{cycle_suffix}.tif")

                def save_map(m, path):
                    # (H3) nodata unico: -9999 dichiarato, i NaN dei float scritti come -9999
                    save_raster(m, path_riferimento, path, local_fallback_dir=dir_rough_f, fill_nan=True)

                def save_doy(m, nome):
                    # (S8) DOY relativo al 1 gennaio di ANNO_INIZIO (<=0 anno precedente, >365 anno successivo)
                    save_map(index_map_to_doy(m, times_cut, ANNO_INIZIO), out_path(f"mappa_{nome}_DOY"))

                save_map(bare2veg, out_path("mappa_bare2veg"))
                save_map(roughness_map1, out_path("mappa_roughness_t1"))
                save_map(roughness_map2, out_path("mappa_roughness_t2"))
                save_map(roughness_map3, out_path("mappa_roughness_t3"))
                save_map(mean_roughness_2d, out_path("mappa_mean_roughness_2d"))
                # (M1) etichette: 0 ok, 1 anomala, 2 SSM al minimo, 3 entrambe, 4 non calcolabile, -9999 senza bare2veg
                save_map(xr.DataArray(rough_flags, coords=roughness_map1.coords, dims=roughness_map1.dims), out_path("mappa_roughness_flags"))
                save_map(veg2bare, out_path("mappa_veg2bare"))
                save_map(att2vol, out_path("mappa_att2vol"))
                save_doy(bare2veg, "bare2veg")
                save_doy(veg2bare, "veg2bare")
                save_doy(att2vol,  "att2vol")
                if no_prev_flag is not None:   # (H2) solo ciclo 2
                    save_map(xr.DataArray(no_prev_flag, coords=bare2veg.coords, dims=bare2veg.dims),
                             out_path("mappa_bare2veg_no_prev_cycle"))

                # =============================================================
                # STEP 6: FILTRO INCOERENTI + VOL -> ATT
                # =============================================================
                has_bare2veg_s      = np.isfinite(bare2veg.values) & (bare2veg.values != -9999)
                has_att2vol_s       = np.isfinite(att2vol.values)  & (att2vol.values  != -9999)
                both_s              = has_bare2veg_s & has_att2vol_s
                delta_t_all_s       = att2vol.values - bare2veg.values
                incoherent_impossible_s = both_s & (delta_t_all_s < DT_INCOHERENT)
                incoherent_plausible_s  = both_s & (delta_t_all_s < 0) & (delta_t_all_s >= DT_INCOHERENT)
                temporally_coherent_s   = both_s & (delta_t_all_s >= 0)
                temporally_incoherent_s = incoherent_plausible_s | incoherent_impossible_s
                only_att2vol_s          = has_att2vol_s & ~has_bare2veg_s

                att2vol_filtered = att2vol.copy()
                att2vol_filtered.values[incoherent_impossible_s] = -9999

                save_map(att2vol_filtered, out_path("mappa_att2vol_filtered"))
                save_doy(att2vol_filtered, "att2vol_filtered")

                # Delta t e classificazione
                delta_t_map_s = np.full_like(att2vol.values, np.nan, dtype=np.float32)
                delta_t_map_s[temporally_coherent_s]   = delta_t_all_s[temporally_coherent_s]
                delta_t_map_s[temporally_incoherent_s] = delta_t_all_s[temporally_incoherent_s]
                save_map(xr.DataArray(delta_t_map_s, coords=att2vol.coords, dims=att2vol.dims), out_path("mappa_delta_t"))

                classification_s = np.zeros_like(att2vol.values, dtype=np.int16)
                classification_s[temporally_coherent_s]   = 1
                classification_s[incoherent_impossible_s] = 2
                classification_s[incoherent_plausible_s]  = 3
                classification_s[only_att2vol_s]          = 4
                save_map(xr.DataArray(classification_s, coords=att2vol.coords, dims=att2vol.dims), out_path("mappa_classificazione"))

                # (S10) stessa finestra minima di volume usata anche nel merge (STEP 7)
                vol2att = run_dynamic_volume_atten(
                    stack_vh_masked_curr, calib_att2vol_map=att2vol_filtered,
                    min_frames_before=2, min_frames_after=2, min_volume_window=MIN_VOLUME_WINDOW,
                    nan_as_unknown=NAN_AS_UNKNOWN)
                save_map(vol2att, out_path("mappa_vol2att"))
                save_doy(vol2att, "vol2att")

                check_transition_map(bare2veg, "bare2veg", len(times_cut))
                check_transition_map(veg2bare, "veg2bare", len(times_cut))
                check_transition_map(att2vol,  "att2vol",  len(times_cut))
                check_transition_map(vol2att,  "vol2att",  len(times_cut))

                # =============================================================
                # STEP 7: VWC PER OGNI BPP
                # =============================================================
                for bpp in bpp_list:
                    bpp_vol = bpp * BPP_VOL_RATIO
                    # (H4) scelta voluta: bpp_map è costante nel tempo. Nei pixel con fase di volume
                    # (att2vol valido) si usa bpp_vol = bpp * BPP_VOL_RATIO per TUTTI i frame, anche
                    # nella fase di suolo attenuato prima di att2vol; quindi anche il VWC di suolo
                    # attenuato e il VWC iniziale a att2vol sono calcolati con bpp_vol. Altrove bpp.
                    # Con BPP_VOL_RATIO = 1 la mappa è uniforme (bpp ovunque).
                    bpp_map = build_bpp_map(att2vol_filtered, bpp, bpp_vol)

                    vwc_stack_soil_att = run_dynamic_VWC_soil_att_alpha2(
                        stack_vv_curr, stack_alpha2_curr, df_inc,
                        bare2veg, mean_roughness_2d, bpp_map, SENS, POL)
                    vwc_stack_soil_att_masked = run_dynamic_masking(vwc_stack_soil_att, stack_vh_masked_curr)

                    vwc_start_t1, vwc_start_t2, vwc_start_t3, \
                    vwc_t1_source, vwc_t2_source, vwc_t3_source = get_vwc_att2vol(
                        stack_vh_masked_curr, vwc_stack_soil_att,
                        att2vol_filtered, att2vol_2, att2vol_3)

                    # (M2) VWC iniziale: proprio -> mediana locale -> mediana di scena (pixel con att->vol) -> NaN
                    mask_calib = np.isfinite(att2vol_filtered.values) & (att2vol_filtered.values != -9999)
                    vwc_init, start_src, start_summary = fill_vwc_start(
                        vwc_start_t1.values, mask_calib, min_val=VWC_START_MIN,
                        window=START_WINDOW, min_px=START_MIN_PX)
                    n_none = start_summary["nessuno (NaN)"]
                    _report("WARN" if n_none else "INFO",
                            f"VWC start bpp={bpp} {cycle_suffix}: {start_summary['att2vol']} pixel con att2vol -> " +
                            ", ".join(f"{k} {start_summary[k]}" for k in
                                      ["proprio", "mediana locale", "mediana scena", "nessuno (NaN)"]) +
                            f" (mediana scena = {start_summary['mediana_scena']:.3f})")
                    vwc_start_combined = xr.DataArray(
                        vwc_init, coords=vwc_start_t1.coords, dims=vwc_start_t1.dims, name="VWC_start")
                    vwc_start_source = xr.DataArray(
                        start_src, coords=vwc_start_t1.coords, dims=vwc_start_t1.dims, name="VWC_start_source")

                    # b del modello di volume: B_VOLUME (0.8 come V10, validato con dati in situ); se None bpp_vol
                    b_volume = B_VOLUME if B_VOLUME is not None else bpp_vol
                    vwc_stack_volume = run_dynamic_VWC_volume_smoothing_Taylor(stack_vv_curr, stack_vh_curr,
                        df_inc, att2vol_filtered, vwc_start_combined,
                        b_volume, 'VH', smooth_window=SMOOTH_WINDOW)

                    time_idx = xr.DataArray(
                        np.arange(len(vwc_stack_soil_att_masked.time)),
                        dims=["time"], coords={"time": vwc_stack_soil_att_masked.time}
                    ).broadcast_like(vwc_stack_soil_att_masked)

                    vol_start         = att2vol_filtered.reindex_like(vwc_stack_soil_att_masked, method="nearest")
                    vol_end           = vol2att.reindex_like(vwc_stack_soil_att_masked,          method="nearest")
                    window_duration_b = (vol2att - att2vol_filtered).reindex_like(
                        vwc_stack_soil_att_masked, method="nearest")

                    in_volume_phase = (
                        (time_idx > vol_start) & vol_start.notnull() & (vol_start != -9999) &
                        ((time_idx < vol_end) | vol_end.isnull()) &
                        ((window_duration_b >= MIN_VOLUME_WINDOW) | vol_end.isnull())
                    )

                    vwc_stack_joined = xr.where(
                        in_volume_phase, vwc_stack_volume, vwc_stack_soil_att_masked
                    ).assign_coords(vwc_stack_soil_att_masked.coords).rename("VWC")

                    vwc_stack_joined_sen_mask = run_dynamic_masking_after_senescence(
                        stack_vv_curr, vwc_stack_joined, veg2bare)
                    # (S5) 0 = assenza di vegetazione, NaN = non valutato (sostituisce fillna(0))
                    vwc_stack_joined_sen_mask = apply_vegetation_period_mask(
                        vwc_stack_joined_sen_mask, bare2veg, veg2bare)

                    # (S6) conteggio VWC non validi (negativi = tau > 1, infiniti)
                    vwc_invalid_count = check_vwc_validity(
                        vwc_stack_joined_sen_mask, name=f"VWC bpp={bpp} {cycle_suffix}")

                    save_stack_as_geotiffs(
                        vwc_stack_joined_sen_mask,
                        output_folder=f"{dir_vwc}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_{cycle_suffix}",
                        folder_fallback=f"{dir_vwc_f}/output_VWC_{SENS}_{ORBITA}{TRACK}_{str(bpp)}_{ANNO_INIZIO}_{cycle_suffix}",
                        param="VWC_joinsen")

                    # Salvataggio mappe VWC dipendenti da bpp
                    save_map(vwc_start_t1, os.path.join(dir_rough, f"mappa_start_VWC_t1_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))
                    save_map(vwc_start_combined, os.path.join(dir_rough, f"mappa_VWC_start_combined_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))
                    save_map(vwc_start_source, os.path.join(dir_rough, f"mappa_VWC_start_source_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))
                    save_map(xr.DataArray(vwc_invalid_count, coords=bare2veg.coords, dims=bare2veg.dims), os.path.join(dir_rough, f"mappa_VWC_invalid_count_{SITO}_{str(M_FINE)}_bpp_{bpp}_{cycle_suffix}.tif"))

                # =============================================================
                # STEP 8: PREPARA IL CICLO SUCCESSIVO (via date, S8)
                # =============================================================
                if cycle_count == max_cycles:
                    logger.info(f"Raggiunto max_cycles={max_cycles}, stop.")
                    break

                prev_veg2bare_dates = index_map_to_dates(veg2bare, times_cut)
                prev_bare2veg_dates = index_map_to_dates(bare2veg, times_cut)
                logger.info(f"Mappe del ciclo {cycle_count} salvate come date per il ciclo {cycle_count + 1}")

        except Exception as e:
            logger.exception(f"[ERRORE] {ANNO_INIZIO} {RON}: {e}")
            _report("ERRORE", f"{ANNO_INIZIO} {RON}: esecuzione interrotta: {e}")
            # (R7) log degli errori nella cartella delle mappe di roughness (fallback locale)
            for d in (dir_rough, dir_rough_f):
                try:
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, error_log_name), "a") as flog:
                        flog.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {ANNO_INIZIO} {RON}: {e}\n")
                        flog.write(traceback.format_exc() + "\n")
                    break
                except OSError:
                    continue
            continue
        finally:
            # (R1) log dei controlli salvato sempre: tutti i cicli, anche in caso di stop o errore
            for d in (dir_rough, dir_rough_f):
                try:
                    save_log(os.path.join(d, check_log_name))
                    break
                except OSError:
                    continue
            if file_handler is not None:
                logging.getLogger().removeHandler(file_handler)
                file_handler.close()
            gc.collect()
