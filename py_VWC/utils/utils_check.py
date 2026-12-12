"""
utils_checks.py
Controlli di qualità sui dati letti dal DB SQLite e sugli stack xarray
usati nella pipeline VWC.

Uso tipico:
    from utils_checks import *
    reset_log()
    check_df(df_vv, "VV", ORBITA, TRACK, other_tracks=["146"])
    ...
    save_log("check_D124_2022.log")
"""
import os
import re
import numpy as np
import pandas as pd

try:
    import rasterio
except ImportError:
    rasterio = None

LOG = []


class DataCheckError(Exception):
    pass


def reset_log():
    LOG.clear()


def save_log(path):
    with open(path, "w") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"Log controlli salvato in: {path}")


def _report(level, msg, strict=False):
    line = f"[{level}] {msg}"
    print(line)
    LOG.append(line)
    if level == "ERRORE" and strict:
        raise DataCheckError(msg)


# =====================================================================
# 1) CONTROLLI SUI DATAFRAME LETTI DAL DB
# =====================================================================
def check_df(df, name, orbita, track, other_tracks=None,
             anno=None, m_start=None, m_end=None,
             max_gap_days=15, check_files=True, strict=True):
    """
    Controlla un dataframe restituito dalle query (get_filtered_data, ecc.).
    - non vuoto, colonne 'date' e 'filepath'
    - date valide, ordinate, senza duplicati
    - file esistenti
    - il filepath contiene la traccia attesa e NON quella di altre orbite
    - copertura temporale e buchi tra acquisizioni
    """
    tag = f"{name} {orbita}{track}"

    if df is None or len(df) == 0:
        _report("ERRORE", f"{tag}: dataframe vuoto", strict)
        return

    for col in ("date", "filepath"):
        if col not in df.columns:
            _report("ERRORE", f"{tag}: colonna '{col}' mancante "
                              f"(colonne: {list(df.columns)})", strict)
            return

    dates = pd.to_datetime(df["date"], errors="coerce")
    n_nat = int(dates.isna().sum())
    if n_nat:
        _report("ERRORE", f"{tag}: {n_nat} date non interpretabili", strict)

    if not dates.dropna().is_monotonic_increasing:
        _report("WARN", f"{tag}: date non ordinate")

    # Date duplicate: tipico se la stessa traccia ha più slice/frame nello stesso giorno
    dup = dates[dates.duplicated(keep=False)]
    if len(dup):
        giorni = sorted(set(d.strftime("%Y-%m-%d") for d in dup.dropna()))
        _report("WARN", f"{tag}: {len(dup)} righe con data duplicata "
                        f"({len(giorni)} giorni, es. {giorni[:5]}). "
                        f"Possibili slice multiple o righe doppie nel DB")
        sub = df.loc[dates.duplicated(keep=False), ["date", "filepath"]].head(6)
        for _, r in sub.iterrows():
            _report("INFO", f"    {r['date']} -> {r['filepath']}")

    if df["filepath"].duplicated().any():
        _report("WARN", f"{tag}: {int(df['filepath'].duplicated().sum())} filepath duplicati")

    # Coerenza orbita/traccia nel path o nelle colonne del DB
    pat_ok = re.compile(rf"(?<!\d){int(track)}(?!\d)")
    no_track = [p for p in df["filepath"] if not pat_ok.search(os.path.basename(str(p)))
                and not pat_ok.search(str(p))]
    if no_track:
        _report("WARN", f"{tag}: {len(no_track)}/{len(df)} file senza la traccia "
                        f"{track} nel path (es. {no_track[0]})")
    for ot in (other_tracks or []):
        pat_bad = re.compile(rf"(?<!\d){int(ot)}(?!\d)")
        wrong = [p for p in df["filepath"] if pat_bad.search(str(p))]
        if wrong:
            _report("ERRORE", f"{tag}: {len(wrong)} file sembrano della traccia {ot} "
                              f"(es. {wrong[0]})", strict)

    for col in df.columns:
        cl = col.lower()
        if cl in ("track", "relative_orbit", "ron", "rel_orbit"):
            vals = set(str(v) for v in df[col].dropna().unique())
            if vals - {str(int(track)), f"{orbita}{track}"}:
                _report("ERRORE", f"{tag}: colonna '{col}' contiene {vals}", strict)
        if cl in ("orbit", "orbita", "orbit_direction", "pass", "direction"):
            vals = set(str(v).upper()[:1] for v in df[col].dropna().unique())
            if vals - {orbita.upper()}:
                _report("ERRORE", f"{tag}: colonna '{col}' contiene direzioni {vals}", strict)

    if check_files:
        missing = [p for p in df["filepath"] if not os.path.exists(str(p))]
        if missing:
            _report("ERRORE", f"{tag}: {len(missing)} file inesistenti (es. {missing[0]})", strict)

    # Copertura temporale
    d = dates.dropna().sort_values()
    if len(d):
        _report("INFO", f"{tag}: {len(df)} righe, {d.iloc[0].date()} -> {d.iloc[-1].date()}")
        if anno is not None and m_start is not None:
            exp_start = pd.Timestamp(anno, m_start, 1)
            if d.iloc[0] - exp_start > pd.Timedelta(days=max_gap_days):
                _report("WARN", f"{tag}: prima data {d.iloc[0].date()} lontana dall'inizio "
                                f"atteso {exp_start.date()}")
        if anno is not None and m_end is not None:
            exp_end = pd.Timestamp(anno, m_end, 1) + pd.offsets.MonthEnd(0)
            if exp_end - d.iloc[-1] > pd.Timedelta(days=max_gap_days):
                _report("WARN", f"{tag}: ultima data {d.iloc[-1].date()} lontana dalla fine "
                                f"attesa {exp_end.date()}")
        gaps = d.drop_duplicates().diff().dt.days
        big = gaps[gaps > max_gap_days]
        for idx, g in big.items():
            _report("WARN", f"{tag}: buco di {int(g)} giorni prima del {d[idx].date()}")
        # Passo di rivisitazione atipico (S1 = multipli di 6 giorni)
        odd = gaps[(gaps > 0) & (gaps % 6 != 0)]
        if len(odd):
            _report("WARN", f"{tag}: {len(odd)} intervalli non multipli di 6 giorni "
                            f"(es. {sorted(set(odd.astype(int)))[:5]}): possibili date "
                            f"di un'altra orbita o date errate nel DB")


def check_same_dates(df_a, name_a, df_b, name_b, tol_days=1):
    """Confronta le date di due dataframe (es. VV vs alpha2, VV vs VH)."""
    da = pd.to_datetime(df_a["date"]).dt.normalize().drop_duplicates()
    db = pd.to_datetime(df_b["date"]).dt.normalize().drop_duplicates()
    only_a = [x for x in da if (abs(db - x) > pd.Timedelta(days=tol_days)).all()]
    only_b = [x for x in db if (abs(da - x) > pd.Timedelta(days=tol_days)).all()]
    if only_a:
        _report("WARN", f"{len(only_a)} date in {name_a} senza corrispondenza in {name_b} "
                        f"(es. {[str(x.date()) for x in only_a[:5]]})")
    if only_b:
        _report("WARN", f"{len(only_b)} date in {name_b} senza corrispondenza in {name_a} "
                        f"(es. {[str(x.date()) for x in only_b[:5]]})")
    if not only_a and not only_b:
        _report("OK", f"date {name_a} / {name_b} coerenti")


# =====================================================================
# 2) CONTROLLI SUI RASTER (griglia, CRS, nodata)
# =====================================================================
def check_raster_grid(df, name, ref_path=None, max_files=None, strict=True):
    """Verifica che tutti i raster abbiano stessa griglia (CRS, transform, shape)."""
    if rasterio is None or df is None or len(df) == 0:
        return
    paths = list(df["filepath"])
    if max_files:
        paths = paths[:max_files]
    if ref_path is None:
        ref_path = paths[0]
    try:
        with rasterio.open(ref_path) as r:
            ref = (r.crs, r.transform, r.shape)
    except Exception as e:
        _report("ERRORE", f"{name}: impossibile aprire il riferimento {ref_path}: {e}", strict)
        return

    # transform confrontata con tolleranza: i file .img (alpha2) e i GTC possono scrivere la stessa
    # griglia con differenze di arrotondamento (es. 5e-19 gradi sulla dimensione del pixel, 2015 D124)
    tol = 1e-6 * max(abs(ref[1].a), abs(ref[1].e))
    diff = []
    for p in paths:
        try:
            with rasterio.open(p) as r:
                if r.crs != ref[0] or r.shape != ref[2] or not r.transform.almost_equals(ref[1], precision=tol):
                    diff.append((p, r.crs, r.shape, r.transform))
                if r.nodata is None:
                    _report("WARN", f"{name}: nodata non definito in {os.path.basename(p)}")
        except Exception as e:
            _report("ERRORE", f"{name}: errore apertura {p}: {e}", strict)
    if diff:
        _report("ERRORE", f"{name}: {len(diff)} raster con griglia diversa dal riferimento "
                          f"{os.path.basename(ref_path)} (shape rif {ref[2]}); "
                          f"es. {os.path.basename(diff[0][0])} shape {diff[0][2]}", strict)
    else:
        _report("OK", f"{name}: griglia coerente su {len(paths)} raster "
                      f"(CRS {ref[0]}, shape {ref[2]})")


# =====================================================================
# 3) CONTROLLI SUGLI STACK xarray
# =====================================================================
# Range plausibili (lineare). Modificabili da script.
EXPECTED_RANGES = {
    "VV":     (1e-4, 1.5),    # ~ -40 .. +2 dB
    "VH":     (1e-5, 0.5),    # ~ -50 .. -3 dB
    "VH_m":   (1e-5, 0.5),
    "VHVV":   (1e-3, 1.5),    # rapporto lineare
    "SSM":    (0.0, 0.7),     # m3/m3 (se in % usare (0, 70))
    "alpha2": (None, None),
}


def _spatial_dims(stack):
    return [d for d in stack.dims if d != "time"]


def check_stack(stack, name, vmin=None, vmax=None, max_nan_frac=0.5,
                z_thresh=4.0, strict=True):
    """
    Controlla uno stack (time, y, x):
    - tempi duplicati / non ordinati
    - frame tutti NaN o con troppi NaN
    - frame costanti
    - valori fuori range (es. dB invece di lineare)
    - frame anomali (mediana spaziale molto diversa dagli altri)
    """
    if stack is None or stack.size == 0:
        _report("ERRORE", f"stack {name}: vuoto", strict)
        return
    if vmin is None and vmax is None and name in EXPECTED_RANGES:
        vmin, vmax = EXPECTED_RANGES[name]

    t = pd.to_datetime(stack.time.values)
    if t.duplicated().any():
        _report("ERRORE", f"stack {name}: {int(t.duplicated().sum())} tempi duplicati "
                          f"(es. {t[t.duplicated()][0].date()})", strict)
    if not t.is_monotonic_increasing:
        _report("ERRORE", f"stack {name}: asse temporale non ordinato", strict)

    sdims = _spatial_dims(stack)
    vals = stack.where(stack != -9999)
    nan_frac = vals.isnull().mean(dim=sdims).values
    all_nan = np.where(nan_frac >= 0.999)[0]
    many_nan = np.where((nan_frac > max_nan_frac) & (nan_frac < 0.999))[0]
    if len(all_nan):
        _report("WARN", f"stack {name}: {len(all_nan)} frame interamente NaN "
                        f"(date {[str(t[i].date()) for i in all_nan[:8]]})")
    if len(many_nan):
        _report("WARN", f"stack {name}: {len(many_nan)} frame con >{int(max_nan_frac*100)}% NaN "
                        f"(date {[str(t[i].date()) for i in many_nan[:8]]})")

    std = vals.std(dim=sdims, skipna=True).values
    const = np.where(np.isfinite(std) & (std == 0))[0]
    if len(const):
        _report("WARN", f"stack {name}: {len(const)} frame costanti "
                        f"(date {[str(t[i].date()) for i in const[:8]]})")

    arr = vals.values
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        _report("ERRORE", f"stack {name}: nessun valore finito", strict)
        return
    q = np.percentile(fin, [1, 50, 99])
    _report("INFO", f"stack {name}: {len(t)} frame {t[0].date()} -> {t[-1].date()}, "
                    f"p1={q[0]:.4g} med={q[1]:.4g} p99={q[2]:.4g}")

    if name in ("VV", "VH", "VH_m") and q[1] < 0:
        _report("ERRORE", f"stack {name}: mediana negativa ({q[1]:.2f}): sembra in dB, "
                          f"la pipeline si aspetta valori lineari", strict)
    if vmin is not None:
        f_low = float(np.mean(fin < vmin))
        if f_low > 0.01:
            _report("WARN", f"stack {name}: {f_low*100:.1f}% valori < {vmin}")
    if vmax is not None:
        f_high = float(np.mean(fin > vmax))
        if f_high > 0.01:
            _report("WARN", f"stack {name}: {f_high*100:.1f}% valori > {vmax}")

    # Frame anomali: z-score robusto sulla mediana spaziale (in dB se positivo)
    med = vals.median(dim=sdims, skipna=True).values
    ok = np.isfinite(med)
    if ok.sum() >= 5:
        m = med.copy()
        if name in ("VV", "VH", "VH_m", "VHVV") and np.all(m[ok] > 0):
            m[ok] = 10 * np.log10(m[ok])
        mad = np.median(np.abs(m[ok] - np.median(m[ok]))) * 1.4826
        if mad > 0:
            z = np.abs(m - np.median(m[ok])) / mad
            bad = np.where(ok & (z > z_thresh))[0]
            for i in bad:
                _report("WARN", f"stack {name}: frame anomalo {t[i].date()} "
                                f"(mediana {med[i]:.4g}, z={z[i]:.1f})")


def check_same_grid(stack, ref, name, atol=None, strict=True):
    """
    Da chiamare PRIMA di align_to: il reindex spaziale 'nearest' senza
    tolleranza nasconde griglie diverse (es. footprint diverso dell'orbita).
    """
    for d in _spatial_dims(ref):
        if d not in stack.dims:
            _report("ERRORE", f"{name}: dimensione '{d}' assente", strict)
            continue
        a, b = stack[d].values, ref[d].values
        if len(a) != len(b):
            _report("ERRORE", f"{name}: dimensione '{d}' lunga {len(a)} vs rif {len(b)}", strict)
            continue
        step = abs(float(b[1] - b[0])) if len(b) > 1 else 1.0
        tol = atol if atol is not None else step * 0.01
        maxdiff = float(np.max(np.abs(a - b)))
        if maxdiff > tol:
            _report("ERRORE", f"{name}: coordinate '{d}' diverse dal riferimento "
                              f"(scarto max {maxdiff:.4g}, passo {step:.4g})", strict)
            return
    _report("OK", f"{name}: griglia identica al riferimento VV")


def check_alignment(aligned, ref, name, max_lost_frames=0, strict=False):
    """
    Da chiamare DOPO align_to: segnala i frame persi (diventati tutti NaN)
    perché la data non era entro la tolleranza di 1 giorno.
    """
    sdims = _spatial_dims(aligned)
    t = pd.to_datetime(ref.time.values)
    a_nan = aligned.isnull().all(dim=sdims).values
    r_nan = ref.isnull().all(dim=sdims).values
    lost = np.where(a_nan & ~r_nan)[0]
    if len(lost) > max_lost_frames:
        _report("ERRORE" if strict else "WARN",
                f"{name}: {len(lost)}/{len(t)} frame persi nell'allineamento a VV "
                f"(date {[str(t[i].date()) for i in lost[:10]]})", strict)
    else:
        _report("OK", f"{name}: allineamento a VV ok ({len(t)} frame)")


# =====================================================================
# 4) CONTROLLI SULLE MAPPE DI TRANSIZIONE (indici temporali)
# =====================================================================
def check_transition_map(m, name, n_time, edge_frames=2, warn_edge_frac=0.3):
    """
    Mappe con indici temporali (bare2veg, att2vol, veg2bare, vol2att):
    percentuale valida, indici fuori range, accumulo ai bordi dello stack.
    """
    v = np.asarray(m.values, dtype=float)
    valid = np.isfinite(v) & (v != -9999)
    n_tot = v.size
    n_val = int(valid.sum())
    if n_val == 0:
        _report("WARN", f"{name}: nessun pixel valido")
        return
    vv = v[valid]
    _report("INFO", f"{name}: {n_val}/{n_tot} pixel validi ({100*n_val/n_tot:.1f}%), "
                    f"indici min={int(vv.min())} med={int(np.median(vv))} max={int(vv.max())} "
                    f"su {n_time} frame")
    out = int(np.sum((vv < 0) | (vv >= n_time)))
    if out:
        _report("ERRORE", f"{name}: {out} indici fuori dallo stack [0, {n_time-1}]")
    edge = np.mean((vv < edge_frames) | (vv >= n_time - edge_frames))
    if edge > warn_edge_frac:
        _report("WARN", f"{name}: {edge*100:.1f}% dei pixel ha la transizione nei primi/ultimi "
                        f"{edge_frames} frame: stack probabilmente troncato o dati anomali")
    # Istogramma compatto
    counts = np.bincount(vv.astype(int).clip(0, n_time - 1), minlength=n_time)
    top = np.argsort(counts)[::-1][:5]
    _report("INFO", f"{name}: indici più frequenti " +
            ", ".join(f"t={i}:{counts[i]}" for i in top if counts[i] > 0))


# =====================================================================
# 4b) CONTROLLI DI PLAUSIBILITÀ SU ROUGHNESS E VWC (flag + conteggi)
# =====================================================================
# Soglia sotto la quale alpha2 alla data di calibrazione è considerato "basso"
# (R = sigma0/alpha2 diverge). VALORE PROVVISORIO, da confermare sui dati.
ALPHA2_MIN = 0.01
# Soglia sul z-score robusto (log10 R, mediana/MAD) per le roughness anomale
ROUGH_Z_THRESH = 4.0

# Codici (bit) della mappa di flag della roughness
FLAG_R_INVALID   = 1   # R1 o R2 non finita o <= 0
FLAG_R_OUTLIER   = 2   # R media anomala (|z| > ROUGH_Z_THRESH in log10)
FLAG_ALPHA2_LOW  = 4   # alpha2 < ALPHA2_MIN in t-1 o t-2


def check_roughness(r1, r2, alpha2_t1, alpha2_t2, calib_mask, name="roughness",
                    alpha2_min=None, z_thresh=None):
    """
    Segnala e conta le roughness non plausibili e la loro relazione con alpha2 basso.
    r1, r2        : roughness in t-1 e t-2 (2D)
    alpha2_t1/_t2 : alpha2 (non smoothato) alle stesse date
    calib_mask    : True dove esiste una data bare2veg
    Restituisce una mappa int16 a bit (FLAG_*), 0 = ok, -9999 = pixel non calibrato.
    """
    alpha2_min = ALPHA2_MIN if alpha2_min is None else alpha2_min
    z_thresh = ROUGH_Z_THRESH if z_thresh is None else z_thresh
    a = np.asarray(getattr(r1, "values", r1), dtype=float)
    b = np.asarray(getattr(r2, "values", r2), dtype=float)
    a1 = np.asarray(alpha2_t1, dtype=float)
    a2 = np.asarray(alpha2_t2, dtype=float)
    calib = np.asarray(calib_mask, dtype=bool)

    flags = np.zeros(a.shape, dtype=np.int16)
    n_cal = int(calib.sum())
    if n_cal == 0:
        _report("WARN", f"{name}: nessun pixel calibrato")
        flags[:] = -9999
        return flags

    invalid = calib & (~np.isfinite(a) | ~np.isfinite(b) | (a <= 0) | (b <= 0))
    flags[invalid] |= FLAG_R_INVALID

    r_mean = (a + b) / 2
    ok = calib & ~invalid
    outlier = np.zeros_like(calib)
    if ok.sum() >= 10:
        lr = np.log10(r_mean[ok])
        med = np.median(lr)
        mad = np.median(np.abs(lr - med)) * 1.4826
        if mad > 0:
            z = np.zeros(a.shape)
            z[ok] = np.abs(np.log10(r_mean[ok]) - med) / mad
            outlier = ok & (z > z_thresh)
            flags[outlier] |= FLAG_R_OUTLIER
        q = np.percentile(r_mean[ok], [1, 50, 99])
        _report("INFO", f"{name}: R media su {int(ok.sum())} pixel validi p1={q[0]:.4g} "
                        f"med={q[1]:.4g} p99={q[2]:.4g}")

    low_a2 = calib & ((a1 < alpha2_min) | (a2 < alpha2_min))
    flags[low_a2] |= FLAG_ALPHA2_LOW
    flags[~calib] = -9999

    bad = invalid | outlier
    n_bad, n_low = int(bad.sum()), int(low_a2.sum())
    n_bad_low = int((bad & low_a2).sum())
    level = "WARN" if n_bad or n_low else "OK"
    _report(level, f"{name}: {n_cal} pixel calibrati; R non valida={int(invalid.sum())}, "
                   f"R anomala (|z|>{z_thresh})={int(outlier.sum())}, "
                   f"alpha2<{alpha2_min}={n_low}; "
                   f"R non plausibile con alpha2 basso={n_bad_low}/{n_bad}")
    return flags


def check_vwc_validity(stack_vwc, name="VWC"):
    """
    Conta i valori di VWC non validi (negativi = tau > 1, oppure infiniti) per frame e per pixel.
    Non modifica i valori. Restituisce una mappa int16 con il numero di frame non validi per pixel.
    """
    st = stack_vwc.transpose("time", ...)
    v = np.asarray(st.values, dtype=float)
    t = pd.to_datetime(st.time.values)
    neg = v < 0
    inf = np.isinf(v)
    invalid = neg | inf
    per_frame = invalid.reshape(v.shape[0], -1).sum(axis=1)
    count_map = invalid.sum(axis=0).astype(np.int16)

    n_pos = int(np.sum(v > 0))
    n_zero = int(np.sum(v == 0))
    n_nan = int(np.isnan(v).sum())
    _report("INFO", f"{name}: valori >0={n_pos}, =0 (no veg)={n_zero}, NaN (non valutati)={n_nan}")
    if n_pos:
        q = np.percentile(v[v > 0], [1, 50, 99])
        _report("INFO", f"{name}: VWC>0 p1={q[0]:.3g} med={q[1]:.3g} p99={q[2]:.3g}")

    n_inv = int(invalid.sum())
    if n_inv:
        bad_frames = np.where(per_frame > 0)[0]
        worst = bad_frames[np.argsort(per_frame[bad_frames])[::-1][:5]]
        _report("WARN", f"{name}: {n_inv} valori non validi (negativi={int(neg.sum())}, "
                        f"infiniti={int(inf.sum())}) in {len(bad_frames)}/{len(t)} frame, "
                        f"{int((count_map > 0).sum())} pixel coinvolti; frame peggiori: "
                        + ", ".join(f"{t[i].date()}({per_frame[i]})" for i in worst))
    else:
        _report("OK", f"{name}: nessun valore negativo o infinito")
    return count_map


# =====================================================================
# 5) WRAPPER: tutti i controlli di input in una chiamata
# =====================================================================
def check_inputs(dfs, orbita, track, other_tracks=None, anno=None,
                 m_start=None, m_end=None, check_grid=True, strict=True):
    """
    dfs: dict nome -> dataframe, es.
         {"VV": df_vv, "VH": df_vh, "SSM": df_SSM, "alpha2": df_alpha2,
          "VH_m": df_vh_masked, "VHVV": df_vhvv}
    """
    _report("INFO", f"===== CHECK INPUT {orbita}{track} anno={anno} mesi {m_start}-{m_end} =====")
    for name, df in dfs.items():
        check_df(df, name, orbita, track, other_tracks=other_tracks,
                 anno=anno, m_start=m_start, m_end=m_end, strict=strict)
    if "VV" in dfs and dfs["VV"] is not None and len(dfs["VV"]):
        for name, df in dfs.items():
            if name != "VV" and df is not None and len(df):
                check_same_dates(dfs["VV"], "VV", df, name)
        if check_grid:
            ref_path = dfs["VV"].iloc[0]["filepath"]
            for name, df in dfs.items():
                if df is not None and len(df):
                    check_raster_grid(df, name, ref_path=ref_path, strict=strict)
