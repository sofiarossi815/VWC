import os, json
import re
import sys
import xarray as xr
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Mironov import mv2alpha_Mir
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
import statistics
from affine import Affine
import rioxarray
from shapely.geometry import box
from distinctipy import distinctipy



"""
Per ogni stazione prende una finestra n×n pixel centrata sul pixel che la contiene
e calcola la media spaziale per ogni data.

Restituisce:
    df      -> DataFrame (righe = stazioni, colonne = date)
    win_gdf -> GeoDataFrame con le finestre (allineate ai pixel) per il plot
    stations -> stazioni riproiettate nel CRS dello stack
"""
def extract_windows_from_raster(raster, stations, id_col="id", n=3):
    """
    Media in una finestra n×n pixel centrata sul pixel di ogni stazione.

    - raster 2D (y, x)        -> Series: un valore per stazione
    - stack 3D (time, y, x)   -> DataFrame: righe = stazioni, colonne = date
    """
    if n % 2 == 0:
        raise ValueError("n deve essere dispari")
    k = n // 2
    res_x, res_y = map(abs, raster.rio.resolution())
    statico = "time" not in raster.dims

    stations = stations.to_crs(raster.rio.crs)

    estratti = {}
    finestre = []

    for sid, geom in zip(stations[id_col], stations.geometry):
        ix = int(abs(raster.x - geom.x).argmin(dim = 'x'))
        iy = int(abs(raster.y - geom.y).argmin(dim = 'y'))

        if abs(float(raster.x[ix]) - geom.x) > res_x or abs(float(raster.y[iy]) - geom.y) > res_y:
            print(f"{sid}: fuori dal raster, saltata")
            continue

        win = raster.isel(x=slice(max(ix - k, 0), ix + k + 1),
                          y=slice(max(iy - k, 0), iy + k + 1))
        media = win.mean(dim=["x", "y"], skipna=True).compute()
        estratti[sid] = media.item() if statico else media.to_series()

        cx, cy = float(raster.x[ix]), float(raster.y[iy])
        finestre.append({
            id_col: sid,
            "geometry": box(cx - (k + 0.5) * res_x, cy - (k + 0.5) * res_y,
                            cx + (k + 0.5) * res_x, cy + (k + 0.5) * res_y),
        })

    if statico:
        out = pd.Series(estratti, name=raster.name)
    else:
        out = pd.DataFrame(estratti).T
    out.index.name = id_col

    win_gdf = gpd.GeoDataFrame(finestre, crs=raster.rio.crs)
    return out, win_gdf, stations

def plot_insieme(stack, stations, win_gdf, id_col="id", t=0, margin=0.01, n=None):
    """Mappa della data t (indice) con le finestre di tutte le stazioni."""
    xmin, ymin, xmax, ymax = stations.total_bounds
    xmin, ymin, xmax, ymax = xmin - margin, ymin - margin, xmax + margin, ymax + margin

    img = stack.isel(time=t).rio.clip_box(xmin, ymin, xmax, ymax).compute()

    fig, ax = plt.subplots(figsize=(10, 8))
    img.plot(ax=ax, cmap="turbo", robust=True, cbar_kwargs={"label": stack.name})
    win_gdf.boundary.plot(ax=ax, color="black", linewidth=1.2, zorder=3)
    stations.plot(ax=ax, color="black", markersize=8, zorder=4)

    for x, y, lab in zip(stations.geometry.x, stations.geometry.y, stations[id_col]):
        ax.annotate(str(lab), (x, y), xytext=(4, 4), textcoords="offset points",
                    fontsize=14, color="white", fontweight="bold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6, lw=0))

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect(1 / np.cos(np.radians(stations.geometry.y.mean())))
    titolo = f"{stack.name} - {pd.Timestamp(img.time.values):%Y-%m-%d}"
    if n:
        titolo += f" finestre {n}×{n} px"
    ax.set_title(titolo)
    plt.tight_layout()


'''
Funzione per la creazione di una palette fissa per ogni stazione
'''

def get_color_map(station_ids, path):
    station_ids = sorted(station_ids)

    # se il file esiste, riusa i colori già assegnati
    color_map = {}
    if os.path.exists(path):
        with open(path) as f:
            color_map = json.load(f)

    # genera colori solo per le stazioni nuove, evitando quelli già usati
    nuove = [s for s in station_ids if s not in color_map]
    if nuove:
        esistenti = [tuple(c) for c in color_map.values()]
        nuovi_colori = distinctipy.get_colors(len(nuove), exclude_colors=esistenti,
                                              pastel_factor=0.1)
        color_map.update({s: list(c) for s, c in zip(nuove, nuovi_colori)})
        with open(path, "w") as f:
            json.dump(color_map, f)

    return {s: tuple(color_map[s]) for s in station_ids}

'''
Funzione per marcare i casi in cui il tau assume valori non fisici
'''

def plot_with_flags(df, ylabel, colors, flag_hi, hline=None, out_path=None):
    """df: stazioni x date. Cerchia i punti con tau > 1 (VWC < 0)."""
    if isinstance(colors, dict):
        colors = [colors.get(s, "grey") for s in df.index]

    ax = df.T.plot(figsize=(12, 5), marker=".", linewidth=2, color=colors)

    for station in df.index:
        if station not in flag_hi.index:
            continue                                   # stazione saltata nel ciclo
        f = flag_hi.loc[station].reindex(df.columns, fill_value=False).astype(bool)
        x = df.columns[f.values]
        y = df.loc[station][f.values].astype(float)
        ax.plot(x, y, linestyle="none", marker="o", markersize=11,
                markerfacecolor="none", markeredgecolor="black",
                markeredgewidth=2, zorder=5)

    stazioni = ax.legend(ncol=5, fontsize=12, loc="upper left")
    ax.add_artist(stazioni)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="black",
                              mew=2, label="tau > 1 (VWC < 0)")],
              fontsize=12, loc="lower right")

    if hline is not None:
        ax.axhline(hline, color="black", linewidth=1, linestyle="--", zorder=0)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Date", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close(ax.figure)
    else:
        plt.show()


'''
Estrazione delle medie dei valori di SSM in situ intorno allorario del passaggio
'''

def average_SSM_for_RON(stack_vv, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 5):
    dates = stack_vv.indexes["time"]
    acq_time = dict_acq_time[f'{RON}']
    delta_pos = pd.Timedelta(hours=hour_pos)
    delta_neg = pd.Timedelta(hours=hour_neg)
    dates_acq = dates.normalize() + acq_time

    insitu_sel = {}
    insitu_mean = {}

    for station in stations["station"]:
        print(f"-----{station}-------")
        df_insitu = pd.read_csv(os.path.join(dir_insitu, f"{station}.csv"))
        df_insitu["Datetime"] = pd.to_datetime(df_insitu["Datetime"])
        df_insitu["SM_mean"] = _filtra_range(df_insitu["SM_mean"].astype(float), station)

        pezzi = []
        for t in dates_acq:
            mask = (
                (df_insitu["Datetime"] >= t - delta_neg)
                & (df_insitu["Datetime"] <= t + delta_pos)
                & (df_insitu["Datetime"].dt.normalize() == t.normalize())
            )
            sel = df_insitu.loc[mask].copy()
            sel["acq_time"] = t
            pezzi.append(sel)

        df_sel = pd.concat(pezzi, ignore_index=True)
        print(df_sel)
        insitu_sel[station] = df_sel

        # Media per blocco -> una serie indicizzata per data (senza ora), come lo stack
        media = df_sel.groupby("acq_time")["SM_mean"].mean()
        media.index = media.index.normalize()
        insitu_mean[station] = media.reindex(dates)    # tutte le date dello stack, NaN se mancano dati

    df_insitu_mean = pd.DataFrame(insitu_mean).T      # righe = stazioni, colonne = date
    df_insitu_mean.index.name = "station"
    return df_insitu_mean


'''
SSM in situ: downsampling e smoothing intorno all'orario del passaggio
'''

SM_VALID_MIN = 0.0   # limiti fisici dell'umidità volumetrica in situ [m3/m3]:
SM_VALID_MAX = 1.0   # i valori fuori da [SM_VALID_MIN, SM_VALID_MAX] vengono scartati


def _filtra_range(s, station=""):
    """Scarta i valori fuori da [SM_VALID_MIN, SM_VALID_MAX] e stampa quanti ne sono stati eliminati."""
    ok = s.between(SM_VALID_MIN, SM_VALID_MAX)
    n_out = int((~ok & s.notna()).sum())
    if n_out:
        print(f"{station}: scartati {n_out} valori SSM in situ fuori da "
              f"[{SM_VALID_MIN}, {SM_VALID_MAX}] su {int(s.notna().sum())}")
        if not ok.any():
            print(f"{station}: ATTENZIONE, nessun valore valido: controllare le unità (m3/m3 o %?)")
    return s.where(ok)


def _leggi_insitu(dir_insitu, station):
    """Serie SM_mean della stazione, indicizzata per Datetime, ordinata, senza duplicati
    e senza valori fuori dal range fisico (filtrati PRIMA di smoothing e campionamento)."""
    df = pd.read_csv(os.path.join(dir_insitu, f"{station}.csv"))
    s = df.set_index(pd.to_datetime(df["Datetime"]))["SM_mean"].astype(float).sort_index()
    s = s[~s.index.duplicated()]
    return _filtra_range(s, station).dropna()


def _campiona(s, origin, step, tol):
    """
    Downsampling "puntuale": valore di s sulla griglia origin + k*step (k intero, anche negativo),
    preso dal campione più vicino entro tol (NaN se non ce n'è).
    Con origin = un orario di passaggio, i passaggi successivi cadono sulla griglia
    se la distanza tra passaggi (6/12 giorni) è multipla di step.
    """
    step = pd.Timedelta(step)
    k0 = int(np.floor((s.index[0] - origin) / step))
    k1 = int(np.ceil((s.index[-1] - origin) / step))
    grid = pd.date_range(origin + k0 * step, origin + k1 * step, freq=step)
    return s.reindex(grid, method="nearest", tolerance=tol)


def _smooth(s, smooth_wind):
    """Media mobile centrata su finestra temporale (i NaN vengono ignorati)."""
    return s.rolling(smooth_wind, center=True, min_periods=1).mean()


def _media_finestra(s, dates_acq, delta_neg, delta_pos):
    """Media di s in [t - delta_neg, t + delta_pos], limitata allo stesso giorno di t, per ogni passaggio t."""
    s = s.dropna()
    valori = []
    for t in dates_acq:
        t0 = max(t - delta_neg, t.normalize())
        t1 = min(t + delta_pos, t.normalize() + pd.Timedelta(days=1) - pd.Timedelta(1, "ns"))
        valori.append(s.loc[t0:t1].mean())
    return np.array(valori, dtype=float)


def _plot_insitu(s_raw, s_mid, label_mid, s_fin, label_fin, titolo, path):
    """Serie grezza, serie intermedia (smoothed o campionata) e serie finale alle date di griglia."""
    fig, ax = plt.subplots(1, 1, figsize=[18, 6])
    ax.plot(s_raw.index, s_raw.values, label="in situ", color="lightgrey")
    ax.plot(s_mid.dropna().index, s_mid.dropna().values, label=label_mid, color="tab:blue", lw=1.5)
    ax.plot(s_fin.index, s_fin.values, label=label_fin, color="tab:red",
            ls="none", marker="o", ms=3)
    ax.set_title(titolo)
    ax.legend(loc="upper right")
    stats_text = (
        f"in situ:  µ = {s_raw.mean():.3f}, s = {s_raw.std():.3f}\n"
        f"{label_mid}:  µ = {s_mid.mean():.3f}, s = {s_mid.std():.3f}\n"
        f"{label_fin}:  µ = {s_fin.mean():.3f}, s = {s_fin.std():.3f}"
    )
    ax.text(0.02, 0.97, stats_text, transform=ax.transAxes, va="top", ha="left",
            fontsize=10, family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"))
    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _SSM_for_RON(ordine, stack_vv, dir_insitu, stations, dict_acq_time, RON,
                 hour_pos, hour_neg, downsamp_step, smooth_wind, path_plot, return_stats=False):
    """
    ordine = "down+smth": campionamento sulla griglia dei passaggi, poi media mobile sui soli campioni
    ordine = "smth+down": media mobile sulla serie completa, poi campionamento sulla griglia
    Restituisce DataFrame stazioni x date dello stack (valore = media in [t - hour_neg, t + hour_pos]).
    Con return_stats=True restituisce anche un DataFrame (una riga per stazione) con media e
    deviazione standard della serie originale e di quella processata.
    """
    stats = []
    dates = stack_vv.indexes["time"]
    acq_time = dict_acq_time[RON]
    delta_pos = pd.Timedelta(hours=hour_pos)
    delta_neg = pd.Timedelta(hours=hour_neg)
    dates_acq = dates.normalize() + acq_time
    origin = dates_acq[0]                         # griglia ancorata a un passaggio reale
    tol = min(delta_pos, delta_neg)               # distanza massima campione grezzo <-> nodo della griglia

    insitu_mean = {}
    for station in stations["station"]:
        print(f"-----{station}-------")
        s_raw = _leggi_insitu(dir_insitu, station)
        if s_raw.empty:
            print(f"{station}: nessun dato in situ")
            insitu_mean[station] = pd.Series(np.nan, index=dates)
            stats.append({"station": station,
                          "mu_serie_originale": np.nan, "std_serie_originale": np.nan,
                          f"mu_serie_{ordine}": np.nan, f"std_serie_{ordine}": np.nan})
            continue

        if ordine == "down+smth":
            s_mid = _campiona(s_raw, origin, downsamp_step, tol)          # campionata
            s_fin = _smooth(s_mid, smooth_wind)                            # campionata + smoothed
            label_mid = f"downsamp {downsamp_step}"
            label = f"downsamp {downsamp_step} + smooth {smooth_wind}"
            fname = f"SSM_insitu_{station}_downsamp_{downsamp_step}_smoothed_{smooth_wind}_{RON}"
        else:
            s_mid = _smooth(s_raw, smooth_wind)                            # smoothed, risoluzione piena
            s_fin = _campiona(s_mid, origin, downsamp_step, tol)           # smoothed + campionata
            label_mid = f"smooth {smooth_wind}"
            label = f"smooth {smooth_wind} + downsamp {downsamp_step}"
            fname = f"SSM_insitu_{station}_smoothed_downsamp_{downsamp_step}_{smooth_wind}_{RON}"

        _plot_insitu(s_raw, s_mid, label_mid, s_fin, label,
                     f"SSM in situ {station} - {label} - {RON}",
                     os.path.join(path_plot, f"{fname}.png"))

        # Serie temporali su file: grezza, intermedia e finale (allineate sull'unione degli istanti)
        pd.concat({"SM_raw": s_raw, "SM_intermedia": s_mid, "SM_finale": s_fin}, axis=1) \
          .rename_axis("Datetime").to_csv(os.path.join(path_plot, f"{fname}.csv"))

        stats.append({"station": station,
                      "mu_serie_originale": s_raw.mean(), "std_serie_originale": s_raw.std(),
                      f"mu_serie_{ordine}": s_fin.mean(), f"std_serie_{ordine}": s_fin.std()})

        # Valore alla data di passaggio (sulla serie già campionata, la finestra contiene il nodo della griglia)
        insitu_mean[station] = pd.Series(_media_finestra(s_fin, dates_acq, delta_neg, delta_pos), index=dates)

    df_insitu_mean = pd.DataFrame(insitu_mean).T      # righe = stazioni, colonne = date
    df_insitu_mean.index.name = "station"
    if return_stats:
        return df_insitu_mean, pd.DataFrame(stats)
    return df_insitu_mean


def downsamp_smooth_SSM_for_RON(stack_vv, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = None, smooth_wind = None, path_plot = 'dir', return_stats=False):
    """Downsampling e poi smoothing di SSM in situ intorno all'orario del passaggio."""
    return _SSM_for_RON("down+smth", stack_vv, dir_insitu, stations, dict_acq_time, RON,
                        hour_pos, hour_neg, downsamp_step, smooth_wind, path_plot, return_stats)


def smooth_downsamp_SSM_for_RON(stack_vv, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = None, smooth_wind = None, path_plot = 'dir', return_stats=False):
    """Smoothing e poi downsampling di SSM in situ intorno all'orario del passaggio."""
    return _SSM_for_RON("smth+down", stack_vv, dir_insitu, stations, dict_acq_time, RON,
                        hour_pos, hour_neg, downsamp_step, smooth_wind, path_plot, return_stats)

'''
Grafico della tabella stat_SSM_insitu
'''

def plot_stat_SSM(df_stats, flag, color_map, downsamp_order, out_path=None):
    """
    Una riga di pannelli per RON:
      - sinistra: µ e s della serie originale (vuoto) e processata (pieno), con barre ±s
      - centro:   ?µ = µ_processata - µ_originale al variare di downsamp_wind
      - destra:   s_processata / s_originale al variare di downsamp_wind (< 1: la serie è più liscia)
    Una linea/colore per stazione (colori di color_map).
    """
    mu_p, sd_p = f"mu_serie_{flag}", f"std_serie_{flag}"
    d = df_stats.copy()
    d["delta_mu"] = d[mu_p] - d["mu_serie_originale"]
    d["ratio_std"] = d[sd_p] / d["std_serie_originale"]
    ordine = [w for w in downsamp_order if w in set(d["downsamp_wind"])]
    pos = {w: i for i, w in enumerate(ordine)}
    d["x"] = d["downsamp_wind"].map(pos)

    rons = list(dict.fromkeys(d["RON"]))
    stazioni = sorted(d["station"].unique())
    smooth = d["smoothing_wind"].iloc[0]

    fig, axes = plt.subplots(len(rons), 3, figsize=(18, 4.2 * len(rons)), squeeze=False)
    for r, ron in enumerate(rons):
        g = d[d["RON"] == ron]
        ax_abs, ax_mu, ax_sd = axes[r]
        n_st = len(stazioni)
        for j, st in enumerate(stazioni):
            s = g[g["station"] == st].sort_values("x")
            if s.empty:
                continue
            col = color_map.get(st, "grey")
            # pannello sinistro: originale (una volta, x = -1) e processata per ogni downsamp
            off = (j - (n_st - 1) / 2) * 0.6 / max(n_st, 1)        # piccolo sfalsamento per non sovrapporre
            ax_abs.errorbar(-1 + off, s["mu_serie_originale"].iloc[0], yerr=s["std_serie_originale"].iloc[0],
                            fmt="o", mfc="white", color=col, capsize=2, ms=5)
            ax_abs.errorbar(s["x"] + off, s[mu_p], yerr=s[sd_p], fmt="o", color=col, capsize=2, ms=5, label=st)
            ax_mu.plot(s["x"], s["delta_mu"], marker="o", color=col, label=st)
            ax_sd.plot(s["x"], s["ratio_std"], marker="o", color=col, label=st)

        ax_abs.set_xticks([-1] + list(pos.values()), ["originale"] + ordine)
        ax_abs.set_ylabel(r"SSM in situ  ($\mu \pm \sigma$)")
        ax_abs.set_title(f"{ron} - " + r"$\mu \pm \sigma$")
        ax_mu.axhline(0, color="black", ls="--", lw=1)
        ax_mu.set_ylabel(r"$\Delta\mu = \mu_{proc} - \mu_{orig}$")
        ax_mu.set_title(f"{ron} - variazione della media")
        ax_sd.axhline(1, color="black", ls="--", lw=1)
        ax_sd.set_ylabel(r"$\sigma_{proc} / \sigma_{orig}$")
        ax_sd.set_title(f"{ron} - rapporto delle deviazioni standard")
        for ax in (ax_mu, ax_sd):
            ax.set_xticks(list(pos.values()), ordine)
        for ax in (ax_abs, ax_mu, ax_sd):
            ax.set_xlabel("downsamp_wind")
            ax.grid(alpha=0.3)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.suptitle(f"SSM in situ: serie originale (vuoto) vs {flag} (pieno) - smoothing {smooth}", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    fig.legend(handles, labels, title="station", loc="center left", fontsize=10,
               bbox_to_anchor=(1.0, 0.5), ncol=1 if len(labels) <= 25 else 2)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Salvato: {out_path}")
    else:
        plt.show()


'''
Funzione per la diagnostica per stazione
'''

PHASE_COLORS = {"bare": "tan", "att": "lightblue", "volume": "lightgreen"}

def _phase_spans(times, phases):
    """Bordi di ogni data a metà tra date consecutive, per colorare le fasi senza buchi."""
    t = pd.DatetimeIndex(times)
    if len(t) < 2:
        return []
    mid = t[:-1] + (t[1:] - t[:-1]) / 2
    edges = [t[0] - (t[1] - t[0]) / 2, *mid, t[-1] + (t[-1] - t[-2]) / 2]
    return [(edges[i], edges[i + 1], ph) for i, ph in enumerate(phases)]

def corr_att(x, y, min_n=3):
    """Pearson, Spearman e numero di coppie valide tra due Series (già mascherate)."""
    p = (pd.concat([x.rename("x"), y.rename("y")], axis=1)
           .replace([np.inf, -np.inf], np.nan).dropna())
    if len(p) < min_n:
        return {"pearson": np.nan, "spearman": np.nan, "n": len(p)}
    return {f"pearson": p["x"].corr(p["y"]),
            f"spearman": p["x"].corr(p["y"], method="spearman"),
            "n": len(p)}


def _testo_corr(ax, corr, nomi, fase="att"):
    righe = []
    for nome in nomi:
        c = corr.get(fase, {}).get(nome)
        if c is not None:
            righe.append(f"{nome}: R_p={c['pearson']:.2f}, R_s={c['spearman']:.2f} (n={c['n']})")
    if righe:
        ax.text(0.02, 0.97, f"[{fase}]\n" + "\n".join(righe),
                transform=ax.transAxes, va="top", ha="left", fontsize=12, family="monospace",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"))


def plot_diag_station(diag, station, corr=None, panel_corr=None, out_path=None, nota=None):
    """
    Grafico diagnostico di una stazione. `nota` (opzionale) viene scritta sotto il nome
    della stazione, es. il motivo di esclusione.
    """
    panel_corr = panel_corr or {}
    d = diag[diag["station"] == station].set_index("time").sort_index()
    if d.empty:
        print(f"{station}: nessun dato diagnostico, grafico saltato")
        return

    pannelli = [("vv", "s° [dB]"), ("sm_insitu", "SSM in situ"), ("alpha2", "alpha2"),
                ("rough_implied", "Roughness implicita"), ("vhvv", "VH/VV [dB]"), ("VWC", "VWC")]

    fig, axes = plt.subplots(len(pannelli), 1, figsize=(12, 15), sharex=True)
    spans = _phase_spans(d.index, d["phase"])
    nf = d["nonfis"].fillna(False).astype(bool)

    def cerchia(ax, y):
        ax.scatter(d.index[nf], y[nf], s=110, facecolors="none",
                   edgecolors="red", linewidths=2, zorder=5)

    for ax, (col, label) in zip(axes, pannelli):
        for t0, t1, ph in spans:
            if ph in PHASE_COLORS:
                ax.axvspan(t0, t1, color=PHASE_COLORS[ph], alpha=0.35, lw=0, zorder=0)

        if col == "vv":
            vv_db = 10*np.log10(d["vv"])
            ax.plot(d.index, vv_db, marker=".", color="tab:green", label="VV")
            ax.plot(d.index, 10*np.log10(d["vh"]), marker=".", color="tab:blue", label="VH")
            cerchia(ax, vv_db)
            ax.legend(loc="upper right")
        elif col == "vhvv":
            r_db = 10*np.log10(d["vhvv"])
            ax.plot(d.index, r_db, marker=".", color="tab:blue", label="VH/VV")
            ax.plot(d.index, -10*np.log10(d["vv"]), marker=".", color="tab:green", label="1/VV")
            cerchia(ax, r_db)
            ax.legend(loc="upper right")
        elif col == "VWC":
            ax.plot(d.index, d["VWC"], marker=".", color="tab:blue", label="VWC in situ")
            # VWC da S1 solo nelle date in cui ci sono sia il backscatter VV sia la SSM da S1
            # (altrimenti la stima satellitare non ha dati di ingresso validi in quella data)
            s1_ok = d["vv"].notna() & d["SSM_S1"].notna()
            vwc_s1 = d["VWC_S1"].where(s1_ok)
            if vwc_s1.notna().any():
                ax.plot(d.index, vwc_s1, marker="s", color="k", label="VWC S1")
            cerchia(ax, d["VWC"])
            ax.axhline(0, color="black", ls="--")
            ax.legend(loc="upper right")
        elif col == "sm_insitu":
            ax.plot(d.index, d["sm_insitu"], marker=".", color="tab:blue", label="SSM in situ")
            ax.plot(d.index, d["SSM_S1"]/10000, marker="s", color="k", label="SSM S1")
            cerchia(ax, d["sm_insitu"])
            ax.legend(loc="upper right")
        else:
            ax.plot(d.index, d[col], marker=".", color="tab:blue")
            cerchia(ax, d[col])
            if col == "rough_implied":
                rb = d["rough_bare2veg"].iloc[0]
                rs1 = d["rough_s1"].iloc[0] if "rough_s1" in d.columns else np.nan
                da_s1 = "rough_fonte" in d.columns and d["rough_fonte"].iloc[0] == "S1"
                if pd.notna(rb):
                    ax.axhline(rb, color="black", ls="--",
                               label="roughness di riferimento" + (" (mappa S1)" if da_s1 else " (in situ)"))
                if pd.notna(rs1) and not da_s1:
                    ax.axhline(rs1, color="tab:orange", ls=":", lw=2, label="roughness mappa S1")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="upper right", fontsize=10)

        if corr:
            _testo_corr(ax, corr, panel_corr.get(col, []))
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    handles = [Patch(color=c, alpha=0.35, label=ph) for ph, c in PHASE_COLORS.items()]
    handles.append(Line2D([], [], marker="o", ls="", mfc="none", mec="red", mew=2, label="tau > 1"))
    fig.legend(handles=handles, ncol=4, loc="upper center", fontsize=10)
    if nota:
        import textwrap
        axes[0].set_title(f"{station}\n" + textwrap.fill(nota, 120), fontsize=11, pad=25,
                          color="firebrick")
    else:
        axes[0].set_title(station, fontsize=14, pad=25)
    axes[-1].set_xlabel("Date")
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    if out_path:
        plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tau_vs_rough(diag, out_path=None):
    a = diag[(diag["phase"] == "att")].dropna(subset=["rough_ratio", "tau", "VWC"])
    if a.empty:
        print("Nessun punto in fase attenuata")
        return

    vmin, vmax = a["VWC"].min(), a["VWC"].max()
    norm = TwoSlopeNorm(vcenter=0, vmin=min(vmin, -1e-6), vmax=max(vmax, 1e-6))

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(a["rough_ratio"], a["tau"], c=a["VWC"], cmap="RdBu", norm=norm,
                    s=30, edgecolors="grey", linewidths=0.3)
    ax.axhline(1, color="black", ls="--")
    ax.axvline(1, color="black", ls="--")
    fig.colorbar(sc, ax=ax, label="VWC")

    ax.set_xlabel("rough_implied / rough_bare2veg\n(> 1: VV più alto di quanto spiegato dal suolo)")
    ax.set_ylabel("tau\n(> 1: VWC negativo)")
    ax.set_title("Fase attenuata - tutte le stazioni")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close(fig)


def plot_extr_stack(df_extr, colors, ylabel = None, path = None):
    ax = df_extr.T.plot(figsize=(12, 5), marker=".", linewidth=2, color = colors)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_xlabel("Date", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(ncol=5, fontsize=12)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(ax.figure)

def scatter_compare(df_x, df_y, xlabel, ylabel, title, out_path=None,
                    color_map=None, tol_days=0, one_to_one=True, show_metrics=True):
    """
    df_x, df_y : DataFrame stazioni x date (righe = stazioni, colonne = date)
    xlabel, ylabel, title : testi del grafico
    out_path   : percorso del file (.png); se None il grafico viene mostrato
    color_map  : dict {stazione: colore}; se None usa una palette di default
    tol_days   : 0 = solo date identiche; > 0 = abbina la data più vicina entro tol_days giorni
    Restituisce (tabella allineata, metriche).
    """
    def to_long(df, nome):
        d = df.copy()
        d.columns = pd.to_datetime(d.columns).normalize()
        d = d.rename_axis("station").reset_index()
        d = d.melt(id_vars="station", var_name="time", value_name=nome)
        d["time"] = pd.to_datetime(d["time"]).astype("datetime64[ns]")
        return d

    lx, ly = to_long(df_x, "x"), to_long(df_y, "y")

    # --- Allineamento ---
    if tol_days == 0:
        m = lx.merge(ly, on=["station", "time"], how="inner")
    else:
        ly = ly.rename(columns={"time": "time_y"})
        m = pd.merge_asof(lx.sort_values("time"), ly.sort_values("time_y"),
                          left_on="time", right_on="time_y", by="station",
                          tolerance=pd.Timedelta(days=tol_days), direction="nearest")

    m = m.astype({"x": float, "y": float})
    m = m[np.isfinite(m["x"]) & np.isfinite(m["y"])]
    if m.empty:
        print(f"{title}: nessuna coppia allineata, grafico saltato")
        return m, None

    # --- Metriche (y rispetto a x) ---
    d = m["y"] - m["x"]
    bias = d.mean()
    rmse = np.sqrt((d ** 2).mean())
    metr = pd.Series({
        "n": len(m),
        "R": m["x"].corr(m["y"]) if len(m) > 2 else np.nan,
        "bias": bias,
        "RMSE": rmse,
        "ubRMSE": np.sqrt(max(rmse ** 2 - bias ** 2, 0)),
    })

    # --- Plot ---
    stazioni = sorted(m["station"].unique())
    if color_map is None:
        cmap = plt.get_cmap("tab20")
        color_map = {s: cmap(i % 20) for i, s in enumerate(stazioni)}

    fig, ax = plt.subplots(figsize=(8, 7))
    for st in stazioni:
        g = m[m["station"] == st]
        ax.scatter(g["x"], g["y"], s=35, color=color_map.get(st, "grey"),
                   edgecolors="black", linewidths=0.3, label=st, zorder=3)

    if one_to_one:
        lo = min(m["x"].min(), m["y"].min())
        hi = max(m["x"].max(), m["y"].max())
        pad = 0.05 * (hi - lo) if hi > lo else 1
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, "k--", lw=1, zorder=2)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_aspect("equal")

    if show_metrics:
        testo = (f"n = {metr.n:.0f}\nR = {metr.R:.2f}\nbias = {metr.bias:.3f}\n"
                 f"RMSE = {metr.RMSE:.3f}\nubRMSE = {metr.ubRMSE:.3f}")
        ax.text(0.03, 0.97, testo, transform=ax.transAxes, va="top", fontsize=11,
                bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


    return m, metr

def idx_to_date(val, df_dates):
    """Indice di frame (dalle mappe fenologiche) -> data. NaN o indice assente -> NaT."""
    sel = df_dates.loc[df_dates["stack_idx"] == np.floor(val), "date"]
    return sel.iloc[0] if len(sel) else pd.NaT


def colori_per(df, color_map):
    """Colori legati all'ID della stazione, nell'ordine delle righe di df."""
    return [color_map.get(s, "grey") for s in df.index]


def salva_plot_tabella(df, ylabel, path, color_map, hline=None):
    """Plot di una tabella stazioni x date, salvato su file e chiuso."""
    if df is None or df.empty:
        print(f"Tabella vuota, grafico saltato: {path}")
        return
    ax = df.T.plot(figsize=(12, 5), marker=".", linewidth=2, color=colori_per(df, color_map))
    if hline is not None:
        ax.axhline(hline, color="black", linewidth=1, linestyle="--", zorder=0)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Date", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(ncol=5, fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(ax.figure)


def tabella(dizionario):
    """Dict {stazione: Series per data} -> DataFrame stazioni x date."""
    df = pd.DataFrame(dizionario).T
    df.index.name = "station"
    df.columns.name = "time"
    return df


def save_table_excel(obj, out_dir, nome, case_tag):
    """
    Salva una tabella (DataFrame o Series) in <out_dir>/<nome>_<case_tag>.xlsx.
    - intervalli e categorie (es. giorni_bin) convertiti in testo, perché Excel non li gestisce
    - date con fuso orario rese "naive", perché Excel non le accetta
    - intestazione bloccata e colonne larghe quanto il contenuto
    Richiede openpyxl.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{nome}_{case_tag}.xlsx")

    df = obj.to_frame() if isinstance(obj, pd.Series) else obj.copy()

    # Indice: intervalli/categorie -> testo
    if isinstance(df.index, (pd.IntervalIndex, pd.CategoricalIndex)):
        df.index = df.index.astype(str)

    # Colonne: intervalli/categorie -> testo, datetime con tz -> naive
    for c in df.columns:
        if isinstance(df[c].dtype, (pd.CategoricalDtype, pd.IntervalDtype)):
            df[c] = df[c].astype(str)
        elif isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_localize(None)

    # Intestazioni di colonna come date (tabelle stazioni x date) -> testo leggibile
    if isinstance(df.columns, pd.DatetimeIndex):
        df.columns = df.columns.strftime("%Y-%m-%d")

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="dati")
        ws = writer.sheets["dati"]
        ws.freeze_panes = "B2"
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(width + 2, 40)

    print(f"Salvato: {path}")
    return path

###################################
# ----- phenological tracking -----
###################################

def detect_bare2veg_station(s_vhvv, soglia_bare=0.5):
    """
    Replica di run_dynamic_roughness_alpha2 su una serie (una stazione).
    s_vhvv: Series VH/VV indicizzata per data, stesse unità della soglia.
    Restituisce la data di t-1 = ultima data di suolo nudo (NaT se non trovata).
    """
    vals = s_vhvv.to_numpy(dtype=float)
    is_bare = vals < soglia_bare            # NaN -> False (vegetato), come nelle mappe
    n = len(vals)

    for t in range(3, n - 2):
        if is_bare[t - 1] and not is_bare[t] and not is_bare[t + 1] and not is_bare[t + 2]:
            return s_vhvv.index[t - 1]

    return  pd.NaT

def detect_bare2veg_second_crop_station(s_vhvv, veg2bare_prec, soglia_bare=0.5):
    """
    Come detect_bare2veg_station, ma cerca la transizione solo dopo veg2bare_prec (indice).
    Restituisce (indici t-1, t-2, t-3) e la data di t-1 = ultima data di suolo nudo.
    """
    vals = s_vhvv.to_numpy(dtype=float)
    is_bare = vals < soglia_bare            # NaN -> False (vegetato), come nelle mappe
    n = len(vals)

    for t in range(3, n - 2):
        if t > veg2bare_prec and is_bare[t - 1] and not is_bare[t] and not is_bare[t + 1] and not is_bare[t + 2]:
            return (t - 1, t - 2, t - 3), s_vhvv.index[t - 1]

    return (np.nan, np.nan, np.nan), pd.NaT

def detect_veg2bare_station(s_vhvv, t_bare2veg, soglia_bare=0.5):
    '''
    Restituisce l'indice t della prima data di suolo nudo dopo il ciclo colturale
    '''

    vals = s_vhvv.to_numpy(dtype=float)
    is_bare = vals < soglia_bare            # NaN -> False (vegetato), come nelle mappe
    n = len(vals)

    for t in range(3, n - 2):
        if t > t_bare2veg and not is_bare[t - 2] and not is_bare[t - 1] and is_bare[t] and not is_bare[t + 1]:
            return t
    return pd.NaT

def detect_att2vol_station(mode_vol, t_bare2veg=None):
    """
    Replica di run_dynamic_att2vol_V2 su una serie (una stazione).
    mode_vol:   serie della classe a maggioranza (1 att, 2 vol), ordinata per data
    t_bare2veg: indice t-1 di bare2veg (None = nessun vincolo)
    Restituisce (indici t-1, t-2, t-3) e l'indice t della prima data in volume
    """
    vals = np.asarray(mode_vol, dtype=float)
    is_vol = vals == 2
    n = len(vals)

    # vincolo bare2veg: se richiesto ma mancante, la mappa non trova nulla
    if t_bare2veg is not None and pd.isna(t_bare2veg):
        return (np.nan, np.nan, np.nan), pd.NaT

    for t in range(3, n - 2):
        att2vol = (not is_vol[t - 3] and not is_vol[t - 2] and not is_vol[t - 1]
                   and is_vol[t] and is_vol[t + 1] and is_vol[t + 2])
        if not att2vol:
            continue
        if t_bare2veg is not None and not (t > t_bare2veg):
            continue                        # la transizione deve venire dopo bare2veg
        return (t - 1, t - 2, t - 3), t

    return (np.nan, np.nan, np.nan), pd.NaT

def detect_vol2att_station(mode_vol, t_att2vol=None):
    """
    Replica di run_dynamic_vol2att_V2 su una serie (una stazione).
    mode_vol:  serie della classe a maggioranza (1 att, 2 vol), ordinata per data
    t_att2vol: indice t di att2vol (None = nessun vincolo)
    Restituisce (indici t-1, t-2, t-3) e l'indice t della prima data di nuovo attenuata
    """
    vals = np.asarray(mode_vol, dtype=float)
    is_vol = vals == 2
    n = len(vals)

    # vincolo att2vol: se richiesto ma mancante, la mappa non trova nulla
    if t_att2vol is not None and pd.isna(t_att2vol):
        return (np.nan, np.nan, np.nan), pd.NaT

    for t in range(3, n - 2):
        vol2att = (is_vol[t - 3] and is_vol[t - 2] and is_vol[t - 1]
                   and not is_vol[t] and not is_vol[t + 1] and not is_vol[t + 2])
        if not vol2att:
            continue
        if t_att2vol is not None and not (t > t_att2vol):
            continue                        # la transizione deve venire dopo att2vol
        return (t - 1, t - 2, t - 3), t

    return (np.nan, np.nan, np.nan), pd.NaT
