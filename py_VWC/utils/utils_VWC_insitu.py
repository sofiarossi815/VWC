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


def crop_to_stations(da, stations, n_max, margin_px=2):
    """Ritaglia il raster al bounding box delle stazioni (+ finestra) e lo carica in RAM."""
    st = stations.to_crs(da.rio.crs)
    rx, ry = map(abs, da.rio.resolution())
    k = n_max // 2 + margin_px
    xmin, ymin, xmax, ymax = st.total_bounds
    return da.rio.clip_box(xmin - k*rx, ymin - k*ry, xmax + k*rx, ymax + k*ry).load()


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
Downsampling e smoothing di SSM in situ intorno allorario del passaggio
'''

def downsamp_smooth_SSM_for_RON(stack_vv, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = None,smooth_wind = None, path_plot = 'dir'):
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
        df_insitu = df_insitu.set_index("Datetime").sort_index()
        acq_dt = pd.to_timedelta(acq_time)

        # Downsampling
        df_insitu["SM_resamp"] = df_insitu[["SM_mean"]].resample(downsamp_step, offset=acq_dt).first()
        # Smoothing
        df_insitu["SM_smooth"] = df_insitu["SM_resamp"].rolling(smooth_wind, center=True).mean()

        # ----- Grafico ---------
        fig, ax = plt.subplots(1,1,figsize = [18,6])
        ax.plot(df_insitu.index, df_insitu['SM_mean'].values, label = 'in situ')
        ax.plot(df_insitu.index, df_insitu['SM_smooth'].values, label = 'in situ smoothed')
        ax.set_title(f'SSM in situ {station} downsamp {downsamp_step} e smoothed {smooth_wind} - {RON}')
        ax.legend()
        mean_raw, std_raw = df_insitu["SM_mean"].mean(), df_insitu["SM_mean"].std()
        mean_smo, std_smo = df_insitu["SM_smooth"].mean(), df_insitu["SM_smooth"].std()

        stats_text = (
            f"in situ:          µ = {mean_raw:.3f}, s = {std_raw:.3f}\n"
            f"in situ smoothed: µ = {mean_smo:.3f}, s = {std_smo:.3f}"
        )

        ax.text(
            0.02, 0.97, stats_text,
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=10, family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
        )
        plt.tight_layout()
        fig.savefig(f"{path_plot}/SSM_insitu_{station}_downsamp_{downsamp_step}_smoothed_{smooth_wind}_{RON}.png")

        df_insitu["Datetime"] = df_insitu.index
        pezzi = []
        for t in dates_acq:
            mask = (
                (df_insitu["Datetime"] >= t - delta_neg)
                & (df_insitu["Datetime"] <= t + delta_pos)
                & (df_insitu["Datetime"].dt.normalize() == t.normalize())
            )
            sel = df_insitu.loc[mask].copy()
            #
            print(sel)
            sel["acq_time"] = t
            pezzi.append(sel)

        df_sel = pd.concat(pezzi, ignore_index=True)
        #print(df_sel)
        insitu_sel[station] = df_sel

        # Media per blocco -> una serie indicizzata per data (senza ora), come lo stack
        media = df_sel.groupby("acq_time")["SM_smooth"].mean()
        media.index = media.index.normalize()
        insitu_mean[station] = media.reindex(dates)    # tutte le date dello stack, NaN se mancano dati

    df_insitu_mean = pd.DataFrame(insitu_mean).T      # righe = stazioni, colonne = date
    df_insitu_mean.index.name = "station"
    return df_insitu_mean

'''
Smoothing e downsampling di SSM in situ intorno allorario del passaggio
'''

def smooth_downsamp_SSM_for_RON(stack_vv, dir_insitu, stations, dict_acq_time, RON, hour_pos = 1, hour_neg = 1, downsamp_step = None,smooth_wind = None, path_plot = 'dir'):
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
        df_insitu = df_insitu.set_index("Datetime").sort_index()
        acq_dt = pd.to_timedelta(acq_time)
        # Smoothing
        df_insitu["SM_smooth"] = df_insitu["SM_mean"].rolling(smooth_wind, center=True).mean()
        # Downsampling
        df_insitu["SM_resamp"] = df_insitu[["SM_smooth"]].resample(downsamp_step, offset=acq_dt).first()


        # ----- Grafico ---------
        fig, ax = plt.subplots(1,1,figsize = [18,6])
        ax.plot(df_insitu.index, df_insitu['SM_resamp'].values, label = 'in situ smoothed + resamp')
        ax.plot(df_insitu.index, df_insitu['SM_smooth'].values, label = 'in situ smoothed')
        ax.set_title(f'SSM in situ {station} smoothed {smooth_wind} e downamp {downsamp_step} 12d - {RON}')
        ax.legend()
        mean_raw, std_raw = df_insitu["SM_resamp"].mean(), df_insitu["SM_resamp"].std()
        mean_smo, std_smo = df_insitu["SM_smooth"].mean(), df_insitu["SM_smooth"].std()

        stats_text = (
            f"in situ smoothed + resamp: µ = {mean_raw:.3f}, s = {std_raw:.3f}\n"
            f"in situ smoothed: µ = {mean_smo:.3f}, s = {std_smo:.3f}"
        )

        ax.text(
            0.02, 0.97, stats_text,
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=10, family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
        )
        plt.tight_layout()
        fig.savefig(f"{path_plot}/SSM_insitu_{station}_smoothed_downamp_{downsamp_step}_{smooth_wind}_{RON}.png")

        df_insitu["Datetime"] = df_insitu.index
        pezzi = []
        for t in dates_acq:
            mask = (
                (df_insitu["Datetime"] >= t - delta_neg)
                & (df_insitu["Datetime"] <= t + delta_pos)
                & (df_insitu["Datetime"].dt.normalize() == t.normalize())
            )
            sel = df_insitu.loc[mask].copy()
            #
            print(sel)
            sel["acq_time"] = t
            pezzi.append(sel)

        df_sel = pd.concat(pezzi, ignore_index=True)
        #print(df_sel)
        insitu_sel[station] = df_sel

        # Media per blocco -> una serie indicizzata per data (senza ora), come lo stack
        media = df_sel.groupby("acq_time")["SM_smooth"].mean()
        media.index = media.index.normalize()
        insitu_mean[station] = media.reindex(dates)    # tutte le date dello stack, NaN se mancano dati

    df_insitu_mean = pd.DataFrame(insitu_mean).T      # righe = stazioni, colonne = date
    df_insitu_mean.index.name = "station"
    return df_insitu_mean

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


def plot_diag_station(diag, station, corr=None, panel_corr=None, out_path=None):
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
            ax.plot(d.index, d["VWC_S1"], marker="s", color="k", label="VWC S1")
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
            rb = d["rough_bare2veg"].iloc[0]
            if col == "rough_implied" and pd.notna(rb):
                ax.axhline(rb, color="black", ls="--", label="roughness di riferimento")
                ax.legend(loc="upper right", fontsize=10)

        if corr:
            _testo_corr(ax, corr, panel_corr.get(col, []))
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    handles = [Patch(color=c, alpha=0.35, label=ph) for ph, c in PHASE_COLORS.items()]
    handles.append(Line2D([], [], marker="o", ls="", mfc="none", mec="red", mew=2, label="tau > 1"))
    fig.legend(handles=handles, ncol=4, loc="upper center", fontsize=10)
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
    Restituisce (indici t-1, t-2, t-3) e la data di t-1 = ultima data di suolo nudo.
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
    Replica di run_dynamic_roughness_alpha2 su una serie (una stazione).
    s_vhvv: Series VH/VV indicizzata per data, stesse unità della soglia.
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
    Restituisce t prima data di suolo vegetato dopo il ciclo colturale
    '''

    vals = s_vhvv.to_numpy(dtype=float)
    is_bare = vals < soglia_bare            # NaN -> False (vegetato), come nelle mappe
    n = len(vals)

    for t in range(3, n - 2):
        if t > t_bare2veg and not is_bare[t - 2] and not is_bare[t - 1] and is_bare[t] and not is_bare[t + 1]:
            return t
    return pd.NaT

def detect_veg2bare_station(s_vhvv, t_bare2veg, soglia_bare=0.5):
    '''
    Restituisce t prima data di suolo vegetato dopo il ciclo colturale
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
    s_fracvol:    Series con la frazione di pixel in volume, indicizzata per data
    t_bare2veg: indice t-1 di bare2veg (None = nessun vincolo, come bare2veg=None)
    Restituisce (indici t-1, t-2, t-3) e la data di t prima data di volume
    """

    is_vol = vals == 2


    # vincolo bare2veg: se richiesto ma mancante, la mappa non trova nulla
    if t_bare2veg is not None and pd.isna(t_bare2veg):
        return (np.nan, np.nan, np.nan), pd.NaT

    for t in range(3, n - 2):
        att2vol = (not is_vol[t - 3] and not is_vol[t - 2] and not is_vol[t - 1]
                   and is_vol[t] and is_vol[t + 1] and is_vol[t + 2])
        if not att2vol:
            continue
        if idx_bare2veg is not None and not (t > idx_bare2veg):
            continue                        # la transizione deve venire dopo bare2veg
        return (t - 1, t - 2, t - 3), t

    return (np.nan, np.nan, np.nan), pd.NaT

def detect_vol2att_station(mode_vol, t_att2vol=None):
    """
    Replica di run_dynamic_vol2att_V2 su una serie (una stazione).
    s_fracvol:    Series con la frazione di pixel in volume, indicizzata per data
    idx_bare2veg: indice t-1 di bare2veg (None = nessun vincolo, come bare2veg=None)
    Restituisce (indici t-1, t-2, t-3) e la data di t prima data di suolo attenuato
    """

    is_vol = vals == 2


    # vincolo bare2veg: se richiesto ma mancante, la mappa non trova nulla
    if t_att2vol is not None and pd.isna(t_att2vol):
        return (np.nan, np.nan, np.nan), pd.NaT

    for t in range(3, n - 2):
        vol2att = (is_vol[t - 3] and is_vol[t - 2] and is_vol[t - 1]
                   and not is_vol[t] and not is_vol[t + 1] and not is_vol[t + 2])
        if not att2vol:
            continue
        if idx_bare2veg is not None and not (t > idx_bare2veg):
            continue                        # la transizione deve venire dopo att2vol
        return (t - 1, t - 2, t - 3), t

    return (np.nan, np.nan, np.nan), pd.NaT
