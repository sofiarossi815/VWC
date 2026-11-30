"""
Script temporaneo: serie SSM in situ ORIGINALI (nessuno smoothing, nessun downsampling).

Produce:
  - un grafico d'insieme con un pannello per stazione (stessi assi, stesso colore)
  - un grafico per ogni stazione
Font di assi, etichette, titolo: 20, bold. Un solo colore per tutte le serie.

Uso:  python plot_insitu_raw.py
"""
import os
import re
import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # salva su file senza aprire finestre
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

############################################
# -------------- PARAMETRI -----------------
############################################
DIR_INSITU = "/home/rossi/mnt/ocean/data/insitu_data/calibration/AT_c_temp/"
OUT_DIR    = "/home/rossi/VWC/VWC_from_insitu_data/SSM_insitu_raw/ApulianTav/"

# Stazioni: None = tutti i CSV della cartella; altrimenti es. ["fg01", "sg05"]
STAZIONI   = None
ESCLUSE    = ["fg4", "fg8"]           # confronto senza maiuscole, "_" e zeri iniziali

# Periodo: None = tutto il file
T_START    = "2015-01-01"
T_END      = "2018-12-31"

TIME_COL   = "Datetime"
VAL_COL    = "SM_mean"
YLABEL     = "SSM [m³/m³]"

COLORE     = "#1f5a99"                # unico colore per tutte le serie
FONTSIZE   = 20
NCOLS      = 2                        # colonne di pannelli nel grafico d'insieme
GAP_MAX    = pd.Timedelta(hours=6)    # buchi più lunghi non vengono uniti dalla linea
Y_LIM      = 0.8                     # es. (0, 0.5) per fissare l'asse y; None = automatico

############################################
# ---------------- STILE -------------------
############################################
plt.rcParams.update({
    "font.size": FONTSIZE, "font.weight": "bold",
    "axes.labelsize": FONTSIZE, "axes.labelweight": "bold",
    "axes.titlesize": FONTSIZE, "axes.titleweight": "bold",
    "xtick.labelsize": FONTSIZE, "ytick.labelsize": FONTSIZE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.5,
    "xtick.major.width": 1.5, "ytick.major.width": 1.5,
    "xtick.major.size": 6, "ytick.major.size": 6,
})


def norm_id(s):
    s = re.sub(r"[\s_\-]", "", str(s).lower())
    return re.sub(r"(\D)0+(\d)", r"\1\2", s)


def leggi_serie(path):
    d = pd.read_csv(path)
    mancanti = [c for c in (TIME_COL, VAL_COL) if c not in d.columns]
    if mancanti:
        raise KeyError(f"colonne {mancanti} assenti; disponibili: {list(d.columns)}")
    t = pd.to_datetime(d[TIME_COL])
    if getattr(t.dt, "tz", None) is not None:          # date con fuso -> date semplici
        t = t.dt.tz_localize(None)
    s = pd.Series(pd.to_numeric(d[VAL_COL], errors="coerce").to_numpy(), index=t).sort_index()
    s = s[~s.index.duplicated()]
    if T_START is not None:
        s = s.loc[pd.Timestamp(T_START):]
    if T_END is not None:
        s = s.loc[:pd.Timestamp(T_END) + pd.Timedelta(days=1)]
    return s.dropna()


def spezza_buchi(s):
    """Inserisce un NaN dove manca il dato per più di GAP_MAX, così la linea non attraversa i buchi."""
    if len(s) < 2:
        return s
    salti = s.index.to_series().diff() > GAP_MAX
    if not salti.any():
        return s
    t_nan = s.index[salti.to_numpy()] - pd.Timedelta(seconds=1)
    return pd.concat([s, pd.Series(np.nan, index=t_nan)]).sort_index()


def formatta_date(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.grid(which="major", alpha=0.35, lw=1)
    ax.grid(which="minor", axis="x", alpha=0.15, lw=0.8)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Elenco dei file
    if STAZIONI is None:
        files = sorted(glob.glob(os.path.join(DIR_INSITU, "*.csv")))
    else:
        files = [os.path.join(DIR_INSITU, f"{s}.csv") for s in STAZIONI]
    escl = {norm_id(s) for s in ESCLUSE}

    # Lettura
    serie = {}
    for f in files:
        st = os.path.splitext(os.path.basename(f))[0]
        if norm_id(st) in escl:
            continue
        if not os.path.exists(f):
            print(f"{st}: file non trovato")
            continue
        try:
            s = leggi_serie(f)
        except Exception as err:
            print(f"{st}: saltata ({err})")
            continue
        if len(s):
            serie[st] = s
            print(f"{st}: {len(s)} misure, {s.index.min():%Y-%m-%d} -> {s.index.max():%Y-%m-%d}")
        else:
            print(f"{st}: nessuna misura nel periodo")

    if not serie:
        print("Nessuna serie da disegnare")
        return

    periodo = f"{T_START or 'inizio'}_{T_END or 'fine'}"
    t0 = pd.Timestamp(T_START) if T_START else min(s.index.min() for s in serie.values())
    t1 = pd.Timestamp(T_END) if T_END else max(s.index.max() for s in serie.values())
    if Y_LIM is not None:
        ylim = Y_LIM
    else:
        lo = min(s.min() for s in serie.values())
        hi = max(s.max() for s in serie.values())
        pad = 0.05 * (hi - lo) if hi > lo else 0.01
        ylim = (lo - pad, hi + pad)

    # ---------- Grafico d'insieme: un pannello per stazione ----------
    n = len(serie)
    nrows = -(-n // NCOLS)
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(12 * NCOLS, 3.2 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (st, s) in zip(axes.flat, serie.items()):
        s_p = spezza_buchi(s)
        ax.plot(s_p.index, s_p.values, lw=1.2, color=COLORE)
        ax.set_title(st, loc="left", pad=6)          # nome sopra il pannello: non copre i dati
        ax.set_xlim(t0, t1)
        ax.set_ylim(ylim)
        formatta_date(ax)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    # etichette delle date sull'ultima riga visibile di ogni colonna
    for c in range(NCOLS):
        col = [axes[r, c] for r in range(nrows) if axes[r, c].get_visible()]
        if col:
            col[-1].tick_params(axis="x", labelbottom=True)
            plt.setp(col[-1].get_xticklabels(), rotation=30, ha="right")
    fig.supylabel(YLABEL, fontsize=FONTSIZE, fontweight="bold")
    fig.suptitle("SSM in situ", fontsize=FONTSIZE + 2, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"SSM_insitu_raw_tutte_{periodo}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvato: {out}")

    # ---------- Una figura per stazione (stessi assi del grafico d'insieme) ----------
    for st, s in serie.items():
        s_p = spezza_buchi(s)
        fig, ax = plt.subplots(figsize=(18, 7))
        ax.plot(s_p.index, s_p.values, lw=1.5, color=COLORE)
        ax.set_xlim(t0, t1)
        ax.set_ylim(ylim)
        formatta_date(ax)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.set_xlabel("Date")
        ax.set_ylabel(YLABEL)
        ax.set_title(f"{st}")
        fig.tight_layout()
        out = os.path.join(OUT_DIR, f"SSM_insitu_raw_{st}_{periodo}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
    print(f"Grafici per stazione salvati in {OUT_DIR}")


if __name__ == "__main__":
    main()
