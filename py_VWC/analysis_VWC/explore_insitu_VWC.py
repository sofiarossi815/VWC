"""
Grafici del VWC stimato da SSM in situ: un grafico per stazione con sovrapposte
le stime ottenute con i diversi tipi di processing della SSM in situ
(ordine smoothing/downsampling, finestra di smoothing, passo di downsampling).

Input: le tabelle riepilogative prodotte da VWC_insitu_downsamp.py
    <BASE_DIR>/riepilogo_<flag>_smooth_<wind>/<SITO>/VWC_insitu_stazioni_*.xlsx
    <BASE_DIR>/riepilogo_<flag>_smooth_<wind>/<SITO>/corr_VHVV_invVV_att_*.xlsx

Il grafico di una stazione viene creato solo se la correlazione VH/VV vs 1/VV
in fase attenuata (stessa stazione, RON e finestra n_pix) supera CORR_SOGLIA.
"""
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


############################################
# -------------- PARAMETERS ----------------
############################################

SITO = "ApulianTav"
ANNO_INIZIO = 2021
BASE_DIR = "/home/rossi/VWC/VWC_from_insitu_data"

CORR_SOGLIA = 0.2                        # grafico solo se correlazione > soglia
CORR_COL    = "pearson_VHVV_1/VV_att"    # oppure "spearman_VHVV_1/VV_att"

# Sottoinsiemi da graficare (None = tutti quelli presenti nelle tabelle)
RON_SEL   = None      # es. ["D37", "A88"]
NPIX_SEL  = None      # es. [3]
BPP_SEL   = None      # es. [0.12]
FLAG_SEL  = None      # es. ["smth+down"]

OUT_DIR = os.path.join(BASE_DIR, "plot_VWC_confronto_smoothing", SITO)

# Stile delle linee: colore = passo di downsampling, tratto = ordine, marker = finestra di smoothing
DOWNSAMP_ORDER = ["12h", "24h", "36h", "48h"]
DOWNSAMP_COLORS = {"12h": "tab:blue", "24h": "tab:orange", "36h": "tab:green", "48h": "tab:red"}
FLAG_STYLES = {"smth+down": "-", "down+smth": "--"}
SMOOTH_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

plt.rcParams.update({
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
})


############################################
# ------------ LETTURA TABELLE -------------
############################################

def leggi_tabelle(nome):
    """Concatena tutte le tabelle <nome>_*.xlsx trovate nelle cartelle riepilogo_* del sito."""
    pattern = os.path.join(BASE_DIR, "riepilogo_*", SITO, f"{nome}_{SITO}_{ANNO_INIZIO}_*.xlsx")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Nessun file trovato: {pattern}")
    print(f"{nome}: {len(files)} file")
    for f in files:
        print("   ", f)
    return pd.concat([pd.read_excel(f) for f in files], ignore_index=True)


def filtra(df, col, valori):
    return df if valori is None else df[df[col].isin(valori)]


# --- VWC: formato largo -> lungo (una riga per stazione/configurazione/data) ---
vwc = leggi_tabelle("VWC_insitu_stazioni")
meta = ["station", "RON", "n_pix", "b_pp", "flag", "smoothing_wind", "downsamp_wind"]
date_cols = [c for c in vwc.columns if c.endswith("_VWC")]
vwc = vwc.drop_duplicates(subset=meta, keep="last")          # stessa configurazione salvata due volte
vwc = (vwc.melt(id_vars=meta, value_vars=date_cols, var_name="time", value_name="VWC")
          .dropna(subset=["VWC"]))
vwc["time"] = pd.to_datetime(vwc["time"].str.replace("_VWC", "", regex=False))
vwc["b_pp"] = vwc["b_pp"].round(4)

for col, sel in [("RON", RON_SEL), ("n_pix", NPIX_SEL), ("b_pp", BPP_SEL), ("flag", FLAG_SEL)]:
    vwc = filtra(vwc, col, sel)

# --- Correlazioni: non dipendono dal processing, una riga per stazione/RON/n_pix ---
corr = (leggi_tabelle("corr_VHVV_invVV_att")
        .drop_duplicates(subset=["station", "RON", "n_pix"])
        .set_index(["station", "RON", "n_pix"]))
if CORR_COL not in corr.columns:
    raise KeyError(f"Colonna {CORR_COL} assente; disponibili: {list(corr.columns)}")


############################################
# ----------------- PLOT -------------------
############################################

smooth_list = sorted(vwc["smoothing_wind"].unique(), key=lambda w: pd.Timedelta(w))
smooth_marker = {w: SMOOTH_MARKERS[i % len(SMOOTH_MARKERS)] for i, w in enumerate(smooth_list)}
flag_list = sorted(vwc["flag"].unique())
down_list = [w for w in DOWNSAMP_ORDER if w in set(vwc["downsamp_wind"])] + \
            sorted(set(vwc["downsamp_wind"]) - set(DOWNSAMP_ORDER))


def legenda(ax):
    """Legenda per attributo (colore, tratto, marker) invece che per singola combinazione."""
    h = [Line2D([], [], color=DOWNSAMP_COLORS.get(w, "grey"), lw=2, label=f"downsamp {w}") for w in down_list]
    h += [Line2D([], [], color="black", ls=FLAG_STYLES.get(f, ":"), label=f) for f in flag_list]
    if len(smooth_list) > 1:
        h += [Line2D([], [], color="black", ls="none", marker=smooth_marker[w], label=f"smooth {w}")
              for w in smooth_list]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10)


esito = []
for (ron, n_pix, bpp, station), g in vwc.groupby(["RON", "n_pix", "b_pp", "station"]):
    r = corr[CORR_COL].get((station, ron, n_pix), float("nan"))
    n_punti = corr["N_punti"].get((station, ron, n_pix), float("nan")) if "N_punti" in corr else float("nan")
    riga = {"station": station, "RON": ron, "n_pix": n_pix, "b_pp": bpp,
            CORR_COL: r, "N_punti": n_punti}

    if pd.isna(r) or r <= CORR_SOGLIA:
        riga["plot"] = f"no (correlazione {r:.2f} <= {CORR_SOGLIA})" if pd.notna(r) else "no (correlazione assente)"
        esito.append(riga)
        continue

    fig, ax = plt.subplots(figsize=(13, 5))
    for (flag, smooth, down), s in g.groupby(["flag", "smoothing_wind", "downsamp_wind"]):
        s = s.sort_values("time")
        ax.plot(s["time"], s["VWC"],
                color=DOWNSAMP_COLORS.get(down, "grey"),
                ls=FLAG_STYLES.get(flag, ":"),
                marker=smooth_marker[smooth], ms=4, lw=1.5, alpha=0.85)

    ax.axhline(0, color="black", lw=1, ls=":", zorder=0)
    ax.set_ylabel("VWC da SSM in situ")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.3)
    ax.set_title(f"{station} - {ron} - {n_pix}x{n_pix} px - bpp {bpp}   "
                 f"(R VH/VV vs 1/VV att = {r:.2f}, n = {n_punti:.0f})")
    legenda(ax)
    plt.tight_layout()

    out_dir = os.path.join(OUT_DIR, ron, f"{n_pix}px_bpp{bpp}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"VWC_insitu_confronto_{station}_{ron}_{n_pix}px_bpp{bpp}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    riga["plot"] = "si"
    esito.append(riga)
    print(f"Salvato: {out_path}")


# --- Riepilogo: quali stazioni sono state graficate e perché le altre no ---
df_esito = pd.DataFrame(esito).sort_values(["RON", "n_pix", "b_pp", "station"])
os.makedirs(OUT_DIR, exist_ok=True)
path_esito = os.path.join(OUT_DIR, f"esito_plot_{SITO}_{ANNO_INIZIO}.xlsx")
df_esito.round(3).to_excel(path_esito, index=False)
print(f"\nGrafici creati: {(df_esito['plot'] == 'si').sum()} su {len(df_esito)}")
print(f"Riepilogo: {path_esito}")
