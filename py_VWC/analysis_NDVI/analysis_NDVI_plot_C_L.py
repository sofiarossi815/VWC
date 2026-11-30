"""
Grafico riepilogativo VH/VV vs NDVI: banda C (Sentinel-1, A146) vs banda L (SAOCOM, AS4).
Usa i CSV cumulati (tutti gli anni) salvati da VHVV_NDVI_fieldscale.py:
    fieldscale_ndvi_{SENS}_bare_th/merged_NDVI_VHVV_allyears_{SENS}_{RON}.csv
Prima di lanciarlo, esegui lo script principale una volta con SENS='S1'
e una volta con SENS='SAO1'.

Produce tre versioni del grafico (scegli quali con PLOT_MODES):
  - 'overlay' : un unico scatter con le due bande sovrapposte (punti piccoli e trasparenti)
  - 'panels'  : due pannelli affiancati con gli stessi assi; in ogni pannello c'è anche
                la retta dell'altra banda, sbiadita, come riferimento
  - 'binned'  : un unico grafico con, per ogni banda, l'area media ± 1 deviazione standard
                di VH/VV per classi di NDVI, più le rette di regressione
R e slope sono sempre calcolati su tutti i punti, non sulle statistiche per classe.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress, pearsonr

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = "ApulianTav"
BASE_DIR = f'/home/rossi/VWC/{SITO}'

# (etichetta breve, etichetta legenda, sensore, RON, colore)
DATASETS = [
    ('C-band', 'C-band (S1 A146)',    'S1',   'A146', '#1f77b4'),  # blu
    ('L-band', 'L-band (SAOCOM AS4)', 'SAO1', 'AS4',  '#d62728'),  # rosso
]

PLOT_MODES = ['overlay', 'panels', 'binned']

# Parametri dei punti: con molti campioni conviene tenerli piccoli e molto trasparenti
POINT_SIZE = 3
POINT_ALPHA = 0.08

# Parametri del grafico 'binned'
BIN_WIDTH = 0.025     # ampiezza delle classi di NDVI
MIN_PER_BIN = 30      # classi con meno campioni non vengono disegnate
# Limiti degli assi del grafico 'binned': None = automatici sull'intervallo dei dati,
# oppure fissali a mano, es. BINNED_XLIM = [0, 1], BINNED_YLIM = [0.05, 0.35]
BINNED_XLIM = None
BINNED_YLIM = None

XLIM = [-0.5, 1]
YLIM = [0, 0.7]

OUT_DIR = f'{BASE_DIR}/summary_C_L_band'
os.makedirs(OUT_DIR, exist_ok=True)


############################################
# --------------- FUNZIONI -----------------
############################################
def load_dataset(sens, ron):
    path = f'{BASE_DIR}/fieldscale_ndvi_{sens}_bare_th/merged_NDVI_VHVV_allyears_{sens}_{ron}.csv'
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} non trovato: lancia prima lo script principale con SENS='{sens}'")
    df = pd.read_csv(path)
    return df[np.isfinite(df['NDVI']) & np.isfinite(df['VHVV'])]


def format_axes(ax, title=None, ylabel=True):
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.set_xlabel('NDVI', fontsize=20, fontweight='bold')
    if ylabel:
        ax.set_ylabel('VH/VV', fontsize=20, fontweight='bold')
    ax.tick_params(labelsize=18)
    ax.grid(True, linestyle='--', alpha=0.5)
    if title:
        ax.set_title(title, fontsize=18, fontweight='bold')


def stats_box(ax, lines, x0=0.03, y0=0.97, step=0.08, fontsize=20):
    """Un riquadro per riga, nel colore della banda corrispondente."""
    for text, color in lines:
        ax.text(x0, y0, text, transform=ax.transAxes, fontsize=fontsize, fontweight='bold',
                va='top', ha='left', color=color,
                bbox=dict(boxstyle='round', facecolor='white', edgecolor=color, alpha=0.9))
        y0 -= step


def plot_regression(ax, d, outline=False, **kw):
    """Retta di regressione tratteggiata; con outline=True disegna prima un contorno
    bianco continuo per staccarla dalla nuvola di punti."""
    x_fit = np.array([d['x'].min(), d['x'].max()])
    y_fit = d['slope'] * x_fit + d['intercept']
    if outline:
        ax.plot(x_fit, y_fit, linestyle='-', color='white', linewidth=kw.get('linewidth', 2.5) + 3)
    ax.plot(x_fit, y_fit, linestyle='--', color=d['color'], **kw)


def stats_line(d):
    return f"{d['short']}:  $R$ = {d['r']:.2f}"


def save(fig, name):
    path = f'{OUT_DIR}/VHVV_NDVI_C_L_band_{SITO}_A146_AS4_{name}.png'
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Salvato: {path}")


############################################
# ------------ CARICAMENTO DATI ------------
############################################
data = []
anni_all = []
for short, label, sens, ron, color in DATASETS:
    df = load_dataset(sens, ron)
    x = df['NDVI'].to_numpy(np.float64)
    y = df['VHVV'].to_numpy(np.float64)
    if len(x) < 2:
        print(f"[SKIP] {label}: campioni insufficienti ({len(x)})")
        continue

    slope, intercept, _, _, _ = linregress(x, y)
    r, p = pearsonr(x, y)
    anni_all += [df['ANNO'].min(), df['ANNO'].max()]
    n_fields = df[['ANNO', 'RASTER_ID']].drop_duplicates().shape[0]
    print(f"{label}: R={r:.3f} (p={p:.2e}), intercept={intercept:.4f}, "
          f"N={len(x)}, campi-anno={n_fields}, anni {df['ANNO'].min()}-{df['ANNO'].max()}")

    data.append(dict(short=short, label=label, color=color, x=x, y=y,
                     slope=slope, intercept=intercept, r=r))

anni = f'{min(anni_all)}-{max(anni_all)}' if anni_all else ''
lines = [(stats_line(d), d['color']) for d in data]


############################################
# --------------- OVERLAY ------------------
############################################
if 'overlay' in PLOT_MODES:
    fig, ax = plt.subplots(figsize=(8, 7))
    # la banda con più punti va sotto, così l'altra resta visibile
    for d in sorted(data, key=lambda d: -len(d['x'])):
        ax.scatter(d['x'], d['y'], s=POINT_SIZE, alpha=POINT_ALPHA, color=d['color'],
                   edgecolors='none', label=d['label'], rasterized=True)
    for d in data:
        plot_regression(ax, d, outline=True, linewidth=2.5)
    stats_box(ax, lines)
    format_axes(ax, f'VH/VV vs NDVI - C vs L band ({anni})')
    leg = ax.legend(loc='lower right', fontsize=14, prop={'weight': 'bold', 'size': 20}, framealpha=0.9)
    for h in leg.legend_handles:
        h.set_alpha(1)
    plt.tight_layout()
    save(fig, 'overlay')


############################################
# ---------------- PANELS ------------------
############################################
if 'panels' in PLOT_MODES:
    fig, axes = plt.subplots(1, len(data), figsize=(7 * len(data), 7), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, data):
        ax.scatter(d['x'], d['y'], s=POINT_SIZE, alpha=POINT_ALPHA * 2, color=d['color'],
                   edgecolors='none', rasterized=True)
        # retta dell'altra banda, sbiadita, come riferimento
        for other in data:
            if other is not d:
                plot_regression(ax, other, linewidth=2, alpha=0.5)
        plot_regression(ax, d, outline=True, linewidth=2.5)
        stats_box(ax, [(stats_line(d), d['color'])])
        format_axes(ax, d['label'], ylabel=(ax is axes[0]))
    fig.suptitle(f'VH/VV vs NDVI ({anni})', fontsize=20, fontweight='bold')
    plt.tight_layout()
    save(fig, 'panels')


############################################
# ---------------- BINNED ------------------
############################################
if 'binned' in PLOT_MODES:
    fig, ax = plt.subplots(figsize=(8, 7))
    edges = np.arange(XLIM[0], XLIM[1] + BIN_WIDTH, BIN_WIDTH)
    centers = (edges[:-1] + edges[1:]) / 2
    x_used, y_used = [], []
    for d in data:
        idx = np.digitize(d['x'], edges) - 1
        mean, std = (np.full(len(centers), np.nan) for _ in range(2))
        for i in range(len(centers)):
            yi = d['y'][idx == i]
            if len(yi) >= MIN_PER_BIN:
                mean[i], std[i] = yi.mean(), yi.std()
        lo, hi = mean - 2*std, mean + 2*std
        ok = np.isfinite(mean)
        if not ok.any():
            print(f"[SKIP] {d['label']}: nessuna classe con almeno {MIN_PER_BIN} campioni")
            continue
        # area media ± 1 std per classe di NDVI
        ax.fill_between(centers, lo, hi, color=d['color'], alpha=0.25, linewidth=0,
                        label=f"{d['label']} \n- mean ± 2 std")

        # retta di regressione limitata all'intervallo delle classi disegnate
        x_fit = np.array([centers[ok].min(), centers[ok].max()])
        ax.plot(x_fit, d['slope'] * x_fit + d['intercept'], linestyle='--',
                color=d['color'], linewidth=2.5)

        x_used += [edges[:-1][ok].min(), edges[1:][ok].max()]
        y_used += [np.nanmin(lo), np.nanmax(hi),
                   *(d['slope'] * x_fit + d['intercept'])]

    format_axes(ax, f'VH/VV vs NDVI - C vs L band ({anni})')

    # assi accorciati sui dati: margine del 5% in x, e in y spazio extra in alto
    # per i riquadri delle statistiche e in basso per la legenda
    if BINNED_XLIM is not None:
        ax.set_xlim(BINNED_XLIM)
    elif x_used:
        x0, x1 = min(x_used), max(x_used)
        ax.set_xlim(x0 - 0.05 * (x1 - x0), x1 + 0.05 * (x1 - x0))
    if BINNED_YLIM is not None:
        ax.set_ylim(BINNED_YLIM)
    elif y_used:
        y0, y1 = min(y_used), max(y_used)
        h = y1 - y0
        ax.set_ylim(max(0, y0 - 0.30 * h), y1 + 0.40 * h)

    stats_box(ax, lines)
    ax.legend(loc='lower right', prop={'weight': 'bold', 'size': 12},)
    plt.tight_layout()
    save(fig, 'binned')
