import os
import re
import sys

# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import *          # get_filtered_data, open_raster, ...


############################################
# ------------- FUNZIONI -------------------
############################################

def preprocess(arr, sigma_is_linear=False):
    """Float32, zeri e valori non finiti -> NaN (unico marcatore di dato non valido).
    Se il backscatter e' lineare lo converte in dB."""
    z = arr.astype(np.float32).copy()
    z[z == 0] = np.nan
    z[~np.isfinite(z)] = np.nan
    if sigma_is_linear:
        z[z <= 0] = np.nan
        z = 10.0 * np.log10(z)
    return z


def detrend_poly(z, order=1, max_pts=300_000, seed=0):
    """Toglie un polinomio 2D di grado `order` (0 = solo la media).
    Ritorna (raster senza trend, trend). I NaN del raster restano NaN."""
    rng = np.random.default_rng(seed)
    valid = np.isfinite(z)

    H, W = z.shape
    y, x = np.linspace(-1, 1, H), np.linspace(-1, 1, W)
    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]

    iy, ix = np.nonzero(valid)
    if iy.size > max_pts:                       # il fit usa un campione di pixel
        s = rng.choice(iy.size, max_pts, replace=False)
        iy, ix = iy[s], ix[s]
    A = np.stack([y[iy] ** i * x[ix] ** j for i, j in terms], axis=1)
    coef = np.linalg.lstsq(A, z[iy, ix].astype(np.float64), rcond=None)[0]

    trend = np.zeros(z.shape, np.float32)       # il trend si costruisce su tutto il raster
    for c, (i, j) in zip(coef, terms):
        trend += (c * y[:, None] ** i * x[None, :] ** j).astype(np.float32)

    return z - trend, trend


def save_trend_figure(z_raw, trend, z_det, title, path, order, show=False):
    """Tre pannelli: raster originale | trend stimato | residuo (raster - trend)."""
    vmin, vmax = np.nanpercentile(z_raw, [2, 98])
    s = np.nanpercentile(np.abs(z_det), 98)
    dtrend = np.nanmax(trend) - np.nanmin(trend)

    fig, axs = plt.subplots(1, 3, figsize=(17, 5.5))
    im0 = axs[0].imshow(z_raw, vmin=vmin, vmax=vmax)
    axs[0].set_title('raster originale')
    im1 = axs[1].imshow(trend, vmin=vmin, vmax=vmax)         # stessa scala dell'originale
    axs[1].set_title(f'trend (ordine {order}), variazione = {dtrend:.3g}')
    im2 = axs[2].imshow(z_det, cmap='RdBu_r', vmin=-s, vmax=s)
    axs[2].set_title('residuo (originale - trend)')
    for ax, im in zip(axs, (im0, im1, im2)):
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xlabel('colonna (pixel)'); ax.set_ylabel('riga (pixel)')
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    #plt.show()
    plt.close(fig)


def autocorrelation_lag(raster, axis, k, min_pairs=1000):
    """Pearson pooled tra pixel a distanza k (in pixel). Ritorna (r, numero di coppie)."""
    if axis == 'x':
        a, b = raster[:, :-k], raster[:, k:]
    elif axis == 'y':
        a, b = raster[:-k, :], raster[k:, :]

    mask = np.isfinite(a) & np.isfinite(b)
    n = int(mask.sum())
    if n < min_pairs:
        return np.nan, n
    r = np.corrcoef(a[mask].astype(np.float64), b[mask].astype(np.float64))[0, 1]
    return r, n


def corr_per_column(raster, k, axis, min_valid=100):
    """Pearson tra la colonna j e la colonna j+k, per ogni j (axis='y': righe)."""
    if axis == 'y':
        raster = raster.T
    a, b = raster[:, :-k], raster[:, k:]
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(axis=0)

    a = np.where(m, a, 0.0).astype(np.float64)   # 0 = solo segnaposto, escluso da m
    b = np.where(m, b, 0.0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        da = np.where(m, a - a.sum(0) / n, 0.0)
        db = np.where(m, b - b.sum(0) / n, 0.0)
        r = (da * db).sum(0) / np.sqrt((da ** 2).sum(0) * (db ** 2).sum(0))
    r[n < min_valid] = np.nan
    return r


def mean_corr(arr, k, axis, min_valid=100):
    """Media (con Fisher) delle correlazioni per colonna/riga. Ritorna (media, std, n. usate)."""
    r = corr_per_column(arr, k, axis, min_valid)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return np.nan, np.nan, 0
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return np.tanh(z.mean()), r.std(), r.size


def curva_pooled(z, axis, lags, min_pairs):
    """Correlazione pooled per tutti i lag. Ritorna (lista di r, lista di n. coppie)."""
    out = [autocorrelation_lag(z, axis, k, min_pairs) for k in lags]
    return [o[0] for o in out], [o[1] for o in out]


def curva_percol(z, axis, lags, min_valid):
    """Media per colonna/riga per tutti i lag. Ritorna (lista di r, lista di n. colonne usate)."""
    out = [mean_corr(z, k, axis, min_valid) for k in lags]
    return [o[0] for o in out], [o[2] for o in out]


def crea_tabella(righe, dates, lags):
    """righe: una lista per ogni data (con un valore per lag) -> DataFrame con la data come indice."""
    idx = pd.to_datetime(pd.Series(dates))
    try:
        idx = idx.dt.tz_localize(None)             # Excel non accetta date con fuso orario
    except (TypeError, AttributeError):
        pass
    return pd.DataFrame(righe, index=pd.Index(idx, name='date'), columns=lags)


def leggi_tabella(path):
    tab = pd.read_excel(path, index_col=0)      # la colonna 'date' torna indice
    tab.columns = tab.columns.astype(int)       # i lag tornano numeri interi
    return tab

############################################
# -------------- PARAMETRI -----------------
############################################

DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

SITO = "ApulianTav"
M_INIZIO = 1
M_FINE = 12
SENS = 'S1'
POL = 'VV'

if SITO == 'ApulianTav':
    RONs = ['A146', 'D124']
    ANNI = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
if SITO == 'Cologne':
    RONs = ['D37', 'A88', 'D139']
    ANNI = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

MASKED = 0              # 0 per file GTC originali, 1 per file gia' mascherati
flag = 'sigma'          # 'alpha' (soil moisture) oppure 'sigma' (backscatter)
only_plots = 1          # 1 se si vogliono solo rifare i plot
SIGMA_IS_LINEAR = True  # solo per flag='sigma': True se il backscatter e' lineare (non dB)

RES = 40                # dimensione pixel [m]
CROP = None #(slice(1000, 2500), slice(800, 2800))   # None per usare tutto il raster
DETREND_ORDER = 1       # 0 = solo media, 1 = piano, 2 = curvatura
MIN_PAIRS = 1000        # coppie minime per calcolare r (pooled)
MIN_VALID = 100         # righe valide minime per colonna (per-colonna)
SHOW_TREND_FIG = False  # True: mostra anche a schermo l'immagine del trend per ogni data
LAG_FOCUS = 20          # lag massimo (in pixel) del grafico di dettaglio a corto raggio

# lag in pixel: devono essere < meta' della dimensione minore del raster (o del crop)
lags = np.arange(1, 51)
# per un decadimento completo sul raster intero, ad esempio:
# lags = np.unique(np.concatenate([np.arange(1, 26), np.geomspace(25, 1500, 45).astype(int)]))

#Parametri per lo stile dei grafici
stile = {
    'font.weight': 'bold',          # tutto il testo in grassetto (tacche e legenda comprese)
    'axes.labelweight': 'bold',     # etichette degli assi
    'axes.titleweight': 'bold',
    'axes.labelsize': 16,           # etichette degli assi
    'axes.titlesize': 16,
    'xtick.labelsize': 14,          # numeri sugli assi (anche quello secondario in alto)
    'ytick.labelsize': 14,
    'legend.fontsize': 13,
}
plt.rcParams.update(stile)

#########################
# ------ OUTPUT ---------
#########################
dir_out = f'/home/rossi/VWC/{SITO}/autocorrelation_analysis/'
dir_trend = os.path.join(dir_out, 'trend_images')
dir_plots = os.path.join(dir_out, 'plot_images')
os.makedirs(dir_out, exist_ok=True)
os.makedirs(dir_trend, exist_ok=True)
os.makedirs(dir_plots, exist_ok=True)

############################################
# ---------------- ANALISI -----------------
############################################

for ANNO in ANNI:
    print(f"\n\n########## ANNO {ANNO} ##########")

    for RON in RONs:
        print(f"\n----- RON: {RON} -----")

        if only_plots == 0:
            match = re.match(r"([a-zA-Z])(\d+)", RON)
            ORBITA, TRACK = match.group(1), match.group(2)

            df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(
                DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)

            clay_map = open_raster(df_text[df_text['texture_class'] == 'clay']['filepath'].iloc[0])/100
            theta_map = open_raster(df_inc['filepath'].iloc[0])

            if flag == 'alpha':
                df = df_SSM
                lin = False
            elif flag == 'sigma':
                df = df_vv
                lin = SIGMA_IS_LINEAR

            if df.shape[0] == 0:
                print("nessun raster, salto")
                continue

            # Una lista per ogni risultato. Ogni elemento della lista e' una data
            # (a sua volta una lista con un valore per ogni lag).
            pooled_raw_x,  pooled_raw_y  = [], []     # pooled senza togliere il trend
            pooled_detr_x, pooled_detr_y = [], []     # pooled dopo aver tolto il trend
            percol_raw_x,  percol_raw_y  = [], []     # per colonna/riga senza trend
            percol_detr_x, percol_detr_y = [], []     # per colonna/riga dopo il trend
            npairs_x, npairs_y = [], []               # n. coppie usate nel pooled
            ncols_x,  ncols_y  = [], []               # n. colonne/righe usate nel per-colonna
            dates = []

            for t in range(df.shape[0]):
                date = df['date'].iloc[t]
                print(f"  [{t + 1}/{df.shape[0]}] {date}")
                dates.append(date)

                curr_map = open_raster(df['filepath'].iloc[t])
                if flag == 'alpha':
                    curr_map = ssm2alpha2_MIR(curr_map/10000, SENS, 'VV', clay_map, theta_map)

                if CROP is not None:
                    curr_map = curr_map[CROP]

                z_raw = preprocess(curr_map, sigma_is_linear=lin)

                if np.isfinite(z_raw).sum() < 10_000:      # raster quasi vuoto: riga di NaN
                    vuota = [np.nan] * len(lags)
                    for lista in (pooled_raw_x, pooled_raw_y, pooled_detr_x, pooled_detr_y,
                                  percol_raw_x, percol_raw_y, percol_detr_x, percol_detr_y,
                                  npairs_x, npairs_y, ncols_x, ncols_y):
                        lista.append(vuota)
                    continue

                z_det, trend = detrend_poly(z_raw, order=DETREND_ORDER)

                # ---- immagine: raster / trend stimato / residuo ----
                tag = pd.to_datetime(date).strftime('%Y%m%d')
                save_trend_figure(
                    z_raw, trend, z_det,
                    title=f'{SITO} {RON} {tag} ({flag})',
                    path=os.path.join(dir_trend, f'trend_{flag}_{SITO}_{RON}_{tag}.png'),
                    order=DETREND_ORDER, show=SHOW_TREND_FIG)

                # ---- direzione x ----
                r, n = curva_pooled(z_raw, 'x', lags, MIN_PAIRS);  pooled_raw_x.append(r);  npairs_x.append(n)
                r, _ = curva_pooled(z_det, 'x', lags, MIN_PAIRS);  pooled_detr_x.append(r)
                r, n = curva_percol(z_raw, 'x', lags, MIN_VALID);  percol_raw_x.append(r);  ncols_x.append(n)
                r, _ = curva_percol(z_det, 'x', lags, MIN_VALID);  percol_detr_x.append(r)

                # ---- direzione y ----
                r, n = curva_pooled(z_raw, 'y', lags, MIN_PAIRS);  pooled_raw_y.append(r);  npairs_y.append(n)
                r, _ = curva_pooled(z_det, 'y', lags, MIN_PAIRS);  pooled_detr_y.append(r)
                r, n = curva_percol(z_raw, 'y', lags, MIN_VALID);  percol_raw_y.append(r);  ncols_y.append(n)
                r, _ = curva_percol(z_det, 'y', lags, MIN_VALID);  percol_detr_y.append(r)

            # ------------------ DataFrame: uno per ogni risultato ------------------
            df_pooled_raw_x  = crea_tabella(pooled_raw_x,  dates, lags)
            df_pooled_raw_y  = crea_tabella(pooled_raw_y,  dates, lags)
            df_pooled_detr_x = crea_tabella(pooled_detr_x, dates, lags)
            df_pooled_detr_y = crea_tabella(pooled_detr_y, dates, lags)
            df_percol_raw_x  = crea_tabella(percol_raw_x,  dates, lags)
            df_percol_raw_y  = crea_tabella(percol_raw_y,  dates, lags)
            df_percol_detr_x = crea_tabella(percol_detr_x, dates, lags)
            df_percol_detr_y = crea_tabella(percol_detr_y, dates, lags)
            df_npairs_x      = crea_tabella(npairs_x,      dates, lags)
            df_npairs_y      = crea_tabella(npairs_y,      dates, lags)
            df_ncols_x       = crea_tabella(ncols_x,       dates, lags)
            df_ncols_y       = crea_tabella(ncols_y,       dates, lags)

            # ------------------ Excel: un file per ogni risultato ------------------
            base = os.path.join(dir_out, f'autocorr_{flag}_{SITO}_{RON}_{ANNO}')
            df_pooled_raw_x.to_excel(base + '_pooled_raw_x.xlsx')
            df_pooled_raw_y.to_excel(base + '_pooled_raw_y.xlsx')
            df_pooled_detr_x.to_excel(base + '_pooled_detr_x.xlsx')
            df_pooled_detr_y.to_excel(base + '_pooled_detr_y.xlsx')
            df_percol_raw_x.to_excel(base + '_percol_raw_x.xlsx')
            df_percol_raw_y.to_excel(base + '_percol_raw_y.xlsx')
            df_percol_detr_x.to_excel(base + '_percol_detr_x.xlsx')
            df_percol_detr_y.to_excel(base + '_percol_detr_y.xlsx')
            df_npairs_x.to_excel(base + '_npairs_x.xlsx')
            df_npairs_y.to_excel(base + '_npairs_y.xlsx')
            df_ncols_x.to_excel(base + '_ncols_x.xlsx')
            df_ncols_y.to_excel(base + '_ncols_y.xlsx')
            print(f"  salvati i file Excel in {dir_out}")

            pd.DataFrame({'lag_pixel': lags, 'dist_m': lags * RES}).to_excel(
                os.path.join(dir_out, 'lags.xlsx'), index=False)

        if only_plots == 1 or only_plots == 0:
            # ---------------- Legge i file nel caso in cui si vogliano fare solo i grafici -----
            base = os.path.join(dir_out, f'autocorr_{flag}_{SITO}_{RON}_{ANNO}')
            df_pooled_raw_x = leggi_tabella(base + '_pooled_raw_x.xlsx')
            df_pooled_raw_y = leggi_tabella(base + '_pooled_raw_y.xlsx')
            df_pooled_detr_x = leggi_tabella(base + '_pooled_detr_x.xlsx')
            df_pooled_detr_y = leggi_tabella(base + '_pooled_detr_y.xlsx')
            df_percol_raw_x = leggi_tabella(base + '_percol_raw_x.xlsx')
            df_percol_raw_y = leggi_tabella(base + '_percol_raw_y.xlsx')
            df_percol_detr_x = leggi_tabella(base + '_percol_detr_x.xlsx')
            df_percol_detr_y = leggi_tabella(base + '_percol_detr_y.xlsx')
            df_npairs_x = leggi_tabella(base + '_npairs_x.xlsx')
            df_npairs_y = leggi_tabella(base + '_npairs_y.xlsx')
            df_ncols_x = leggi_tabella(base + '_ncols_x.xlsx')
            df_ncols_y = leggi_tabella(base + '_ncols_y.xlsx')
            print(f"  importati i file Excel in {dir_out}")
            lags = df_pooled_raw_x.columns.values
            # ------------------ Grafico di confronto (media e std sulle date) ------------------
            # (etichetta, colore, stile linea, tabella)
            confronto_x = [('pooled, senza trend',          'C0', '-',  df_pooled_raw_x),
                           ('pooled, con trend tolto',      'C1', '-',  df_pooled_detr_x),
                           ('per colonna, senza trend',     'C2', '--', df_percol_raw_x),
                           ('per colonna, con trend tolto', 'C3', '--', df_percol_detr_x)]
            confronto_y = [('pooled, senza trend',          'C0', '-',  df_pooled_raw_y),
                           ('pooled, con trend tolto',      'C1', '-',  df_pooled_detr_y),
                           ('per riga, senza trend',        'C2', '--', df_percol_raw_y),
                           ('per riga, con trend tolto',    'C3', '--', df_percol_detr_y)]

            confronto_simp = [('pooled x',          'C0', '-',  df_pooled_raw_x),
                                ('per colonna x',     'C1', '--', df_percol_raw_x),
                                ('pooled y',          'C2', '-',  df_pooled_raw_y),
                                ('per riga y',        'C3', '--', df_percol_raw_y)]

            fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
            for ax, confronto, titolo in zip(axs, (confronto_x, confronto_y),
                                         ('direzione x (colonne)', 'direzione y (righe)')):
                for label, col, ls, tab in confronto:
                    mu, sd = tab.mean(axis=0).values, tab.std(axis=0).values
                    ax.plot(lags * RES, mu, color=col, ls=ls, lw=2, label=label)
                    ax.fill_between(lags * RES, mu - sd, mu + sd, color=col, alpha=0.12)
                ax.set_ylim([0.1, 1])
                ax.axhline(1 / np.e, ls=':', color='gray')
                ax.set_title(titolo)
                ax.set_xlabel('Distanza (m)')

                # asse in alto con il lag in pixel (conversione m <-> pixel)
                sec = ax.secondary_xaxis('top', functions=(lambda v: v / RES, lambda v: v * RES))
                sec.set_xlabel('Lag (pixel)')

                ax.legend()
            axs[0].set_ylabel('Correlazione')
            fig.suptitle(f'{SITO} {RON} {ANNO} ({flag}) - media e std sulle date, detrend ordine {DETREND_ORDER}')
            plt.tight_layout()
            fig.savefig(os.path.join(dir_plots, f'autocorr_confronto_{flag}_{SITO}_{RON}_{ANNO}.png'), dpi=150)

            # ------------------ Grafico confronto lungo x e y senza eliminazione del trend ------------------
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            for label, col, ls, tab in confronto_simp:
                mu, sd = tab.mean(axis=0).values, tab.std(axis=0).values
                ax.plot(lags * RES, mu, color=col, ls=ls, lw=2, label=label)
                ax.fill_between(lags * RES, mu - sd, mu + sd, color=col, alpha=0.12)
                ax.axhline(1 / np.e, ls=':', color='gray')
                ax.set_ylim([0.1, 1])

                ax.set_xlabel('Distanza (m)')

                # asse in alto con il lag in pixel (conversione m <-> pixel)
                sec = ax.secondary_xaxis('top', functions=(lambda v: v / RES, lambda v: v * RES))
                sec.set_xlabel('Lag (pixel)')

                ax.legend()
            ax.set_ylabel('Correlazione')
            fig.suptitle(f'{SITO} {RON} {ANNO} ({flag}) - media e std sulle date')
            plt.tight_layout()
            fig.savefig(os.path.join(dir_plots, f'autocorr_confronto_x_y_{flag}_{SITO}_{RON}_{ANNO}.png'), dpi=150)

            # ------------------ Grafico di dettaglio sui lag bassi ------------------
            sel = lags <= LAG_FOCUS
            lags_f = lags[sel]
            fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
            for ax, confronto, titolo in zip(axs, (confronto_x, confronto_y),
                                             ('direzione x (colonne)', 'direzione y (righe)')):
                for label, col, ls, tab in confronto:
                    mu = tab.mean(axis=0).values[sel]
                    sd = tab.std(axis=0).values[sel]
                    ax.plot(lags_f, mu, color=col, ls=ls, lw=1.5, marker='o', ms=5, label=label)
                    ax.fill_between(lags_f, mu - sd, mu + sd, color=col, alpha=0.10)
                    ax.axhline(1 / np.e, ls=':', color='gray')
                    ax.set_ylim([0.1, 1])
                    ax.set_xticks(lags_f)                       # una tacca per ogni lag
                    ax.grid(True, alpha=0.4)
                    ax.set_title(titolo)
                    ax.set_xlabel('Lag (pixel)')
                    sec = ax.secondary_xaxis('top', functions=(lambda v: v * RES, lambda v: v / RES))
                    sec.set_xlabel('Distanza (m)')
                    ax.legend()
            axs[0].set_ylabel('Correlazione')
            fig.suptitle(f'{SITO} {RON} {ANNO} ({flag}) - dettaglio lag 1-{LAG_FOCUS}')
            plt.tight_layout()
            fig.savefig(os.path.join(dir_plots, f'autocorr_focus_{flag}_{SITO}_{RON}_{ANNO}.png'), dpi=150)

            # ------------------ Grafico di dettaglio sui lag bassi confronto tra x e y ------------------
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            for label, col, ls, tab in confronto_simp:
                mu = tab.mean(axis=0).values[sel]
                sd = tab.std(axis=0).values[sel]
                ax.plot(lags_f, mu, color=col, ls=ls, lw=1.5, marker='o', ms=5, label=label)
                ax.fill_between(lags_f, mu - sd, mu + sd, color=col, alpha=0.10)
            ax.axhline(1 / np.e, ls=':', color='gray')
            ax.set_ylim([0.1, 1])
            ax.set_xticks(lags_f)                       # una tacca per ogni lag
            ax.grid(True, alpha=0.4)
            ax.set_xlabel('Lag (pixel)')
            sec = ax.secondary_xaxis('top', functions=(lambda v: v * RES, lambda v: v / RES))
            sec.set_xlabel('Distanza (m)')

            ax.legend()
            ax.set_ylabel('Correlazione')
            fig.suptitle(f'{SITO} {RON} {ANNO} ({flag}) - dettaglio lag 1-{LAG_FOCUS}, detrend ordine {DETREND_ORDER}')
            plt.tight_layout()
            fig.savefig(os.path.join(dir_plots, f'autocorr_focus_x_y_{flag}_{SITO}_{RON}_{ANNO}.png'), dpi=150)
