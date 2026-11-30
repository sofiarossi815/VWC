"""
Media dei pixel in un intorno QUADRATO attorno al centro (centro escluso) e correlazione
tra il pixel centrale originale e il nuovo pixel (nello STESSO pixel, senza lag).

raggio R = semi-lato del quadrato (finestra (2R+1) x (2R+1)):
  R = 1  -> 8 vicini
  R = 2  -> 24 vicini
  R = 3  -> 48 vicini, ecc.

Passare mappe GIA' prive di trend (output di detrend_poly) e con NaN dove non valido.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter


def neighbor_mean(z, raggio=1, min_frac=0.6, keep_mask=True):
    """Ogni pixel = media dei pixel validi del quadrato (2R+1)x(2R+1), centro escluso.
    min_frac: frazione minima di pixel del vicinato che deve essere valida, altrimenti NaN.
    keep_mask: se True i pixel centrali non validi restano NaN."""
    size = 2 * raggio + 1
    n_vicini = size * size - 1

    valid = np.isfinite(z)
    v = np.where(valid, z, 0.0).astype(np.float64)
    vm = valid.astype(np.float64)

    # media mobile * numero di celle = somma sulla finestra; poi si toglie il centro
    s = uniform_filter(v, size=size, mode='constant', cval=0.0) * size * size - v
    n = np.rint(uniform_filter(vm, size=size, mode='constant', cval=0.0) * size * size - vm)

    ok = n >= min_frac * n_vicini
    if keep_mask:
        ok &= valid
    out = np.full(z.shape, np.nan, dtype=np.float32)
    out[ok] = (s[ok] / n[ok]).astype(np.float32)
    return out


def r0_centro_media(z, raggio=1, min_frac=0.6):
    """Correlazione, nello stesso pixel, tra l'originale e la media del quadrato (centro escluso).
    Usa solo i pixel in cui la mappa filtrata e' valida.
    Ritorna un dict: r0, n_pixel, var_originale, var_filtrata, z_f (mappa filtrata)."""
    z_f = neighbor_mean(z, raggio, min_frac)
    m = np.isfinite(z_f)
    o, f = z[m].astype(np.float64), z_f[m].astype(np.float64)
    return {'r0': np.corrcoef(o, f)[0, 1], 'n_pixel': int(m.sum()),
            'var_originale': o.var(), 'var_filtrata': f.var(), 'z_f': z_f}


def r0_per_raggio(z, raggi=(1, 2, 3, 4, 5, 7, 10, 15, 20), res=40, min_frac=0.6):
    """Per ogni raggio calcola r0 (vedi r0_centro_media).
    Serve a scegliere il raggio che da' la correlazione voluta."""
    righe = []
    for R in raggi:
        ris = r0_centro_media(z, R, min_frac)
        righe.append({'raggio_pixel': R, 'lato_pixel': 2 * R + 1, 'raggio_m': R * res,
                      'n_pixel_vicinato': (2 * R + 1) ** 2 - 1,
                      'n_pixel_usati': ris['n_pixel'],
                      'r0': ris['r0'],
                      'var_filtrata/var_originale': ris['var_filtrata'] / ris['var_originale']})
    return pd.DataFrame(righe)


def scegli_raggio(tab, r0_target, tol=0.05):
    """Dalla tabella di r0_per_raggio, il raggio con r0 piu' vicino al valore voluto.
    Avvisa se nessun raggio arriva entro `tol` dal target."""
    i = (tab['r0'] - r0_target).abs().idxmin()
    riga = tab.loc[i]
    if abs(riga['r0'] - r0_target) > tol:
        lo, hi = tab['r0'].min(), tab['r0'].max()
        if r0_target > hi:
            print(f"ATTENZIONE: target {r0_target} sopra il massimo ottenibile (r0 = {hi:.2f}).")
        elif r0_target < lo:
            print(f"ATTENZIONE: target {r0_target} non raggiunto (r0 minimo = {lo:.2f} con "
                  f"raggio {tab.loc[tab['r0'].idxmin(), 'raggio_pixel']} px). Prova raggi piu' grandi.")
        else:
            sopra = tab[tab['r0'] >= r0_target]['raggio_pixel'].max()
            sotto = tab[tab['r0'] < r0_target]['raggio_pixel'].min()
            print(f"ATTENZIONE: nessun raggio entro {tol} dal target {r0_target} "
                  f"(migliore: r0 = {riga['r0']:.2f}). Infittisci i raggi tra {sopra} e {sotto} pixel.")
    return riga


def plot_r0_per_raggio(tab, res=40, titolo=''):
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(tab['raggio_pixel'], tab['r0'], 'o-', ms=6)
    ax.set_xlabel('Raggio del quadrato (pixel)  [lato = 2R+1]')
    ax.set_ylabel('r0 = corr(originale, filtrata)')
    sec = ax.secondary_xaxis('top', functions=(lambda v: v * res, lambda v: v / res))
    sec.set_xlabel('Raggio (m)')
    ax.grid(True, alpha=0.4)
    ax.set_title(titolo)
    plt.tight_layout()
    return fig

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

# ------------------------------- uso -------------------------------
# z_det, trend = detrend_poly(preprocess(curr_map), order=1)     # gia' nel tuo script
#
# tab = r0_per_raggio(z_det, res=RES)                # r0 per vari raggi
# print(tab)
# plot_r0_per_raggio(tab, res=RES); plt.show()
#
# riga = scegli_raggio(tab, r0_target=0.6)           # raggio per la correlazione voluta
# ris = r0_centro_media(z_det, int(riga['raggio_pixel']))
# z_f, r0 = ris['z_f'], ris['r0']                    # mappa filtrata e correlazione
