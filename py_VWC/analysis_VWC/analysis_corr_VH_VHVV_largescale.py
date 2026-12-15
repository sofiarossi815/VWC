"""
Test a larga scala: la correlazione tra VH e VH/VV dopo il bare2veg separa le colture a volume
(barbabietola a Rur, pomodoro al Tavoliere) dai cereali? Solo analisi, l'algoritmo non cambia.

Idea da verificare: correlazione buona -> coltura di volume; correlazione scarsa -> suolo attenuato.
Controllo: correlazione VH/VV vs VV, perché VH/VV contiene VV (a denominatore) e le due serie sono in parte
correlate per costruzione.

Scelte (concordate):
  - per pixel, Pearson in dB, r con segno;
  - finestre dal bare2veg (FINESTRE): 60 e 180 giorni (date d con bare2veg <= d <= bare2veg + giorni) e
    'fino al veg2bare'; tutte troncate al veg2bare V18 dello stesso ciclo (d < veg2bare: il veg2bare è il primo
    frame di suolo nudo); per 'fino al veg2bare' i pixel senza veg2bare non sono valutati;
  - almeno MIN_FRAME frame con VV e VH validi nella finestra, altrimenti pixel "non valutabile";
  - bare2veg dalle mappe V18 (DOY), cicli 1 e 2;
  - tutti gli anni e orbite; Cologne: barbabietola vs Winter soft wheat, Spring soft wheat, Winter barley;
    Tavoliere: pomodoro vs Winter cereals.
Scelte tecniche:
  - asse dei tempi: date del VV da agosto anno-1 a dicembre anno (il bare2veg del grano è spesso in ott-nov
    dell'anno prima); VV o VH = 0 (scena non coperta) -> NaN;
  - si tiene un bare2veg solo se cade nell'anno colturale della carta (1 set anno-1 .. 31 ago anno): un bare2veg
    autunnale del ciclo 2 appartiene alla coltura successiva; e solo se la finestra (dopo il troncamento) è tutta
    dentro l'asse.
Uscite in /home/rossi/VWC/{SITO}/corr_VH_VHVV_V18/: r per pixel-ciclo (csv.gz), figura dei boxplot,
tabella con AUC e quote sopra soglia.

    python analysis_corr_VH_VHVV_largescale.py Cologne
    python analysis_corr_VH_VHVV_largescale.py ApulianTav
    python analysis_corr_VH_VHVV_largescale.py Cologne ROC     # solo figure e tabelle dai risultati salvati
"""
import os
import sys
import textwrap
import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, '/home/rossi/VWC/py_VWC/utils')
from utils_SQLite_quaries import get_filtered_data   # stessa query di main_VWC_V11


def concat_and_dedup(df_prec=None, df_curr=None):
    """Copia di utils.concat_and_dedup (utils.py importa moduli non necessari qui): primo file per data."""
    df = pd.concat([df_prec, df_curr], ignore_index=True) if df_prec is not None else df_curr
    return df.drop_duplicates(subset=['date'], keep='first').sort_values('date').reset_index(drop=True)

############################################
# -------------- PARAMETERS ----------------
############################################
DB = '/home/rossi/PySQLite/sentinel1_metadata.db'
SITO = sys.argv[1] if len(sys.argv) > 1 else 'Cologne'
V = 18
# nome -> giorni dal bare2veg (None = fino al veg2bare); etichetta per titoli
FINESTRE = {'60gg': 60, '180gg': 180, 'v2b': None}
ETICHETTA_FIN = {'60gg': 'nei 60 giorni dopo il bare2veg', '180gg': 'nei 180 giorni dopo il bare2veg',
                 'v2b': 'dal bare2veg al veg2bare'}
MIN_FRAME = 5
SOGLIE_R = [0.3, 0.5, 0.7]
DR = '/home/rossi/mnt/hav/soil/work/data_SR'
CFG = {
    'Cologne': dict(ANNI=[2021, 2022, 2023, 2024, 2025], RONS=['D37', 'A88', 'D139', 'A15'],
                    VOLUME='Sugar beet',
                    COLTURE={'Sugar beet': 'barbabietola', 'Winter soft wheat': 'grano tenero inv.',
                             'Spring soft wheat': 'grano tenero prim.', 'Winter barley': 'orzo inv.'},
                    LUOGO='Rur'),
    'ApulianTav': dict(ANNI=list(range(2017, 2026)), RONS=['D124', 'A146', 'A44'],
                       VOLUME='Tomato',
                       COLTURE={'Tomato': 'pomodoro', 'Winter cereals': 'cereali vernini'},
                       LUOGO='Tavoliere'),
}
globals().update(CFG[SITO])
CEREALI = [c for c in COLTURE if c != VOLUME]
MAPS = f'{DR}/VWC/roughness_V{V}/{SITO}/mappe_per_VWC_{{a}}_S1_{{r}}/mappa_{{m}}_DOY_{SITO}_10_{{c}}.tif'
LU_SHP = f'{DR}/{SITO}/shapefiles/landuse_upd_{{a}}.shp'
LU_TIF = f'{DR}/{SITO}/rasters/landuse_upd_{{a}}.tif'
OUT = f'/home/rossi/VWC/{SITO}/corr_VH_VHVV_V{V}'
os.makedirs(OUT, exist_ok=True)

FS = 17
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600']   # ordine fisso: coltura di volume per prima


############################################
# ------------- LETTURA DATI ---------------
############################################
def pixel_colture(anno):
    shp = gpd.read_file(LU_SHP.format(a=anno), ignore_geometry=True)
    mancanti = [c for c in COLTURE if not (shp['CROP'] == c).any()]
    if mancanti:
        print(f'  {anno}: colture assenti nella carta: {mancanti}')
    shp = shp[shp['CROP'].isin(COLTURE)]
    crop_by_id = dict(zip(shp['RASTER_ID'].astype(int), shp['CROP']))
    with rasterio.open(LU_TIF.format(a=anno)) as r:
        lu = r.read(1)
        tr, shape = r.transform, r.shape
    flat = np.flatnonzero(np.isin(lu, list(crop_by_id)))
    rid = lu.ravel()[flat]
    crop = np.array([crop_by_id[i] for i in rid])
    return flat, rid, crop, tr, shape


def lettore(flat, tr, shape):
    """Lettura sui pixel della carta colturale; griglie spostate (A15) lette con finestra boundless."""
    def leggi(f, fill=0):
        with rasterio.open(f) as r:
            if r.shape == shape and r.transform.almost_equals(tr, precision=1e-7):
                a = r.read(1)
            else:
                if abs(r.res[0] - tr.a) > 1e-9 or abs(r.res[1] + tr.e) > 1e-9:
                    raise ValueError(f'risoluzione diversa dalla carta colturale: {f}')
                c0 = round((tr.c - r.transform.c) / tr.a)
                r0 = round((tr.f - r.transform.f) / tr.e)
                a = r.read(1, window=rasterio.windows.Window(c0, r0, shape[1], shape[0]),
                           boundless=True, fill_value=fill)
            return a.ravel()[flat].astype(np.float32)
    return leggi


def doy_a_data(doy, anno):
    d = np.full(doy.shape, np.datetime64('NaT'), dtype='datetime64[D]')
    ok = np.isfinite(doy) & (doy != -9999)
    d[ok] = np.datetime64(f'{anno - 1}-12-31') + doy[ok].astype(int)
    return d


def carica(anno, ron):
    """Stack (T, N) di VV e VH in dB sui pixel delle colture (asse ago anno-1 .. dic anno) e bare2veg per ciclo."""
    cache = f'{OUT}/dati_{anno}_{ron}.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    o, t = ron[0], ron[1:]
    flat, rid, crop, tr, shape = pixel_colture(anno)
    leggi = lettore(flat, tr, shape)
    df_vv, df_vh, *_ = get_filtered_data(DB, SITO, anno, 1, 12, o, t, 0, 'S1')
    df_vv_p, df_vh_p, *_ = get_filtered_data(DB, SITO, anno - 1, 8, 12, o, t, 0, 'S1')
    vv = concat_and_dedup(df_vv_p, df_vv).set_index('date')['filepath']
    vh = concat_and_dedup(df_vh_p, df_vh).set_index('date')['filepath']
    vv.index = pd.to_datetime(vv.index.astype(str)); vh.index = pd.to_datetime(vh.index.astype(str))
    date = vv.index.values.astype('datetime64[D]')
    T, N = len(date), len(flat)
    VV = np.full((T, N), np.nan, np.float32)
    VH = np.full((T, N), np.nan, np.float32)
    for i, d in enumerate(vv.index):
        a = leggi(vv[d], fill=0)
        VV[i] = np.where(a > 0, 10 * np.log10(np.where(a > 0, a, 1)), np.nan)
        if d in vh.index:
            a = leggi(vh[d], fill=0)
            VH[i] = np.where(a > 0, 10 * np.log10(np.where(a > 0, a, 1)), np.nan)
    out = dict(date=date, rid=rid, crop=crop, VV=VV, VH=VH)
    for c in ['cycle1', 'cycle2']:
        f = MAPS.format(a=anno, r=ron, m='bare2veg', c=c)
        out[f'bare2veg_{c}'] = doy_a_data(leggi(f, fill=-9999), anno) if os.path.exists(f) else \
            np.full(N, np.datetime64('NaT'), dtype='datetime64[D]')
    np.savez_compressed(cache, **out)
    print(f'letto {anno} {ron}: {T} date, {N} pixel')
    return out


def carica_veg2bare(anno, ron):
    """veg2bare V18 per ciclo sugli stessi pixel di carica (cache separata, la cache degli stack resta valida)."""
    cache = f'{OUT}/veg2bare_{anno}_{ron}.npz'
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    flat, rid, crop, tr, shape = pixel_colture(anno)
    leggi = lettore(flat, tr, shape)
    out = {}
    for c in ['cycle1', 'cycle2']:
        f = MAPS.format(a=anno, r=ron, m='veg2bare', c=c)
        out[f'veg2bare_{c}'] = doy_a_data(leggi(f, fill=-9999), anno) if os.path.exists(f) else \
            np.full(len(flat), np.datetime64('NaT'), dtype='datetime64[D]')
    np.savez_compressed(cache, **out)
    return out


############################################
# -------------- CORRELAZIONE --------------
############################################
def pearson_mascherato(x, y, m):
    """Pearson per colonna su (T, N) usando solo le righe con m True; restituisce r e n."""
    n = m.sum(0).astype(np.float64)
    x = np.where(m, x, 0).astype(np.float64)
    y = np.where(m, y, 0).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        mx, my = x.sum(0) / n, y.sum(0) / n
        cov = (x * y).sum(0) / n - mx * my
        vx = (x * x).sum(0) / n - mx ** 2
        vy = (y * y).sum(0) / n - my ** 2
        r = cov / np.sqrt(vx * vy)
    r[(n < MIN_FRAME) | (vx <= 1e-12) | (vy <= 1e-12)] = np.nan
    return r, n


def analizza(anno, ron):
    d = carica(anno, ron)
    v2b_all = carica_veg2bare(anno, ron)
    date, VV, VH = d['date'], d['VV'], d['VH']
    if len(v2b_all['veg2bare_cycle1']) != len(d['rid']):
        raise ValueError('veg2bare e stack con pixel diversi')
    VHVV = VH - VV
    valido = np.isfinite(VV) & np.isfinite(VH)
    inizio_anno = np.datetime64(f'{anno - 1}-09-01')
    fine_anno = np.datetime64(f'{anno}-08-31')
    righe = []
    for c in ['cycle1', 'cycle2']:
        b2v, v2b = d[f'bare2veg_{c}'], v2b_all[f'veg2bare_{c}']
        ok = ~np.isnat(b2v)
        nell_anno = ok & (b2v >= inizio_anno) & (b2v <= fine_anno) & (b2v >= date[0])
        sel = np.flatnonzero(nell_anno)
        if sel.size == 0:
            continue
        b, v = b2v[sel], v2b[sel]
        ha_v2b = ~np.isnat(v) & (v > b)
        out = dict(anno=anno, RON=ron, ciclo=c, rid=d['rid'][sel], crop=d['crop'][sel], bare2veg=b,
                   veg2bare=np.where(ha_v2b, v, np.datetime64('NaT')))
        msg = []
        for w, gg in FINESTRE.items():
            if gg is None:
                fine = np.where(ha_v2b, v - 1, np.datetime64('NaT'))           # ultimo giorno prima del veg2bare
                usabile = ha_v2b & (v - 1 <= date[-1])
            else:
                fine = np.where(ha_v2b, np.minimum(b + gg, v - 1), b + gg)
                usabile = fine <= date[-1]
            finestra = (date[:, None] >= b[None, :]) & (date[:, None] <= fine[None, :])
            m = finestra & valido[:, sel] & usabile[None, :]
            r_vhvv, n = pearson_mascherato(VH[:, sel], VHVV[:, sel], m)
            r_vv, _ = pearson_mascherato(VHVV[:, sel], VV[:, sel], m)
            r_vhvv[~usabile] = np.nan; r_vv[~usabile] = np.nan
            out[f'n_frame_{w}'] = n.astype(np.int16)
            out[f'r_VH_VHVV_{w}'] = r_vhvv.astype(np.float32)
            out[f'r_VHVV_VV_{w}'] = r_vv.astype(np.float32)
            msg.append(f'{w} {np.isfinite(r_vhvv).sum()}')
        righe.append(pd.DataFrame(out))
        print(f'  {anno} {ron} {c}: {ok.sum()} b2v, {sel.size} nell\'anno colturale, {ha_v2b.sum()} con veg2bare; '
              f'valutabili: ' + ', '.join(msg))
    return pd.concat(righe, ignore_index=True) if righe else None


def vista(df, w):
    """Colonne della finestra w rinominate in r_VH_VHVV / r_VHVV_VV / n_frame (per tabelle e figure)."""
    return df.rename(columns={f'{k}_{w}': k for k in ['r_VH_VHVV', 'r_VHVV_VV', 'n_frame']})


############################################
# --------------- STATISTICHE --------------
############################################
def auc(pos, neg):
    """AUC = P(r_volume > r_cereale) (Mann-Whitney), 0.5 = nessuna separazione."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    v = np.concatenate([pos, neg])
    rk = pd.Series(v).rank().values
    return (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def riepilogo(df, chiavi):
    righe = []
    for k, g in df.groupby(chiavi):
        k = k if isinstance(k, tuple) else (k,)
        base = dict(zip(chiavi, k))
        for var in ['r_VH_VHVV', 'r_VHVV_VV']:
            pos = g.loc[g['crop'] == VOLUME, var].values
            for cr in COLTURE:
                x = g.loc[g['crop'] == cr, var].values
                if len(x) == 0:
                    continue
                riga = dict(base, variabile=var, coltura=cr, n_pixel_ciclo=len(x),
                            quota_valutabili=round(float(np.isfinite(x).mean()), 3),
                            r_mediana=round(float(np.nanmedian(x)), 3) if np.isfinite(x).any() else np.nan)
                for s in SOGLIE_R:
                    riga[f'quota_r>={s}'] = round(float(np.mean(x[np.isfinite(x)] >= s)), 3) \
                        if np.isfinite(x).any() else np.nan
                riga[f'AUC_{VOLUME}_vs_coltura'] = round(float(auc(pos, x)), 3) if cr != VOLUME else np.nan
                righe.append(riga)
    return pd.DataFrame(righe)


############################################
# ----------------- FIGURA -----------------
############################################
def figura(df, w):
    rons = [r for r in RONS if (df['RON'] == r).any()]
    colture = [c for c in COLTURE if (df['crop'] == c).any()]
    variabili = [('r_VH_VHVV', 'r(VH, VH/VV)'), ('r_VHVV_VV', 'r(VH/VV, VV) - controllo')]
    fig, axes = plt.subplots(len(rons), 2, figsize=(max(16, 2.2 * len(ANNI) * len(colture) / 2), 4.3 * len(rons)),
                             sharex=True, sharey=True, squeeze=False)
    wb = 0.8 / len(colture)
    for i, ron in enumerate(rons):
        for j, (var, tit) in enumerate(variabili):
            ax = axes[i, j]
            for k, cr in enumerate(colture):
                dati, pos = [], []
                for a_i, anno in enumerate(ANNI):
                    x = df.loc[(df['RON'] == ron) & (df['anno'] == anno) & (df['crop'] == cr), var].values
                    x = x[np.isfinite(x)]
                    if len(x) >= 20:
                        dati.append(x); pos.append(a_i - 0.4 + wb * (k + 0.5))
                if dati:
                    bp = ax.boxplot(dati, positions=pos, widths=wb * 0.85, patch_artist=True, showfliers=False,
                                    whis=(5, 95), medianprops=dict(color='white', lw=2))
                    for p in bp['boxes']:
                        p.set(facecolor=PALETTE[k], edgecolor=PALETTE[k])
                    for el in bp['whiskers'] + bp['caps']:
                        el.set(color=PALETTE[k], lw=1.2)
            ax.axhline(0, color=TXT2, lw=0.8)
            ax.set_ylim(-1.02, 1.02)
            ax.set_xticks(range(len(ANNI)))
            ax.set_xticklabels([str(a) for a in ANNI])
            ax.grid(True, axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
            for s_ in ['top', 'right']:
                ax.spines[s_].set_visible(False)
            ax.tick_params(colors=TXT2, labelsize=FS - 3)
            if i == 0:
                ax.set_title(tit, color=TXT, fontsize=FS + 1, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{ron}\nr di Pearson', color=TXT, fontsize=FS - 1)
    fig.legend([Patch(facecolor=PALETTE[k]) for k in range(len(colture))], [COLTURE[c] for c in colture],
               loc='upper center', ncol=len(colture), frameon=False, fontsize=FS - 1, bbox_to_anchor=(0.5, 0.965),
               labelcolor=TXT)
    fig.suptitle(f'{LUOGO}: correlazione per pixel {ETICHETTA_FIN[w]} (V18), per orbita e anno',
                 fontsize=FS + 3, fontweight='bold', color=TXT, y=1.0)
    testo = (f'Pearson per pixel in dB, finestra {ETICHETTA_FIN[w]} (troncata al veg2bare), almeno {MIN_FRAME} frame '
             f'con VV e VH validi. bare2veg delle mappe V18 (cicli 1 e 2) nell\'anno colturale (1 set anno-1 .. '
             f'31 ago anno). Box: 25-75% dei pixel, linea bianca = mediana, baffi = 5-95%; box solo con almeno 20 '
             f'pixel. VH/VV contiene VV: r(VH/VV, VV) serve da controllo.')
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    larg = fig.get_size_inches()[0]
    fig.text(0.5, 0.005, '\n'.join(textwrap.wrap(testo, int(larg * 72 / (FS - 3) / 0.55))), ha='center', va='bottom',
             fontsize=FS - 3, color=TXT2)
    f = f'{OUT}/corr_VH_VHVV_{SITO}_{w}_V{V}.png'
    fig.savefig(f, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvata', f)


SOGLIE_GRIGLIA = np.round(np.arange(1.0, -1.0001, -0.01), 2)   # soglie di r per la ROC (decrescenti)
MARKER_SOGLIA = {0.3: 'o', 0.5: 's', 0.7: '^'}


def roc(pos, neg):
    """Curva ROC per la regola 'r >= soglia -> coltura di volume': FPR (cereale sopra soglia), TPR (volume sopra)."""
    pos, neg = np.sort(pos[np.isfinite(pos)]), np.sort(neg[np.isfinite(neg)])
    tpr = 1 - np.searchsorted(pos, SOGLIE_GRIGLIA, side='left') / len(pos)
    fpr = 1 - np.searchsorted(neg, SOGLIE_GRIGLIA, side='left') / len(neg)
    return np.r_[0, fpr, 1], np.r_[0, tpr, 1]


def figura_roc(df, w):
    """ROC per orbita (tutti gli anni): positivo = coltura di volume, negativo = ciascun cereale."""
    rons = [r for r in RONS if (df['RON'] == r).any()]
    cereali = [c for c in CEREALI if (df['crop'] == c).any()]
    col = {c: PALETTE[k + 1] for k, c in enumerate([c for c in COLTURE if c != VOLUME])}
    variabili = [('r_VH_VHVV', '-', 'r(VH, VH/VV)'), ('r_VHVV_VV', '--', 'r(VH/VV, VV) - controllo')]
    fig, axes = plt.subplots(1, len(rons), figsize=(5.6 * len(rons), 6.4), sharex=True, sharey=True, squeeze=False)
    for j, ron in enumerate(rons):
        ax = axes[0, j]
        g = df[df['RON'] == ron]
        righe_auc = []
        for cr in cereali:
            for var, ls, _ in variabili:
                pos = g.loc[g['crop'] == VOLUME, var].values
                neg = g.loc[g['crop'] == cr, var].values
                if np.isfinite(pos).sum() < 20 or np.isfinite(neg).sum() < 20:
                    continue
                fpr, tpr = roc(pos, neg)
                ax.plot(fpr, tpr, color=col[cr], ls=ls, lw=2.2 if ls == '-' else 1.6)
                if ls == '-':
                    for s, mk in MARKER_SOGLIA.items():
                        k = int(np.flatnonzero(SOGLIE_GRIGLIA == s)[0]) + 1
                        ax.plot(fpr[k], tpr[k], mk, color=col[cr], ms=9, mec='white', mew=1.2)
                righe_auc.append((cr, var, auc(pos, neg)))
        ax.plot([0, 1], [0, 1], color=TXT2, lw=0.8, ls=':')
        testo = []
        for cr in cereali:
            a = {v: x for c, v, x in righe_auc if c == cr}
            if a:
                testo.append(f"{COLTURE[cr]}: {a.get('r_VH_VHVV', np.nan):.2f} / {a.get('r_VHVV_VV', np.nan):.2f}")
        ax.text(0.98, 0.03, 'AUC (r(VH,VH/VV) / controllo)\n' + '\n'.join(testo), transform=ax.transAxes,
                ha='right', va='bottom', fontsize=FS - 5, color=TXT,
                bbox=dict(facecolor='white', edgecolor=GRID, boxstyle='round,pad=0.3'))
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.set_aspect('equal')
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=TXT2, labelsize=FS - 3)
        ax.set_title(ron, color=TXT, fontsize=FS + 1, fontweight='bold')
        ax.set_xlabel(f'quota di pixel del cereale con r >= soglia', color=TXT, fontsize=FS - 3)
        if j == 0:
            ax.set_ylabel(f'quota di pixel di {COLTURE[VOLUME]} con r >= soglia', color=TXT, fontsize=FS - 3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col[c], lw=3) for c in cereali]
    l = [f'{COLTURE[VOLUME]} vs {COLTURE[c]}' for c in cereali]
    h += [Line2D([], [], color=TXT, ls=ls, lw=2) for _, ls, _ in variabili]
    l += [t for *_, t in variabili]
    h += [Line2D([], [], marker=mk, color=TXT2, ls='', ms=9) for mk in MARKER_SOGLIA.values()]
    l += [f'soglia r = {s}' for s in MARKER_SOGLIA]
    fig.legend(h, l, loc='upper center', ncol=min(len(l), 5), frameon=False, fontsize=FS - 3,
               bbox_to_anchor=(0.5, 0.95), labelcolor=TXT)
    fig.suptitle(f'{LUOGO}: curve ROC della regola "r >= soglia -> coltura di volume" ({ETICHETTA_FIN[w]}, tutti gli '
                 f'anni)', fontsize=FS + 2, fontweight='bold', color=TXT, y=1.0)
    testo = (f'Positivi: pixel di {COLTURE[VOLUME]}; negativi: pixel di ciascun cereale (pixel-ciclo con r valutabile, '
             f'anni {ANNI[0]}-{ANNI[-1]} insieme). Soglie di r da 1 a -1 con passo 0.01; diagonale = nessuna '
             f'separazione. Marker sulle curve di r(VH, VH/VV).')
    fig.tight_layout(rect=[0, 0.13, 1, 0.84])
    larg = fig.get_size_inches()[0]
    fig.text(0.5, 0.005, '\n'.join(textwrap.wrap(testo, int(larg * 72 / (FS - 3) / 0.55))), ha='center', va='bottom',
             fontsize=FS - 3, color=TXT2)
    f = f'{OUT}/roc_VH_VHVV_{SITO}_{w}_V{V}.png'
    fig.savefig(f, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvata', f)


############################################
# ------------------ MAIN ------------------
############################################
def uscite(df):
    with pd.ExcelWriter(f'{OUT}/corr_VH_VHVV_riepilogo_{SITO}_V{V}.xlsx') as xw:
        for chiavi, nome in [(['RON'], 'per_orbita'), (['RON', 'anno'], 'per_orbita_anno'),
                             (['RON', 'ciclo'], 'per_orbita_ciclo')]:
            pd.concat([riepilogo(vista(df, w), chiavi).assign(finestra=w) for w in FINESTRE],
                      ignore_index=True).to_excel(xw, sheet_name=nome, index=False)
    for w in FINESTRE:
        figura(vista(df, w), w)
        figura_roc(vista(df, w), w)


if __name__ == '__main__':
    f_csv = f'{OUT}/corr_per_pixel_{SITO}_V{V}.csv.gz'
    if 'ROC' in sys.argv[2:]:       # solo figure e tabelle dai risultati per pixel già salvati
        uscite(pd.read_csv(f_csv))
        sys.exit()
    tutti = []
    for anno in ANNI:
        for ron in RONS:
            try:
                r = analizza(anno, ron)
            except Exception as e:      # dati assenti per orbita/anno: si segnala e si prosegue
                print(f'  {anno} {ron}: saltato ({type(e).__name__}: {e})')
                continue
            if r is not None:
                tutti.append(r)
    df = pd.concat(tutti, ignore_index=True)
    df.to_csv(f_csv, index=False)
    uscite(df)
