"""
Analisi a larga scala per coltura e sito (anni con carta colturale): il comportamento visto su pochi campi
(VH/VV estivo vicino alla soglia suolo nudo, volume frammentato, pochi att2vol, veg2bare anticipato)
è circoscritto o si ripete su tutti i campi della coltura e negli altri anni?
    python analysis_crop_largescale.py Cologne      -> barbabietola a Rur, 2021-2025 (+ riferimenti 2017 ICOS F11, 2019 SARSense)
    python analysis_crop_largescale.py ApulianTav   -> pomodoro al Tavoliere, 2017-2025

1) Ingressi, per campo e per data (mar-ott), dai GTC sulla griglia della carta colturale:
   VH e VV medi (lineare), VH/VV = VH medio / VV medio, % pixel con VH/VV >= SOGLIA_BARE (regola di
   bare2veg/veg2bare), % pixel in classe volume (ScattClass = 2, primo file se la data ha più slice).
   Pixel con VV o VH <= 0 esclusi; un campo-data vale solo se almeno il 50% dei pixel è valido.
   Cache in OUT/serie_campi_{anno}_{RON}.csv.gz.
2) Figura 1: per data, mediana tra i campi (e 25-75%) per anno e orbita (+ eventuali campi di riferimento).
3) Figura 2: distribuzioni per campo degli esiti dell'algoritmo (V18, tabelle flag_per_campo di
   analysis_VWC_tempAp_debug): quota di pixel con att2vol, data mediana di att2vol e di veg2bare, bias VWC SAR - CWC S2.
4) Tabella riepilogativa per anno e orbita (+ riferimenti, + SSM estiva di stazione se disponibile).
Solo analisi: nessuna modifica all'algoritmo.
"""
import os
import sys
import sqlite3
import textwrap
import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

############################################
# -------------- PARAMETERS ----------------
############################################
DB = '/home/rossi/PySQLite/sentinel1_metadata.db'
SITO = sys.argv[1] if len(sys.argv) > 1 else 'Cologne'
V = 18
SOGLIA_BARE_DB = -7.7                       # SOGLIA_BARE di main_VWC_V11 (VH/VV), uguale per tutti i siti
SOGLIA_LIN = 10 ** (SOGLIA_BARE_DB / 10)
MIN_COP = 0.5                               # quota minima di pixel validi per tenere un campo-data
D0, D1 = (3, 1), (10, 31)                   # finestra (mese, giorno)
DR = '/home/rossi/mnt/hav/soil/work/data_SR'
CFG = {
    'Cologne': dict(
        CROP='Sugar beet', COLTURA='Barbabietola', LUOGO='Rur', TAG='barbabietola',
        ANNI=[2021, 2022, 2023, 2024, 2025], RONS=['D37', 'A88', 'D139', 'A15'], bpp=0.12,
        ESTATE=(7, 8), V2B_PRECOCE=(9, 1),
        OUT=f'/home/rossi/VWC/Cologne/sugarbeet_largescale_V{V}',
        REF_DIAG='/home/rossi/VWC/SARSense/diagnosi_barbabietola_{a}_{c}.xlsx',
        REF_VEG='/home/rossi/VWC/SARSense/diagnosi_barbabietola_frazione_vegetata.xlsx',
        REF={'2017 ICOS F11': (2017, ['F11']), '2019 SARSense': (2019, ['F01', 'F04', 'F47'])},
        SSM_STATION='/home/rossi/mnt/ocean/data/insitu_data/calibration/rur_calibration/selhausen.csv'),
    'ApulianTav': dict(
        CROP='Tomato', COLTURA='Pomodoro', LUOGO='Tavoliere', TAG='pomodoro',
        ANNI=list(range(2017, 2026)), RONS=['D124', 'A146', 'A44'], bpp=0.1,
        ESTATE=(7, 8), V2B_PRECOCE=(8, 1),
        OUT=f'/home/rossi/VWC/ApulianTav/tomato_largescale_V{V}',
        REF_DIAG=None, REF_VEG=None, REF={}, SSM_STATION=None),
}
if SITO not in CFG:
    raise ValueError(f'SITO non gestito: {SITO} (scegli tra {list(CFG)})')
globals().update(CFG[SITO])
bpp = CFG[SITO]['bpp']
V2B_DOY = pd.Timestamp(2001, *V2B_PRECOCE).dayofyear    # veg2bare "precoce" se prima di questa data
MESI = ['gen', 'feb', 'mar', 'apr', 'mag', 'giu', 'lug', 'ago', 'set', 'ott', 'nov', 'dic']
EST_LAB = f'{MESI[ESTATE[0] - 1]}_{MESI[ESTATE[-1] - 1]}'                       # es. lug_ago
V2B_LAB = f'{V2B_PRECOCE[1]}_{MESI[V2B_PRECOCE[0] - 1]}'                       # es. 1_set
LU_SHP = f'{DR}/{SITO}/shapefiles/landuse_upd_{{a}}.shp'
LU_TIF = f'{DR}/{SITO}/rasters/landuse_upd_{{a}}.tif'
CROP_FILE = CROP.replace(' ', '_')
FLAG = (f'/home/rossi/VWC/{SITO}/plots_{{a}}_{{r}}_V{V}_S1/stats/'
        f'flag_per_campo_{CROP_FILE}_bpp_{bpp}_merged_{{r}}.xlsx')
os.makedirs(OUT, exist_ok=True)

FS = 17
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
# colore per anno in ordine fisso; oltre 8 anni (o per distinguere l'era S1A+B dal 2022 in poi) la linea
# tratteggiata è la codifica secondaria: anni >= 2022 tratteggiati, colori ripresi dall'inizio della palette
_pre = [a for a in ANNI if a < 2022]
_post = [a for a in ANNI if a >= 2022]
if len(ANNI) <= len(PALETTE):
    COL_ANNO = {a: PALETTE[i] for i, a in enumerate(ANNI)}
else:
    COL_ANNO = {**{a: PALETTE[i] for i, a in enumerate(_pre)},
                **{a: PALETTE[(len(_pre) + i) % len(PALETTE)] for i, a in enumerate(_post)}}
LS_ANNO = {a: ('--' if (a >= 2022 and len(ANNI) > len(PALETTE)) else '-') for a in ANNI}
STILE_REF = {'2017 ICOS F11': dict(color=TXT, ls='-', lw=2.0), '2019 SARSense': dict(color=TXT2, ls='--', lw=2.0)}
_COL_RON = ['#f47230', '#00b894', '#8e5ad8', '#d63a5e']   # come analysis_VWC_multiyear (un colore per orbita)
COL_RON = {r: _COL_RON[i] for i, r in enumerate(RONS)}


############################################
# --------------- ESTRAZIONE ---------------
############################################
def estrai(anno, ron):
    """Serie per campo e per data (cache csv.gz)."""
    cache = f'{OUT}/serie_campi_{anno}_{ron}.csv.gz'
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=['date'])
    shp = gpd.read_file(LU_SHP.format(a=anno), ignore_geometry=True)
    ids = np.sort(shp.loc[shp['CROP'] == CROP, 'RASTER_ID'].astype(int).unique())
    with rasterio.open(LU_TIF.format(a=anno)) as r:
        lu = r.read(1)
        lu_tr, lu_shape = r.transform, r.shape
    flat = np.flatnonzero(np.isin(lu, ids))          # pixel della coltura
    lab = np.searchsorted(ids, lu.ravel()[flat])      # indice compatto del campo
    npix = np.bincount(lab, minlength=len(ids))

    con = sqlite3.connect(DB)
    base = f"site='{SITO}' and orbit='{ron[0]}' and track='{ron[1:]}' and year={anno}"
    fp = {}
    for k, cond in [('vv', "pol='vv' and masked=0"), ('vh', "pol='vh' and masked=0"), ('cl', "pol='vh' and masked=2")]:
        q = pd.read_sql(f"select date, filepath from S1_clipped where {base} and {cond}", con)
        q['date'] = pd.to_datetime(q['date'].astype(str))
        fp[k] = q.drop_duplicates('date').set_index('date')['filepath']
    con.close()

    def leggi(f):
        with rasterio.open(f) as r:
            if r.shape == lu_shape and r.transform.almost_equals(lu_tr, precision=1e-7):
                a = r.read(1)
            else:
                # stessa risoluzione ma estensione diversa (es. A15): finestra della carta colturale,
                # fuori scena = 0 (pixel non valido)
                if abs(r.res[0] - lu_tr.a) > 1e-9 or abs(r.res[1] + lu_tr.e) > 1e-9:
                    raise ValueError(f'risoluzione diversa dalla carta colturale: {f}')
                c0 = round((lu_tr.c - r.transform.c) / lu_tr.a)
                r0 = round((lu_tr.f - r.transform.f) / lu_tr.e)
                win = rasterio.windows.Window(c0, r0, lu_shape[1], lu_shape[0])
                a = r.read(1, window=win, boundless=True, fill_value=0)
            return a.ravel()[flat].astype(float)

    righe = []
    date = sorted(d for d in set(fp['vv'].index) & set(fp['vh'].index)
                  if pd.Timestamp(anno, *D0) <= d <= pd.Timestamp(anno, *D1))
    for d in date:
        v, h = leggi(fp['vv'][d]), leggi(fp['vh'][d])
        ok = (v > 0) & (h > 0) & np.isfinite(v) & np.isfinite(h)
        n_ok = np.bincount(lab[ok], minlength=len(ids))
        s_v = np.bincount(lab[ok], weights=v[ok], minlength=len(ids))
        s_h = np.bincount(lab[ok], weights=h[ok], minlength=len(ids))
        n_veg = np.bincount(lab[ok], weights=(h[ok] / v[ok] >= SOGLIA_LIN), minlength=len(ids))
        if d in fp['cl'].index:
            c = leggi(fp['cl'][d])
            n_vol = np.bincount(lab, weights=(c == 2), minlength=len(ids))
        else:
            n_vol = np.full(len(ids), np.nan)
        cop = n_ok / npix
        tieni = cop >= MIN_COP
        with np.errstate(invalid='ignore', divide='ignore'):
            righe.append(pd.DataFrame(dict(
                RASTER_ID=ids[tieni], date=d, n_pixel=npix[tieni], cop=cop[tieni].round(3),
                VV=(s_v / n_ok)[tieni], VH=(s_h / n_ok)[tieni],
                perc_veg=(100 * n_veg / n_ok)[tieni], perc_vol=(100 * n_vol / npix)[tieni])))
    df = pd.concat(righe, ignore_index=True) if righe else pd.DataFrame()
    df.to_csv(cache, index=False)
    print(f'estratto {anno} {ron}: {len(ids)} campi, {len(date)} date')
    return df


def aggiungi_db(df):
    df = df.copy()
    df['VH_dB'] = 10 * np.log10(df['VH'])
    df['VHVV_dB'] = 10 * np.log10(df['VH'] / df['VV'])
    return df


def mediane(df):
    g = df.groupby('date')
    out = pd.concat({k: g[k].quantile([.25, .5, .75]).unstack() for k in ['VH_dB', 'VHVV_dB', 'perc_veg', 'perc_vol']},
                    axis=1)
    out['n_campi'] = g.size()
    return out


def riferimenti():
    """Serie dei campi di riferimento (diagnosi 2017/2019): media tra i campi per orbita e data."""
    veg = pd.read_excel(REF_VEG, parse_dates=['date']) if REF_VEG and os.path.exists(REF_VEG) else None
    out = {}
    for nome, (a, campi) in REF.items():
        L = []
        for c in campi:
            d = pd.read_excel(REF_DIAG.format(a=a, c=c))
            d['date'] = pd.to_datetime(d['date'])
            d = d[d['cop'] > MIN_COP]
            d = d.assign(VH_lin=10 ** (d['VH'] / 10), VV_lin=10 ** (d['VV'] / 10), perc_vol=100 * d['vol'])
            if veg is not None:
                v = veg[(veg['anno'] == a) & (veg['campo'] == c)][['RON', 'date', 'perc_veg']]
                d = d.merge(v, on=['RON', 'date'], how='left')
            L.append(d)
        d = pd.concat(L)
        g = d.groupby(['RON', 'date'])
        m = g[['VH_lin', 'VV_lin', 'perc_vol'] + (['perc_veg'] if 'perc_veg' in d else [])].mean()
        m['VH_dB'] = 10 * np.log10(m['VH_lin'])
        m['VHVV_dB'] = 10 * np.log10(m['VH_lin'] / m['VV_lin'])
        out[nome] = m.reset_index()
    return out


############################################
# ---------------- FIGURE -----------------
############################################
def a2000(s):
    return pd.to_datetime(s).map(lambda t: t.replace(year=2000))


def stile(ax, ylab, titolo=None):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s_ in ['top', 'right']:
        ax.spines[s_].set_visible(False)
    for s_ in ['left', 'bottom']:
        ax.spines[s_].set_color('#bbbbbb')
    ax.tick_params(colors=TXT2, labelsize=FS - 2)
    ax.set_ylabel(ylab, color=TXT, fontsize=FS - 1)
    if titolo:
        ax.set_title(titolo, color=TXT, fontsize=FS + 1, fontweight='bold')


def etichette_righe(fig, axes, nomi):
    for ax, n in zip(axes[:, 0], nomi):
        pos = ax.get_position()
        fig.text(0.005, pos.y0 + pos.height / 2, n, rotation=90, va='center', ha='left',
                 color=TXT, fontsize=FS + 1, fontweight='bold')


def didascalia(fig, testo):
    fs = FS - 3
    n_car = int(fig.get_figwidth() * 72 / (fs * 0.55))
    fig.text(0.5, 0.005, textwrap.fill(' '.join(testo.split()), width=n_car),
             ha='center', va='bottom', fontsize=fs, color=TXT2)


def figura_serie(serie, ref):
    var = [('VH_dB', 'VH [dB]', 'VH (mediana tra i campi)'),
           ('VHVV_dB', 'VH/VV [dB]', 'VH/VV (mediana tra i campi)'),
           ('perc_veg', '% pixel', f'Pixel con VH/VV ≥ {SOGLIA_BARE_DB} dB'),
           ('perc_vol', '% pixel', 'Pixel in classe volume')]
    rons = [r for r in RONS if any((a, r) in serie for a in ANNI)]
    fig, axes = plt.subplots(len(rons), len(var), figsize=(26, 4.3 * len(rons)), sharex=True, squeeze=False)
    for i, ron in enumerate(rons):
        for j, (k, ylab, tit) in enumerate(var):
            ax = axes[i, j]
            for a in ANNI:
                if (a, ron) not in serie:
                    continue
                m = serie[(a, ron)]
                x = a2000(m.index)
                ax.fill_between(x, m[(k, 0.25)], m[(k, 0.75)], color=COL_ANNO[a], alpha=0.10, lw=0)
                ax.plot(x, m[(k, 0.5)], color=COL_ANNO[a], ls=LS_ANNO[a], lw=2.0, label=f'{a}')
            for nome, d in ref.items():
                d = d[d['RON'] == ron].sort_values('date')
                if k in d and d[k].notna().any():
                    ax.plot(a2000(d['date']), d[k], label=nome, zorder=4, **STILE_REF[nome])
            if k == 'VHVV_dB':
                ax.axhline(SOGLIA_BARE_DB, color=TXT2, lw=1, ls=':')
            if k.startswith('perc'):
                ax.set_ylim(-3, 103)
            ax.set_xlim(pd.Timestamp(2000, *D0), pd.Timestamp(2000, *D1))
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
            stile(ax, ylab, tit if i == 0 else None)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=TXT2, lw=1, ls=':')); l.append(f'soglia suolo nudo {SOGLIA_BARE_DB} dB')
    fig.legend(h, l, loc='upper center', ncol=min(len(l), 8), frameon=False, fontsize=FS - 1,
               bbox_to_anchor=(0.5, 0.985), labelcolor=TXT)
    fig.suptitle(f'{COLTURA} a {LUOGO}: ingressi SAR per anno (tutti i campi della carta colturale)'
                 + (' e campi di riferimento' if REF else ''),
                 fontsize=FS + 3, fontweight='bold', color=TXT, y=1.0)
    rif = ('Nero: 2017 ICOS F11 (1 campo); grigio tratteggiato: 2019 SARSense, media di F01, F04, F47. ' if REF else '')
    stili = ('Anni dal 2022 tratteggiati (rivisita a 12 giorni nel 2022-2024, S1C dal 2025). '
             if any(v == '--' for v in LS_ANNO.values()) else '')
    didascalia(fig, f'Linee colorate: mediana tra i campi di {COLTURA.lower()} della carta colturale dell\'anno, banda 25-75%. '
                    'Medie di campo da GTC VV/VH (pixel con VV o VH <= 0 esclusi, campo-data tenuto se almeno il 50% dei pixel è valido); '
                    'VH/VV = VH medio / VV medio. ' + rif +
                    'Classe volume: ScattClass 2 del VH. Anni sovrapposti per giorno dell\'anno. ' + stili +
                    'Nel 2022-2024 la rivisita per orbita è di 12 giorni (circa metà delle date).')
    fig.tight_layout(rect=[0.025, 0.05, 1, 0.92 if len(l) > 8 else 0.94])
    etichette_righe(fig, axes, rons)
    out = f'{OUT}/{TAG}_ingressi_per_anno_V{V}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvato', out)


def figura_esiti(flag):
    met = [('att2vol_DOY_frac', 'quota', 'Quota di pixel con att2vol', 100, '% pixel del campo'),
           ('att2vol_DOY_mediana', 'doy', 'Data mediana di att2vol', 1, 'data'),
           ('veg2bare_DOY_mediana', 'doy', 'Data mediana di veg2bare', 1, 'data'),
           ('bias', 'val', 'Bias VWC SAR − CWC S2 (per campo)', 1, 'kg/m²')]
    rons = [r for r in RONS if (flag['RON'] == r).any()]
    fig, axes = plt.subplots(1, len(met), figsize=(max(26, 4.2 * len(ANNI)), 7.5))
    w = 0.8 / len(rons)
    for ax, (k, tipo, tit, fatt, ylab) in zip(axes, met):
        for j, ron in enumerate(rons):
            dati, pos = [], []
            for i, a in enumerate(ANNI):
                v = flag.loc[(flag['anno'] == a) & (flag['RON'] == ron), k].dropna() * fatt
                if tipo == 'doy':
                    v = v[(v > 0) & (v <= 366)]
                if len(v):
                    dati.append(v.values); pos.append(i - 0.4 + w * (j + 0.5))
            if not dati:
                continue
            bp = ax.boxplot(dati, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=False,
                            medianprops=dict(color='white', lw=2), whiskerprops=dict(color=COL_RON[ron]),
                            capprops=dict(color=COL_RON[ron]))
            for b in bp['boxes']:
                b.set(facecolor=COL_RON[ron], edgecolor=COL_RON[ron])
        ax.set_xticks(range(len(ANNI)))
        ax.set_xticklabels([str(a) for a in ANNI])
        if tipo == 'doy':
            mesi = pd.date_range('2000-04-01', '2000-12-01', freq='MS')
            ax.set_yticks(mesi.dayofyear)
            ax.set_yticklabels(mesi.strftime('%b'))
        if k == 'bias':
            ax.axhline(0, color=TXT2, lw=1)
        stile(ax, ylab, tit)
    h = [plt.Rectangle((0, 0), 1, 1, color=COL_RON[r]) for r in rons]
    fig.legend(h, rons, loc='upper center', ncol=len(rons), frameon=False, fontsize=FS - 1,
               bbox_to_anchor=(0.5, 0.97), labelcolor=TXT, title='orbita', title_fontsize=FS - 1)
    fig.suptitle(f'{COLTURA} a {LUOGO}: esiti dell\'algoritmo per campo (V{V}), per anno e orbita',
                 fontsize=FS + 3, fontweight='bold', color=TXT, y=1.02)
    didascalia(fig, 'Box: 25-75% dei campi, linea bianca = mediana, baffi = 1.5 IQR (outlier non disegnati). '
                    f'Tabelle flag_per_campo di analysis_VWC_tempAp_debug (merged, bpp {bpp}). Quota att2vol: pixel del campo con '
                    'att2vol in cycle1 o cycle2; date: mediane tra i pixel del campo (con la rivisita a 12 giorni molti campi hanno la stessa data e il box si riduce a una linea); bias: VWC SAR medio − CWC S2 medio sulla stagione.')
    fig.tight_layout(rect=[0, 0.08, 1, 0.9])
    out = f'{OUT}/{TAG}_esiti_per_anno_V{V}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvato', out)


############################################
# ----------------- MAIN -------------------
############################################
if __name__ == '__main__':
    serie, campi = {}, []
    for a in ANNI:
        for ron in RONS:
            df = estrai(a, ron)
            if df.empty or 'RASTER_ID' not in df:
                continue
            df = aggiungi_db(df)
            serie[(a, ron)] = mediane(df)
            campi.append(df.assign(anno=a, RON=ron))
    campi = pd.concat(campi, ignore_index=True)
    ref = riferimenti()
    figura_serie(serie, ref)

    L = []
    for a in ANNI:
        for ron in RONS:
            p = FLAG.format(a=a, r=ron)
            if os.path.exists(p):
                L.append(pd.read_excel(p).assign(anno=a, RON=ron))
            else:
                print('manca la tabella dei flag', a, ron)
    flag = pd.concat(L, ignore_index=True) if L else pd.DataFrame(columns=['anno', 'RON'])
    if L:
        figura_esiti(flag)

    # ---- tabella riepilogativa ----
    if SSM_STATION and os.path.exists(SSM_STATION):
        ssm = pd.read_csv(SSM_STATION, parse_dates=['Datetime'])
        ssm_est = ssm[ssm['Datetime'].dt.month.isin([6, 7, 8])].groupby(ssm['Datetime'].dt.year)['SM_mean'].mean()
    else:
        ssm_est = pd.Series(dtype=float)
    est = campi[campi['date'].dt.month.isin(ESTATE)]
    righe = []
    for (a, ron), g in est.groupby(['anno', 'RON']):
        per_campo = g.groupby('RASTER_ID').agg(VHVV=('VHVV_dB', 'median'),
                                              sotto=('VHVV_dB', lambda x: (x < SOGLIA_BARE_DB).mean()))
        f = flag[(flag['anno'] == a) & (flag['RON'] == ron)]
        righe.append(dict(
            anno=str(a), RON=ron, n_campi=g['RASTER_ID'].nunique(),
            n_date_mar_ott=campi[(campi['anno'] == a) & (campi['RON'] == ron)]['date'].nunique(),
            SSM_stazione_giu_ago=round(ssm_est.get(a, np.nan), 3),
            **{f'VH_{EST_LAB}': round(g['VH_dB'].median(), 2), f'VHVV_{EST_LAB}': round(g['VHVV_dB'].median(), 2)},
            perc_campo_date_VHVV_sotto_soglia=round(100 * (g['VHVV_dB'] < SOGLIA_BARE_DB).mean(), 1),
            perc_campi_VHVV_mediano_sotto_soglia=round(100 * (per_campo['VHVV'] < SOGLIA_BARE_DB).mean(), 1),
            perc_pixel_vegetati=round(g['perc_veg'].median(), 1), perc_pixel_volume=round(g['perc_vol'].median(), 1),
            att2vol_quota_mediana=round(100 * f['att2vol_DOY_frac'].median(), 1) if len(f) else np.nan,
            perc_campi_att2vol_sotto_50=round(100 * (f['att2vol_DOY_frac'] < 0.5).mean(), 1) if len(f) else np.nan,
            **{f'perc_campi_veg2bare_prima_{V2B_LAB}': round(100 * (f['veg2bare_DOY_mediana'] < V2B_DOY).mean(), 1) if len(f) else np.nan},
            bias_mediano=round(f['bias'].median(), 2) if len(f) else np.nan,
            r_mediano=round(f['r'].median(), 2) if len(f) else np.nan))
    # stessa metrica degli anni con carta colturale: quota di coppie campo-data (estate) sotto soglia
    sotto_ref = {}
    for nome, (a_, campi_ref) in REF.items():
        for c in campi_ref:
            d_ = pd.read_excel(REF_DIAG.format(a=a_, c=c))
            d_['date'] = pd.to_datetime(d_['date'])
            d_ = d_[(d_['cop'] > MIN_COP) & d_['date'].dt.month.isin(ESTATE)]
            for ron, g_ in d_.groupby('RON'):
                sotto_ref.setdefault((nome, ron), []).extend((g_['VHVV'] < SOGLIA_BARE_DB).tolist())
    for nome, d in ref.items():
        a = REF[nome][0]
        for ron, g in d[d['date'].dt.month.isin(ESTATE)].groupby('RON'):
            righe.append(dict(anno=nome, RON=ron, n_campi=len(REF[nome][1]),
                              n_date_mar_ott=d[d['RON'] == ron]['date'].nunique(),
                              SSM_stazione_giu_ago=round(ssm_est.get(a, np.nan), 3),
                              **{f'VH_{EST_LAB}': round(10 * np.log10(g['VH_lin'].mean()), 2),
                                 f'VHVV_{EST_LAB}': round(10 * np.log10(g['VH_lin'].mean() / g['VV_lin'].mean()), 2)},
                              perc_campo_date_VHVV_sotto_soglia=round(100 * np.mean(sotto_ref[(nome, ron)]), 1),
                              perc_pixel_vegetati=round(g['perc_veg'].median(), 1) if 'perc_veg' in g else np.nan,
                              perc_pixel_volume=round(g['perc_vol'].median(), 1)))
    tab = pd.DataFrame(righe)
    tab.to_excel(f'{OUT}/{TAG}_riepilogo_per_anno_V{V}.xlsx', index=False)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
    print(tab.to_string(index=False))
