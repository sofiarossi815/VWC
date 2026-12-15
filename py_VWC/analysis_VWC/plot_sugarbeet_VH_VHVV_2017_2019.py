"""
Confronto degli andamenti di VH e VH/VV (medie di campo) della barbabietola:
2017 campo ICOS F11 vs 2019 campi SARSense F01, F04, F47, per orbita.
Input: SARSense/diagnosi_barbabietola_{anno}_{campo}.xlsx (diagnosi del 14/12/2026).
Asse x = giorno dell'anno (i due anni sovrapposti). Marker pieno = frame con >= 50% dei pixel
del campo in classe volume (ScattClass = 2), vuoto altrimenti.
"""
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import geopandas as gpd
import rasterio
import sqlite3
from rasterio.features import geometry_mask

ROOT = '/home/rossi/VWC/SARSense'
OUT = f'{ROOT}/figures_V18/sugar_beet'
RONS = ['D37', 'A88', 'D139', 'A15']
SOGLIA_BARE_DB = -7.7
CAMPI = [  # (anno, campo, colore, stile, marker)
    (2017, 'F11', '#257de0', '-', 'o'),
    (2019, 'F01', '#f47230', '--', 's'),
    (2019, 'F04', '#00b894', '--', '^'),
    (2019, 'F47', '#f2a600', '--', 'D'),
]
INSITU = {2017: ['2017-07-18', '2017-07-27'], 2019: ['2019-06-25', '2019-08-07']}
MAPS = '/home/rossi/mnt/hav/soil/work/data_SR/VWC/roughness_V18/Cologne/mappe_per_VWC_{a}_S1_{r}'
SHP = '/home/rossi/VWC/SARSense/shapefiles/landuse_upd_SARSense_2019.shp'
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
FS = 17

os.makedirs(OUT, exist_ok=True)


def etichette_orbite(fig, axes):
    """Nome dell'orbita sul bordo sinistro, a metà di ogni riga (dopo tight_layout, per non spostare i pannelli)."""
    for ax, ron in zip(axes[:, 0], RONS):
        pos = ax.get_position()
        fig.text(0.005, pos.y0 + pos.height / 2, ron, rotation=90, va='center', ha='left',
                 color=TXT, fontsize=FS + 1, fontweight='bold')


def didascalia(fig, testo, **kw):
    """Didascalia in basso, a capo secondo la larghezza della figura (non deve allargare il PNG)."""
    fs = FS - 3
    n_car = int(fig.get_figwidth() * 72 / (fs * 0.55))
    righe = textwrap.fill(' '.join(testo.split()), width=n_car)
    fig.text(0.5, 0.005, righe, ha='center', va='bottom', fontsize=fs, color=TXT2)

dati = {}
for anno, campo, *_ in CAMPI:
    d = pd.read_excel(f'{ROOT}/diagnosi_barbabietola_{anno}_{campo}.xlsx')
    d['date'] = pd.to_datetime(d['date'])
    d = d[d['cop'] > 0.5].copy()                       # solo frame che coprono il campo
    d['x'] = d['date'].apply(lambda t: t.replace(year=2000))   # stesso asse per entrambi gli anni
    dati[(anno, campo)] = d

fig, axes = plt.subplots(len(RONS), 2, figsize=(13, 13), sharex=True)
for i, ron in enumerate(RONS):
    for j, (var, ylab) in enumerate([('VH', 'VH [dB]'), ('VHVV', 'VH/VV [dB]')]):
        ax = axes[i, j]
        for anno, campo, col, ls, mk in CAMPI:
            d = dati[(anno, campo)]
            d = d[d['RON'] == ron].sort_values('x')
            if d.empty:
                continue
            lw = 2.4 if anno == 2017 else 1.6
            ax.plot(d['x'], d[var], color=col, ls=ls, lw=lw, zorder=3,
                    label=f'{anno} {campo}' + (' (ICOS)' if anno == 2017 else ''))
            vol = d['vol'] >= 0.5
            ax.scatter(d.loc[vol, 'x'], d.loc[vol, var], s=40, marker=mk, color=col,
                       edgecolor='white', linewidth=1.2, zorder=4)
            ax.scatter(d.loc[~vol, 'x'], d.loc[~vol, var], s=32, marker=mk, facecolor='white',
                       edgecolor=col, linewidth=1.3, zorder=4)
        if var == 'VHVV':
            ax.axhline(SOGLIA_BARE_DB, color=TXT2, lw=1, ls=':', zorder=2)
        # date delle misure in situ (tacche in basso)
        for anno, ds in INSITU.items():
            for ds_ in ds:
                x = pd.Timestamp(ds_).replace(year=2000)
                ax.axvline(x, ymax=0.06, color='#257de0' if anno == 2017 else '#f47230', lw=2.5)
        ax.set_xlim(pd.Timestamp('2000-03-01'), pd.Timestamp('2000-10-16'))
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        for s in ['left', 'bottom']:
            ax.spines[s].set_color('#bbbbbb')
        ax.tick_params(colors=TXT2, labelsize=FS - 2)
        ax.set_ylabel(ylab, color=TXT, fontsize=FS - 1)
        if i == 0:
            ax.set_title('VH' if var == 'VH' else 'VH/VV', color=TXT, fontsize=FS + 1, fontweight='bold')
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))

h, l = axes[0, 0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color=TXT2, lw=1, ls=':')); l.append('soglia suolo nudo VH/VV −7.7 dB')
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=FS - 1,
           bbox_to_anchor=(0.5, 0.975), labelcolor=TXT)
fig.suptitle('Barbabietola: VH e VH/VV medi di campo, 2017 (ICOS F11) e 2019 (F01, F04, F47)',
             fontsize=FS + 3, fontweight='bold', color=TXT, y=0.995)
didascalia(fig,
         'Marker pieno: ≥50% dei pixel del campo in classe volume (ScattClass 2); vuoto: meno del 50%. '
         'Tacche in basso: date delle misure in situ (blu 2017, arancio 2019).\n'
         'Medie in lineare convertite in dB; esclusi i frame che non coprono il campo. Anni sovrapposti per giorno dell\'anno.',
         ha='center', va='bottom', fontsize=FS - 3, color=TXT2)
fig.tight_layout(rect=[0.035, 0.065, 1, 0.95])
etichette_orbite(fig, axes)
out = f'{OUT}/confronto_VH_VHVV_barbabietola_2017_2019.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print('salvato', out)
plt.close(fig)


############################################
# --- FIGURA 2: PIXEL IN FASE DI VOLUME ----
############################################
# Sinistra: % dei pixel del campo in classe volume (ScattClass = 2) a ogni data (ingresso).
# Destra: % cumulata dei pixel del campo con att2vol rilevato entro la data (mappa att2vol_filtered,
# quella usata per il VWC; per pixel la prima data valida tra cycle1 e cycle2).
geoms = gpd.read_file(SHP)


def first_att2vol(anno, campo, ron):
    """DOY del primo att2vol (cycle1/cycle2) per ogni pixel del campo; NaN = mai. None se mancano le mappe."""
    geom = geoms[geoms['Field_ID'] == campo].geometry.values
    doys = []
    for cyc in ['cycle1', 'cycle2']:
        f = f"{MAPS.format(a=anno, r=ron)}/mappa_att2vol_filtered_DOY_Cologne_10_{cyc}.tif"
        if not os.path.exists(f):
            return None
        with rasterio.open(f) as r:
            m = ~geometry_mask(geom, out_shape=r.shape, transform=r.transform)
            v = r.read(1)[m].astype(float)
        v[(v <= 0) | ~np.isfinite(v)] = np.nan
        doys.append(v)
    return np.fmin(*doys)   # prima data valida; NaN solo se manca in entrambi i cicli


def stile_asse(ax, i, j, titolo, ylab):
    for anno, ds in INSITU.items():
        for ds_ in ds:
            ax.axvline(pd.Timestamp(ds_).replace(year=2000), ymax=0.06,
                       color='#257de0' if anno == 2017 else '#f47230', lw=2.5)
    ax.set_xlim(pd.Timestamp('2000-03-01'), pd.Timestamp('2000-10-16'))
    ax.set_ylim(-3, 103)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s_ in ['top', 'right']:
        ax.spines[s_].set_visible(False)
    for s_ in ['left', 'bottom']:
        ax.spines[s_].set_color('#bbbbbb')
    ax.tick_params(colors=TXT2, labelsize=FS - 2)
    ax.set_ylabel(ylab, color=TXT, fontsize=FS - 1)
    if i == 0:
        ax.set_title(titolo, color=TXT, fontsize=FS + 1, fontweight='bold')
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))


giorni = pd.date_range('2000-03-01', '2000-10-16', freq='D')
fig, axes = plt.subplots(len(RONS), 2, figsize=(13, 13), sharex=True)
righe_tab = []
for i, ron in enumerate(RONS):
    axL, axR = axes[i, 0], axes[i, 1]
    for anno, campo, col, ls, mk in CAMPI:
        lw = 2.4 if anno == 2017 else 1.6
        lab = f'{anno} {campo}' + (' (ICOS)' if anno == 2017 else '')
        d = dati[(anno, campo)]
        d = d[d['RON'] == ron].sort_values('x')
        if not d.empty:
            axL.plot(d['x'], 100 * d['vol'], color=col, ls=ls, lw=lw, marker=mk, ms=5,
                     mfc='white', mec=col, mew=1.2, zorder=3, label=lab)
        doy = first_att2vol(anno, campo, ron)
        if doy is None:
            continue
        n = doy.size
        # DOY -> data dell'anno, poi riportata sull'asse comune (anno 2000)
        date_a2v = (pd.Timestamp(anno - 1, 12, 31) + pd.to_timedelta(doy[np.isfinite(doy)], unit='D'))
        date_a2v = pd.DatetimeIndex([t.replace(year=2000) for t in date_a2v])
        cum = [100 * (date_a2v <= g).sum() / n for g in giorni]
        axR.step(giorni, cum, where='post', color=col, ls=ls, lw=lw, zorder=3, label=lab)
        righe_tab.append(dict(RON=ron, campo=f'{anno}_{campo}', n_pixel=n,
                              perc_att2vol=round(100 * np.isfinite(doy).sum() / n, 1),
                              att2vol_mediano=(pd.Timestamp(anno - 1, 12, 31)
                                               + pd.Timedelta(days=float(np.nanmedian(doy)))).strftime('%d/%m')
                              if np.isfinite(doy).any() else '-'))
    stile_asse(axL, i, 0, 'Pixel in classe volume (ScattClass 2)', '% pixel del campo')
    stile_asse(axR, i, 1, 'Pixel con att2vol rilevato (cumulato)', '% pixel del campo')

h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=FS - 1,
           bbox_to_anchor=(0.5, 0.975), labelcolor=TXT)
fig.suptitle('Barbabietola: pixel in fase di volume, 2017 (ICOS F11) e 2019 (F01, F04, F47)',
             fontsize=FS + 3, fontweight='bold', color=TXT, y=0.995)
didascalia(fig,
         'Sinistra: quota dei pixel del campo in classe volume a ogni acquisizione (mappe ScattClass del VH). '
         'Destra: quota dei pixel con att2vol (mappa att2vol_filtered, V18)\n'
         'entro la data; per pixel la prima data tra cycle1 e cycle2. '
         'Tacche in basso: date delle misure in situ (blu 2017, arancio 2019). Anni sovrapposti per giorno dell\'anno.',
         ha='center', va='bottom', fontsize=FS - 3, color=TXT2)
fig.tight_layout(rect=[0.035, 0.065, 1, 0.95])
etichette_orbite(fig, axes)
out = f'{OUT}/confronto_pixel_volume_barbabietola_2017_2019.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print('salvato', out)
tab = pd.DataFrame(righe_tab)
print(tab.pivot(index='campo', columns='RON', values=['perc_att2vol', 'att2vol_mediano']).to_string())


############################################
# --- FIGURA 3: SUOLO NUDO / VEGETATO ------
############################################
# Regola dell'algoritmo (_bare_veg_states, run_dynamic_roughness*, post_harvest_V2): stato nudo se
# VH/VV < SOGLIA_BARE (-7.7 dB), calcolato pixel per pixel dai GTC VV/VH (VV o VH <= 0 esclusi).
# bare2veg: primo evento (cycle1 o cycle2) tra 1/3 e 16/10; veg2bare: primo evento successivo a quel bare2veg.
DB = '/home/rossi/PySQLite/sentinel1_metadata.db'
SOGLIA_LIN = 10 ** (SOGLIA_BARE_DB / 10)
CACHE = f'{ROOT}/diagnosi_barbabietola_frazione_vegetata.xlsx'
FIN0, FIN1 = '2000-03-01', '2000-10-16'


def frazione_vegetata():
    """% pixel del campo con VH/VV >= soglia per data (cache in CACHE)."""
    if os.path.exists(CACHE):
        return pd.read_excel(CACHE, parse_dates=['date'])
    con = sqlite3.connect(DB)
    righe = []
    for anno in sorted({a for a, *_ in CAMPI}):
        campi = [c for a, c, *_ in CAMPI if a == anno]
        for ron in RONS:
            base = f"site='Cologne' and orbit='{ron[0]}' and track='{ron[1:]}' and year={anno} and masked=0"
            fp = {}
            for pol in ['vv', 'vh']:
                q = pd.read_sql(f"select date, filepath from S1_clipped where {base} and pol='{pol}'", con)
                q['date'] = pd.to_datetime(q['date'].astype(str))
                fp[pol] = q.drop_duplicates('date').set_index('date')['filepath']
            maschere = {}
            for dt in sorted(set(fp['vv'].index) & set(fp['vh'].index)):
                if not (pd.Timestamp(anno, 2, 15) <= dt <= pd.Timestamp(anno, 10, 31)):
                    continue
                with rasterio.open(fp['vv'][dt]) as rv, rasterio.open(fp['vh'][dt]) as rh:
                    k = (rv.transform, rv.shape)
                    if k not in maschere:
                        maschere[k] = {c: ~geometry_mask(geoms[geoms['Field_ID'] == c].geometry.values,
                                                         out_shape=rv.shape, transform=rv.transform) for c in campi}
                    vv, vh = rv.read(1).astype(float), rh.read(1).astype(float)
                for c in campi:
                    m = maschere[k][c]
                    v, h = vv[m], vh[m]
                    ok = (v > 0) & (h > 0) & np.isfinite(v) & np.isfinite(h)
                    if ok.mean() < 0.5:          # frame che non copre il campo
                        continue
                    righe.append(dict(anno=anno, campo=c, RON=ron, date=dt,
                                      perc_veg=100 * np.mean(h[ok] / v[ok] >= SOGLIA_LIN)))
            print('letto', anno, ron)
    df = pd.DataFrame(righe)
    df.to_excel(CACHE, index=False)
    return df


def transizioni(anno, campo, ron):
    """Per pixel: data (anno 2000) del bare2veg della stagione e del veg2bare successivo; None se mancano le mappe."""
    geom = geoms[geoms['Field_ID'] == campo].geometry.values
    ev = {}
    for tr in ['bare2veg', 'veg2bare']:
        vals = []
        for cyc in ['cycle1', 'cycle2']:
            f = f"{MAPS.format(a=anno, r=ron)}/mappa_{tr}_DOY_Cologne_10_{cyc}.tif"
            if not os.path.exists(f):
                return None
            with rasterio.open(f) as r:
                m = ~geometry_mask(geom, out_shape=r.shape, transform=r.transform)
                v = r.read(1)[m].astype(float)
            v[(v == -9999) | ~np.isfinite(v)] = np.nan
            vals.append(v)
        ev[tr] = np.vstack(vals)                  # (2 cicli, n pixel), DOY rispetto all'anno
    t0 = (pd.Timestamp(anno, 3, 1) - pd.Timestamp(anno - 1, 12, 31)).days
    t1 = (pd.Timestamp(anno, 10, 16) - pd.Timestamp(anno - 1, 12, 31)).days
    b = np.where((ev['bare2veg'] >= t0) & (ev['bare2veg'] <= t1), ev['bare2veg'], np.nan)
    b2v = np.nanmin(np.where(np.isfinite(b), b, np.inf), axis=0)
    b2v[~np.isfinite(b2v)] = np.nan
    v = np.where(ev['veg2bare'] > b2v[None, :], ev['veg2bare'], np.inf)
    v2b = np.min(v, axis=0)
    v2b[~np.isfinite(v2b)] = np.nan
    b2v_prima = np.nanmin(np.where(np.isfinite(ev['bare2veg']), ev['bare2veg'], np.inf), axis=0) < t0

    def a_data(d):
        return pd.DatetimeIndex([(pd.Timestamp(anno - 1, 12, 31) + pd.Timedelta(days=x)).replace(year=2000)
                                 if np.isfinite(x) else pd.NaT for x in d])
    return a_data(b2v), a_data(v2b), b2v_prima


fv = frazione_vegetata()
fig, axes = plt.subplots(len(RONS), 3, figsize=(18, 13), sharex=True)
righe_tab = []
for i, ron in enumerate(RONS):
    axA, axB, axC = axes[i]
    for anno, campo, col, ls, mk in CAMPI:
        lw = 2.4 if anno == 2017 else 1.6
        lab = f'{anno} {campo}' + (' (ICOS)' if anno == 2017 else '')
        d = fv[(fv['anno'] == anno) & (fv['campo'] == campo) & (fv['RON'] == ron)].sort_values('date')
        if not d.empty:
            axA.plot(d['date'].apply(lambda t: t.replace(year=2000)), d['perc_veg'], color=col, ls=ls, lw=lw,
                     marker=mk, ms=5, mfc='white', mec=col, mew=1.2, zorder=3, label=lab)
        tr = transizioni(anno, campo, ron)
        if tr is None:
            continue
        b2v, v2b, prima = tr
        n = len(b2v)
        for ax, dd in [(axB, b2v), (axC, v2b)]:
            dd = dd.dropna()
            ax.step(giorni, [100 * (dd <= g).sum() / n for g in giorni], where='post',
                    color=col, ls=ls, lw=lw, zorder=3, label=lab)
        med = lambda dd: dd.dropna().sort_values()[len(dd.dropna()) // 2].strftime('%d/%m') if dd.notna().any() else '-'
        righe_tab.append(dict(RON=ron, campo=f'{anno}_{campo}', n=n,
                              b2v_perc=round(100 * b2v.notna().sum() / n), b2v_med=med(b2v),
                              v2b_perc=round(100 * v2b.notna().sum() / n), v2b_med=med(v2b),
                              b2v_prima_marzo=round(100 * prima.sum() / n)))
    for j, (ax, tit) in enumerate([(axA, f'Pixel vegetati (VH/VV ≥ {SOGLIA_BARE_DB} dB)'),
                                   (axB, 'bare2veg rilevato (cumulato)'),
                                   (axC, 'veg2bare rilevato (cumulato)')]):
        stile_asse(ax, i, j, tit, '% pixel del campo' if j == 0 else '')
        ax.set_xlim(pd.Timestamp(FIN0), pd.Timestamp(FIN1))

h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=FS - 1,
           bbox_to_anchor=(0.5, 0.975), labelcolor=TXT)
fig.suptitle('Barbabietola: stato suolo nudo / vegetato da VH/VV, 2017 (ICOS F11) e 2019 (F01, F04, F47)',
             fontsize=FS + 3, fontweight='bold', color=TXT, y=0.995)
didascalia(fig,
         'Sinistra: quota dei pixel con VH/VV ≥ −7.7 dB a ogni acquisizione (GTC VV/VH, frame che coprono il campo). '
         'Centro: pixel con bare2veg (primo evento tra cycle1 e cycle2 dal 1/3 al 16/10).\n'
         'Destra: pixel con veg2bare successivo a quel bare2veg (mappe V18). '
         'Tacche in basso: date delle misure in situ (blu 2017, arancio 2019). Anni sovrapposti per giorno dell\'anno.',
         ha='center', va='bottom', fontsize=FS - 3, color=TXT2)
fig.tight_layout(rect=[0.035, 0.065, 1, 0.95])
etichette_orbite(fig, axes)
out = f'{OUT}/confronto_suolo_nudo_vegetato_barbabietola_2017_2019.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print('salvato', out)
pd.set_option('display.width', 250)
print(pd.DataFrame(righe_tab).set_index(['campo', 'RON']).sort_index().to_string())
