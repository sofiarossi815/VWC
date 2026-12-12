"""
Diagnosi della sottostima del VWC V18 sui campi JDS con misure in situ (ESU).

Per ogni coppia in situ - SAR di data_for_regression_{TYPE}.xlsx (explore_SARAGRI_JDS) legge i pixel
del campo (RASTER_ID nel raster landuse_upd_{ANNO}) e ricava:
  - composizione del merged nella data SAR: quota di pixel > 0, = 0, NaN; media pixel >= 0 (quella usata
    nelle analisi) e media dei soli pixel > 0;
  - lo stesso per ciclo 1 e ciclo 2, e da quale ciclo viene il valore dei pixel > 0 del merged;
  - fase del pixel nella data, per ciclo: senza bare2veg, nudo (t <= bare2veg), suolo attenuato,
    volume (att2vol <= t < vol2att), attenuato dopo il volume, dopo veg2bare;
  - mediana delle date bare2veg / att2vol / vol2att / veg2bare, quota di att2vol da ripiego;
  - fonte della roughness (0 media t-1/t-2, 1 t-1, 2 t-2, 3 t-3, 4 nessuna, 5 frame precedente),
    numero di alpha2 mancanti, fonte e valore del VWC iniziale;
  - VV, VH, VH/VV [dB] e SSM medi del campo nella data (file fieldscale_*_S1).
Sola lettura: non modifica mappe né valori.

Output (OUT_DIR):
  diagnosi_coppie_{TYPE}.xlsx  una riga per coppia (foglio 'coppie'), riepilogo per coltura e per
                               fase dominante ('per_coltura', 'per_fase')
  serie_campo_*.png            serie temporali dei campi peggiori (N_WORST per coltura in CROPS_PANEL)
"""
import os, re, glob, sys
import numpy as np
import pandas as pd
import rasterio
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = 'JDS'
V = 18
TYPE = 'merged'
BPP = 0.1
ANNI = [2021, 2022, 2023, 2024]
RONS = ['A117', 'D95']
M_FINE = 10                                   # suffisso delle mappe del main (_JDS_10_)
CROPS_PANEL = ['MAIZE', 'RICE', 'SOFT WHEAT']
N_WORST = 3
SSM_SCALE = 1 / 10000                         # SSM salvato x10000 (come in compare_SARAGRI_fields)

H = f'/home/rossi/mnt/hav/soil/work/data_SR/VWC'
VWC_DIR = H + f'/output_VWC_V{V}/{SITO}/output_VWC_S1_{{ron}}_{BPP}_{{anno}}_{{cyc}}'
MAP_DIR = H + f'/roughness_V{V}/{SITO}/mappe_per_VWC_{{anno}}_S1_{{ron}}'
LANDUSE = '/home/rossi/mnt/hav/soil/work/data_SR/JDS/rasters/landuse_upd_{anno}.tif'
REGR = f'/home/rossi/VWC/{SITO}/fieldscale_{{anno}}_S1_{{ron}}_{BPP}_V{V}/data_for_regression_{TYPE}.xlsx'
AUX = f'/home/rossi/VWC/{SITO}/fieldscale_{{var_l}}_S1/{{var}}_*_mean_fieldscale_{{anno}}_{{ron}}.xlsx'
OUT_DIR = f'/home/rossi/VWC/{SITO}/diagnosi_sottostima_V{V}'
os.makedirs(OUT_DIR, exist_ok=True)

PHASES = ['no_b2v', 'nudo', 'attenuato', 'volume', 'att_post_vol', 'post_v2b', 'nan_mappe']
FS, FW = 14, 'bold'


############################################
# ----------------- HELPERS ----------------
############################################
def read(path):
    with rasterio.open(path) as s:
        a = s.read(1).astype('float64')
        nd = s.nodata
    if nd is not None and np.isfinite(nd):
        a[a == nd] = np.nan
    a[a == -9999] = np.nan
    return a


_cache = {}
def cached(path):
    if path not in _cache:
        _cache[path] = read(path) if os.path.exists(path) else None
    return _cache[path]


def vwc_files(anno, ron, cyc, prefix):
    d = VWC_DIR.format(ron=ron, anno=anno, cyc=cyc)
    out = {}
    for f in glob.glob(f'{d}/{prefix}_*.tif'):
        m = re.search(r'_(\d{8})\.tif$', f)
        if m:
            out[pd.Timestamp(m.group(1))] = f
    return dict(sorted(out.items()))


def doy_to_date(doy, anno):
    """Le mappe *_DOY sono giorni dal 31/12 dell'anno precedente (negativi = anno prima)."""
    return pd.Timestamp(anno - 1, 12, 31) + pd.to_timedelta(doy, unit='D')


def cycle_maps(anno, ron, cyc):
    d = MAP_DIR.format(anno=anno, ron=ron)
    g = lambda n: cached(f'{d}/mappa_{n}_{SITO}_{M_FINE}_{cyc}.tif')
    gb = lambda n: cached(f'{d}/mappa_{n}_{SITO}_{M_FINE}_bpp_{BPP}_{cyc}.tif')
    return dict(b2v=g('bare2veg_DOY'), a2v=g('att2vol_DOY'), v2a=g('vol2att_DOY'), v2b=g('veg2bare_DOY'),
                a2v_src=g('att2vol_source'), r_src=g('roughness_source'), r_flag=g('roughness_flags'),
                n_a2=g('n_alpha2_mancante'), st_src=gb('VWC_start_source'), st_val=gb('VWC_start_combined'))


def phase(mp, idx, date, anno):
    """Fase del pixel nella data per un ciclo (array di etichette)."""
    t = (date - pd.Timestamp(anno - 1, 12, 31)).days
    b2v, a2v, v2a, v2b = (mp[k][idx] if mp[k] is not None else np.full(idx[0].size, np.nan)
                          for k in ('b2v', 'a2v', 'v2a', 'v2b'))
    ph = np.full(b2v.size, 'nan_mappe', dtype=object)
    no = ~np.isfinite(b2v); ph[no] = 'no_b2v'
    ok = np.isfinite(b2v)
    ph[ok & (t <= b2v)] = 'nudo'
    veg = ok & (t > b2v)
    ph[veg] = 'attenuato'
    ph[veg & np.isfinite(a2v) & (t >= a2v)] = 'volume'
    ph[veg & np.isfinite(a2v) & np.isfinite(v2a) & (t >= v2a) & (v2a > a2v)] = 'att_post_vol'
    ph[veg & np.isfinite(v2b) & (t >= v2b)] = 'post_v2b'
    return ph


def comp(v, tag):
    n = v.size
    pos = v > 0
    return {f'{tag}_pct_pos': 100 * pos.mean(), f'{tag}_pct_zero': 100 * (v == 0).mean(),
            f'{tag}_pct_nan': 100 * np.isnan(v).mean(), f'{tag}_pct_neg': 100 * (v < 0).mean(),
            f'{tag}_mean_ge0': np.nanmean(np.where(v >= 0, v, np.nan)) if (v >= 0).any() else np.nan,
            f'{tag}_mean_pos': v[pos].mean() if pos.any() else np.nan}


_aux = {}
def aux_series(var, anno, ron):
    key = (var, anno, ron)
    if key not in _aux:
        fs = glob.glob(AUX.format(var_l=var.lower(), var=var, anno=anno, ron=ron))
        parts = []
        for f in fs:
            d = pd.read_excel(f)
            dc = [c for c in d.columns if re.fullmatch(r'\d{8}', str(c))]
            m = d.melt(id_vars=['RASTER_ID'], value_vars=dc, var_name='date', value_name=var)
            parts.append(m)
        a = pd.concat(parts) if parts else pd.DataFrame(columns=['RASTER_ID', 'date', var])
        a['date'] = pd.to_datetime(a['date'].astype(str), format='%Y%m%d')
        _aux[key] = a.drop_duplicates(['RASTER_ID', 'date']).set_index(['RASTER_ID', 'date'])[var]
    return _aux[key]


def db(x):
    return 10 * np.log10(x) if np.isfinite(x) and x > 0 else np.nan


def fmt_date(doy, anno):
    return doy_to_date(doy, anno).strftime('%Y-%m-%d') if np.isfinite(doy) else None


############################################
# ----------------- MAIN -------------------
############################################
rows = []
for anno in ANNI:
    lu = cached(LANDUSE.format(anno=anno))
    for ron in RONS:
        fr = REGR.format(anno=anno, ron=ron)
        if not os.path.exists(fr):
            print(f'mancante: {fr}'); continue
        pairs = pd.read_excel(fr)
        f_mrg = vwc_files(anno, ron, 'merged', 'VWC_merged')
        f_c = {c: vwc_files(anno, ron, c, 'VWC_joinsen') for c in ('cycle1', 'cycle2')}
        maps = {c: cycle_maps(anno, ron, c) for c in ('cycle1', 'cycle2')}
        for _, p in pairs.iterrows():
            fid, date = int(p['Field_ID']), pd.Timestamp(p['date_vwc'])
            idx = np.where(lu == fid)
            r = dict(ANNO=anno, RON=ron, Field_ID=fid, CROP=p['CROP'], date_sar=date.date(),
                     date_insitu=pd.Timestamp(p['date_biom']).date(), insitu=p['biom_value'],
                     VWC_campo=p['VWC'], err=p['VWC'] - p['biom_value'], n_px=idx[0].size)
            if date not in f_mrg:
                print(f'  {anno} {ron} campo {fid}: merged del {date.date()} mancante'); continue
            m = cached(f_mrg[date])[idx]
            r.update(comp(m, 'mrg'))
            vc = {}
            for c in ('cycle1', 'cycle2'):
                tag = 'c1' if c == 'cycle1' else 'c2'
                v = cached(f_c[c][date])[idx] if date in f_c[c] else np.full(idx[0].size, np.nan)
                vc[c] = v
                r[f'{tag}_disponibile'] = date in f_c[c]
                r.update(comp(v, tag))
                mp = maps[c]
                ph = phase(mp, idx, date, anno)
                for k in PHASES:
                    r[f'{tag}_fase_{k}'] = 100 * (ph == k).mean()
                for k in ('b2v', 'a2v', 'v2a', 'v2b'):
                    a = mp[k][idx] if mp[k] is not None else np.array([np.nan])
                    r[f'{tag}_{k}_med'] = fmt_date(np.nanmedian(a), anno) if np.isfinite(a).any() else None
                    r[f'{tag}_{k}_pct'] = 100 * np.isfinite(a).mean()
                if mp['a2v_src'] is not None:
                    s = mp['a2v_src'][idx]
                    r[f'{tag}_a2v_ripiego_pct'] = 100 * (s == 1).mean()
                if mp['r_src'] is not None:
                    s = mp['r_src'][idx]
                    for code, lab in [(0, 't1t2'), (1, 't1'), (2, 't2'), (3, 't3'), (4, 'nessuna'), (5, 'estesa')]:
                        r[f'{tag}_R_{lab}_pct'] = 100 * (s == code).mean()
                if mp['n_a2'] is not None:
                    r[f'{tag}_n_alpha2_mancante_med'] = np.nanmedian(mp['n_a2'][idx])
                if mp['st_val'] is not None:
                    r[f'{tag}_VWC_start_med'] = np.nanmedian(mp['st_val'][idx])
                if mp['st_src'] is not None:
                    s = mp['st_src'][idx]
                    for code in (0, 1, 2):
                        r[f'{tag}_start_src{code}_pct'] = 100 * (s == code).mean()
            # fase dominante del ciclo che porta il valore (c1 se ha più pixel > 0 o fasi vegetate)
            pos = m > 0
            r['mrg_pos_da_c1_pct'] = 100 * (pos & (vc['cycle1'] > 0)).sum() / max(pos.sum(), 1)
            r['mrg_pos_da_c2_pct'] = 100 * (pos & (vc['cycle2'] > 0)).sum() / max(pos.sum(), 1)
            for var in ('VV', 'VH', 'VHVV', 'SSM'):
                s = aux_series(var, anno, ron)
                val = s.get((fid, date), np.nan)
                if var == 'SSM':
                    r['SSM_m3m3'] = val * SSM_SCALE if np.isfinite(val) else np.nan
                else:
                    r[f'{var}_dB'] = db(val)
            rows.append(r)

D = pd.DataFrame(rows)
# Fase dominante: quella del ciclo con più pixel vegetati (non nudo / senza b2v)
def dom_phase(r):
    best = None
    for tag in ('c1', 'c2'):
        veg = sum(r[f'{tag}_fase_{k}'] for k in ('attenuato', 'volume', 'att_post_vol'))
        if best is None or veg > best[0]:
            best = (veg, tag)
    tag = best[1]
    ph = max(PHASES, key=lambda k: r[f'{tag}_fase_{k}'])
    return pd.Series({'ciclo_veg': tag, 'fase_dominante': ph})
D[['ciclo_veg', 'fase_dominante']] = D.apply(dom_phase, axis=1)
D['causa_media'] = np.where(D['mrg_pct_pos'] < 50, 'pochi pixel > 0',
                            np.where(D['mrg_mean_pos'] < 0.5 * D['insitu'], 'pixel > 0 bassi', 'ok/altro'))
D = D.sort_values('err')

agg = dict(n=('err', 'size'), insitu=('insitu', 'mean'), VWC_campo=('VWC_campo', 'mean'),
           bias=('err', 'mean'), mrg_pct_pos=('mrg_pct_pos', 'mean'), mrg_pct_zero=('mrg_pct_zero', 'mean'),
           mrg_pct_nan=('mrg_pct_nan', 'mean'), mrg_mean_pos=('mrg_mean_pos', 'mean'),
           c1_R_nessuna=('c1_R_nessuna_pct', 'mean'), c2_R_nessuna=('c2_R_nessuna_pct', 'mean'),
           c1_a2v_pct=('c1_a2v_pct', 'mean'), c2_a2v_pct=('c2_a2v_pct', 'mean'),
           VHVV_dB=('VHVV_dB', 'mean'), VH_dB=('VH_dB', 'mean'), SSM=('SSM_m3m3', 'mean'))
per_crop = D.groupby('CROP').agg(**agg).round(2)
per_phase = D.groupby(['CROP', 'fase_dominante']).agg(**agg).round(2)
per_cause = D.groupby(['CROP', 'causa_media']).agg(**agg).round(2)

out_x = f'{OUT_DIR}/diagnosi_coppie_{TYPE}.xlsx'
with pd.ExcelWriter(out_x) as xw:
    D.round(3).to_excel(xw, sheet_name='coppie', index=False)
    per_crop.to_excel(xw, sheet_name='per_coltura')
    per_phase.to_excel(xw, sheet_name='per_fase')
    per_cause.to_excel(xw, sheet_name='per_causa')
print(f'salvato: {out_x} ({len(D)} coppie)')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(per_crop.to_string()); print(per_phase.to_string()); print(per_cause.to_string())


############################################
# ------------- PANNELLI -------------------
############################################
def field_series(anno, ron, fid):
    lu = cached(LANDUSE.format(anno=anno)); idx = np.where(lu == fid)
    out = {}
    for cyc, pref in (('merged', 'VWC_merged'), ('cycle1', 'VWC_joinsen'), ('cycle2', 'VWC_joinsen')):
        s = {}
        for d, f in vwc_files(anno, ron, cyc, pref).items():
            v = cached(f)[idx]
            s[d] = (np.nanmean(np.where(v >= 0, v, np.nan)) if (v >= 0).any() else np.nan,
                    v[v > 0].mean() if (v > 0).any() else np.nan, 100 * (v > 0).mean())
        out[cyc] = pd.DataFrame(s, index=['mean_ge0', 'mean_pos', 'pct_pos']).T.sort_index()
    for var in ('VV', 'VH', 'VHVV', 'SSM'):
        s = aux_series(var, anno, ron)
        s = s.xs(fid, level='RASTER_ID') if fid in s.index.get_level_values(0) else pd.Series(dtype=float)
        out[var] = (s * SSM_SCALE) if var == 'SSM' else 10 * np.log10(s.where(s > 0))
    return out


def panel(anno, ron, fid, crop, pairs):
    S = field_series(anno, ron, fid)
    mp = {c: cycle_maps(anno, ron, c) for c in ('cycle1', 'cycle2')}
    idx = np.where(cached(LANDUSE.format(anno=anno)) == fid)
    fig, axs = plt.subplots(4, 1, figsize=(13, 13), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3, 1.6, 1.3]))
    ax = axs[0]
    ax.plot(S['merged'].index, S['merged']['mean_ge0'], 'k-o', lw=2.5, ms=5, label='merged, mean px >= 0')
    ax.plot(S['merged'].index, S['merged']['mean_pos'], 'k--', lw=1.5, label='merged, mean px > 0')
    ax.plot(S['cycle1'].index, S['cycle1']['mean_ge0'], '-', color='tab:blue', lw=1.8, label='cycle 1')
    ax.plot(S['cycle2'].index, S['cycle2']['mean_ge0'], '-', color='tab:orange', lw=1.8, label='cycle 2')
    ax.scatter(pd.to_datetime(pairs['date_insitu']), pairs['insitu'], s=110, color='tab:green',
               edgecolor='k', zorder=5, label='in situ')
    ax.set_ylabel('VWC [kg/m²]', fontsize=FS, fontweight=FW)
    ax2 = axs[1]
    ax2.plot(S['merged'].index, S['merged']['pct_pos'], 'k-o', ms=4)
    ax2.set_ylabel('% px > 0\n(merged)', fontsize=FS - 2, fontweight=FW); ax2.set_ylim(-5, 105)
    ax3 = axs[2]
    for var, c in (('VV', 'tab:blue'), ('VH', 'tab:red'), ('VHVV', 'tab:purple')):
        if len(S[var]):
            ax3.plot(S[var].index, S[var].values, '-o', ms=3, color=c, label=var)
    ax3.set_ylabel('[dB]', fontsize=FS - 2, fontweight=FW); ax3.legend(fontsize=10, ncol=3)
    ax4 = axs[3]
    if len(S['SSM']):
        ax4.plot(S['SSM'].index, S['SSM'].values, '-o', ms=3, color='tab:brown')
    ax4.set_ylabel('SSM\n[m³/m³]', fontsize=FS - 2, fontweight=FW)
    # date di transizione (mediana sul campo) per ciclo
    for c, col in (('cycle1', 'tab:blue'), ('cycle2', 'tab:orange')):
        for k, ls in (('b2v', '-'), ('a2v', '--'), ('v2a', ':'), ('v2b', '-.')):
            a = mp[c][k][idx] if mp[c][k] is not None else np.array([np.nan])
            if np.isfinite(a).any():
                d = doy_to_date(np.nanmedian(a), anno)
                for axx in axs:
                    axx.axvline(d, color=col, ls=ls, lw=1.3, alpha=0.8)
                axs[0].text(d, axs[0].get_ylim()[1], f'{k}\n{100*np.isfinite(a).mean():.0f}%', color=col,
                            fontsize=8, ha='center', va='bottom')
    axs[0].legend(fontsize=10, loc='upper left')
    for axx in axs:
        axx.grid(alpha=0.3); axx.tick_params(labelsize=11)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.suptitle(f'{SITO} {anno} {ron} - campo {fid} ({crop}) - bpp {BPP} V{V}\n'
                 f'linee: b2v (—), att2vol (--), vol2att (:), veg2bare (-.); blu ciclo 1, arancio ciclo 2',
                 fontsize=FS - 1, fontweight=FW, y=1.0)
    fig.tight_layout()
    out = f'{OUT_DIR}/serie_campo_{fid}_{crop.replace(" ", "_")}_{anno}_{ron}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'salvato: {os.path.basename(out)}')


for crop in CROPS_PANEL:
    g = (D[D['CROP'] == crop].groupby(['ANNO', 'RON', 'Field_ID'])['err'].mean().sort_values().head(N_WORST))
    for (anno, ron, fid), _ in g.items():
        pairs = D[(D['ANNO'] == anno) & (D['RON'] == ron) & (D['Field_ID'] == fid)]
        panel(anno, ron, fid, crop, pairs)
