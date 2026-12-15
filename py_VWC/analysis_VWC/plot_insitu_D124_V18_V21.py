"""Confronto in situ V18-V21 sulle stesse coppie (Tavoliere, D124, bpp 0.1): scatter per sito e serie dei
campi in cui V21 differisce da V20 (ISAFORM 2022 avg_field, SARAGRI 2022 campo 2). Legge
analysis_insitu_versions/coppie_insitu_V18_V19_V20_V21.csv (analysis_insitu_versions.py V18,V19,V20,V21)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
D = '/home/rossi/VWC/analysis_insitu_versions'
VERS = ['V18', 'V19', 'V20', 'V21']
COL = {'V18': '#2a78d6', 'V19': '#f47230', 'V20': '#1aa985', 'V21': '#7d5cf0'}
d = pd.read_csv(f'{D}/coppie_insitu_V18_V19_V20_V21.csv', parse_dates=['date'])
d = d[(d.RON == 'D124') & (d.bpp == 0.1)]
d = d[(d.site != 'SENSAGRI') | (d.crop == 'Wheat')]
d['S'] = d.site + ' ' + d.year.astype(str)
k = ['S', 'field', 'date']
p = d.pivot_table(index=k, columns='ver', values='VWC', aggfunc='first').dropna(subset=VERS)
p = p.join(d.drop_duplicates(k).set_index(k)['biom']).reset_index()
siti = ['SENSAGRI 2017', 'SENSAGRI 2018', 'ISAFORM 2021', 'ISAFORM 2022', 'SARAGRI 2022']
fig = plt.figure(figsize=(22, 10.5))
gs = fig.add_gridspec(2, 10, height_ratios=[1, 0.9], hspace=0.32, wspace=0.6)
SIZE = {'V18': 120, 'V19': 75, 'V20': 40, 'V21': 14}   # cerchi concentrici: versioni uguali si vedono tutte
for j, s in enumerate(siti):
    ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2]); g = p[p.S == s]
    lim = max(4, np.ceil(np.nanmax(g[VERS + ['biom']].values.clip(max=8)) + 0.3))
    txt = []
    for v in VERS:
        ax.scatter(g.biom, g[v].clip(upper=lim - 0.1), s=SIZE[v], facecolor='none' if v != 'V21' else COL[v], edgecolor=COL[v], lw=1.6, label=v)
        e = g[v] - g.biom
        txt.append(f'{v}: bias {e.mean():+.2f}  RMSE {np.sqrt((e**2).mean()):.2f}')
    ax.plot([0, lim], [0, lim], ls='--', color='#999', lw=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_title(f'{s}  (n = {len(g)})', fontsize=13, fontweight='bold')
    ax.set_xlabel('VWC in situ [kg/m²]'); ax.set_ylabel('VWC SAR [kg/m²]' if j == 0 else '')
    ax.text(0.03, 0.97, '\n'.join(txt), transform=ax.transAxes, va='top', fontsize=9, family='monospace',
            bbox=dict(fc='white', ec='#ddd', alpha=.9))
    ax.grid(color='#eee'); ax.spines[['top', 'right']].set_visible(False)
    if j == 0: ax.legend(loc='lower right', fontsize=10, frameon=False)
# serie dei campi in cui V21 differisce
CAMPI = [('ISAFORM 2022', 'avg_field', 'ISAFORM 2022 – pomodoro'), ('SARAGRI 2022', '2', 'SARAGRI 2022 – frumento, campo 2')]
for j, (s, f, tit) in enumerate(CAMPI):
    ax = fig.add_subplot(gs[1, 5 * j:5 * j + 5])
    g = d[(d.S == s) & (d.field.astype(str) == f)].sort_values('date')
    for v in VERS:
        gv = g[g.ver == v]; ax.plot(gv.date, gv.VWC, marker='o', ms=5, lw=2, color=COL[v], label=v)
    b = g.drop_duplicates('date')
    ax.plot(b.date, b.biom, marker='s', ms=8, lw=0, color='#191919', label='in situ')
    ax.set_title(tit, fontsize=13, fontweight='bold'); ax.set_ylabel('VWC [kg/m²]')
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.grid(color='#eee'); ax.spines[['top', 'right']].set_visible(False); ax.legend(fontsize=10, frameon=False, ncol=5, loc='upper left')
fig.suptitle('Confronto in situ V18–V21 sulle stesse coppie: Tavoliere, D124, bpp 0.1', fontsize=16, fontweight='bold', y=0.99)
fig.text(0.5, 0.005, 'Sopra: tutte le coppie campo-data comuni alle quattro versioni (cerchi concentrici: versioni con lo stesso valore si sovrappongono; valori sopra la scala sul bordo). '
         'Sotto: i due campi in cui V21 differisce da V20. SENSAGRI: solo frumento.', ha='center', fontsize=10, color='#666')
out = f'{D}/confronto_D124_V18_V21.png'; fig.savefig(out, dpi=130, bbox_inches='tight'); print('salvato', out)
