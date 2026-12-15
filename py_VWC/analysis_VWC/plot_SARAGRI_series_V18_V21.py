"""Serie temporali SARAGRI 2022 (frumento duro, ESU1-3) VWC SAR V18-V21 vs in situ e CWC S2, stesso stile di
plot_ISAFORM_series_V18_V21.py. D124, bpp 0.1, mappe merged native. Campi = id del raster SARAGRI_2022_wheat.tif
(stessa griglia del VWC). Media del campo sui pixel validi (NaN e negativi esclusi). In situ: VWC_avg (una misura
per data e campo, nessuna deviazione standard del VWC nel dataset). Metriche: data SAR più vicina entro 5 giorni."""
import glob, os, numpy as np, pandas as pd, rasterio, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams['font.family'] = 'sans-serif'; plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
BASE = '/home/rossi/VWC/SARAGRI'; DR = '/hav/soil/work/data_SR/VWC'; RON, BPP, ANNO = 'D124', '0.1', 2022
VERS = ['V18', 'V19', 'V20', 'V21']
COL = {'V18': '#2a78d6', 'V19': '#f47230', 'V20': '#1aa985', 'V21': '#7d5cf0'}
# spessore decrescente: dove le versioni coincidono si vedono le linee una dentro l'altra
LW = {'V18': 9, 'V19': 6.5, 'V20': 4, 'V21': 1.8}
MS = {'V18': 15, 'V19': 11, 'V20': 7.5, 'V21': 4}
D0, D1 = pd.Timestamp('2022-02-01'), pd.Timestamp('2022-07-15')
FS, FW = 16, 'bold'
import sys
RES = '250m' if '250m' in sys.argv[1:] else 'nativo'   # '250m': prodotto smoothato 3x3 di test_250m_V18_V21.py
GLOB = ('/home/rossi/VWC/test_250m/{v}/output_VWC_S1_{RON}_{BPP}_{anno}_merged/VWC_250m_sm_avg_*.tif' if RES == '250m'
        else DR + '/output_VWC_{v}/ApulianTav/output_VWC_S1_{RON}_{BPP}_{anno}_merged/VWC_merged_*.tif')
with rasterio.open(f'{BASE}/SARAGRI_2022_wheat.tif') as s: crop = s.read(1)
MASK_C = {}   # maschere sulla griglia 3x3: pixel grossolani con almeno metà dei 9 pixel nel campo
def maschera_coarse(m):
    H, W = m.shape; Hc, Wc = -(-H // 3), -(-W // 3)
    p = np.zeros((Hc * 3, Wc * 3), bool); p[:H, :W] = m
    return p.reshape(Hc, 3, Wc, 3).sum(axis=(1, 3)) >= 5

b = pd.read_excel(f'{BASE}/Dataset_SARAGRI_CREA_Durum Wheat & Mustard_2022.xlsx')
b.columns = [c.replace('​', '').strip() for c in b.columns]
b['Ref_N'] = b.Ref_N.astype(str).str.replace('​', '').str.strip()
b = b[b.Ref_N.str.startswith('FRU')]

def serie(v, m):
    out = {}
    for f in sorted(glob.glob(GLOB.format(v=v, RON=RON, BPP=BPP, anno=ANNO))):
        d = pd.Timestamp(os.path.basename(f)[-12:-4])
        if not D0 <= d <= D1: continue
        with rasterio.open(f) as x:
            a = x.read(1)
            mm = m if a.shape == m.shape else MASK_C[id(m)]
            z = a[mm].astype(float)
        ok = z[np.isfinite(z) & (z >= 0)]
        out[d] = ok.mean() if ok.size else np.nan
    return pd.Series(out).sort_index()

def metriche(s, ins):
    s = s.dropna(); xs, ys = [], []
    for _, r in ins.iterrows():
        k = np.argmin(np.abs(s.index - r.date))
        if abs(s.index[k] - r.date) <= pd.Timedelta('5D'): xs.append(r.avg); ys.append(s.iloc[k])
    xs, ys = np.array(xs), np.array(ys); e = ys - xs
    return f'n={len(xs)} r={np.corrcoef(xs, ys)[0, 1]:.2f} bias={e.mean():+.2f} RMSE={np.sqrt((e**2).mean()):.2f}'

o = pd.read_excel(f'{BASE}/fieldscale_vwc_opt/VWC_opt' + ('_250m_sm_avg' if RES == '250m' else '') + f'_mean_fieldscale_{ANNO}_U0.xlsx')
fig, axes = plt.subplots(3, 1, figsize=(15, 15.6))
for ax, i in zip(axes, [1, 2, 3]):
    m = crop == i
    MASK_C[id(m)] = maschera_coarse(m)
    ins = b[b.Ref_N.str.contains(rf'ESU{i}(?!\d)', regex=True)]
    ins = pd.DataFrame(dict(date=pd.to_datetime(ins.Date), avg=pd.to_numeric(ins.VWC_avg, errors='coerce'))).dropna().sort_values('date')
    lines, labs = [], []
    for v in VERS:
        s = serie(v, m)
        l, = ax.plot(s.index, s.values, color=COL[v], marker='o', ms=MS[v], lw=LW[v], alpha=1, solid_capstyle='round')
        lines.append(l); labs.append(f'{v}  {metriche(s, ins)}')
    so = o[o.id == i].iloc[0][[c for c in o.columns if str(c).isdigit()]].astype(float)
    so.index = pd.to_datetime(so.index.astype(str)); so = so[(so.index >= D0) & (so.index <= D1)].dropna()
    l, = ax.plot(so.index, so.values, color='darkorange', marker='^', ms=6, lw=2, alpha=.8); lines.append(l); labs.append('CWC da S2')
    l, = ax.plot(ins.date, ins.avg, color='black', marker='*', ms=14, lw=2.5); lines.append(l); labs.append('VWC in situ')
    ax.set_title(f'DURUM WHEAT {ANNO} – campo ESU{i} – {RON}, bpp {BPP} ({int(m.sum()) if RES == "nativo" else int(MASK_C[id(m)].sum())} pixel {RES})', fontsize=FS, fontweight=FW)
    ax.set_ylabel('VWC/CWC [kg/m²]', fontsize=FS - 2, fontweight=FW)
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[10, 20]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.tick_params(labelsize=FS - 4); ax.grid(True, ls='--', alpha=.4); ax.axhline(0, color='#888', lw=1); ax.set_ylim(bottom=-0.1)
    ax.legend(lines, labs, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=FS - 5, frameon=False, borderaxespad=0)
fig.suptitle(f'SARAGRI frumento duro: VWC SAR V18–V21 ({RES}) vs in situ e CWC S2', fontsize=FS + 2, fontweight=FW, y=0.995)
fig.text(0.5, -0.005, 'Linee di spessore decrescente (V18 la più spessa, V21 la più sottile): dove le versioni coincidono si vedono una dentro l\'altra.', ha='center', fontsize=FS - 4, color='#555')
fig.tight_layout()
out = f'{BASE}/figures_V21/serie_SARAGRI_V18_V21_{RON}_bpp_{BPP}_{RES}.png'; os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches='tight'); print('salvato', out)
