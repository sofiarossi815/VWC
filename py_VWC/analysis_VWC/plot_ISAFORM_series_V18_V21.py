"""Serie temporali ISAFORM (pomodoro) VWC SAR V18-V21 vs in situ e CWC S2, stile vwc_insitu_vs_estim_field di
explore_ISAFORM.py. D124, bpp 0.1, mappe merged native (V21 esiste solo così). Maschere come explore_ISAFORM:
pixel col centro nel poligono, sotto 3 pixel all_touched. In situ: Plant_VWC_Avg/Std, solo date con biomassa
fresca. Media del campo sui pixel validi (NaN e negativi esclusi, come explore_ISAFORM). Metriche: data SAR più vicina entro 5 giorni da ogni misura."""
import glob, os, numpy as np, pandas as pd, geopandas as gpd, rasterio, matplotlib
from rasterio.features import geometry_mask
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams['font.family'] = 'sans-serif'; plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
BASE = '/home/rossi/VWC/ISAFORM_2021_2022'; DR = '/hav/soil/work/data_SR/VWC'; RON, BPP = 'D124', '0.1'
VERS = ['V18', 'V19', 'V20', 'V21']
COL = {'V18': '#2a78d6', 'V19': '#f47230', 'V20': '#1aa985', 'V21': '#7d5cf0'}
# spessore decrescente: dove le versioni coincidono si vedono le linee una dentro l'altra
LW = {'V18': 9, 'V19': 6.5, 'V20': 4, 'V21': 1.8}
MS = {'V18': 15, 'V19': 11, 'V20': 7.5, 'V21': 4}
CAMPI = [(2021, 'STR'), (2021, 'WW'), (2022, 'avg_field')]
FS, FW = 16, 'bold'
import sys
RES = '250m' if '250m' in sys.argv[1:] else 'nativo'   # '250m': prodotto smoothato 3x3 di test_250m_V18_V21.py
GLOB = ('/home/rossi/VWC/test_250m/{v}/output_VWC_S1_{RON}_{BPP}_{anno}_merged/VWC_250m_sm_avg_*.tif' if RES == '250m'
        else DR + '/output_VWC_{v}/ApulianTav/output_VWC_S1_{RON}_{BPP}_{anno}_merged/VWC_merged_*.tif')
shp = gpd.read_file(f'{BASE}/Pomodoro_ISAFORM/Pomodoro_ISAFORM.shp')
shp['name'] = shp.name.astype(str).str.strip(); shp['ANNO'] = shp.ANNO.astype(int)

def insitu(anno):
    d = pd.read_excel(f'{BASE}/SMARTIES_{anno}.xlsx'); d.columns = d.columns.str.strip()
    d = d[d.Plant_Weat_Biomass_Avg_kg_m2.notna()]
    return pd.DataFrame(dict(field=d.field.astype(str).str.strip(), date=pd.to_datetime(d.data).dt.normalize(),
                             avg=pd.to_numeric(d.Plant_VWC_Avg_kg_m2, errors='coerce'),
                             std=pd.to_numeric(d.Plant_VWC_Std_kg_m2, errors='coerce'))).dropna(subset=['avg'])

def serie(v, anno, geom):
    fs = sorted(glob.glob(GLOB.format(v=v, RON=RON, BPP=BPP, anno=anno)))
    out, m = {}, None
    for f in fs:
        d = pd.Timestamp(os.path.basename(f)[-12:-4])
        if not (pd.Timestamp(f'{anno}-05-01') <= d <= pd.Timestamp(f'{anno}-09-20')): continue
        with rasterio.open(f) as x:
            if m is None:
                g = gpd.GeoSeries([geom], crs=shp.crs).to_crs(x.crs)
                m = geometry_mask(g, out_shape=x.shape, transform=x.transform, invert=True)
                if m.sum() < 3: m = geometry_mask(g, out_shape=x.shape, transform=x.transform, invert=True, all_touched=True)
            z = x.read(1)[m].astype(float)
        ok = z[np.isfinite(z) & (z >= 0)]    # come explore_ISAFORM: pixel negativi non validi, esclusi dalla media
        out[d] = ok.mean() if ok.size else np.nan
    return pd.Series(out).sort_index(), (0 if m is None else int(m.sum()))

def metriche(s, ins):
    s = s.dropna(); xs, ys = [], []
    for _, r in ins.iterrows():
        if s.empty: break
        k = np.argmin(np.abs(s.index - r.date))
        if abs(s.index[k] - r.date) <= pd.Timedelta('5D'): xs.append(r.avg); ys.append(s.iloc[k])
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 2: return f'n={len(xs)}'
    e = ys - xs; r = np.corrcoef(xs, ys)[0, 1] if len(xs) > 2 else np.nan
    return f'n={len(xs)} r={r:.2f} bias={e.mean():+.2f} RMSE={np.sqrt((e**2).mean()):.2f}'

fig, axes = plt.subplots(len(CAMPI), 1, figsize=(15, 5.2 * len(CAMPI)))
for ax, (anno, campo) in zip(axes, CAMPI):
    geom = shp[(shp.ANNO == anno) & (shp.name == campo)].geometry.iloc[0]; campo_cur = f'{campo} {anno}'
    ins = insitu(anno); ins = ins[ins.field == campo] if campo != 'avg_field' else ins[ins.field == 'avg_field'] if (ins.field == 'avg_field').any() else ins.groupby('date', as_index=False)[['avg', 'std']].mean()
    lines, labs = [], []
    for v in VERS:
        s, npx = serie(v, anno, geom)
        l, = ax.plot(s.index, s.values, color=COL[v], marker='o', ms=MS[v], lw=LW[v], alpha=1, solid_capstyle='round')
        lines.append(l); labs.append(f'{v}  {metriche(s, ins)}')
    # CWC S2 nativo (output di explore_ISAFORM; id = ordine dei campi dell'anno in explore_ISAFORM)
    fo = f'{BASE}/fieldscale_vwc_opt_{anno}/VWC_opt' + ('_250m_sm_avg' if RES == '250m' else '') + f'_mean_fieldscale_{anno}_U0.xlsx'
    if os.path.exists(fo):
        o = pd.read_excel(fo); idx = {2021: {'STR': 0, 'WW': 1}, 2022: {'avg_field': 0}}[anno][campo]
        so = o.iloc[idx][[c for c in o.columns if str(c).isdigit()]].astype(float)
        so.index = pd.to_datetime(so.index.astype(str)); so = so[(so.index.month >= 5) & (so.index <= pd.Timestamp(f'{anno}-09-20'))].dropna()
        l, = ax.plot(so.index, so.values, color='darkorange', marker='^', ms=6, lw=2, ls='-', alpha=.8)
        lines.append(l); labs.append('CWC da S2')
    eb = ax.errorbar(ins.date, ins['avg'], yerr=ins['std'], color='black', marker='*', ms=14, lw=2.5, capsize=4)
    lines.append(eb); labs.append('VWC in situ (± std)')
    ax.set_title(f'TOMATO {anno} – campo {campo} – {RON}, bpp {BPP} ({npx} pixel)', fontsize=FS, fontweight=FW)
    ax.set_ylabel('VWC/CWC [kg/m²]', fontsize=FS - 2, fontweight=FW)
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[10, 20]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.tick_params(labelsize=FS - 4); ax.grid(True, ls='--', alpha=.4); ax.axhline(0, color='#888', lw=1); ax.set_ylim(bottom=-0.1)
    ax.legend(lines, labs, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=FS - 5, frameon=False, borderaxespad=0)
fig.suptitle(f'ISAFORM pomodoro: VWC SAR V18–V21 ({RES}) vs in situ e CWC S2', fontsize=FS + 2, fontweight=FW, y=0.995)
fig.text(0.5, -0.005, 'Linee di spessore decrescente (V18 la più spessa, V21 la più sottile): dove le versioni coincidono si vedono una dentro l\'altra.', ha='center', fontsize=FS - 4, color='#555')
fig.tight_layout()
out = f'{BASE}/figures_V21/serie_ISAFORM_V18_V21_{RON}_bpp_{BPP}_{RES}.png'; os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches='tight'); print('salvato', out)
