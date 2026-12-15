"""Analisi pluriennale per sito.

1) Serie temporali per coltura (anni con shapefile colture e output di analysis_VWC_tempAp_debug):
   una figura per coltura, un pannello per anno. In ogni pannello, per data, media ± std (o mediana e 25-75%, SERIES_STAT)
   tra i campi del VWC SAR (una linea per orbita) e del CWC S2 (a 250 m il CWC aggregato 3x3 come il SAR).
   Oltre alla figura con tutti i campi, una figura per gruppo di ciclo (CYCLE_SPLIT): il ciclo di ogni
   campo è il 'ciclo_prevalente' di analysis_VWC_tempAp_debug (stats/flag_per_campo_*_merged_{RON}.xlsx),
   per anno e orbita: ogni serie di un'orbita usa l'etichetta di quella orbita. Il CWC di un gruppo usa i
   campi del gruppo in almeno un'orbita. Campi con ciclo 0 o senza tabella dei flag: gruppo a parte.
2) Mappe medie stagionali a 250 m (postproc_VWC), confronto tra anni: un pannello per periodo
   (winter, spring, summer, autumn, annuale), asse x = anno, orbite affiancate.
   Riga 1: mediana e 25-75% oppure media ± std dei pixel > 0 (SEASON_STATS); riga 2: quota di pixel a zero (suolo nudo per
   tutta la stagione). Punto vuoto: stagione con meno di MIN_DATES date nel merged.
   Statistiche su tutti i pixel in stagionali_per_anno_*_statistiche.xlsx.
"""
import os
import re
import sqlite3
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = sys.argv[1] if len(sys.argv) > 1 else "ApulianTav"   # es. python analysis_VWC_multiyear.py Cologne
SENS = 'S1'
V = 18
version = f'_V{V}'
TYPE = '250m_sm_avg'                # serie temporali: VWC per campo del merged

if SITO == 'ApulianTav':
    RONs = ['A146', 'D124']
    bpp = 0.1
    crops = ['Tomato', 'Winter cereals']
elif SITO == 'Cologne':
    RONs = ['D37', 'A88', 'D139']
    bpp = 0.12
    crops = ['Winter soft wheat', 'Spring soft wheat', 'Winter barley', 'Sugar beet']
elif SITO == 'JDS':
    RONs = ['A117', 'D95']
    bpp = 0.1
    crops = ['MAIZE', 'SOFT WHEAT', 'RICE', 'SOYBEAN', 'BARLEY']
else:
    raise ValueError(f"SITO non gestito: {SITO}")

ANNI = list(range(2015, 2027))  # si usano solo gli anni per cui esistono i file
ORBIT_S2, TRACK_S2 = 'U', '0'

DIR_VWC_FIELD = f'/home/rossi/VWC/output_VWC{version}/{SITO}/fieldscale_{{ANNO}}_{SENS}_{{RON}}_{bpp}{version}'
DIR_OPT_FIELD = f'/home/rossi/VWC/{SITO}/fieldscale_vwc_opt'
OPT_SFX = '' if TYPE == 'merged' else f'_{TYPE}'     # CWC alla stessa risoluzione del VWC (250 m: aggregato 3x3)
# tabelle per campo con il ciclo prevalente (calcolate sul merged da analysis_VWC_tempAp_debug)
FLAG_TABLE = (f'/home/rossi/VWC/{SITO}/plots_{{ANNO}}_{{RON}}{version}_{SENS}/stats/'
              f'flag_per_campo_{{CF}}_bpp_{bpp}_merged_{{RON}}.xlsx')
DIR_VWC_AVG = f'/home/rossi/output_VWC{version}_avg_250m/{SITO}'
OUT_DIR = f'/home/rossi/VWC/{SITO}/multiyear{version}'
os.makedirs(OUT_DIR, exist_ok=True)

PERIODI = ['winter', 'spring', 'summer', 'autumn', 'annual']
PERIODI_PLOT = ['winter', 'spring', 'summer', 'autumn']   # nel grafico l'annuale non c'è (resta nell'xlsx)
# stesse finestre di postproc_VWC (anno solare), come MMDD
PERIODO_MMDD = {'winter': ('0101', '0320'), 'spring': ('0321', '0620'), 'summer': ('0621', '0922'),
                'autumn': ('0923', '1231'), 'annual': ('0101', '1231')}
PERIODO_LABEL = {'winter': 'winter (1/1-20/3)', 'spring': 'spring (21/3-20/6)',
                 'summer': 'summer (21/6-22/9)', 'autumn': 'autumn (23/9-31/12)', 'annual': 'annuale'}

# statistica dei pixel > 0 nella figura stagionale (una figura per voce):
#   'median' -> mediana e 25-75%;  'mean' -> media ± deviazione standard
SEASON_STATS = ['median', 'mean']
# statistica tra i campi nelle serie temporali per coltura: 'mean' (media ± std) o 'median' (mediana e 25-75%)
SERIES_STAT = 'median'
# Serie per ciclo: una figura per gruppo (0 = nessun ciclo attivo o campo non classificato)
CYCLE_SPLIT = True
CYCLE_GROUPS = {1: 'ciclo 1', 2: 'ciclo 2', 0: 'nessun ciclo / non classificato'}
MIN_DATES = 5                  # stagioni con meno date nel merged: punto vuoto nel grafico
FS = 1.5                       # fattore per tutti i testi delle figure (1 = dimensioni originali)
plt.rcParams['font.size'] = 10 * FS   # testi senza dimensione esplicita (es. etichette dell'asse y delle serie)
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"

COL_REF = '#257de0'                                 # CWC S2
ORBIT_COLORS = ['#f47230', '#00b894', '#8e5ad8', '#d63a5e']   # VWC SAR, un colore fisso per orbita
RON_COLOR = {r: ORBIT_COLORS[i] for i, r in enumerate(RONs)}


############################################
# ---------------- HELPERS -----------------
############################################
def read_wide(path):
    """Tabella per campo (RASTER_ID x date YYYYMMDD) -> formato lungo (RASTER_ID, Date, value)."""
    df = pd.read_excel(path)
    df = df.loc[:, ~df.columns.astype(str).str.startswith('Unnamed')]
    dcols = [c for c in df.columns if re.fullmatch(r'\d{8}', str(c))]
    long = df.melt(id_vars=['RASTER_ID'], value_vars=dcols, var_name='Date', value_name='value')
    long['RASTER_ID'] = pd.to_numeric(long['RASTER_ID'], errors='coerce')
    long = long.dropna(subset=['RASTER_ID'])
    long['RASTER_ID'] = long['RASTER_ID'].astype(int)
    long['Date'] = pd.to_datetime(long['Date'].astype(str), format='%Y%m%d')
    return long


def quantiles_by_date(long):
    v = long.dropna(subset=['value'])
    if v.empty:
        return pd.DataFrame(columns=['q25', 'q50', 'q75', 'media', 'std', 'n_campi'], index=pd.DatetimeIndex([], name='Date'))
    g = v.groupby('Date')['value']
    q = g.quantile([.25, .5, .75]).unstack()
    q.columns = ['q25', 'q50', 'q75']
    q['media'] = g.mean()
    q['std'] = g.std()
    q['n_campi'] = g.size()
    return q


def load_crop_series(crop):
    """{anno: {'CWC S2': long, RON: long, ...}} solo per gli anni con almeno un file VWC."""
    cf = crop.replace(' ', '_')
    out = {}
    for anno in ANNI:
        d = {}
        for ron in RONs:
            p = os.path.join(DIR_VWC_FIELD.format(ANNO=anno, RON=ron),
                             f'VWC_{cf}_bpp_{bpp}_{TYPE}_mean_fieldscale_{anno}_{ron}.xlsx')
            if os.path.exists(p):
                d[ron] = read_wide(p)
        if not d:
            continue
        p_opt = os.path.join(DIR_OPT_FIELD, f'VWC_opt_{cf}{OPT_SFX}_mean_fieldscale_{anno}_{ORBIT_S2}{TRACK_S2}.xlsx')
        if os.path.exists(p_opt):
            opt = read_wide(p_opt)
            # stessi campi del VWC: unione dei campi presenti in almeno un'orbita
            ids = set().union(*[set(x['RASTER_ID']) for x in d.values()])
            d['CWC S2'] = opt[opt['RASTER_ID'].isin(ids)]
        else:
            print(f"  [{crop} {anno}] CWC S2 per campo non trovato: {p_opt}")
        out[anno] = d
    return out


def plot_crop_series(crop, series, group_label=None, file_tag=''):
    anni = sorted(series)
    ncol = min(3, len(anni))
    nrow = int(np.ceil(len(anni) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.2 * nrow), sharey=True, squeeze=False)
    rows = []
    for ax, anno in zip(axes.flat, anni):
        d = series[anno]
        items = ([('CWC S2', COL_REF, 'CWC S2')] if 'CWC S2' in d else []) + \
                [(r, RON_COLOR[r], f'VWC SAR {r}') for r in RONs if r in d]
        n_txt = []
        for key, col, lab in items:
            q = quantiles_by_date(d[key])
            q = q[q.index.year == anno] if key == 'CWC S2' else q   # S2: solo l'anno del pannello
            if q.empty:
                continue
            if SERIES_STAT == 'mean':
                c, lo, hi = q['media'], q['media'] - q['std'], q['media'] + q['std']
            else:
                c, lo, hi = q['q50'], q['q25'], q['q75']
            ax.fill_between(q.index, lo, hi, color=col, alpha=.15, lw=0)
            ax.plot(q.index, c, color=col, lw=2 if key == 'CWC S2' else 1.6, label=lab,
                    marker='o' if key != 'CWC S2' else None, ms=2.5)
            n_txt.append(f"{key}: {d[key]['RASTER_ID'].nunique()}")
            rows.append(q.reset_index().assign(anno=anno, fonte=key))
        ax.set_title(f'{anno}', fontsize=10 * FS)
        ax.text(0.99, 0.98, 'fields  ' + '  '.join(n_txt), transform=ax.transAxes, ha='right', va='top',
                fontsize=6.5 * FS, color='#444')
        ax.set_xlim(pd.Timestamp(anno, 1, 1), pd.Timestamp(anno, 12, 31))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.tick_params(labelsize=8 * FS)
        ax.grid(alpha=.3)
    for ax in axes.flat[len(anni):]:
        ax.set_visible(False)
    for i in range(nrow):
        axes[i, 0].set_ylabel('VWC SAR / CWC S2 [kg/m²]')
    # legenda unica con tutte le voci (CWC + orbite presenti in almeno un anno)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = ['CWC S2'] + [f'VWC SAR {r}' for r in RONs]
    labs = [l for l in order if l in handles]
    if not labs:   # nessuna serie con dati (es. gruppo di ciclo senza campi): niente figura
        plt.close(fig)
        print(f"  [{crop}{' - ' + group_label if group_label else ''}] nessun dato da disegnare, figura saltata")
        return
    fig.legend([handles[l] for l in labs], labs, loc='upper center', ncol=len(labs), fontsize=8 * FS,
               bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.suptitle(f'{SITO} - {crop}' + (f' - {group_label}' if group_label else '')
                 + f': VWC SAR ({TYPE}, bpp={bpp}) and CWC S2 by field '
                 + ('(mean ± std of the fields)' if SERIES_STAT == 'mean' else '(median and 25-75% tof the fields)'),
                 fontsize=11 * FS, y=1.04)
    fig.tight_layout()
    cf = crop.replace(' ', '_')
    sfx = 'media' if SERIES_STAT == 'mean' else 'mediana'
    path = os.path.join(OUT_DIR, f'serie_{cf}_bpp_{bpp}_{TYPE}_{sfx}{file_tag}.png')
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    if rows:
        pd.concat(rows, ignore_index=True)[['anno', 'fonte', 'Date', 'n_campi', 'media', 'std', 'q25', 'q50', 'q75']] \
            .to_excel(os.path.join(OUT_DIR, f'serie_{cf}_bpp_{bpp}_{TYPE}_statistiche{file_tag}.xlsx'), index=False)
    print(f"  salvato {path}")


def cycle_labels(crop, anno, ron):
    """RASTER_ID -> ciclo prevalente (1, 2, 0) per anno e orbita; None se la tabella non esiste."""
    p = FLAG_TABLE.format(ANNO=anno, RON=ron, CF=crop.replace(' ', '_'))
    if not os.path.exists(p):
        return None
    t = pd.read_excel(p, sheet_name='per_campo', usecols=['RASTER_ID', 'ciclo_prevalente'])
    t = t.dropna().drop_duplicates('RASTER_ID')
    return pd.Series(t['ciclo_prevalente'].astype(int).values, index=t['RASTER_ID'].astype(int).values)


def split_by_cycle(crop, series):
    """{gruppo: series filtrata} + tabella dei conteggi. Etichetta per orbita; CWC: campi del gruppo
    in almeno un'orbita. Campi assenti dalla tabella (o anno senza tabella) -> gruppo 0."""
    out = {g: {} for g in CYCLE_GROUPS}
    counts = []
    for anno, d in series.items():
        ids_by_group = {g: set() for g in CYCLE_GROUPS}
        per_group = {g: {} for g in CYCLE_GROUPS}
        for ron in [r for r in RONs if r in d]:
            lab = cycle_labels(crop, anno, ron)
            ids = d[ron]['RASTER_ID']
            g_of = ids.map(lab).fillna(0).astype(int) if lab is not None else pd.Series(0, index=ids.index)
            for g in CYCLE_GROUPS:
                sub = d[ron][g_of.values == g]
                if not sub.empty:
                    per_group[g][ron] = sub
                    ids_by_group[g] |= set(sub['RASTER_ID'])
                counts.append(dict(anno=anno, RON=ron, gruppo=CYCLE_GROUPS[g],
                                   n_campi=int(sub['RASTER_ID'].nunique()) if not sub.empty else 0,
                                   tabella_cicli=lab is not None))
        for g in CYCLE_GROUPS:
            if per_group[g] and 'CWC S2' in d:
                per_group[g]['CWC S2'] = d['CWC S2'][d['CWC S2']['RASTER_ID'].isin(ids_by_group[g])]
            if per_group[g]:
                out[g][anno] = per_group[g]
    return out, pd.DataFrame(counts)


def seasonal_map_path(ron, anno, periodo):
    sfx = '' if periodo == 'annual' else f'_{periodo}'
    return os.path.join(DIR_VWC_AVG, f'VWC_avg_{SENS}_{ron}_{bpp}_{anno}{sfx}_250m_smooth.tif')


def read_map(path):
    with rasterio.open(path) as s:
        a = s.read(1, masked=True).astype(np.float64).filled(np.nan)
    return a[np.isfinite(a)]


def season_dates(ron):
    """Numero di date del merged in ogni periodo (stesse finestre di postproc_VWC), per anno."""
    orb, trk = re.match(r'([A-Z])(\d+)', ron).groups()
    with sqlite3.connect(DB_NAME) as con:
        d = pd.read_sql("SELECT DISTINCT date FROM VWC_clipped WHERE site=? AND orbit=? AND track=? "
                        "AND bpp=? AND vers=? AND type='merged' AND sens=?",
                        con, params=(SITO, orb, trk, bpp, V, SENS))
    d = pd.to_datetime(d['date'].astype(str).str[:8], format='%Y%m%d')
    out = {}
    for anno in ANNI:
        dy = d[d.dt.year == anno]
        md = dy.dt.strftime('%m%d')
        for per, (a, b) in PERIODO_MMDD.items():
            out[(anno, per)] = int(((md >= a) & (md <= b)).sum())
    return out


def season_stats(ron):
    """Una riga per anno e periodo: statistiche della mappa media stagionale (tutti i pixel validi)."""
    n_dates = season_dates(ron)
    rows = []
    for anno in ANNI:
        for per in PERIODI:
            p = seasonal_map_path(ron, anno, per)
            if not os.path.exists(p):
                continue
            v = read_map(p)
            pos = v[v > 0]
            n_zero = int((v <= 0).sum())   # zeri (e residui numerici negativi ~1e-7)
            row = {'orbita': ron, 'anno': anno, 'periodo': per, 'n_date': n_dates.get((anno, per), np.nan),
                   'n_validi': v.size, 'n_zero': n_zero, 'frac_zero': n_zero / v.size if v.size else np.nan,
                   'n_pos': pos.size, 'media_con_zeri': v.mean() if v.size else np.nan,
                   'file': os.path.basename(p)}
            if pos.size:
                qs = np.percentile(pos, [5, 25, 50, 75, 95, 99])
                row.update(dict(zip(['q05', 'q25', 'q50', 'q75', 'q95', 'q99'], qs)),
                           media_pos=pos.mean(), std_pos=pos.std(), max=pos.max())
            rows.append(row)
    return rows


STAT_INFO = {
    'median': dict(c='q50', lo='q25', hi='q75', agg='median', nome='mediana',
                   desc='punto = mediana dei pixel > 0, barra = 25-75%'),
    'mean': dict(c='media_pos', lo='m_lo', hi='m_hi', agg='mean', nome='media',
                 desc='punto = media dei pixel > 0, barra = ± 1 deviazione standard'),
}


def plot_season_summary(st, stat='median'):
    """Per ogni stagione due pannelli a tutta larghezza: statistica dei pixel > 0 (sopra, vedi STAT_INFO) e quota
    di pixel a zero (sotto). Asse x = anno, orbite affiancate; asse y proprio per ogni stagione.
    Linea tratteggiata: mediana o media pluriennale della stagione (anni e orbite con almeno MIN_DATES date).
    Punto vuoto: meno di MIN_DATES date nel periodo. Grigio: anni senza mappe per nessuna orbita."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    info = STAT_INFO[stat]
    st = st.assign(m_lo=st['media_pos'] - st['std_pos'], m_hi=st['media_pos'] + st['std_pos'])
    C, LO, HI, AGG = info['c'], info['lo'], info['hi'], info['agg']
    anni = sorted(st['anno'].unique())
    mancanti = [a for a in range(anni[0], anni[-1] + 1) if a not in anni]
    rons = [r for r in RONs if r in set(st['orbita'])]
    off = {r: (i - (len(rons) - 1) / 2) * 0.18 for i, r in enumerate(rons)}
    n = len(PERIODI_PLOT)
    # per stagione: riga vuota (spazio per il titolo), VWC, zeri
    fig, axes = plt.subplots(3 * n, 1, figsize=(14, 4.2 * n + 1.5), sharex=True, squeeze=False,
                             gridspec_kw={'height_ratios': [0.28, 2.2, 1] * n, 'hspace': 0.12})
    axes = axes[:, 0]
    for k in range(n):
        axes[3 * k].set_visible(False)
    axes = [ax for i, ax in enumerate(axes) if i % 3]
    for k, per in enumerate(PERIODI_PLOT):
        a1, a2 = axes[2 * k], axes[2 * k + 1]
        sp = st[st.periodo == per]
        ok = sp[sp['n_date'] >= MIN_DATES]
        for ax in (a1, a2):
            ref = (ok[C] if ax is a1 else 100 * ok['frac_zero']).agg(AGG)
            if np.isfinite(ref):
                ax.axhline(ref, color='#777', ls='--', lw=1, zorder=1)
            for a in mancanti:
                ax.axvspan(a - 0.5, a + 0.5, color='#e6e6e6', lw=0, zorder=0)
        for r in rons:
            s = sp[sp.orbita == r].sort_values('anno')
            if s.empty:
                continue
            # anni mancanti come NaN: la linea di guida si interrompe invece di attraversare il buco
            s = s.set_index('anno').reindex(range(anni[0], anni[-1] + 1)).rename_axis('anno').reset_index()
            s = s[s['anno'].between(s.dropna(subset=[C])['anno'].min(), s.dropna(subset=[C])['anno'].max())]
            x = s['anno'] + off[r]
            col = RON_COLOR[r]
            few = (s['n_date'] < MIN_DATES).values
            a1.vlines(x, s[LO], s[HI], color=col, lw=1.2, alpha=.45, zorder=2)
            a1.plot(x, s[C], color=col, lw=0.8, alpha=.5, zorder=2)          # guida tra gli anni
            a1.scatter(x[~few], s[C][~few], color=col, s=40, zorder=3, edgecolor='white', lw=0.8)
            a1.scatter(x[few], s[C][few], facecolor='white', edgecolor=col, s=40, zorder=3, lw=1.5)
            z = 100 * s['frac_zero']
            a2.plot(x, z, color=col, lw=0.8, alpha=.5, zorder=2)
            a2.scatter(x[~few], z[~few], color=col, s=22, zorder=3)
            a2.scatter(x[few], z[few], facecolor='white', edgecolor=col, s=22, zorder=3, lw=1.3)
        a1.set_ylim(bottom=0)
        a2.set_ylim(bottom=0)
        for a in mancanti:
            a1.text(a, 0.5, 'nessuna\nmappa', transform=a1.get_xaxis_transform(), ha='center', va='center',
                    fontsize=7 * FS, color='#888')
        a1.set_ylabel('VWC pixel > 0\n[kg/m²]', fontsize=8 * FS)
        a2.set_ylabel('zeri [%]', fontsize=8 * FS)
        a1.set_title(PERIODO_LABEL[per], fontsize=9.5 * FS, loc='left', fontweight='bold')
        for ax in (a1, a2):
            ax.grid(axis='y', alpha=.3)
            ax.tick_params(labelsize=8 * FS)
    axes[-1].set_xticks(range(anni[0], anni[-1] + 1))
    axes[-1].set_xlim(anni[0] - 0.6, anni[-1] + 0.6)
    handles = [Line2D([], [], color=RON_COLOR[r], marker='o', ms=8, lw=1.2, label=r) for r in rons] + \
              [Line2D([], [], color='#555', marker='o', ms=8, mfc='white', mew=1.5, lw=0, label=f'< {MIN_DATES} date nel periodo'),
               Line2D([], [], color='#777', ls='--', lw=1, label=f"{info['nome']} pluriennale")]
    if mancanti:
        handles.append(Patch(color='#e6e6e6', label='nessuna mappa'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize=8 * FS, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f'{SITO} - bpp={bpp}: VWC medio stagionale a 250 m, confronto tra anni\n'
                 f"{info['desc']}", fontsize=10 * FS, y=0.995)
    fig.subplots_adjust(top=0.95, bottom=0.04, left=0.09, right=0.98)
    path = os.path.join(OUT_DIR, f"stagionali_per_anno_{SENS}_{bpp}_{info['nome']}.png")
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"  salvato {path}")


############################################
# ----------------- MAIN -------------------
############################################
print(f"===== {SITO}: serie temporali per coltura =====")
for crop in crops:
    series = load_crop_series(crop)
    if not series:
        print(f"[{crop}] nessun file VWC per campo trovato. Salto.")
        continue
    print(f"[{crop}] anni: {sorted(series)}")
    plot_crop_series(crop, series)
    if CYCLE_SPLIT:
        by_cycle, counts = split_by_cycle(crop, series)
        senza = sorted(int(a) for a in counts.loc[~counts['tabella_cicli'], 'anno'].unique())
        if senza:
            print(f"  [{crop}] anni senza tabella dei cicli (campi nel gruppo 0): {senza}")
        for g, ser in by_cycle.items():
            if ser:
                plot_crop_series(crop, ser, CYCLE_GROUPS[g], f'_ciclo{g}')
        cf = crop.replace(' ', '_')
        counts.pivot_table(index=['anno', 'RON'], columns='gruppo', values='n_campi', aggfunc='sum') \
            .reset_index().to_excel(os.path.join(OUT_DIR, f'serie_{cf}_bpp_{bpp}_{TYPE}_campi_per_ciclo.xlsx'),
                                    index=False)

print(f"\n===== {SITO}: mappe stagionali a 250 m, confronto tra anni =====")
all_stats = []
for ron in RONs:
    all_stats += season_stats(ron)
if all_stats:
    st = pd.DataFrame(all_stats)
    out = os.path.join(OUT_DIR, f'stagionali_per_anno_{SENS}_{bpp}_statistiche.xlsx')
    st.to_excel(out, index=False)
    print(f"  salvato {out}")
    for stat in SEASON_STATS:
        plot_season_summary(st, stat)
else:
    print(f"  nessuna mappa stagionale in {DIR_VWC_AVG}")
