import os
import re
import glob
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

############################################
# -------------- STILE GRAFICI -------------
############################################
FS_LABEL = 22     # etichette degli assi
FS_TICK = 18      # numeri sulle tacche degli assi
FS_LEGEND = 16    # legende
FS_TITLE = 20     # titoli dei pannelli
LEGEND_NCOL = 4   # n° di colonne della legenda sotto le figure
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)   # nasconde gli avvisi 'findfont' sul grassetto
plt.rcParams.update({
    'font.weight': 'bold',
    'axes.labelsize': FS_LABEL, 'axes.labelweight': 'bold',
    'axes.titlesize': FS_TITLE, 'axes.titleweight': 'bold',
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEGEND, 'legend.title_fontsize': FS_LEGEND,
    'figure.titlesize': FS_TITLE + 2, 'figure.titleweight': 'bold',
    'mathtext.default': 'bf',
})

############################################
# -------------- PARAMETERS ----------------
############################################
SITO = 'ApulianTav'
SENS = 'SAO1'
BASE = f'/home/rossi/VWC/{SITO}'
OUT_DIR = f'{BASE}/confronto_soglie_{SENS}'

# Versioni da confrontare: nome -> (tabella per anno/orbita, tabella per classe d'angolo o None)
# Le versioni il cui file non esiste vengono saltate con un avviso.
VERSIONI = {
    'campo':         (f'{BASE}/summary_VHVV_NDVI_{SENS}.xlsx', None),
    'pixel masked0': (f'{BASE}/summary_VHVV_NDVI_pixel_{SENS}_masked0.xlsx',
                      f'{BASE}/summary_VHVV_NDVI_pixel_INC_{SENS}_masked0.xlsx'),
    'pixel masked1': (f'{BASE}/summary_VHVV_NDVI_pixel_{SENS}_masked1.xlsx',
                      f'{BASE}/summary_VHVV_NDVI_pixel_INC_{SENS}_masked1.xlsx'),
    'grid masked0':  (f'{BASE}/summary_VHVV_NDVI_grid_{SENS}_masked0.xlsx',
                      f'{BASE}/summary_VHVV_NDVI_grid_INC_{SENS}_masked0.xlsx'),
    'grid masked1':  (f'{BASE}/summary_VHVV_NDVI_grid_{SENS}_masked1.xlsx',
                      f'{BASE}/summary_VHVV_NDVI_grid_INC_{SENS}_masked1.xlsx'),
}
GRUPPO_INC = 'ALL'   # per il confronto per angolo: 'ALL' (tutte le orbite) oppure una singola orbita, es. 'D124'

# ---- Soglia unificata: tutte le orbite (quindi tutti gli angoli) e tutti gli anni in un'unica regressione ----
SITI_UNIFICATI = ['ApulianTav', 'Cologne']   # una soglia per sito; con 2 o più siti anche la soglia comune
NDVI_SOGLIA = 0.3                            # NDVI a cui si valuta la retta (come negli script di analisi)
# Dati cumulati per orbita scritti dagli script di analisi (percorso relativo a /home/rossi/VWC/{sito}).
# Le chiavi sono le stesse di VERSIONI, così i colori coincidono; le versioni senza file vengono saltate.
CSV_VERSIONI = {
    'campo':         f'fieldscale_ndvi_{SENS}_bare_th/merged_NDVI_VHVV_allyears_{SENS}_*.csv',
    'pixel masked0': f'pixelscale_ndvi_{SENS}_bare_th_masked0/merged_NDVI_VHVV_pixel_allyears_{SENS}_*.csv',
    'pixel masked1': f'pixelscale_ndvi_{SENS}_bare_th_masked1/merged_NDVI_VHVV_pixel_allyears_{SENS}_*.csv',
    # griglia: i grid_stats contengono tutte le celle con le % di NaN, così il filtro si decide qui sotto
    'grid masked0':  f'gridscale9km_ndvi_{SENS}_bare_th_masked0/grid_stats_*_{SENS}_*.xlsx',
    'grid masked1':  f'gridscale9km_ndvi_{SENS}_bare_th_masked1/grid_stats_*_{SENS}_*.xlsx',
}
# Filtro sulle celle del grigliato (solo versioni grid): % max di pixel NaN per tenere una cella in una data
MAX_NAN_NDVI = 25
MAX_NAN_VHVV = 25

os.makedirs(OUT_DIR, exist_ok=True)


############################################
# ----------- LETTURA DELLE TABELLE --------
############################################
def leggi(path, versione):
    """Legge una tabella riassuntiva e aggiunge la colonna VERSIONE (None se il file non c'è)."""
    if path is None:
        return None
    if not os.path.exists(path):
        print(f"[WARN] {versione}: file non trovato, versione saltata -> {path}")
        return None
    df = pd.read_excel(path)
    df['ANNO'] = df['ANNO'].astype(str)
    if 'THRESHOLD_STD' not in df.columns:      # es. tabella a scala di campo (senza std)
        df['THRESHOLD_STD'] = np.nan
    return df.assign(VERSIONE=versione)


tab, tab_inc = [], []
for versione, (f_main, f_inc) in VERSIONI.items():
    d = leggi(f_main, versione)
    if d is not None:
        tab.append(d)
    d = leggi(f_inc, versione)
    if d is not None:
        if 'GRUPPO' not in d.columns:          # tabelle prodotte prima dell'analisi per orbita
            d['GRUPPO'] = 'ALL'
        tab_inc.append(d)

if not tab:
    raise SystemExit("Nessuna tabella trovata: controlla BASE e VERSIONI.")

df = pd.concat(tab, ignore_index=True)
versioni = [v for v in VERSIONI if v in df['VERSIONE'].unique()]
colori = dict(zip(VERSIONI, plt.cm.tab10(np.arange(len(VERSIONI)))))   # colore fisso per versione, in tutte le figure
rons = sorted(df['RON'].unique())

# Riga "tutti gli anni" (ANNO = 'AAAA-AAAA') e righe dei singoli anni
is_cum = df['ANNO'].str.contains('-')
df_cum = df[is_cum]
df_anni = df[~is_cum].copy()
df_anni['ANNO'] = df_anni['ANNO'].astype(int)


def legenda_sotto(fig, ax, titolo='Versione'):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, title=titolo, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(labels), LEGEND_NCOL), frameon=False)


############################################
# --- 1) SOGLIA E R CUMULATI PER ORBITA ----
############################################
if not df_cum.empty:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    x0 = np.arange(len(rons))
    larg = 0.8 / len(versioni)
    for i, v in enumerate(versioni):
        d = df_cum[df_cum['VERSIONE'] == v].set_index('RON').reindex(rons)
        xx = x0 - 0.4 + larg * (i + 0.5)
        ax1.errorbar(xx, d['THRESHOLD'], yerr=d['THRESHOLD_STD'], fmt='o', markersize=10,
                     capsize=4, color=colori[v], markeredgecolor='k', label=v)
        ax2.plot(xx, d['R_VHVV_NDVI'], 'o', markersize=10, color=colori[v], markeredgecolor='k', label=v)
    for ax in (ax1, ax2):
        ax.set_xticks(x0)
        ax.set_xticklabels(rons)
        ax.set_xlabel('RON')
        ax.grid(True, linestyle='--', alpha=0.5)
    ax1.set_ylabel('Threshold [dB]')
    ax1.set_title('VH/VV a NDVI = 0.3 (± std)')
    ax2.set_ylabel('R VH/VV - NDVI')
    ax2.set_ylim([0, 1])
    ax2.set_title('Correlazione')
    anni_cum = ', '.join(sorted(df_cum['ANNO'].unique()))
    fig.suptitle(f'Confronto soglie - {SITO} {SENS} - tutti gli anni ({anni_cum})')
    plt.tight_layout()
    legenda_sotto(fig, ax1)
    fig.savefig(f'{OUT_DIR}/confronto_soglie_cumulate_{SENS}.png', bbox_inches='tight')
    plt.close(fig)


############################################
# ------ 2) SOGLIA PER ANNO E PER ORBITA ---
############################################
if not df_anni.empty:
    fig, axes = plt.subplots(1, len(rons), figsize=(7 * len(rons), 6.5), sharey=True, squeeze=False)
    for ax, ron in zip(axes[0], rons):
        for v in versioni:
            d = df_anni[(df_anni['VERSIONE'] == v) & (df_anni['RON'] == ron)].sort_values('ANNO')
            if d.empty:
                continue
            ax.errorbar(d['ANNO'], d['THRESHOLD'], yerr=d['THRESHOLD_STD'], fmt='o-', markersize=8,
                        capsize=3, color=colori[v], markeredgecolor='k', label=v)
        ax.set_title(ron)
        ax.set_xlabel('Anno')
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(True, linestyle='--', alpha=0.5)
    axes[0][0].set_ylabel('Threshold [dB]')
    fig.suptitle(f'Soglia per anno - {SITO} {SENS}')
    plt.tight_layout()
    # legenda con tutte le versioni presenti (anche se mancano nel primo pannello)
    for v in versioni:
        axes[0][0].plot([], [], 'o-', color=colori[v], markeredgecolor='k', label=v)
    h, l = axes[0][0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), title='Versione', loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(uniq), LEGEND_NCOL), frameon=False)
    fig.savefig(f'{OUT_DIR}/confronto_soglie_per_anno_{SENS}.png', bbox_inches='tight')
    plt.close(fig)


############################################
# ---- 3) SOGLIA E R PER ANGOLO D'INCIDENZA -
############################################
df_inc = pd.concat(tab_inc, ignore_index=True) if tab_inc else pd.DataFrame()
if not df_inc.empty:
    df_inc = df_inc[df_inc['GRUPPO'] == GRUPPO_INC].copy()
if not df_inc.empty:
    # centro della classe d'angolo, da etichette tipo '27-30'
    lim = df_inc['INC_RANGE'].astype(str).str.extract(r'([\d.]+)-([\d.]+)').astype(float)
    df_inc['INC_CENTRO'] = lim.mean(axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    for v in versioni:
        d = df_inc[df_inc['VERSIONE'] == v].sort_values('INC_CENTRO')
        if d.empty:
            continue
        ax1.errorbar(d['INC_CENTRO'], d['THRESHOLD'], yerr=d['THRESHOLD_STD'], fmt='o-', markersize=8,
                     capsize=3, color=colori[v], markeredgecolor='k', label=v)
        ax2.plot(d['INC_CENTRO'], d['R_VHVV_NDVI'], 'o-', markersize=8, color=colori[v], markeredgecolor='k', label=v)
    for ax in (ax1, ax2):
        ax.set_xlabel('Incidence angle [°]')
        ax.grid(True, linestyle='--', alpha=0.5)
    ax1.set_ylabel('Threshold [dB]')
    ax1.set_title('VH/VV a NDVI = 0.3 (± std)')
    ax2.set_ylabel('R VH/VV - NDVI')
    ax2.set_ylim([0, 1])
    ax2.set_title('Correlazione')
    fig.suptitle(f'Confronto per angolo d\'incidenza - {SITO} {SENS} - orbite: {GRUPPO_INC}')
    plt.tight_layout()
    legenda_sotto(fig, ax1)
    fig.savefig(f'{OUT_DIR}/confronto_soglie_INC_{GRUPPO_INC}_{SENS}.png', bbox_inches='tight')
    plt.close(fig)
else:
    print(f"[WARN] nessuna tabella per angolo d'incidenza con GRUPPO = {GRUPPO_INC}")


############################################
# --- 4) SOGLIA UNIFICATA PER SITO E TRA SITI
############################################
@lru_cache(maxsize=None)
def leggi_grid_stats(f):
    """grid_stats_*.xlsx completo (tutte le celle), con le colonne VHVV e RON uniformate. Letto una volta sola."""
    d = pd.read_excel(f)
    col = [c for c in d.columns if str(c).startswith('VHVV_') and not str(c).endswith('_PCT')][0]
    d = d.rename(columns={col: 'VHVV'})
    d['RON'] = col.replace('VHVV_', '')
    return d


def leggi_blocchi(f):
    """Blocchi di (NDVI, VHVV, RON): dai CSV cumulati a blocchi, oppure da un grid_stats_*.xlsx
    tenendo solo le celle con % di NaN entro MAX_NAN_NDVI e MAX_NAN_VHVV."""
    if f.endswith('.xlsx'):
        d = leggi_grid_stats(f)
        ok = (d['NDVI_NAN_PCT'] <= MAX_NAN_NDVI) & (d['VHVV_NAN_PCT'] <= MAX_NAN_VHVV)
        yield d.loc[ok, ['NDVI', 'VHVV', 'RON']]
    else:
        yield from pd.read_csv(f, usecols=['NDVI', 'VHVV', 'RON'], chunksize=2_000_000)


def accumula(files):
    """Somme per la regressione VH/VV vs NDVI, lette a blocchi (vanno bene anche file molto grandi)."""
    acc = {'n': 0, 'sx': 0.0, 'sy': 0.0, 'sxx': 0.0, 'syy': 0.0, 'sxy': 0.0, 'sw2': 0.0}
    rons = set()
    for f in files:
        for ch in leggi_blocchi(f):
            x = ch['NDVI'].to_numpy(np.float64)
            y = ch['VHVV'].to_numpy(np.float64)
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            acc['n'] += len(x)
            acc['sw2'] += len(x)          # peso 1 per punto
            acc['sx'] += x.sum()
            acc['sy'] += y.sum()
            acc['sxx'] += (x * x).sum()
            acc['syy'] += (y * y).sum()
            acc['sxy'] += (x * y).sum()
            rons.update(ch['RON'].astype(str).unique())
    return acc, rons


def pesa_siti(accs):
    """Somme combinate con lo stesso peso totale per ogni sito: ogni punto pesa 1 / (n° punti del suo sito)."""
    out = {k: 0.0 for k in accs[0]}
    for a in accs:
        f = 1.0 / a['n']
        for k in ('n', 'sx', 'sy', 'sxx', 'syy', 'sxy'):
            out[k] += a[k] * f
        out['sw2'] += a['sw2'] * f**2
    out['n_punti'] = sum(a['n'] for a in accs)
    return out


def soglia_da_somme(acc, x0=NDVI_SOGLIA):
    """Retta, soglia (dB) a NDVI = x0 e sua deviazione standard, con le stesse formule degli script di analisi.
    Con somme pesate (pesa_siti) è una regressione pesata: la numerosità usata per std e errori è quella efficace,
    n_eff = (somma pesi)^2 / somma pesi^2; senza pesi n_eff = n e i risultati coincidono con quelli non pesati."""
    W = acc['n']                                   # somma dei pesi (= n° punti se non pesato)
    n_eff = W**2 / acc['sw2']
    if n_eff < 3:
        return None
    mx, my = acc['sx'] / W, acc['sy'] / W
    sxx = acc['sxx'] - W * mx**2
    syy = acc['syy'] - W * my**2
    sxy = acc['sxy'] - W * mx * my
    slope = sxy / sxx
    intercept = my - slope * mx
    s_res = np.sqrt(max(syy - slope * sxy, 0.0) / W * n_eff / (n_eff - 2))
    y0 = intercept + slope * x0
    sd_lin = s_res * np.sqrt(1 + 1/n_eff + (x0 - mx)**2 / (n_eff * sxx / W))
    return {'N': int(acc.get('n_punti', W)), 'N_EFF': n_eff, 'SLOPE': slope, 'INTERCEPT': intercept,
            'THRESHOLD': 10 * np.log10(y0) if y0 > 0 else np.nan,
            'THRESHOLD_STD': 10 / np.log(10) * sd_lin / y0 if y0 > 0 else np.nan,
            'R_VHVV_NDVI': sxy / np.sqrt(sxx * syy)}


uni_rows = []
for v, patt in CSV_VERSIONI.items():
    acc_tot, siti_ok, rons_tot, acc_siti = None, [], [], []
    filtro = f'NDVI<={MAX_NAN_NDVI}%, VHVV<={MAX_NAN_VHVV}%' if patt.endswith('.xlsx') else ''
    for sito in SITI_UNIFICATI:
        files = sorted(glob.glob(f'/home/rossi/VWC/{sito}/{patt}'))
        if not files:
            print(f"[WARN] soglia unificata {v} - {sito}: nessun CSV trovato ({patt})")
            continue
        acc, rr = accumula(files)
        res = soglia_da_somme(acc)
        if res is None:
            continue
        uni_rows.append({'VERSIONE': v, 'SITO': sito, 'PESO': '', 'RON': ', '.join(sorted(rr)), 'FILTRO_NAN': filtro, **res})
        acc_siti.append(acc)
        acc_tot = acc if acc_tot is None else {k: acc_tot[k] + acc[k] for k in acc}
        siti_ok.append(sito)
        rons_tot += [f'{sito}:{r}' for r in sorted(rr)]
    # soglia comune a tutti i siti disponibili per questa versione
    if len(siti_ok) >= 2:
        # (a) ogni punto pesa uguale: il sito con più punti pesa di più
        res = soglia_da_somme(acc_tot)
        if res is not None:
            uni_rows.append({'VERSIONE': v, 'SITO': ' + '.join(siti_ok), 'PESO': 'punti',
                             'RON': ', '.join(rons_tot), 'FILTRO_NAN': filtro, **res})
        # (b) ogni sito pesa uguale (regressione pesata)
        res = soglia_da_somme(pesa_siti(acc_siti))
        if res is not None:
            uni_rows.append({'VERSIONE': v, 'SITO': ' + '.join(siti_ok) + ' (pesi uguali)', 'PESO': 'sito',
                             'RON': ', '.join(rons_tot), 'FILTRO_NAN': filtro, **res})

df_uni = pd.DataFrame(uni_rows, columns=['VERSIONE', 'SITO', 'PESO', 'RON', 'FILTRO_NAN', 'N', 'N_EFF', 'SLOPE', 'INTERCEPT',
                                         'THRESHOLD', 'THRESHOLD_STD', 'R_VHVV_NDVI'])
print(df_uni)

if not df_uni.empty:
    siti_x = list(dict.fromkeys(df_uni['SITO']))              # siti singoli, poi la combinazione
    vers_u = [v for v in CSV_VERSIONI if v in df_uni['VERSIONE'].unique()]
    col_u = {v: colori.get(v, plt.cm.tab10(i)) for i, v in enumerate(vers_u)}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    x0 = np.arange(len(siti_x))
    larg = 0.8 / len(vers_u)
    for i, v in enumerate(vers_u):
        d = df_uni[df_uni['VERSIONE'] == v].set_index('SITO').reindex(siti_x)
        xx = x0 - 0.4 + larg * (i + 0.5)
        ax1.errorbar(xx, d['THRESHOLD'], yerr=d['THRESHOLD_STD'], fmt='o', markersize=10,
                     capsize=4, color=col_u[v], markeredgecolor='k', label=v)
        ax2.plot(xx, d['R_VHVV_NDVI'], 'o', markersize=10, color=col_u[v], markeredgecolor='k', label=v)
    for ax in (ax1, ax2):
        ax.set_xticks(x0)
        ax.set_xticklabels([s_.replace(' + ', ' +\n').replace(' (pesi', '\n(pesi') for s_ in siti_x])
        ax.set_xlabel('Sito')
        ax.grid(True, linestyle='--', alpha=0.5)
    ax1.set_ylabel('Threshold [dB]')
    ax1.set_title(f'VH/VV a NDVI = {NDVI_SOGLIA} (± std)')
    ax2.set_ylabel('R VH/VV - NDVI')
    ax2.set_ylim([0, 1])
    ax2.set_title('Correlazione')
    fig.suptitle(f'Soglia unificata (tutte le orbite e tutti gli angoli) - {SENS}')
    plt.tight_layout()
    legenda_sotto(fig, ax1)
    fig.savefig(f'{OUT_DIR}/soglia_unificata_{SENS}.png', bbox_inches='tight')
    plt.close(fig)


############################################
# -- 5) MASCHERAMENTO DELLE CELLE (CAT) ----
############################################
# Per ogni sito e versione a griglia: quante celle x date superano le soglie di NaN e per quale motivo
CATEGORIE = ['valide', 'escluse NDVI', 'escluse VH/VV', 'escluse entrambi']
COL_CAT = {'valide': '#5ab4ac', 'escluse NDVI': '#d8b365', 'escluse VH/VV': '#8c510a', 'escluse entrambi': '#bdbdbd'}   # diversi dai colori delle versioni

grid_vers = [v for v, patt in CSV_VERSIONI.items() if patt.endswith('.xlsx')]
mask_data = {}        # (sito, versione) -> DataFrame con NDVI_NAN_PCT, VHVV_NAN_PCT, RON, CATEGORIA
for sito in SITI_UNIFICATI:
    for v in grid_vers:
        files = sorted(glob.glob(f'/home/rossi/VWC/{sito}/{CSV_VERSIONI[v]}'))
        if not files:
            continue
        d = pd.concat([leggi_grid_stats(f)[['CAT', 'RON', 'NDVI_NAN_PCT', 'VHVV_NAN_PCT']] for f in files], ignore_index=True)
        over_n = (d['NDVI_NAN_PCT'] > MAX_NAN_NDVI) | (d['NDVI_NAN_PCT'] >= 100)
        over_v = (d['VHVV_NAN_PCT'] > MAX_NAN_VHVV) | (d['VHVV_NAN_PCT'] >= 100)
        d['CATEGORIA'] = np.select([~over_n & ~over_v, over_n & ~over_v, ~over_n & over_v],
                                   CATEGORIE[:3], default=CATEGORIE[3])
        mask_data[(sito, v)] = d

mask_rows = []
for (sito, v), d in mask_data.items():
    for ron, g in [('ALL', d)] + list(d.groupby('RON')):
        pct = g['CATEGORIA'].value_counts(normalize=True).reindex(CATEGORIE, fill_value=0) * 100
        mask_rows.append({'SITO': sito, 'VERSIONE': v, 'RON': ron, 'N_CELLE_DATE': len(g),
                          'PCT_VALIDE': pct['valide'], 'PCT_ESCLUSE_NDVI': pct['escluse NDVI'],
                          'PCT_ESCLUSE_VHVV': pct['escluse VH/VV'], 'PCT_ESCLUSE_ENTRAMBI': pct['escluse entrambi'],
                          'MEDIANA_NAN_NDVI': g['NDVI_NAN_PCT'].median(), 'MEDIANA_NAN_VHVV': g['VHVV_NAN_PCT'].median(),
                          'FILTRO_NAN': f'NDVI<={MAX_NAN_NDVI}%, VHVV<={MAX_NAN_VHVV}%'})
df_mask = pd.DataFrame(mask_rows)
if not df_mask.empty:
    print(df_mask[df_mask['RON'] == 'ALL'])

    siti_m = [s_ for s_ in SITI_UNIFICATI if any(k[0] == s_ for k in mask_data)]
    bins = np.arange(0, 102.5, 2.5)
    fig, axes = plt.subplots(len(siti_m), 3, figsize=(24, 6 * len(siti_m)), squeeze=False)
    for riga, sito in zip(axes, siti_m):
        ax_v, ax_n, ax_b = riga
        vers_s = [v for v in grid_vers if (sito, v) in mask_data]
        for v in vers_s:
            d = mask_data[(sito, v)]
            w = np.full(len(d), 100 / len(d))       # % di celle x date
            ax_v.hist(d['VHVV_NAN_PCT'], bins=bins, weights=w, histtype='step', linewidth=2.5,
                      color=colori.get(v), label=v)
            ax_n.hist(d['NDVI_NAN_PCT'], bins=bins, weights=w, histtype='step', linewidth=2.5,
                      color=colori.get(v), label=v)
        ax_v.axvline(MAX_NAN_VHVV, color='r', linestyle='--', linewidth=2)
        ax_n.axvline(MAX_NAN_NDVI, color='r', linestyle='--', linewidth=2)
        ax_v.set_title(f'{sito} - pixel VH/VV NaN per cella')
        ax_n.set_title(f'{sito} - pixel NDVI NaN per cella')
        for ax in (ax_v, ax_n):
            ax.set_xlabel('% pixel NaN nella cella')
            ax.set_ylabel('% celle x date')
            ax.set_xlim([0, 100])
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='upper center')

        # barre impilate: esito del filtro per versione
        left = np.zeros(len(vers_s))
        for c in CATEGORIE:
            val = np.array([df_mask.query("SITO == @sito and VERSIONE == @v and RON == 'ALL'")[
                {'valide': 'PCT_VALIDE', 'escluse NDVI': 'PCT_ESCLUSE_NDVI',
                 'escluse VH/VV': 'PCT_ESCLUSE_VHVV', 'escluse entrambi': 'PCT_ESCLUSE_ENTRAMBI'}[c]].iloc[0]
                for v in vers_s])
            ax_b.barh(vers_s, val, left=left, color=COL_CAT[c], edgecolor='k', label=c)
            for y_, (l_, w_) in enumerate(zip(left, val)):
                if w_ >= 6:
                    ax_b.text(l_ + w_ / 2, y_, f'{w_:.0f}%', ha='center', va='center', color='k')
            left += val
        ax_b.set_xlim([0, 100])
        ax_b.set_xlabel('% celle x date')
        ax_b.set_title(f'{sito} - esito del filtro')
        ax_b.grid(True, axis='x', linestyle='--', alpha=0.5)
        ax_b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)

    fig.suptitle(f'Mascheramento delle celle del grigliato - {SENS} - soglie: NDVI <= {MAX_NAN_NDVI}%, VH/VV <= {MAX_NAN_VHVV}% (- - soglia)')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/mascheramento_celle_{SENS}.png', bbox_inches='tight')
    plt.close(fig)
else:
    print("[WARN] nessun grid_stats trovato: statistica sul mascheramento delle celle non calcolata")


# ---- Distribuzione della % di NaN per CAT, solo nelle date in cui la cella è tenuta (categoria 'valide') ----
cat_rows = []
for (sito, v), d in mask_data.items():
    tot = d.groupby('CAT').size()
    val = d[d['CATEGORIA'] == 'valide']
    for cat, g in val.groupby('CAT'):
        cat_rows.append({'SITO': sito, 'VERSIONE': v, 'CAT': cat, 'N_DATE': int(tot[cat]), 'N_DATE_VALIDE': len(g),
                         'PCT_DATE_VALIDE': 100 * len(g) / tot[cat],
                         'NAN_VHVV_MEDIANA': g['VHVV_NAN_PCT'].median(), 'NAN_VHVV_P90': g['VHVV_NAN_PCT'].quantile(0.9),
                         'NAN_NDVI_MEDIANA': g['NDVI_NAN_PCT'].median(), 'NAN_NDVI_P90': g['NDVI_NAN_PCT'].quantile(0.9)})
df_cat = pd.DataFrame(cat_rows)

for v in grid_vers:
    siti_v = [s_ for s_ in SITI_UNIFICATI if (s_, v) in mask_data]
    if not siti_v:
        continue
    fig, axes = plt.subplots(len(siti_v), 2, figsize=(26, 5.5 * len(siti_v)), squeeze=False)
    for riga, sito in zip(axes, siti_v):
        val = mask_data[(sito, v)].query("CATEGORIA == 'valide'")
        for ax, col, soglia, nome, colore in [(riga[0], 'VHVV_NAN_PCT', MAX_NAN_VHVV, 'VH/VV', '#8c510a'),
                                              (riga[1], 'NDVI_NAN_PCT', MAX_NAN_NDVI, 'NDVI', '#d8b365')]:
            if val.empty:
                ax.set_axis_off()
                continue
            ordine = val.groupby('CAT')[col].median().sort_values().index      # CAT ordinate per mediana
            dati = [val.loc[val['CAT'] == c, col].to_numpy() for c in ordine]
            ax.boxplot(dati, positions=np.arange(len(dati)), widths=0.7, whis=(5, 95), showfliers=False,
                       patch_artist=True, boxprops=dict(facecolor=colore, edgecolor=colore),
                       medianprops=dict(color='k', linewidth=1.5), whiskerprops=dict(color=colore),
                       capprops=dict(color=colore))
            ax.axhline(soglia, color='r', linestyle='--', linewidth=2)
            ax.set_xticks([])
            ax.set_xlim([-1, len(dati)])
            ax.set_ylim([0, max(soglia * 1.1, 1)])
            ax.set_xlabel(f'CAT ordinate per mediana ({len(dati)} celle)')
            ax.set_ylabel(f'% pixel {nome} NaN')
            ax.set_title(f'{sito} - {nome}: date tenute per ogni CAT')
            ax.grid(True, axis='y', linestyle='--', alpha=0.5)
    fig.suptitle(f'% di NaN per CAT nelle date tenute - {v} - {SENS} (box: 25-75%, baffi: 5-95%, - - soglia)')
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/nan_per_cat_{v.replace(" ", "_")}_{SENS}.png', bbox_inches='tight')
    plt.close(fig)


############################################
# ---------- TABELLE DI CONFRONTO ----------
############################################
out_xlsx = f'{OUT_DIR}/confronto_soglie_{SENS}.xlsx'
with pd.ExcelWriter(out_xlsx) as xw:
    # soglie cumulate affiancate: una riga per orbita, una colonna per versione
    if not df_cum.empty:
        piv = df_cum.pivot_table(index='RON', columns='VERSIONE',
                                 values=['THRESHOLD', 'THRESHOLD_STD', 'R_VHVV_NDVI'])
        piv = piv.reindex(columns=versioni, level=1)
        piv.round(3).to_excel(xw, sheet_name='cumulato')
    if not df_anni.empty:
        piv = df_anni.pivot_table(index=['RON', 'ANNO'], columns='VERSIONE', values='THRESHOLD')
        piv.reindex(columns=versioni).round(3).to_excel(xw, sheet_name='per_anno')
    if not df_inc.empty:
        piv = df_inc.pivot_table(index='INC_RANGE', columns='VERSIONE', values=['THRESHOLD', 'R_VHVV_NDVI'])
        piv = piv.reindex(columns=versioni, level=1)
        piv.round(3).to_excel(xw, sheet_name=f'INC_{GRUPPO_INC}')
    # soglia unificata per sito e tra siti
    if not df_uni.empty:
        df_uni.round({'N_EFF': 0, 'SLOPE': 4, 'INTERCEPT': 4, 'THRESHOLD': 3, 'THRESHOLD_STD': 3, 'R_VHVV_NDVI': 3}) \
              .to_excel(xw, sheet_name='soglia_unificata', index=False)
    # mascheramento delle celle del grigliato, per sito, versione e orbita (RON = ALL: tutte le orbite)
    if not df_mask.empty:
        df_mask.round(2).to_excel(xw, sheet_name='mascheramento_celle', index=False)
    # % di NaN per CAT nelle date tenute
    if not df_cat.empty:
        df_cat.round(2).to_excel(xw, sheet_name='nan_per_cat', index=False)
    # tutte le righe originali, con la versione di provenienza
    df.to_excel(xw, sheet_name='tutte_le_righe', index=False)

print(f"Figure e tabella di confronto salvate in: {OUT_DIR}")
