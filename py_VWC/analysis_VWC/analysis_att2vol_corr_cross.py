"""
Incrocio tra le regole att2vol simulate (analysis_att2vol_rule_largescale.py) e la correlazione per pixel
r(VH, VH/VV) nei 60 giorni dopo il bare2veg (analysis_corr_VH_VHVV_largescale.py). Solo analisi.

Scenari (per ciclo, poi pixel con att2vol in almeno un ciclo, come nella simulazione delle regole):
  - regola R senza correlazione: R in V18 (3 consecutivi), 2 consecutivi, 2 su 3, 3 su 5;
  - filtro (E):          att2vol se R è soddisfatta e r >= soglia;
  - regola condizionata: se r >= soglia si applica R (meno rigida), altrimenti la V18.
  Pixel-ciclo con r non valutabile: si applica la V18 (senza correlazione non cambia nulla).
r: Pearson in dB, finestra bare2veg..bare2veg+60 giorni troncata al veg2bare, almeno 5 frame validi, bare2veg
nell'anno colturale (1 set anno-1 .. 31 ago anno) e finestra dentro l'asse (stesse scelte del test di correlazione).
Colture: quelle della simulazione delle regole (Rur: barbabietola, grano tenero invernale; Tavoliere: pomodoro,
cereali vernini). Usa le cache dei due script (vanno lanciati prima).

    python analysis_att2vol_corr_cross.py Cologne
    python analysis_att2vol_corr_cross.py ApulianTav
    python analysis_att2vol_corr_cross.py ApulianTav FIG   # solo le figure per anno dai risultati salvati
"""
import os
import sys
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_att2vol_rule_largescale as RG      # regole att2vol (cache dati_*.npz con classi e VH)
import analysis_corr_VH_VHVV_largescale as CR      # correlazione (cache dati_*.npz con VV e VH, veg2bare)

SITO, V = RG.SITO, RG.V
FIN = 60
SOGLIE = [0.5, 0.7]
VOLUME = CR.VOLUME
CEREALE = [c for c in RG.COLTURE if c != VOLUME][0]
OUT = f'/home/rossi/VWC/{SITO}/att2vol_corr_cross_V{V}'
os.makedirs(OUT, exist_ok=True)

NOMI_REGOLA = [n for n, *_ in RG.REGOLE]
V18 = NOMI_REGOLA[0]
FS = 17
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
COL_REGOLA = dict(zip(NOMI_REGOLA, RG.COL_REGOLA))
MK_MODO = {'senza r': 'o', 'filtro r>=0.5': 's', 'filtro r>=0.7': 'D',
           'condizionata r>=0.5': '^', 'condizionata r>=0.7': 'v'}


def r60(anno, ron, flat_rg):
    """r(VH, VH/VV) a 60 giorni per ciclo sui pixel della simulazione delle regole (NaN = non valutabile)."""
    d = CR.carica(anno, ron)
    v2b_all = CR.carica_veg2bare(anno, ron)
    flat_cr = CR.pixel_colture(anno)[0]
    idx = np.searchsorted(flat_cr, flat_rg)
    if not np.array_equal(flat_cr[np.clip(idx, 0, len(flat_cr) - 1)], flat_rg):
        raise ValueError('pixel della simulazione non presenti nella cache della correlazione')
    date = d['date']
    VV, VH = d['VV'][:, idx], d['VH'][:, idx]
    VHVV = VH - VV
    valido = np.isfinite(VV) & np.isfinite(VH)
    out = {}
    for c in ['cycle1', 'cycle2']:
        b, v = d[f'bare2veg_{c}'][idx], v2b_all[f'veg2bare_{c}'][idx]
        ok = ~np.isnat(b) & (b >= np.datetime64(f'{anno - 1}-09-01')) & (b <= np.datetime64(f'{anno}-08-31')) & \
            (b >= date[0])
        ha_v2b = ~np.isnat(v) & ~np.isnat(b) & (v > b)
        fine = np.where(ha_v2b, np.minimum(b + FIN, v - 1), b + FIN)
        ok &= fine <= date[-1]
        m = (date[:, None] >= b[None, :]) & (date[:, None] <= fine[None, :]) & valido & ok[None, :]
        r, _ = CR.pearson_mascherato(VH, VHVV, m)
        r[~ok] = np.nan
        out[c] = r
    return out


def analizza(anno, ron):
    d = RG.carica(anno, ron)
    flat_rg = RG.pixel_colture(anno)[0]
    if len(flat_rg) != len(d['rid']):
        raise ValueError('cache della simulazione e carta colturale con pixel diversi')
    r = r60(anno, ron, flat_rg)
    date, C, H = d['date'], d['C'], d['H']
    jump = RG.salto_ok(H)
    ha = {}     # scenario -> (N,) att2vol in almeno un ciclo
    for c in ['cycle1', 'cycle2']:
        b2v = RG.indice(d[f'bare2veg_{c}'], date)
        sim = {nome: RG.simula(C, jump, b2v, n_dopo, min_vol) >= 0 for nome, n_dopo, min_vol in RG.REGOLE}
        rc = r[c]
        val = np.isfinite(rc)
        sc = {}
        for nome in NOMI_REGOLA:
            sc[(nome, 'senza r')] = sim[nome]
            for s in SOGLIE:
                sopra = val & (rc >= s)
                sc[(nome, f'filtro r>={s}')] = np.where(val, sim[nome] & sopra, sim[V18])
                if nome != V18:
                    sc[(nome, f'condizionata r>={s}')] = np.where(sopra, sim[nome], sim[V18])
        for k, x in sc.items():
            ha[k] = ha.get(k, np.zeros_like(x)) | x
    righe = []
    r_val = np.isfinite(r['cycle1']) | np.isfinite(r['cycle2'])
    for cr in [VOLUME, CEREALE]:
        m = d['crop'] == cr
        for (nome, modo), x in ha.items():
            righe.append(dict(anno=anno, RON=ron, coltura=cr, regola=nome, modo=modo, n_pixel=int(m.sum()),
                              n_att2vol=int(x[m].sum()), n_r_valutabile=int(r_val[m].sum())))
    print(f'  {anno} {ron}: {len(flat_rg)} pixel, r valutabile in almeno un ciclo: {r_val.mean():.1%}')
    # per campo: quota di pixel con att2vol per scenario (come la figura per anno della simulazione delle regole)
    px = pd.DataFrame({f'{nome} | {modo}': x for (nome, modo), x in ha.items()})
    px['r_valutabile'] = r_val
    px['rid'], px['crop'] = d['rid'], d['crop']
    campi = px.groupby(['rid', 'crop']).mean().reset_index()
    campi['n_pixel'] = px.groupby(['rid', 'crop']).size().values
    return pd.DataFrame(righe), campi.assign(anno=anno, RON=ron)


def figura(tab):
    """Compromesso per orbita: % pixel di cereale con att2vol (x, da tenere basso) vs coltura di volume (y)."""
    rons = [r for r in RG.RONS if (tab['RON'] == r).any()]
    fig, axes = plt.subplots(1, len(rons), figsize=(5.8 * len(rons), 6.6), sharey=True, squeeze=False)
    for j, ron in enumerate(rons):
        ax = axes[0, j]
        g = tab[tab['RON'] == ron].groupby(['coltura', 'regola', 'modo'])[['n_att2vol', 'n_pixel']].sum()
        q = (g['n_att2vol'] / g['n_pixel'] * 100).unstack('coltura')
        for (nome, modo), row in q.iterrows():
            ax.plot(row[CEREALE], row[VOLUME], MK_MODO[modo], color=COL_REGOLA[nome], ms=11 if modo == 'senza r'
                    else 9, mec='white', mew=1.2, ls='')
        for nome in NOMI_REGOLA:      # linea dalla regola senza r ai suoi filtri (stesso colore)
            pts = [q.loc[(nome, m_)] for m_ in ['senza r', 'filtro r>=0.5', 'filtro r>=0.7'] if (nome, m_) in q.index]
            ax.plot([p[CEREALE] for p in pts], [p[VOLUME] for p in pts], color=COL_REGOLA[nome], lw=1, alpha=0.6)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=TXT2, labelsize=FS - 3)
        ax.set_xlim(left=0); ax.set_ylim(0, 100)
        ax.set_title(ron, color=TXT, fontsize=FS + 1, fontweight='bold')
        ax.set_xlabel(f'% pixel di {RG.COLTURE[CEREALE]} con att2vol', color=TXT, fontsize=FS - 3)
        if j == 0:
            ax.set_ylabel(f'% pixel di {RG.COLTURE[VOLUME]} con att2vol', color=TXT, fontsize=FS - 3)
    h = [Line2D([], [], color=COL_REGOLA[n], lw=4) for n in NOMI_REGOLA]
    l = list(NOMI_REGOLA)
    h += [Line2D([], [], marker=mk, color=TXT2, ls='', ms=9) for mk in MK_MODO.values()]
    l += [{'senza r': 'senza correlazione'}.get(m_, m_.replace('r>=', 'r ≥ ')) for m_ in MK_MODO]
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=FS - 3, bbox_to_anchor=(0.5, 0.95),
               labelcolor=TXT)
    fig.suptitle(f'{RG.LUOGO}: regole att2vol con e senza la correlazione r(VH, VH/VV) a {FIN} giorni '
                 f'(pixel, anni {RG.ANNI[0]}-{RG.ANNI[-1]})', fontsize=FS + 2, fontweight='bold', color=TXT, y=1.0)
    testo = ('In alto a sinistra è meglio: molti att2vol nella coltura di volume, pochi nel cereale. Filtro: att2vol se la '
             'regola è soddisfatta e r ≥ soglia (linea sottile dalla regola senza r ai suoi filtri). Condizionata: '
             'regola indicata dal colore se r ≥ soglia, altrimenti V18. Pixel-ciclo con r non valutabile: V18. r: '
             f'Pearson in dB, bare2veg..bare2veg+{FIN} giorni troncata al veg2bare, almeno 5 frame.')
    fig.tight_layout(rect=[0, 0.12, 1, 0.82])
    larg = fig.get_size_inches()[0]
    fig.text(0.5, 0.005, '\n'.join(textwrap.wrap(testo, int(larg * 72 / (FS - 3) / 0.55))), ha='center', va='bottom',
             fontsize=FS - 3, color=TXT2)
    f = f'{OUT}/att2vol_corr_{SITO}_V{V}.png'
    fig.savefig(f, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvata', f)


MODI_ANNO = ['senza r', 'filtro r>=0.5', 'filtro r>=0.7', 'condizionata r>=0.5', 'condizionata r>=0.7']
COL_MODO = {'senza r': '#257de0', 'filtro r>=0.5': '#f47230', 'filtro r>=0.7': '#00b894',
            'condizionata r>=0.5': '#f2a600', 'condizionata r>=0.7': '#ee7fac'}


def figura_anni(campi, nome):
    """Come att2vol_regole_{SITO}: mediana tra i campi della quota di pixel con att2vol, per anno, coltura e orbita;
    una figura per regola, con la V18 senza correlazione come riferimento."""
    colture = [VOLUME, CEREALE]
    rons = [r for r in RG.RONS if (campi['RON'] == r).any()]
    fig, axes = plt.subplots(2, len(rons), figsize=(6.5 * len(rons), 10.4), sharex=True, sharey=True, squeeze=False)
    serie = [(f'{V18} | senza r', 'V18 senza correlazione (riferimento)', TXT, '-', 2.6)]
    for m_ in MODI_ANNO:
        if nome == V18 and m_.startswith('condizionata'):
            continue
        if nome == V18 and m_ == 'senza r':
            continue
        etich = {'senza r': f'{nome} senza correlazione'}.get(m_, f'{nome}, ' + m_.replace('r>=', 'r ≥ '))
        serie.append((f'{nome} | {m_}', etich, COL_MODO[m_], '--', 1.9))
    for i, cr in enumerate(colture):
        for j, ron in enumerate(rons):
            ax = axes[i, j]
            g = campi[(campi['crop'] == cr) & (campi['RON'] == ron)]
            for col, etich, c_, ls, lw in serie:
                s_ = g.groupby('anno')[col].median() * 100
                ax.plot(s_.index, s_.values, color=c_, ls=ls, lw=lw, marker='o', ms=6, label=etich)
            ax.set_ylim(-3, 103)
            ax.set_xticks(RG.ANNI)
            ax.set_xticklabels([str(a)[2:] for a in RG.ANNI])
            ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
            for s_ in ['top', 'right']:
                ax.spines[s_].set_visible(False)
            ax.tick_params(colors=TXT2, labelsize=FS - 2)
            if i == 0:
                ax.set_title(ron, color=TXT, fontsize=FS + 1, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{RG.COLTURE[cr]}\n% pixel con att2vol', color=TXT, fontsize=FS - 1)
            if i == 1:
                ax.set_xlabel('anno', color=TXT, fontsize=FS - 1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=FS - 2, bbox_to_anchor=(0.5, 0.955),
               labelcolor=TXT)
    fig.suptitle(f'{RG.LUOGO}: quota di pixel con att2vol per campo (mediana tra i campi), regola {nome} con la '
                 f'correlazione r(VH, VH/VV) a {FIN} giorni', fontsize=FS + 3, fontweight='bold', color=TXT, y=1.0)
    testo = ('Filtro: att2vol se la regola è soddisfatta e r ≥ soglia. Condizionata: la regola si applica se r ≥ soglia, '
             'altrimenti V18. Pixel-ciclo con r non valutabile (meno di 5 frame validi nei 60 giorni, frequente con la '
             'rivisita a 12 giorni del 2022-2024): '
             f'V18. r: Pearson in dB, bare2veg..bare2veg+{FIN} giorni troncata al veg2bare. Nel cereale un att2vol è '
             'indesiderato.')
    fig.tight_layout(rect=[0.0, 0.06, 1, 0.86])
    larg = fig.get_size_inches()[0]
    fig.text(0.5, 0.005, '\n'.join(textwrap.wrap(testo, int(larg * 72 / (FS - 3) / 0.55))), ha='center', va='bottom',
             fontsize=FS - 3, color=TXT2)
    tag = {'V18 (3 consecutivi)': 'V18', '2 consecutivi': '2cons', '2 su 3': '2su3', '3 su 5': '3su5'}[nome]
    f = f'{OUT}/att2vol_corr_per_anno_{tag}_{SITO}_V{V}.png'
    fig.savefig(f, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvata', f)


def riepilogo(tab, chiavi):
    g = tab.groupby(chiavi + ['regola', 'modo', 'coltura'])[['n_att2vol', 'n_pixel', 'n_r_valutabile']].sum()
    q = (g['n_att2vol'] / g['n_pixel'] * 100).round(1).unstack('coltura')
    q.columns = [f'% att2vol {RG.COLTURE[c]}' for c in q.columns]
    qv = (g['n_r_valutabile'] / g['n_pixel'] * 100).round(1).unstack('coltura')
    qv.columns = [f'% r valutabile {RG.COLTURE[c]}' for c in qv.columns]
    return q.join(qv).reset_index()


if __name__ == '__main__':
    if 'FIG' in sys.argv[2:]:       # solo le figure per anno dai risultati per campo già salvati
        campi = pd.read_csv(f'{OUT}/att2vol_corr_per_campo_{SITO}_V{V}.csv.gz')
        for nome in NOMI_REGOLA:
            figura_anni(campi, nome)
        sys.exit()
    tutti, tutti_campi = [], []
    for anno in RG.ANNI:
        for ron in RG.RONS:
            try:
                t, c = analizza(anno, ron)
            except Exception as e:
                print(f'  {anno} {ron}: saltato ({type(e).__name__}: {e})')
                continue
            tutti.append(t); tutti_campi.append(c)
    tab = pd.concat(tutti, ignore_index=True)
    campi = pd.concat(tutti_campi, ignore_index=True)
    campi.to_csv(f'{OUT}/att2vol_corr_per_campo_{SITO}_V{V}.csv.gz', index=False)
    tab.to_csv(f'{OUT}/att2vol_corr_conteggi_{SITO}_V{V}.csv', index=False)
    with pd.ExcelWriter(f'{OUT}/att2vol_corr_riepilogo_{SITO}_V{V}.xlsx') as xw:
        riepilogo(tab, ['RON']).to_excel(xw, sheet_name='per_orbita', index=False)
        riepilogo(tab, ['RON', 'anno']).to_excel(xw, sheet_name='per_orbita_anno', index=False)
    figura(tab)
    for nome in NOMI_REGOLA:
        figura_anni(campi, nome)
