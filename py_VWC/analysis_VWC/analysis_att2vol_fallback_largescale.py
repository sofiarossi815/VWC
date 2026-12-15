"""
Effetto del ripiego att2vol (solo analisi, l'algoritmo non cambia).

Ripiego = seconda passata sui pixel senza att2vol: prima basta che 2 dei 3 frame t-3..t-1 siano non volume
(regola standard: tutti e 3); la condizione dopo t e il salto di VH restano quelli della regola.
Qui si confronta, per la regola V18 (3 consecutivi) e la regola V19 (3 su 5), l'esito con e senza ripiego e con
due correzioni del ripiego (caso Frum_D18, SENSAGRI 2018 D124: salto scartato a t, poi a t+1 il ripiego accetta
una finestra "prima" che contiene il frame di volume dopo il salto e lo usa come att2vol):
  (1) frame att2vol t-1 non volume (classe 1), anche nel ripiego (volume tollerato solo in t-3 o t-2);
  (2) salto di VH misurato rispetto all'ultimo frame NON volume con VH valido (non all'ultimo VH valido).
Dati, asse dei tempi (nov anno-1 -> ott anno) e bare2veg (mappe V18) come analysis_att2vol_rule_largescale.py,
di cui si riusa la cache dati_{anno}_{ron}.npz.

    python analysis_att2vol_fallback_largescale.py Cologne
    python analysis_att2vol_fallback_largescale.py ApulianTav
"""
import os
import sys
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/rossi/VWC/py_VWC/analysis_VWC')
import analysis_att2vol_rule_largescale as RG   # legge SITO da sys.argv[1]

SITO, ANNI, RONS, COLTURE, LUOGO = RG.SITO, RG.ANNI, RG.RONS, RG.COLTURE, RG.LUOGO
OUT = f'/home/rossi/VWC/{SITO}/att2vol_fallback_largescale_V18'
os.makedirs(OUT, exist_ok=True)

# (nome, n frame dopo, minimo volume, ripiego (2 = 2 su 3 prima, None = nessuno), (1) t-1 non volume, (2) salto da non volume)
SCENARI = [('V18 con ripiego', 3, 3, 2, False, False),
           ('V18 ripiego (1)', 3, 3, 2, True, False),
           ('V18 ripiego (2)', 3, 3, 2, False, True),
           ('V18 ripiego (1)+(2)', 3, 3, 2, True, True),
           ('V18 senza ripiego', 3, 3, None, False, False),
           ('3 su 5 con ripiego', 5, 3, 2, False, False),
           ('3 su 5 ripiego (1)', 5, 3, 2, True, False),
           ('3 su 5 ripiego (2)', 5, 3, 2, False, True),
           ('3 su 5 ripiego (1)+(2)', 5, 3, 2, True, True),
           ('3 su 5 senza ripiego', 5, 3, None, False, False)]
# in figura: V18 attuale come riferimento e le varianti della regola V19
IN_FIGURA = {'V18 con ripiego': ('#191919', '-'), '3 su 5 con ripiego': ('#00b894', '-'),
             '3 su 5 ripiego (2)': ('#f47230', '--'),
             '3 su 5 ripiego (1)+(2)': ('#8e44ad', '-'),   # coincide con (1): con t-1 non volume il salto (2) = salto V18
             '3 su 5 senza ripiego': ('#00b894', ':')}


def salto_ok_nonvol(H, C, jump_max=RG.JUMP_MAX_DB):
    """(2) (T, N): True dove VH(t) - VH dell'ultimo frame non volume (classe 1, VH valido) prima di t <= jump_max.
    NaN (VH mancante a t o nessun frame non volume prima) -> True."""
    db = np.where(H > 0, 10 * np.log10(H), np.nan)
    ok = np.ones(H.shape, bool)
    last = np.full(H.shape[1], np.nan, np.float32)
    for t in range(H.shape[0]):
        with np.errstate(invalid='ignore'):
            ok[t] = ~((db[t] - last) > jump_max)
        last = np.where((C[t] == 1) & np.isfinite(db[t]), db[t], last)
    return ok


def simula(C, jump_ok, b2v_idx, n_dopo, min_vol, fallback=2, tm1_nonvol=False, before=3):
    """Come RG.simula, con ripiego opzionale (None) e vincolo (1) sul frame t-1 nel ripiego."""
    T, N = C.shape
    vol, nonvol = C == 2, C == 1
    res = np.full(N, -1, np.int32)
    has_b2v = b2v_idx >= 0
    passate = ['standard'] + (['ripiego'] if fallback is not None else [])
    for passata in passate:
        for t in range(before, T - 1):
            dopo = vol[t:t + n_dopo]
            if dopo.shape[0] < min_vol:
                break
            n_prima = nonvol[t - before:t].sum(axis=0)
            if passata == 'standard':
                prima_ok = n_prima == before
            else:
                prima_ok = n_prima >= fallback
                if tm1_nonvol:
                    prima_ok = prima_ok & nonvol[t - 1]
            if n_dopo == min_vol:
                dopo_ok = dopo.all(axis=0) if dopo.shape[0] == n_dopo else np.zeros(N, bool)
            else:
                dopo_ok = vol[t] & (dopo.sum(axis=0) >= min_vol)
            m = prima_ok & dopo_ok & jump_ok[t] & has_b2v & (t > b2v_idx) & (res < 0)
            res[m] = t - 1
    return res
FS = RG.FS


def analizza(anno, ron):
    d = RG.carica(anno, ron)
    date, C, H = d['date'], d['C'], d['H']
    jump = {False: RG.salto_ok(H), True: salto_ok_nonvol(H, C)}
    b2v = {c: RG.indice(d[f'bare2veg_{c}'], date) for c in ['cycle1', 'cycle2']}
    # controllo: senza varianti la simulazione coincide con quella di analysis_att2vol_rule_largescale
    for c in b2v:
        assert np.array_equal(simula(C, jump[False], b2v[c], 5, 3), RG.simula(C, jump[False], b2v[c], 5, 3))
    px = pd.DataFrame(dict(rid=d['rid'], crop=d['crop']))
    for nome, n_dopo, min_vol, fb, v1, v2 in SCENARI:
        ii = [simula(C, jump[v2], b2v[c], n_dopo, min_vol, fallback=fb, tm1_nonvol=v1) for c in b2v]
        px[f'a2v_{nome}'] = (ii[0] >= 0) | (ii[1] >= 0)
    campi = px.groupby(['rid', 'crop']).agg({f'a2v_{n}': 'mean' for n, *_ in SCENARI}).reset_index()
    return campi.assign(anno=anno, RON=ron)


def figura(campi):
    colture = list(COLTURE)
    rons = [r for r in RONS if (campi['RON'] == r).any()]
    fig, axes = plt.subplots(len(colture), len(rons), figsize=(6.5 * len(rons), 5.2 * len(colture)),
                             sharex=True, sharey=True, squeeze=False)
    for i, cr in enumerate(colture):
        for j, ron in enumerate(rons):
            ax = axes[i, j]
            g = campi[(campi['crop'] == cr) & (campi['RON'] == ron)]
            for nome, (col, ls) in IN_FIGURA.items():
                s = g.groupby('anno')[f'a2v_{nome}'].median() * 100
                ax.plot(s.index, s.values, color=col, ls=ls, lw=2.2, marker='o', ms=5, label=nome)
            ax.set_ylim(-3, 103)
            ax.set_xticks(ANNI); ax.set_xticklabels([str(a)[2:] for a in ANNI])
            ax.grid(True, color=RG.GRID, lw=0.8); ax.set_axisbelow(True)
            for s_ in ['top', 'right']:
                ax.spines[s_].set_visible(False)
            ax.tick_params(colors=RG.TXT2, labelsize=FS - 2)
            if i == 0:
                ax.set_title(ron, color=RG.TXT, fontsize=FS + 1, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{COLTURE[cr]}\n% pixel con att2vol', color=RG.TXT, fontsize=FS - 1)
            if i == len(colture) - 1:
                ax.set_xlabel('anno', color=RG.TXT, fontsize=FS - 1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=FS - 1,
               bbox_to_anchor=(0.5, 0.965), labelcolor=RG.TXT)
    fig.suptitle(f'{LUOGO}: quota di pixel con att2vol per campo (mediana tra i campi), con e senza ripiego',
                 fontsize=FS + 3, fontweight='bold', color=RG.TXT, y=1.0)
    testo = ('Simulazione sui pixel dei campi della carta colturale (bare2veg delle mappe V18, cicli 1 e 2, asse nov-ott). '
             'Regola standard: 3 frame non volume prima di t; ripiego (solo pixel senza att2vol): 2 dei 3 frame prima '
             'non volume. Dopo t: V18 = 3 volume consecutivi, 3 su 5 = t volume e almeno 3 di t..t+4. Salto VH <= 5 dB. '
             '(1): nel ripiego il frame att2vol t-1 deve essere non volume. (2): salto misurato rispetto all\'ultimo '
             'frame non volume invece che all\'ultimo VH valido. (1) da sola dà lo stesso risultato di (1)+(2) e non è disegnata.')
    fs = FS - 3
    fig.text(0.5, 0.005, textwrap.fill(testo, int(fig.get_figwidth() * 72 / (fs * 0.55))),
             ha='center', va='bottom', fontsize=fs, color=RG.TXT2)
    fig.tight_layout(rect=[0, 0.06, 1, 0.88])
    out = f'{OUT}/att2vol_ripiego_{SITO}_V18.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('salvato', out)


if __name__ == '__main__':
    if 'FIG' in sys.argv[2:]:       # solo figura dal csv già calcolato
        figura(pd.read_csv(f'{OUT}/att2vol_ripiego_per_campo_{SITO}_V18.csv.gz'))
        sys.exit()
    L = []
    for a in ANNI:
        for ron in RONS:
            try:
                L.append(analizza(a, ron))
            except Exception as e:
                print(f'[SALTO] {a} {ron}: {e}')
    campi = pd.concat(L, ignore_index=True)
    campi.to_csv(f'{OUT}/att2vol_ripiego_per_campo_{SITO}_V18.csv.gz', index=False)
    figura(campi)
    righe = []
    for (cr, a), g in campi.groupby(['crop', 'anno']):
        r = dict(coltura=cr, anno=a, n_campi_orbita=len(g))
        for nome, *_ in SCENARI:
            r[f'pixel%_{nome}'] = round(100 * g[f'a2v_{nome}'].mean(), 1)
            r[f'campi>=50%_{nome}'] = round(100 * (g[f'a2v_{nome}'] >= 0.5).mean(), 1)
            r[f'campi>=20%_{nome}'] = round(100 * (g[f'a2v_{nome}'] >= 0.2).mean(), 1)
        righe.append(r)
    tab = pd.DataFrame(righe)
    tot = []
    for cr, g in campi.groupby('crop'):
        r = dict(coltura=cr, n_campi_orbita=len(g))
        for nome, *_ in SCENARI:
            r[f'pixel%_{nome}'] = round(100 * g[f'a2v_{nome}'].mean(), 1)
            r[f'campi>=50%_{nome}'] = round(100 * (g[f'a2v_{nome}'] >= 0.5).mean(), 1)
            r[f'campi>=20%_{nome}'] = round(100 * (g[f'a2v_{nome}'] >= 0.2).mean(), 1)
        tot.append(r)
    tot = pd.DataFrame(tot)
    with pd.ExcelWriter(f'{OUT}/att2vol_ripiego_riepilogo_{SITO}_V18.xlsx') as w:
        tot.to_excel(w, sheet_name='totale', index=False)
        tab.to_excel(w, sheet_name='per_anno', index=False)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
    print(tot.T.to_string())
    print(tab[['coltura', 'anno'] + [c for c in tab.columns if c.startswith('campi>=50%')]].to_string(index=False))
