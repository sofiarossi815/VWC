"""
vwc_attribution.py
-------------------
Funzioni per quantificare, lungo la serie temporale, quanto della
variazione del VWC stimato sia dovuta a sigma0 e quanto ad alpha2.

Si basa sulla scomposizione esatta:

    ln(tau^2) = ln(sigma0) - ln(alpha2) - ln(F)        (F assunto costante, Eq. 12)
    VWC       = -(cos(theta) / (2 * b_pp)) * ln(tau^2)                     (Eq. 14)

L'analisi e' fatta a PASSI (una acquisizione rispetto alla precedente,
via pandas .diff()), non cumulata dalla prima data della serie: in questo
modo ogni transizione DOY[i-1] -> DOY[i] mostra il proprio contributo
locale, il che rende immediato individuare ESATTAMENTE tra quali due
acquisizioni consecutive nasce un salto anomalo (es. un bug di
calibrazione a blocchi), invece di vederlo "spalmato" su tutta la serie
come accadrebbe con una vista puramente cumulata.

Per ogni passo, la variazione di VWC si scompone in due contributi
additivi indipendenti:

    Delta_VWC[i] = contrib_sigma0[i] + contrib_alpha2[i]

    contrib_sigma0[i] = -(cos(theta)/2) * Delta[ln(sigma0)][i] / b_pp
    contrib_alpha2[i] = +(cos(theta)/2) * Delta[ln(alpha2)][i] / b_pp

dove Delta[x][i] = x[i] - x[i-1] (differenza tra acquisizioni consecutive).

Sono comunque disponibili anche le versioni CUMULATE (somma cumulata dei
passi, quindi equivalenti a un confronto con la prima data) per il
quadro d'insieme sull'intera stagione.

Se b_pp non e' noto, i contributi vengono comunque calcolati in unita'
"kg/m2 * b_pp" (cioe' senza b_pp a denominatore): il confronto RELATIVO
tra i due contributi (chi domina e di quanto, in un dato passo) resta
valido e non richiede di conoscere b_pp.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_vwc_attribution(df, doy_col='DOY', sigma0_col=None, alpha2_col=None,
                             theta_col='theta_mean', b_pp=None):
    """
    Decompone, passo per passo (acquisizione i rispetto alla i-1), la
    variazione di VWC nei due contributi additivi dovuti a sigma0 e
    alpha2 (F assunto costante, come da Eq. 12 del documento).

    Parametri
    ---------
    df : pd.DataFrame
        Deve contenere le colonne doy_col, sigma0_col, alpha2_col
        (e opzionalmente theta_col).
    sigma0_col, alpha2_col : str
        Nomi delle colonne di sigma0 (lineare, non dB) e alpha2.
    theta_col : str
        Nome della colonna dell'angolo di incidenza in GRADI. Se assente,
        cos(theta) viene posto pari a 1.
    b_pp : float o None
        Coefficiente di calibrazione dell'Eq. 14. Se fornito, i contributi
        sono restituiti anche in kg/m^2 (unita' fisiche); se None, restano
        in unita' "kg/m2 * b_pp" (confrontabili comunque tra loro).

    Ritorna
    -------
    pd.DataFrame ordinato per DOY, con le colonne aggiuntive:
        ln_sigma0, ln_alpha2,
        d_ln_sigma0_step, d_ln_alpha2_step, d_ln_tau2_step        (variazioni PASSO-PASSO, riga 0 = NaN)
        contrib_sigma0_step, contrib_alpha2_step, vwc_pred_step   (contributi PASSO-PASSO)
        d_ln_sigma0_cum, d_ln_alpha2_cum, d_ln_tau2_cum           (versioni CUMULATE, riga 0 = 0)
        contrib_sigma0_cum, contrib_alpha2_cum, vwc_pred_cum
        (+ le corrispondenti colonne "_kgm2"/"_vwc" se b_pp e' dato)
    """
    for col in (sigma0_col, alpha2_col):
        if col not in df.columns:
            raise KeyError(f"Colonna '{col}' non trovata nel dataframe.")

    out = df.sort_values(doy_col).reset_index(drop=True).copy()

    # scarta righe non valide/non fisiche (sigma0<=0, alpha2<=0, NaN)
    valid = (out[sigma0_col] > 0) & (out[alpha2_col] > 0) \
        & out[sigma0_col].notna() & out[alpha2_col].notna()
    n_dropped = (~valid).sum()
    if n_dropped > 0:
        print(f"[compute_vwc_attribution] scartate {n_dropped} righe non valide "
              f"(sigma0<=0, alpha2<=0 o NaN)")
    out = out[valid].reset_index(drop=True)
    if len(out) == 0:
        raise ValueError("Nessun dato valido per il calcolo dell'attribuzione.")

    out['ln_sigma0'] = np.log(out[sigma0_col])
    out['ln_alpha2'] = np.log(out[alpha2_col])

    # --- variazioni PASSO-PASSO: acquisizione i rispetto alla i-1 ---
    # .diff() confronta ogni riga con la precedente (NON con la prima riga
    # della serie): la riga 0 e' NaN perche' non ha un "prima" con cui confrontarsi.
    out['d_ln_sigma0_step'] = out['ln_sigma0'].diff()
    out['d_ln_alpha2_step'] = out['ln_alpha2'].diff()
    out['d_ln_tau2_step'] = out['d_ln_sigma0_step'] - out['d_ln_alpha2_step']

    # --- versioni cumulate (somma dei passi = confronto con la prima acquisizione) ---
    out['d_ln_sigma0_cum'] = out['d_ln_sigma0_step'].fillna(0).cumsum()
    out['d_ln_alpha2_cum'] = out['d_ln_alpha2_step'].fillna(0).cumsum()
    out['d_ln_tau2_cum'] = out['d_ln_sigma0_cum'] - out['d_ln_alpha2_cum']

    if theta_col in out.columns:
        cos_theta = np.cos(np.deg2rad(out[theta_col]))
    else:
        print(f"[compute_vwc_attribution] colonna '{theta_col}' assente: uso cos(theta)=1")
        cos_theta = 1.0

    # contributi PASSO-PASSO, in unita' "kg/m2 * b_pp" (utile anche senza conoscere b_pp)
    out['contrib_sigma0_step'] = -0.5 * cos_theta * out['d_ln_sigma0_step']
    out['contrib_alpha2_step'] = 0.5 * cos_theta * out['d_ln_alpha2_step']
    out['vwc_pred_step'] = out['contrib_sigma0_step'] + out['contrib_alpha2_step']

    # contributi CUMULATI
    out['contrib_sigma0_cum'] = -0.5 * cos_theta * out['d_ln_sigma0_cum']
    out['contrib_alpha2_cum'] = 0.5 * cos_theta * out['d_ln_alpha2_cum']
    out['vwc_pred_cum'] = out['contrib_sigma0_cum'] + out['contrib_alpha2_cum']

    if b_pp is not None:
        for suffix in ('step', 'cum'):
            out[f'contrib_sigma0_{suffix}_kgm2'] = out[f'contrib_sigma0_{suffix}'] / b_pp
            out[f'contrib_alpha2_{suffix}_kgm2'] = out[f'contrib_alpha2_{suffix}'] / b_pp
            out[f'vwc_pred_{suffix}_kgm2'] = out[f'vwc_pred_{suffix}'] / b_pp

    return out


def print_attribution_summary(att, doy_col='DOY', label='', top_n=10):
    """
    Stampa un riepilogo numerico in due parti:
      1) il bilancio NETTO (prima vs ultima acquisizione, via le colonne
         cumulate) - il quadro d'insieme sull'intera serie;
      2) i top_n PASSI (transizioni DOY[i-1] -> DOY[i]) con la maggiore
         anomalia in valore assoluto di d_ln_tau2_step - cioe' le
         transizioni specifiche dove il disaccoppiamento tra sigma0 e
         alpha2 e' piu' marcato, utili per localizzare bug o eventi reali
         (es. pioggia, cambio di finestra di calibrazione).
    """
    # --- 1) bilancio netto (cumulato) ---
    d_sigma0 = att['d_ln_sigma0_cum'].iloc[-1]
    d_alpha2 = att['d_ln_alpha2_cum'].iloc[-1]
    d_tau2 = att['d_ln_tau2_cum'].iloc[-1]
    ratio = abs(d_sigma0) / abs(d_alpha2) if d_alpha2 != 0 else np.nan
    if d_tau2 < 0:
        direction = "VWC sovrastimato (tau2 in calo)"
    elif d_tau2 > 0:
        direction = "VWC sottostimato (tau2 in aumento)"
    else:
        direction = "nessun bias netto"

    print(f"--- Attribuzione VWC {label} ---")
    print(f"[Bilancio netto: prima vs ultima acquisizione]")
    print(f"  Delta ln(sigma0) totale : {d_sigma0:+.3f}")
    print(f"  Delta ln(alpha2) totale : {d_alpha2:+.3f}")
    print(f"  Delta ln(tau2) netto    : {d_tau2:+.3f}  -> {direction}")
    print(f"  Peso relativo |sigma0| / |alpha2| : {ratio:.2f}x "
          f"({'sigma0 domina' if ratio > 1 else 'alpha2 domina'})")

    # --- 2) passi piu' anomali (transizioni consecutive) ---
    steps = att.dropna(subset=['d_ln_tau2_step']).copy()
    steps['abs_d_ln_tau2_step'] = steps['d_ln_tau2_step'].abs()
    top = steps.sort_values('abs_d_ln_tau2_step', ascending=False).head(top_n)

    print(f"[Top {min(top_n, len(steps))} transizioni piu' anomale]")
    for _, row in top.iterrows():
        idx = row.name
        doy_prev = att.loc[idx - 1, doy_col] if idx - 1 in att.index else '?'
        doy_curr = row[doy_col]
        step_dir = "sovrastima" if row['d_ln_tau2_step'] < 0 else "sottostima"
        print(f"  DOY {doy_prev} -> {doy_curr}:  "
              f"d_ln(sigma0)={row['d_ln_sigma0_step']:+.3f}  "
              f"d_ln(alpha2)={row['d_ln_alpha2_step']:+.3f}  "
              f"d_ln(tau2)={row['d_ln_tau2_step']:+.3f}  ({step_dir})")
    print()


def plot_vwc_attribution(df, doy_col='DOY', sigma0_col=None, alpha2_col=None,
                          theta_col='theta_mean', b_pp=None,
                          vwc_measured_col=None, vwc_retrieved_col=None,
                          title='', out_path=None):
    """
    Genera un grafico a due pannelli:
      1) barre affiancate: il contributo di sigma0 e di alpha2 alla
         variazione di VWC in OGNI SINGOLA transizione DOY[i-1]->DOY[i]
         (non cumulato) - permette di individuare a colpo d'occhio la
         transizione specifica in cui nasce un salto anomalo;
      2) l'andamento CUMULATO (dalla prima acquisizione) confrontato con
         il VWC osservato (misurato e/o stimato dalla pipeline) - il
         quadro d'insieme sull'intera stagione.

    Ritorna (fig, att) dove att e' il dataframe di compute_vwc_attribution.
    """
    att = compute_vwc_attribution(df, doy_col=doy_col, sigma0_col=sigma0_col,
                                   alpha2_col=alpha2_col, theta_col=theta_col,
                                   b_pp=b_pp)

    if b_pp is not None:
        unit_label = 'kg/m$^2$'
        suffix = '_kgm2'
    else:
        unit_label = r'kg/m$^2 \times b_{pp}$'
        suffix = ''

    col_sigma0_step, col_alpha2_step = f'contrib_sigma0_step{suffix}', f'contrib_alpha2_step{suffix}'
    col_sigma0_cum, col_alpha2_cum, col_pred_cum = (
        f'contrib_sigma0_cum{suffix}', f'contrib_alpha2_cum{suffix}', f'vwc_pred_cum{suffix}')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 11))

    # --- pannello 1: contributi PASSO-PASSO (barre affiancate per transizione) ---
    steps = att.dropna(subset=['d_ln_tau2_step']).copy()
    x = np.arange(len(steps))
    bar_w = 0.4
    ax1.bar(x - bar_w/2, steps[col_sigma0_step], width=bar_w,
            label=r'contributo $\sigma_0$', color='tab:red')
    ax1.bar(x + bar_w/2, steps[col_alpha2_step], width=bar_w,
            label=r'contributo $\alpha^2$', color='tab:blue')
    ax1.axhline(0, color='grey', lw=1)
    # etichette asse x: "DOY_prec -> DOY_corr", ruotate per leggibilita'
    xlabels = [f"{att.loc[i-1, doy_col]}\n\u2193{att.loc[i, doy_col]}" for i in steps.index]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=10)
    ax1.set_ylabel(f'Contributo per transizione [{unit_label}]', fontweight='bold')
    ax1.legend(frameon=True)
    ax1.set_title((title if title else
                   r'Attribuzione della variazione di VWC: $\sigma_0$ vs $\alpha^2$')
                  + ' - per transizione DOY\u2192DOY', fontweight='bold')

    # --- pannello 2: andamento cumulato + confronto con VWC osservato ---
    ax2.plot(att[doy_col], att[col_sigma0_cum], label=r'contributo $\sigma_0$ (cumulato)',
              lw=2, marker='o', color='tab:red', alpha=0.7)
    ax2.plot(att[doy_col], att[col_alpha2_cum], label=r'contributo $\alpha^2$ (cumulato)',
              lw=2, marker='s', color='tab:blue', alpha=0.7)
    ax2.plot(att[doy_col], att[col_pred_cum], label=r'$\Delta$VWC previsto (somma)',
              lw=2.5, linestyle='--', color='black')

    if vwc_retrieved_col and vwc_retrieved_col in df.columns:
        s = df.sort_values(doy_col).dropna(subset=[vwc_retrieved_col])
        if len(s) > 0:
            ax2.plot(s[doy_col], s[vwc_retrieved_col] - s[vwc_retrieved_col].iloc[0],
                      label='VWC stimato (retrieval), $\\Delta$ da t0',
                      lw=2.5, marker='^', color='darkblue')
    if vwc_measured_col and vwc_measured_col in df.columns:
        s2 = df.dropna(subset=[vwc_measured_col]).sort_values(doy_col)
        if len(s2) > 0:
            ax2.plot(s2[doy_col], s2[vwc_measured_col] - s2[vwc_measured_col].iloc[0],
                      label='VWC misurato, $\\Delta$ da t0',
                      lw=2.5, marker='v', color='darkgreen')

    ax2.axhline(0, color='grey', lw=1)
    ax2.set_xlabel('DOY', fontweight='bold')
    ax2.set_ylabel(f'$\\Delta$VWC cumulato [{unit_label}]', fontweight='bold')
    ax2.legend(frameon=True)
    ax2.set_title('Quadro cumulato sull\'intera stagione', fontweight='bold')

    for ax in (ax1, ax2):
        for label in ax.get_yticklabels():
            label.set_fontsize(13)
        for spine in ax.spines.values():
            spine.set_linewidth(2)

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, bbox_inches='tight')

    print_attribution_summary(att, doy_col=doy_col, label=title)

    return fig, att
