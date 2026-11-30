import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

############################################
# -------------- PARAMETERS ----------------
############################################
ANNO = 2022
SENS = 'S1'
RONs = ['A146', 'D124']
version = '_V8'

FIELDS = [1, 2, 3]            # <-- 'id' dei tre campi da confrontare
PROBLEM_FIELD = 2             # campo con VWC sottostimato (linea più spessa nei grafici)
FIELD_COLORS = {1: 'tab:blue', 2: 'tab:red', 3: 'tab:green'}

# Confronto tra orbite
ORBIT_COLORS = {'A146': 'tab:orange', 'D124': 'tab:purple'}   # colori di riserva: tab:cyan, tab:brown, ...
ORBIT_MARKERS = {'A146': 'o', 'D124': 's'}
MAX_DT_DAYS = 3               # tolleranza (giorni) per accoppiare date di orbite diverse nelle statistiche/scatter

MONTH_START, MONTH_END = None, None   # es. 3 e 6 per limitare la stagione; None = tutte le date

BASE = '/home/rossi/VWC/SARAGRI'
OUT_FIG = f'{BASE}/figures{version}'
os.makedirs(OUT_FIG, exist_ok=True)

# Grafica
FS, FW = 18, 'bold'
LW, LW_PROBLEM, MS = 2.5, 4.5, 8

# Tutte le variabili disponibili: prefisso del file fieldscale, label asse y, conversione in dB, fattore di scala
ALL_VARS = {
    'VV':   dict(prefix='VV',   label='VV [dB]',     db=True,  scale=1.0),
    'VH':   dict(prefix='VH',   label='VH [dB]',     db=True,  scale=1.0),
    'VHVV': dict(prefix='VHVV', label='VH/VV [dB]',  db=True,  scale=1.0),
    'SSM':  dict(prefix='SSM',  label='SSM [m³/m³]', db=False, scale=1 / 10000),  # SSM salvato x10000
}

# I pannelli da generare: nome del set -> lista di variabili (chiavi di ALL_VARS)
PANEL_SETS = {
    'full': ['VV', 'VH', 'VHVV', 'SSM'],
    'vv_ssm': ['VV', 'SSM'],
}


############################################
# ----------------- HELPERS ----------------
############################################
def is_date_col(c):
    s = str(c)
    return s.isdigit() and len(s) == 8


def load_var(var, ron, fields):
    """Legge il file fieldscale (media) di una variabile.
    Ritorna ({id: serie indicizzata per data}, {id: n_pixels})."""
    cfg = ALL_VARS[var]
    orb, trk = re.match(r"([a-zA-Z])(\d+)", ron).groups()
    out_dir = f'{BASE}/fieldscale_{ANNO}_{SENS}_{orb}{trk}'
    path = f'{out_dir}/{cfg["prefix"]}_mean_fieldscale_{ANNO}_{orb}{trk}.xlsx'
    df = pd.read_excel(path)

    ids = pd.to_numeric(df['id'], errors='coerce')
    date_cols = {c: pd.to_datetime(str(c), format='%Y%m%d') for c in df.columns if is_date_col(c)}
    if MONTH_START is not None and MONTH_END is not None:
        date_cols = {c: d for c, d in date_cols.items() if MONTH_START <= d.month <= MONTH_END}

    series, npix = {}, {}
    for f in fields:
        row = df[ids == f]
        if row.empty:
            print(f"ATTENZIONE: id {f} non trovato in {os.path.basename(path)}")
            continue
        row = row.iloc[0]
        s = pd.Series({d: pd.to_numeric(row[c], errors='coerce') for c, d in date_cols.items()}).sort_index()
        if cfg['db']:
            s = 10 * np.log10(s.where(s > 0))
        else:
            s = s * cfg['scale']
        series[f] = s
        npix[f] = row['n_pixels'] if 'n_pixels' in row.index else np.nan
    return series, npix


def style_axis(ax, var):
    ax.set_ylabel(ALL_VARS[var]['label'], fontsize=FS, fontweight=FW)
    ax.tick_params(labelsize=FS - 2, width=2, length=6)
    for lab in ax.get_yticklabels():
        lab.set_fontweight(FW)
    ax.grid(True, ls='--', alpha=0.5)


def set_date_ticks(ax, all_dates):
    ax.set_xticks(all_dates)
    ax.set_xticklabels([d.strftime('%d/%m') for d in all_dates], rotation=90)
    for lab in ax.get_xticklabels():
        lab.set_fontweight(FW)
    ax.set_xlabel('Date', fontsize=FS, fontweight=FW)


def make_panel_figure(data, ron, panel_name, var_order):
    """Disegna una figura con un pannello per variabile (in var_order), asse x condiviso.
    Confronto tra CAMPI, per una singola orbita."""
    vars_present = [v for v in var_order if v in data]
    if not vars_present:
        print(f"Nessun dato per il set '{panel_name}' ({ron}).")
        return

    fig, axes = plt.subplots(len(vars_present), 1, figsize=(14, 4.5 * len(vars_present)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, var in zip(axes, vars_present):
        for f, s in data[var].items():
            ax.plot(s.index, s.values, marker='o', ms=MS,
                    lw=LW_PROBLEM if f == PROBLEM_FIELD else LW,
                    color=FIELD_COLORS.get(f), label=f'Field {f}', zorder=3 if f == PROBLEM_FIELD else 2)
        style_axis(ax, var)

    axes[0].legend(prop={'size': FS - 2, 'weight': FW}, loc='center left',
                   bbox_to_anchor=(1.02, 0.5), borderaxespad=0)

    all_dates = sorted(set().union(*[set(data[v][f].dropna().index)
                                     for v in vars_present for f in data[v]]))
    set_date_ticks(axes[-1], all_dates)

    fig.suptitle(f"{' / '.join(vars_present)} per campo - {ron} - {ANNO}", fontsize=FS + 2, fontweight=FW)
    plt.tight_layout()
    out_png = f'{OUT_FIG}/compare_fields_{panel_name}_{ron}_{ANNO}.png'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato: {out_png}")


def make_orbit_figure(all_data, field, panel_name, var_order):
    """NUOVO: per un singolo campo, una figura con un pannello per variabile;
    in ogni pannello una linea per orbita. Confronto tra ORBITE."""
    rons = [r for r in all_data if all_data[r]]
    vars_present = [v for v in var_order if any(v in all_data[r] and field in all_data[r][v] for r in rons)]
    if not vars_present:
        return

    fig, axes = plt.subplots(len(vars_present), 1, figsize=(14, 4.5 * len(vars_present)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, var in zip(axes, vars_present):
        for ron in rons:
            s = all_data[ron].get(var, {}).get(field)
            if s is None:
                continue
            ax.plot(s.index, s.values, marker=ORBIT_MARKERS.get(ron, 'o'), ms=MS, lw=LW,
                    color=ORBIT_COLORS.get(ron), label=ron)
        style_axis(ax, var)

    axes[0].legend(prop={'size': FS - 2, 'weight': FW}, loc='center left',
                   bbox_to_anchor=(1.02, 0.5), borderaxespad=0)

    all_dates = sorted(set().union(*[set(all_data[r][v][field].dropna().index)
                                     for r in rons for v in vars_present
                                     if v in all_data[r] and field in all_data[r][v]]))
    set_date_ticks(axes[-1], all_dates)

    tag = ' (campo problematico)' if field == PROBLEM_FIELD else ''
    fig.suptitle(f"Confronto orbite - Field {field}{tag} - {' / '.join(vars_present)} - {ANNO}",
                 fontsize=FS + 2, fontweight=FW)
    plt.tight_layout()
    out_png = f'{OUT_FIG}/compare_orbits_{panel_name}_field{field}_{ANNO}.png'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato: {out_png}")


def match_orbits(s1, s2, tol_days=MAX_DT_DAYS):
    """Accoppia le date della serie s1 con la più vicina di s2 entro tol_days.
    Ritorna un DataFrame con colonne date1, date2, v1, v2."""
    a = s1.dropna().rename('v1').rename_axis('date1').reset_index()
    b = s2.dropna().rename('v2').rename_axis('date2').reset_index()
    if a.empty or b.empty:
        return pd.DataFrame(columns=['date1', 'date2', 'v1', 'v2'])
    b['date_key'] = b['date2']
    m = pd.merge_asof(a.sort_values('date1'), b.sort_values('date2'),
                      left_on='date1', right_on='date2',
                      direction='nearest', tolerance=pd.Timedelta(days=tol_days))
    return m.dropna(subset=['v2'])[['date1', 'date2', 'v1', 'v2']]


def make_orbit_scatter(all_data, ron1, ron2, var_order):
    """NUOVO: scatter orbita1 vs orbita2 (date accoppiate), righe = campi, colonne = variabili."""
    vars_present = [v for v in var_order if v in all_data.get(ron1, {}) and v in all_data.get(ron2, {})]
    if not vars_present:
        return
    fig, axes = plt.subplots(len(FIELDS), len(vars_present),
                             figsize=(5.5 * len(vars_present), 5 * len(FIELDS)), squeeze=False)
    for i, f in enumerate(FIELDS):
        for j, var in enumerate(vars_present):
            ax = axes[i, j]
            s1 = all_data[ron1][var].get(f)
            s2 = all_data[ron2][var].get(f)
            if s1 is None or s2 is None:
                ax.axis('off')
                continue
            m = match_orbits(s1, s2)
            ax.scatter(m['v2'], m['v1'], s=80, color=FIELD_COLORS.get(f), edgecolor='k', zorder=3)
            if len(m):
                lo = min(m['v1'].min(), m['v2'].min())
                hi = max(m['v1'].max(), m['v2'].max())
                pad = 0.05 * (hi - lo if hi > lo else 1)
                ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k--', lw=1.5, zorder=1)
            ax.set_xlabel(f'{ron2}  {ALL_VARS[var]["label"]}', fontsize=FS - 4, fontweight=FW)
            ax.set_ylabel(f'{ron1}  {ALL_VARS[var]["label"]}', fontsize=FS - 4, fontweight=FW)
            ax.set_title(f'Field {f} (n={len(m)})', fontsize=FS - 2, fontweight=FW)
            ax.tick_params(labelsize=FS - 6)
            ax.grid(True, ls='--', alpha=0.5)
    fig.suptitle(f'{ron1} vs {ron2} (1:1 tratteggiata, tol. ±{MAX_DT_DAYS} gg) - {ANNO}',
                 fontsize=FS, fontweight=FW)
    plt.tight_layout()
    out_png = f'{OUT_FIG}/compare_orbits_scatter_{ron1}_vs_{ron2}_{ANNO}.png'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato: {out_png}")


def make_orbit_allfields_figure(all_data, panel_name, var_order):
    """NUOVO: tutti i campi e tutte le orbite nello stesso pannello.
    Colore = campo, stile linea/marker = orbita."""
    rons = [r for r in all_data if all_data[r]]
    vars_present = [v for v in var_order if any(v in all_data[r] for r in rons)]
    if not vars_present:
        return
    LS = ['-', '--', ':', '-.']

    fig, axes = plt.subplots(len(vars_present), 1, figsize=(14, 4.5 * len(vars_present)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, var in zip(axes, vars_present):
        for k, ron in enumerate(rons):
            for f, s in all_data[ron].get(var, {}).items():
                ax.plot(s.index, s.values, marker=ORBIT_MARKERS.get(ron, 'o'), ms=MS - 1,
                        ls=LS[k % len(LS)], lw=LW_PROBLEM if f == PROBLEM_FIELD else LW,
                        color=FIELD_COLORS.get(f), label=f'Field {f} - {ron}',
                        zorder=3 if f == PROBLEM_FIELD else 2)
        style_axis(ax, var)
    axes[0].legend(prop={'size': FS - 4, 'weight': FW}, loc='center left',
                   bbox_to_anchor=(1.02, 0.5), borderaxespad=0)

    all_dates = sorted(set().union(*[set(all_data[r][v][f].dropna().index)
                                     for r in rons for v in vars_present
                                     if v in all_data[r] for f in all_data[r][v]]))
    set_date_ticks(axes[-1], all_dates)
    fig.suptitle(f"Campi e orbite ({' / '.join(rons)}) - {' / '.join(vars_present)} - {ANNO}",
                 fontsize=FS + 2, fontweight=FW)
    plt.tight_layout()
    out_png = f'{OUT_FIG}/compare_orbits_allfields_{panel_name}_{ANNO}.png'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato: {out_png}")


def make_orbit_diff_figure(all_data, ron1, ron2, var_order):
    """NUOVO: differenza nel tempo (ron1 - ron2, date accoppiate) per ogni campo, un pannello per variabile."""
    vars_present = [v for v in var_order if v in all_data.get(ron1, {}) and v in all_data.get(ron2, {})]
    if not vars_present:
        return
    fig, axes = plt.subplots(len(vars_present), 1, figsize=(14, 4.5 * len(vars_present)), sharex=True)
    axes = np.atleast_1d(axes)
    all_dates = set()
    for ax, var in zip(axes, vars_present):
        for f in FIELDS:
            s1 = all_data[ron1][var].get(f)
            s2 = all_data[ron2][var].get(f)
            if s1 is None or s2 is None:
                continue
            m = match_orbits(s1, s2)
            if m.empty:
                continue
            ax.plot(m['date1'], m['v1'] - m['v2'], marker='o', ms=MS,
                    lw=LW_PROBLEM if f == PROBLEM_FIELD else LW,
                    color=FIELD_COLORS.get(f), label=f'Field {f}', zorder=3 if f == PROBLEM_FIELD else 2)
            all_dates |= set(m['date1'])
        ax.axhline(0, color='k', lw=1.5)
        style_axis(ax, var)
        ax.set_ylabel(f'? {ALL_VARS[var]["label"]}', fontsize=FS, fontweight=FW)
    axes[0].legend(prop={'size': FS - 2, 'weight': FW}, loc='center left',
                   bbox_to_anchor=(1.02, 0.5), borderaxespad=0)
    if all_dates:
        set_date_ticks(axes[-1], sorted(all_dates))
    fig.suptitle(f'Differenza {ron1} - {ron2} (tol. ±{MAX_DT_DAYS} gg) - {ANNO}',
                 fontsize=FS + 2, fontweight=FW)
    plt.tight_layout()
    out_png = f'{OUT_FIG}/compare_orbits_diff_{ron1}_minus_{ron2}_{ANNO}.png'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato: {out_png}")


def make_orbit_bias_bars(all_data, ron1, ron2, var_order):
    """NUOVO: istogramma del bias medio (ron1 - ron2) per campo, barre di errore = dev. std della differenza."""
    vars_present = [v for v in var_order if v in all_data.get(ron1, {}) and v in all_data.get(ron2, {})]
    if not vars_present:
        return
    fig, axes = plt.subplots(1, len(vars_present), figsize=(4.5 * len(vars_present), 5.5), squeeze=False)
    for ax, var in zip(axes[0], vars_present):
        for k, f in enumerate(FIELDS):
            s1 = all_data[ron1][var].get(f)
            s2 = all_data[ron2][var].get(f)
            if s1 is None or s2 is None:
                continue
            d = match_orbits(s1, s2)
            d = d['v1'] - d['v2']
            if d.empty:
                continue
            ax.bar(k, d.mean(), yerr=d.std() if len(d) > 1 else 0, capsize=6,
                   color=FIELD_COLORS.get(f), edgecolor='k', lw=2 if f == PROBLEM_FIELD else 1)
        ax.axhline(0, color='k', lw=1.5)
        ax.set_xticks(range(len(FIELDS)))
        ax.set_xticklabels([f'Field {f}' for f in FIELDS], fontsize=FS - 6, fontweight=FW)
        ax.set_title(ALL_VARS[var]['label'], fontsize=FS - 2, fontweight=FW)
        ax.set_ylabel(f'bias {ron1} - {ron2}', fontsize=FS - 4, fontweight=FW)
        ax.tick_params(axis='y', labelsize=FS - 6)
        ax.grid(True, axis='y', ls='--', alpha=0.5)
    fig.suptitle(f'Bias medio ± dev. std tra orbite - {ANNO}', fontsize=FS, fontweight=FW)
    plt.tight_layout()
    out_png = f'{OUT_FIG}/compare_orbits_bias_{ron1}_vs_{ron2}_{ANNO}.png'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Salvato: {out_png}")


############################################
# ----------------- MAIN -------------------
############################################
summary_rows = []
needed_vars = sorted({v for vs in PANEL_SETS.values() for v in vs})

ALL_DATA = {}   # ALL_DATA[ron][var][field] -> serie
ALL_NPIX = {}   # ALL_NPIX[ron][field] -> n_pixels

for RON in RONs:
    print(f"\n===== {RON} =====")
    data, npix = {}, {}
    for var in needed_vars:
        try:
            data[var], n = load_var(var, RON, FIELDS)
            if var == 'VV':
                npix = n
        except Exception as e:
            print(f"ATTENZIONE: impossibile leggere {var} per {RON}: {e}")

    ALL_DATA[RON] = data
    ALL_NPIX[RON] = npix
    if not data:
        continue

    # ---- confronto tra campi (per orbita) ----
    for panel_name, var_order in PANEL_SETS.items():
        make_panel_figure(data, RON, panel_name, var_order)

    # ---------- Tabella riassuntiva per campo (su tutte le variabili lette) ----------
    for f in FIELDS:
        row = {'RON': RON, 'id': f, 'n_pixels': npix.get(f, np.nan)}
        for var, sf in data.items():
            if f not in sf:
                continue
            s = sf[f]
            others = [sf[o] for o in FIELDS if o != f and o in sf]
            row[f'{var}_mean'] = s.mean()
            row[f'{var}_std'] = s.std()
            if others:
                # differenza media rispetto alla media degli altri campi, alle stesse date
                row[f'{var}_delta_vs_altri'] = (s - pd.concat(others, axis=1).mean(axis=1)).mean()
        summary_rows.append(row)

df_summary = pd.DataFrame(summary_rows)
if not df_summary.empty:
    print("\n--- Riassunto per campo (dB per VV/VH/VH-VV, m³/m³ per SSM) ---")
    print(df_summary.round(3).to_string(index=False))
    out_xlsx = f'{OUT_FIG}/compare_fields_backscatter_ssm_summary_{ANNO}.xlsx'
    df_summary.to_excel(out_xlsx, index=False)
    print(f"Salvato: {out_xlsx}")

############################################
# ---------- CONFRONTO TRA ORBITE ----------
############################################
valid_rons = [r for r in RONs if ALL_DATA.get(r)]
if len(valid_rons) >= 2:
    print("\n===== CONFRONTO TRA ORBITE =====")

    # 1) serie temporali: una figura per campo e per set di pannelli, linee = orbite
    for f in FIELDS:
        for panel_name, var_order in PANEL_SETS.items():
            make_orbit_figure(ALL_DATA, f, panel_name, var_order)

    # 1b) tutti i campi e tutte le orbite insieme (colore = campo, linea = orbita)
    for panel_name, var_order in PANEL_SETS.items():
        make_orbit_allfields_figure(ALL_DATA, panel_name, var_order)

    # 2) statistiche, scatter, differenze nel tempo e bias per ogni coppia di orbite
    orbit_rows = []
    for i in range(len(valid_rons)):
        for j in range(i + 1, len(valid_rons)):
            r1, r2 = valid_rons[i], valid_rons[j]
            make_orbit_scatter(ALL_DATA, r1, r2, PANEL_SETS['full'])
            make_orbit_diff_figure(ALL_DATA, r1, r2, PANEL_SETS['full'])
            make_orbit_bias_bars(ALL_DATA, r1, r2, PANEL_SETS['full'])
            for f in FIELDS:
                for var in needed_vars:
                    s1 = ALL_DATA[r1].get(var, {}).get(f)
                    s2 = ALL_DATA[r2].get(var, {}).get(f)
                    if s1 is None or s2 is None:
                        continue
                    m = match_orbits(s1, s2)
                    d = m['v1'] - m['v2']
                    orbit_rows.append({
                        'pair': f'{r1} vs {r2}', 'id': f, 'var': var,
                        f'mean_{r1}': s1.mean(), f'mean_{r2}': s2.mean(),
                        'n_pairs': len(m),
                        'bias (r1-r2)': d.mean() if len(m) else np.nan,
                        'RMSD': np.sqrt((d ** 2).mean()) if len(m) else np.nan,
                        'corr': m['v1'].corr(m['v2']) if len(m) > 2 else np.nan,
                        'mean_abs_dt_gg': (m['date1'] - m['date2']).abs().dt.days.mean() if len(m) else np.nan,
                    })

    df_orb = pd.DataFrame(orbit_rows)
    if not df_orb.empty:
        print("\n--- Differenze tra orbite per campo (dB per VV/VH/VH-VV, m³/m³ per SSM) ---")
        print(df_orb.round(3).to_string(index=False))
        out_xlsx = f'{OUT_FIG}/compare_orbits_summary_{ANNO}.xlsx'
        df_orb.to_excel(out_xlsx, index=False)
        print(f"Salvato: {out_xlsx}")
else:
    print("Servono almeno due orbite con dati per il confronto tra orbite.")
