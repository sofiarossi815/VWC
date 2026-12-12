"""Flag del main (mappe per ciclo) portati a scala di campo, per l'analisi dei VWC merged.

Solo segnalazione: nessun valore di VWC viene modificato o filtrato.

Il VWC merged mette insieme due cicli. Per ogni pixel si sceglie il ciclo prevalente nelle date
analizzate: quello con più frame "attivi", cioè con la coltura nel pixel (finito in almeno una data
del ciclo, come nel merge) e valore diverso da 0 (VWC > 0 oppure NaN nel periodo vegetativo).
I flag del pixel sono quelli del ciclo prevalente. A parità vince il ciclo 1. Pixel senza frame
attivi in nessun ciclo: ciclo 0 (nessuna vegetazione nelle date analizzate), flag NaN.

Codici delle mappe (vedi docstring di main_VWC_V11.py).
"""
import os
import re

import numpy as np
import pandas as pd
import rasterio
import rioxarray  # noqa: F401
import xarray as xr
from rasterio.enums import Resampling
from scipy.stats import kruskal, spearmanr

NODATA = -9999

# mappe a categorie: nome mappa -> (prefisso colonne, {codice: etichetta})
CAT_MAPS = {
    'roughness_source': ('rsrc', {0: 't1t2', 1: 'solo_t1', 2: 'solo_t2', 3: 't3', 4: 'nessuna',
                                  5: 'estesa', NODATA: 'no_b2v'}),
    'roughness_flags': ('rflag', {0: 'ok', 1: 'R_anomala', 2: 'SSM_min', 3: 'entrambe',
                                  4: 'non_calc', NODATA: 'no_b2v'}),
    'att2vol_source': ('a2v', {0: 'standard', 1: 'ripiego', NODATA: 'nessuno'}),
    'VWC_start_source': ('start', {0: 'proprio', 1: 'med_locale', 2: 'med_scena', 3: 'nessuno',
                                   NODATA: 'no_a2v'}),
    'bare2veg_no_prev_cycle': ('noprev', {0: 'con_ciclo1', 1: 'senza_ciclo1', NODATA: 'no_b2v'}),
}
# conteggi di frame per pixel (-9999 = NaN)
COUNT_MAPS = ['n_vol_senza_att2vol', 'n_alpha2_mancante', 'VWC_n_interpolati', 'VWC_invalid_count']
# DOY delle transizioni (relativo al 1 gennaio dell'anno, -9999 = nessuna transizione)
DOY_MAPS = ['bare2veg_DOY', 'att2vol_DOY', 'vol2att_DOY', 'veg2bare_DOY']
CONT_MAPS = ['roughness_giorni_estesa']
BPP_MAPS = {'VWC_start_source', 'VWC_n_interpolati', 'VWC_invalid_count'}
ONLY_CYCLE2 = {'bare2veg_no_prev_cycle'}


# ---------------------------------------------------------------- ciclo prevalente
def _date_of(path):
    m = re.search(r'(\d{8})', os.path.basename(path))
    return m.group(1) if m else None


def list_cycle_files(dirs, name):
    """GeoTIFF di un ciclo cercati in più cartelle (es. /hav e fallback locale del main)."""
    files = {}
    for base in dirs:
        d = os.path.join(base, name)
        if os.path.isdir(d):
            files.update({f: os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.tif')})
    return sorted(files.values())


def dominant_cycle(cycle_files, dates):
    """cycle_files: {1: [path...], 2: [path...]}; dates: date YYYYMMDD analizzate (merged).
    Ritorna (dom, n_attivi_c1, n_attivi_c2, path di riferimento). dom: 0 nessuno, 1, 2."""
    dates = set(dates)
    counts, ref = {}, None
    for c in (1, 2):
        paths = cycle_files.get(c) or []
        has_crop = cnt = None
        for p in paths:
            with rasterio.open(p) as s:
                a = s.read(1).astype(np.float32)
                if s.nodata is not None and np.isfinite(s.nodata):
                    a[a == s.nodata] = np.nan
            ref = ref or p
            fin = np.isfinite(a)
            has_crop = fin if has_crop is None else (has_crop | fin)
            if _date_of(p) in dates:
                act = (a != 0).astype(np.int16)          # NaN != 0: periodo vegetativo senza VWC
                cnt = act if cnt is None else cnt + act
        if has_crop is None:
            counts[c] = None
            continue
        counts[c] = np.where(has_crop, cnt, 0).astype(np.int16) if cnt is not None \
            else np.zeros(has_crop.shape, np.int16)
    shape = next(v.shape for v in counts.values() if v is not None)
    n1 = counts[1] if counts[1] is not None else np.zeros(shape, np.int16)
    n2 = counts[2] if counts[2] is not None else np.zeros(shape, np.int16)
    dom = np.zeros(shape, np.int8)
    dom[(n1 > 0) & (n1 >= n2)] = 1
    dom[(n2 > 0) & (n2 > n1)] = 2
    return dom, n1, n2, ref


# ---------------------------------------------------------------- mappe dei flag
def find_flag_map(dir_rough, sito, name, cycle, bpp=None):
    pat = re.compile(rf'^mappa_{re.escape(name)}_{re.escape(sito)}_\d+_'
                     + (rf'bpp_{re.escape(str(bpp))}_' if bpp is not None else '')
                     + rf'cycle{cycle}\.tif$')
    hits = sorted(f for f in os.listdir(dir_rough) if pat.match(f))
    return os.path.join(dir_rough, hits[0]) if hits else None


def _read(path, shape):
    if path is None:
        return None
    with rasterio.open(path) as s:
        a = s.read(1).astype(np.float32)
    if a.shape != shape:
        raise ValueError(f"{os.path.basename(path)}: shape {a.shape} diversa dagli output VWC {shape}")
    return a


def composite_flag_maps(dir_rough, sito, bpp, dom):
    """Per ogni mappa: valore del ciclo prevalente del pixel (NaN dove dom == 0 o mappa assente).
    Le mappe a categorie tengono il codice -9999; nelle altre -9999 diventa NaN."""
    out, missing = {}, []
    for name in list(CAT_MAPS) + COUNT_MAPS + DOY_MAPS + CONT_MAPS:
        b = bpp if name in BPP_MAPS else None
        comp = np.full(dom.shape, np.nan, np.float32)
        found = False
        for c in (1, 2):
            if c == 1 and name in ONLY_CYCLE2:
                continue
            a = _read(find_flag_map(dir_rough, sito, name, c, b), dom.shape)
            if a is None:
                missing.append(f'{name} ciclo {c}')
                continue
            found = True
            if name not in CAT_MAPS:
                a[a == NODATA] = np.nan
            sel = dom == c
            comp[sel] = a[sel]
        if found:
            out[name] = comp
    return out, missing


def to_grid(arrays, ref_path, target):
    """Porta le mappe 2D (griglia degli output VWC) sulla griglia di target (nearest)."""
    with rioxarray.open_rasterio(ref_path) as ref:     # chiuso subito (niente file aperti all'uscita)
        y, x, crs, tr = ref.y.values, ref.x.values, ref.rio.crs, ref.rio.transform()
    names = list(arrays)
    da = xr.DataArray(np.stack([arrays[n] for n in names]).astype(np.float32),
                      dims=('band', 'y', 'x'), coords={'band': np.arange(len(names)), 'y': y, 'x': x})
    da = da.rio.write_crs(crs).rio.write_transform(tr)
    same = (da.rio.crs == target.rio.crs and da.shape[1:] == (target.rio.height, target.rio.width)
            and np.allclose(tuple(da.rio.transform())[:6], tuple(target.rio.transform())[:6]))
    if not same:
        print("  [flag] riproiezione delle mappe dei flag sulla griglia della mappa colture (nearest)")
        da = da.rio.write_nodata(np.nan, encoded=False).rio.reproject_match(
            target, resampling=Resampling.nearest, nodata=np.nan)
    vals = da.values
    return {n: vals[i] for i, n in enumerate(names)}


# ---------------------------------------------------------------- aggregazione per campo
def field_flag_table(field_indices, maps):
    """Una riga per campo. maps contiene 'ciclo', 'n_att_c1', 'n_att_c2' e le mappe composte."""
    rows = []
    for fid, idx in field_indices.items():
        r, c = idx[-2], idx[-1]
        dom = maps['ciclo'][r, c]
        n = dom.size
        assigned = dom > 0
        na = int(assigned.sum())
        both = (maps['n_att_c1'][r, c] > 0) & (maps['n_att_c2'][r, c] > 0)
        row = {'RASTER_ID': int(fid), 'n_pixel': n,
               'frac_ciclo1': float((dom == 1).mean()), 'frac_ciclo2': float((dom == 2).mean()),
               'frac_nessun_ciclo': float((dom == 0).mean()), 'frac_entrambi_attivi': float(both.mean())}
        row['ciclo_prevalente'] = (int(np.bincount(dom[assigned].astype(int), minlength=3)[1:].argmax() + 1)
                                   if na else 0)
        for name, (short, codes) in CAT_MAPS.items():
            if name not in maps:
                continue
            v = maps[name][r, c][assigned]
            base = v[np.isfinite(v)]   # noprev: solo i pixel del ciclo 2 (NaN negli altri)
            for code, lab in codes.items():
                row[f'{short}_{lab}'] = float((base == code).mean()) if base.size else np.nan
        for name in COUNT_MAPS:
            if name in maps:
                v = maps[name][r, c][assigned]
                v = v[np.isfinite(v)]
                row[f'{name}_media'] = float(v.mean()) if v.size else np.nan
                row[f'{name}_frac_px'] = float((v > 0).mean()) if v.size else np.nan
        for name in DOY_MAPS:
            if name in maps:
                v = maps[name][r, c][assigned]
                v = v[np.isfinite(v)]
                row[f'{name}_frac'] = v.size / na if na else np.nan
                row[f'{name}_mediana'] = float(np.median(v)) if v.size else np.nan
                row[f'{name}_IQR'] = float(np.subtract(*np.percentile(v, [75, 25]))) if v.size else np.nan
        for name in CONT_MAPS:
            if name in maps:
                v = maps[name][r, c][assigned]
                v = v[np.isfinite(v)]
                row[f'{name}_mediana'] = float(np.median(v)) if v.size else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def temporal_coverage(df_mean, frac_valid=None):
    """Copertura temporale del VWC di campo (formato wide: RASTER_ID + colonne data).
    Stagione = dalla prima all'ultima data con VWC > 0 del campo.
    frac_valid (opzionale, da valid_fraction_per_field): quota di pixel validi per data."""
    cols = [c for c in df_mean.columns if pd.notna(pd.to_datetime(str(c), errors='coerce'))
            and c not in ('RASTER_ID', 'n_pixels')]
    dts = pd.to_datetime([str(c) for c in cols])
    order = np.argsort(dts)
    cols, dts = [cols[i] for i in order], dts[order]
    vals = df_mean[cols].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    fv = None
    if frac_valid is not None:
        fv = frac_valid.reindex(index=df_mean['RASTER_ID'].astype(int).values,
                                columns=dts.strftime('%Y%m%d'))
    rows = []
    for i, rid in enumerate(df_mean['RASTER_ID'].values):
        v = vals[i]
        pos = np.where(v > 0)[0]
        row = {'RASTER_ID': int(rid), 'n_date': len(v), 'frac_date_NaN': float(np.isnan(v).mean()),
               'n_date_VWC_pos': len(pos)}
        if len(pos):
            s, e = pos[0], pos[-1]
            seg = v[s:e + 1]
            ok = np.where(np.isfinite(seg))[0]
            gaps = np.diff(dts[s:e + 1][ok].values).astype('timedelta64[D]').astype(int) if len(ok) > 1 else []
            row.update({'stagione_inizio': dts[s].date(), 'stagione_fine': dts[e].date(),
                        'n_date_stagione': len(seg), 'frac_NaN_stagione': float(np.isnan(seg).mean()),
                        'gap_max_giorni': int(max(gaps)) if len(gaps) else np.nan})
            if fv is not None:
                f = fv.iloc[i, s:e + 1].to_numpy(float)
                row['frac_px_NaN_stagione'] = float(np.nanmean(1 - f)) if np.isfinite(f).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy_per_field(merged_df, col_ref, col_sar):
    """Bias e RMSD diretti (SAR - riferimento) per campo, oltre a r/RMSE di correlation_per_field."""
    d = merged_df.dropna(subset=[col_ref, col_sar])
    diff = d[col_sar] - d[col_ref]
    g = diff.groupby(d['RASTER_ID'])
    out = pd.DataFrame({'bias': g.mean(), 'rmsd': np.sqrt((diff ** 2).groupby(d['RASTER_ID']).mean()),
                        'VWC_SAR_medio': d.groupby('RASTER_ID')[col_sar].mean(),
                        'VWC_rif_medio': d.groupby('RASTER_ID')[col_ref].mean()}).reset_index()
    out['RASTER_ID'] = out['RASTER_ID'].astype(int)
    # RMSD relativo: separa l'errore dal livello di VWC del campo (campi con VWC alto hanno RMSD alto)
    out['rmsd_rel'] = out['rmsd'] / out['VWC_rif_medio'].where(out['VWC_rif_medio'] > 0)
    return out


# ---------------------------------------------------------------- flag contro accordo
def _majority(df, short, labels, min_frac=0.5):
    cols = [f'{short}_{l}' for l in labels if f'{short}_{l}' in df]
    if not cols:
        return None
    sub = df[cols]
    has = sub.notna().any(axis=1)
    lab = sub.fillna(-1).idxmax(axis=1).str[len(short) + 1:]
    lab = lab.where(sub.max(axis=1) >= min_frac, 'misto')
    return lab.where(has)


def flag_groups(df, gap_days=24):
    """Gruppi per campo (etichetta della maggioranza dei pixel, 'misto' se nessuna supera il 50%)."""
    g = pd.DataFrame({'RASTER_ID': df['RASTER_ID']})
    g['ciclo'] = df['ciclo_prevalente'].map({0: 'nessuno', 1: 'ciclo 1', 2: 'ciclo 2'})
    for name, (short, codes) in CAT_MAPS.items():
        lab = _majority(df, short, codes.values())
        if lab is not None:
            g[short] = lab
    for name in ['n_vol_senza_att2vol', 'n_alpha2_mancante', 'VWC_n_interpolati', 'VWC_invalid_count']:
        col = f'{name}_frac_px'
        if col in df:
            g[name] = np.where(df[col].isna(), None, np.where(df[col] >= 0.5, 'si (>=50% px)', 'no'))
    if 'frac_NaN_stagione' in df:
        g['NaN_stagione'] = pd.cut(df['frac_NaN_stagione'], [-0.01, 0, 0.2, 1.01],
                                   labels=['0', '0-20%', '>20%']).astype(object)
    if 'gap_max_giorni' in df:
        g['gap_max'] = np.where(df['gap_max_giorni'].isna(), None,
                                np.where(df['gap_max_giorni'] > gap_days, f'>{gap_days} gg', f'<={gap_days} gg'))
    return g


def holm(p):
    """p-value corretti con Holm (i NaN restano NaN)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if ok.size:
        order = ok[np.argsort(p[ok])]
        m = ok.size
        adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
        out[order] = np.minimum(adj, 1)
    return out


def _gcol(flag, df):
    return flag if flag not in df.columns else f'{flag}_grp'


def compare_groups(df, groups, metrics=('r', 'rmsd', 'rmsd_rel', 'bias'), min_n=5):
    """Per ogni flag: n, mediana delle metriche per gruppo e Kruskal-Wallis tra i gruppi con >= min_n campi.
    epsilon2 = H / (n - 1): ampiezza dell'effetto (0 nessuna, 1 gruppi del tutto separati).
    p_kruskal_holm: p corretto con Holm su tutti i test (flag x metrica) della tabella."""
    rows, tests = [], {}
    d = df.merge(groups, on='RASTER_ID', suffixes=('', '_grp'))
    for flag in [c for c in groups.columns if c != 'RASTER_ID']:
        col = _gcol(flag, df)
        for m in metrics:
            sub = d[[col, m]].dropna()
            ok = [k for k, s in sub.groupby(col) if len(s) >= min_n]
            p = h = eps2 = np.nan
            if len(ok) >= 2:
                try:
                    vals = [sub.loc[sub[col] == k, m] for k in ok]
                    h, p = kruskal(*vals)
                    n_tot = sum(len(v) for v in vals)
                    eps2 = h / (n_tot - 1)
                    tests[(flag, m)] = p
                except ValueError:
                    pass
            for k, s in sub.groupby(col):
                rows.append({'flag': flag, 'gruppo': k, 'metrica': m, 'n_campi': len(s),
                             'mediana': s[m].median(), 'q25': s[m].quantile(.25), 'q75': s[m].quantile(.75),
                             'H': h, 'epsilon2': eps2, 'p_kruskal': p, 'nel_test': k in ok})
    out = pd.DataFrame(rows)
    if tests and not out.empty:
        keys = list(tests)
        adj = dict(zip(keys, holm([tests[k] for k in keys])))
        out['p_kruskal_holm'] = [adj.get((f, m), np.nan) for f, m in zip(out.flag, out.metrica)]
    return out


# gruppo di riferimento per il confronto (se manca o è piccolo: il gruppo più numeroso)
REF_GROUP = {'ciclo': 'ciclo 1', 'rsrc': 't1t2', 'rflag': 'ok', 'a2v': 'standard', 'start': 'proprio',
             'noprev': 'con_ciclo1', 'NaN_stagione': '0', 'gap_max': '<=24 gg'}


def reference_group(flag, counts, min_n=5):
    pref = REF_GROUP.get(flag, 'no')
    if counts.get(pref, 0) >= min_n:
        return pref
    return counts.idxmax() if len(counts) else None


def compare_to_reference(df, groups, metrics=('bias', 'r', 'rmsd_rel'), min_n=5, n_boot=2000, seed=0):
    """Ogni gruppo (>= min_n campi) contro il riferimento del flag: differenza delle mediane
    (gruppo - riferimento) con intervallo bootstrap al 95% e Mann-Whitney; p corretti con Holm
    su tutte le righe della tabella."""
    from scipy.stats import mannwhitneyu
    rng = np.random.default_rng(seed)
    d = df.merge(groups, on='RASTER_ID', suffixes=('', '_grp'))
    rows = []
    for flag in [c for c in groups.columns if c != 'RASTER_ID']:
        col = _gcol(flag, df)
        counts = d[col].value_counts()
        counts = counts[counts >= min_n]
        if len(counts) < 2:
            continue
        ref = reference_group(flag, counts, min_n)
        for m in metrics:
            r_vals = d.loc[d[col] == ref, m].dropna().to_numpy(float)
            if len(r_vals) < min_n:
                continue
            r_boot = np.median(rng.choice(r_vals, (n_boot, len(r_vals))), axis=1)
            for k in counts.index:
                if k == ref:
                    continue
                g_vals = d.loc[d[col] == k, m].dropna().to_numpy(float)
                if len(g_vals) < min_n:
                    continue
                diff_boot = np.median(rng.choice(g_vals, (n_boot, len(g_vals))), axis=1) - r_boot
                p = mannwhitneyu(g_vals, r_vals, alternative='two-sided').pvalue
                rows.append({'flag': flag, 'gruppo': k, 'riferimento': ref, 'metrica': m,
                             'n': len(g_vals), 'n_rif': len(r_vals),
                             'mediana': np.median(g_vals), 'mediana_rif': np.median(r_vals),
                             'diff_mediana': np.median(g_vals) - np.median(r_vals),
                             'ci95_low': np.percentile(diff_boot, 2.5), 'ci95_high': np.percentile(diff_boot, 97.5),
                             'p_mannwhitney': p})
    out = pd.DataFrame(rows)
    if not out.empty:
        out['p_holm'] = holm(out['p_mannwhitney'])
    return out


def spearman_table(df, metrics=('r', 'rmsd', 'rmsd_rel', 'bias'), min_n=10):
    skip = {'RASTER_ID', 'n', 'r', 'r2', 'p_value', 'slope', 'rmse', 'bias', 'rmsd', 'rmsd_rel',
            'VWC_SAR_medio', 'VWC_rif_medio', 'ciclo_prevalente'}
    rows = []
    for c in df.columns:
        if c in skip or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        for m in metrics:
            sub = df[[c, m]].dropna()
            if len(sub) < min_n or sub[c].nunique() < 2:
                continue
            rho, p = spearmanr(sub[c], sub[m])
            rows.append({'variabile': c, 'metrica': m, 'n_campi': len(sub), 'rho': rho, 'p_value': p})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out['p_holm'] = holm(out['p_value'])
    return out.sort_values('p_value')


def plot_flag_boxplots(df, groups, out_path, title, metrics=('r', 'rmsd', 'rmsd_rel'), min_n=3):
    """Boxplot delle metriche per gruppo di flag (una colonna per flag)."""
    import matplotlib.pyplot as plt
    d = df.merge(groups, on='RASTER_ID', suffixes=('', '_grp'))
    def _col(f):
        return f if f not in df.columns else f'{f}_grp'
    # solo i flag con almeno due gruppi di >= min_n campi (gli altri non permettono confronti)
    flags = [c for c in groups.columns if c != 'RASTER_ID'
             and (d[_col(c)].value_counts() >= min_n).sum() >= 2]
    if not flags:
        return
    labels_m = {'r': 'r (VWC SAR vs CWC S2)', 'rmsd': 'RMSD [kg/m²]', 'rmsd_rel': 'RMSD / CWC S2 medio',
                'bias': 'bias VWC SAR - CWC S2 [kg/m²]'}
    fig, axes = plt.subplots(len(metrics), len(flags), figsize=(2.6 * len(flags), 3.2 * len(metrics)),
                             squeeze=False, sharey='row')
    for j, flag in enumerate(flags):
        col = _col(flag)
        cats = [k for k, s in d.groupby(col) if len(s) >= min_n]
        for i, m in enumerate(metrics):
            ax = axes[i, j]
            data = [d.loc[d[col] == k, m].dropna().values for k in cats]
            if any(len(x) for x in data):
                ax.boxplot(data, widths=0.5, showfliers=True,
                           medianprops=dict(color='#257de0', lw=2), flierprops=dict(markersize=3))
                ax.set_xticks(range(1, len(cats) + 1))
                ax.set_xticklabels([f'{k}\n(n={len(x)})' for k, x in zip(cats, data)], rotation=45,
                                   ha='right', fontsize=7)
            if i == 0:
                ax.set_title(flag, fontsize=9)
            if j == 0:
                ax.set_ylabel(labels_m.get(m, m))
            ax.grid(axis='y', alpha=.3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


LEGENDA = [
    ('ciclo prevalente', 'per pixel, ciclo con più frame attivi (coltura nel pixel e VWC != 0) nelle date del merged; '
                         'frac_entrambi_attivi = pixel attivi in tutti e due i cicli'),
    ('rsrc_*', 'mappa_roughness_source: t1t2 media R(t-1),R(t-2); solo_t1/solo_t2; t3; nessuna; estesa (ricerca 90 gg); no_b2v'),
    ('rflag_*', 'mappa_roughness_flags: ok; R_anomala (|z| robusto); SSM_min (SSM <= 0.015 in t-1/t-2); entrambe; non_calc; no_b2v'),
    ('a2v_*', 'mappa_att2vol_source: standard; ripiego (fallback); nessuno'),
    ('start_*', 'mappa_VWC_start_source (bpp): proprio; med_locale (5x5); med_scena; nessuno; no_a2v'),
    ('noprev_*', 'mappa_bare2veg_no_prev_cycle (solo pixel del ciclo 2)'),
    ('*_media / *_frac_px', 'conteggi di frame per pixel: media sul campo e quota di pixel con almeno 1 frame'),
    ('n_vol_senza_att2vol', 'frame vegetativi fuori dal volume con classe VH = volume (VWC NaN da maschera)'),
    ('n_alpha2_mancante', 'frame vegetativi fuori dal volume con alpha2 NaN (SSM mancante)'),
    ('VWC_n_interpolati', 'frame senza VV interpolati tra il precedente e il successivo'),
    ('VWC_invalid_count', 'VWC non validi (negativi o infiniti)'),
    ('*_DOY_*', 'giorno dell anno della transizione (<=0 anno precedente): quota di pixel con la transizione, mediana, IQR'),
    ('roughness_giorni_estesa_mediana', 'giorni tra la R estesa e il bare2veg'),
    ('frac_date_NaN, frac_NaN_stagione', 'quota di date con media di campo NaN (tutte / tra prima e ultima data con VWC > 0)'),
    ('frac_px_NaN_stagione', 'quota media di pixel NaN del campo nelle date della stagione'),
    ('gap_max_giorni', 'distanza massima tra due date valide consecutive nella stagione'),
    ('r, p_value, rmse, slope, n', 'correlation_per_field (rmse = residui della regressione)'),
    ('bias, rmsd', 'VWC SAR - CWC S2 interpolato, diretti'),
    ('rmsd_rel', 'rmsd / CWC S2 medio del campo (toglie l effetto del livello di VWC)'),
    ('gruppi', 'etichetta della maggioranza dei pixel (>=50%), altrimenti misto; conteggi: si se >=50% dei pixel ha almeno 1 frame'),
    ('foglio gruppi: H, epsilon2, p_kruskal, p_kruskal_holm', 'Kruskal-Wallis tra i gruppi con >= 5 campi; epsilon2 = H/(n-1) ampiezza dell effetto; Holm su tutti i test flag x metrica'),
    ('foglio vs_riferimento', 'ogni gruppo contro il riferimento del flag (REF_GROUP, altrimenti il gruppo più numeroso): differenza delle mediane, IC 95% bootstrap (2000), Mann-Whitney, p_holm su tutte le righe'),
    ('foglio spearman: p_holm', 'p di Spearman corretti con Holm su tutte le coppie variabile x metrica'),
]


# ======================================================================== visualizzazioni
CAT_COLORS = ['#257de0', '#f47230', '#00b894', '#8e5ad8', '#d63a5e', '#c9a100', '#4fb3c9']
GREY_GROUPS = {'misto': '#9e9e9e', 'nessuno': '#d0d0d0', 'no_b2v': '#d0d0d0', 'no_a2v': '#d0d0d0'}
COL_SAR, COL_REF = '#f47230', '#257de0'
METRIC_LABEL = {'r': 'r (VWC SAR vs CWC S2)', 'rmsd': 'RMSD [kg/m²]', 'rmsd_rel': 'RMSD / CWC S2 medio',
                'bias': 'bias VWC SAR - CWC S2 [kg/m²]'}


def _group_colors(labels):
    cols, i = {}, 0
    for lab in labels:
        if lab in GREY_GROUPS:
            cols[lab] = GREY_GROUPS[lab]
        else:
            cols[lab] = CAT_COLORS[i % len(CAT_COLORS)]
            i += 1
    return cols


def plot_group_timeseries(merged_df, df, groups, col_ref, col_sar, anno, out_dir, tag, min_n=5,
                          ref_label='CWC S2', sar_label='VWC SAR'):
    """Una figura per flag: un pannello per gruppo (>= min_n campi), mediana e 25-75% tra i campi
    del VWC SAR e ottico per data; linea tratteggiata = mediana del DOY att2vol dei campi del gruppo."""
    import matplotlib.pyplot as plt
    md = merged_df[['RASTER_ID', 'Date', col_ref, col_sar]].copy()
    md['RASTER_ID'] = md['RASTER_ID'].astype(int)
    md['Date'] = pd.to_datetime(md['Date'].astype(str))
    d = md.merge(groups, on='RASTER_ID', how='left', suffixes=('', '_grp'))
    a2v = df.set_index('RASTER_ID')['att2vol_DOY_mediana'] if 'att2vol_DOY_mediana' in df else None
    paths = []
    for flag in [c for c in groups.columns if c != 'RASTER_ID']:
        col = flag if flag not in md.columns else f'{flag}_grp'
        counts = groups[flag].value_counts()
        cats = [k for k in counts.index if counts[k] >= min_n]
        if len(cats) < 2:
            continue
        fig, axes = plt.subplots(1, len(cats), figsize=(3.6 * len(cats), 3.4), sharey=True, squeeze=False)
        for ax, k in zip(axes[0], cats):
            sub = d[d[col] == k]
            for c_, colr, lab in [(col_ref, COL_REF, ref_label), (col_sar, COL_SAR, sar_label)]:
                q = sub.groupby('Date')[c_].quantile([.25, .5, .75]).unstack()
                ax.fill_between(q.index, q[0.25], q[0.75], color=colr, alpha=.18, lw=0)
                ax.plot(q.index, q[0.5], color=colr, lw=2, label=lab)
            if a2v is not None:
                ids = groups.loc[groups[flag] == k, 'RASTER_ID']
                doy = a2v.reindex(ids).median()
                if np.isfinite(doy):
                    ax.axvline(pd.Timestamp(anno, 1, 1) + pd.Timedelta(days=float(doy) - 1),
                               color='#555', ls='--', lw=1, label='att2vol (mediana)')
            ax.set_title(f'{k} (n={counts[k]})', fontsize=9)
            ax.tick_params(axis='x', labelrotation=45, labelsize=7)
            ax.grid(alpha=.3)
        axes[0, 0].set_ylabel('VWC SAR / CWC S2 [kg/m²]')
        axes[0, 0].legend(fontsize=7, loc='upper left')
        fig.suptitle(f'{flag}: VWC per gruppo (mediana e 25-75% tra i campi)', fontsize=10)
        fig.tight_layout()
        path = os.path.join(out_dir, f'serie_gruppi_{flag}_{tag}.png')
        fig.savefig(path, dpi=130, bbox_inches='tight')
        plt.close(fig)
        paths.append(path)
    return paths


def plot_forest(cmp_ref, out_path, title, metrics=('bias', 'r', 'rmsd_rel'), alpha=0.05):
    """Differenza delle mediane (gruppo - riferimento) con IC 95% bootstrap.
    Punto pieno: p di Mann-Whitney corretto con Holm < alpha; vuoto altrimenti."""
    import matplotlib.pyplot as plt
    if cmp_ref is None or cmp_ref.empty:
        return
    keys = cmp_ref[['flag', 'gruppo', 'riferimento']].drop_duplicates().reset_index(drop=True)
    metrics = [m for m in metrics if m in set(cmp_ref.metrica)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics) + 2.5, 0.32 * len(keys) + 1.4),
                             sharey=True, squeeze=False)
    y = np.arange(len(keys))[::-1]
    flags = keys['flag'].tolist()
    for ax, m in zip(axes[0], metrics):
        sub = cmp_ref[cmp_ref.metrica == m].set_index(['flag', 'gruppo'])
        for yi, (f, g, _) in zip(y, keys.values):
            if (f, g) not in sub.index:
                continue
            r = sub.loc[(f, g)]
            sig = r['p_holm'] < alpha
            ax.plot([r['ci95_low'], r['ci95_high']], [yi, yi], color='#555', lw=1.5)
            ax.plot(r['diff_mediana'], yi, 'o', ms=6, mec='#257de0', mfc='#257de0' if sig else 'white', mew=1.5)
        ax.axvline(0, color='#999', lw=1)
        for i in range(1, len(flags)):          # separatori tra flag
            if flags[i] != flags[i - 1]:
                ax.axhline(y[i] + 0.5, color='#ddd', lw=0.8)
        ax.set_title(METRIC_LABEL.get(m, m), fontsize=9)
        ax.set_xlabel('gruppo - riferimento (mediana)', fontsize=8)
        ax.grid(axis='x', alpha=.3)
    n_of = cmp_ref.drop_duplicates(['flag', 'gruppo']).set_index(['flag', 'gruppo'])['n']
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([f'{f}: {g} (n={n_of[(f, g)]}) vs {ref}' for f, g, ref in keys.values], fontsize=7)
    fig.suptitle(f'{title}\npunto pieno: Mann-Whitney con correzione di Holm p < {alpha}; barre: IC 95% bootstrap',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_flag_maps(crop_shape, df, groups, out_path, title,
                   flags=('ciclo', 'a2v', 'start', 'n_vol_senza_att2vol'), metrics=('bias', 'r')):
    """Mappe dei campi: gruppo di ciascun flag (colori a categorie) e metriche di accordo.
    In grigio chiaro i campi della coltura non analizzati."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    gdf = crop_shape[['RASTER_ID', 'geometry']].copy()
    gdf['RASTER_ID'] = pd.to_numeric(gdf['RASTER_ID'], errors='coerce')
    gdf = gdf.dropna(subset=['RASTER_ID'])
    gdf['RASTER_ID'] = gdf['RASTER_ID'].astype(int)
    g2 = groups.rename(columns={c: f'{c}__g' for c in groups.columns if c != 'RASTER_ID'})
    gdf = gdf.merge(g2, on='RASTER_ID', how='left').merge(
        df[['RASTER_ID'] + [m for m in metrics if m in df]], on='RASTER_ID', how='left')
    flags = [f for f in flags if f'{f}__g' in gdf]
    panels = [('f', f) for f in flags] + [('m', m) for m in metrics if m in gdf]
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.6 * nrow), squeeze=False)
    for ax, (kind, name) in zip(axes.flat, panels):
        gdf.plot(ax=ax, color='#eeeeee', edgecolor='white', linewidth=0.3)
        if kind == 'f':
            col = f'{name}__g'
            sub = gdf.dropna(subset=[col])
            order = sub[col].value_counts().index.tolist()
            cmap = _group_colors(order)
            sub.plot(ax=ax, color=sub[col].map(cmap), edgecolor='#333', linewidth=0.3)
            ax.legend(handles=[Patch(color=cmap[k], label=f'{k} ({(sub[col] == k).sum()})') for k in order],
                      fontsize=7, loc='lower left', frameon=True)
            ax.set_title(name, fontsize=10)
        else:
            sub = gdf.dropna(subset=[name])
            if name == 'r':
                kw = dict(cmap='RdYlGn', vmin=-1, vmax=1)
            else:
                v = float(np.nanpercentile(np.abs(sub[name]), 95)) if len(sub) else 1
                kw = dict(cmap='RdBu_r', vmin=-v, vmax=v) if name == 'bias' else dict(cmap='viridis', vmin=0, vmax=v)
            sub.plot(ax=ax, column=name, edgecolor='#333', linewidth=0.3, legend=True,
                     legend_kwds={'shrink': 0.6, 'label': METRIC_LABEL.get(name, name)}, **kw)
            ax.set_title(METRIC_LABEL.get(name, name), fontsize=10)
        ax.set_axis_off()
    for ax in list(axes.flat)[len(panels):]:
        ax.set_axis_off()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


SCATTER_VARS = ['a2v_standard', 'a2v_ripiego', 'a2v_nessuno', 'start_med_scena', 'frac_ciclo2',
                'frac_entrambi_attivi', 'n_vol_senza_att2vol_frac_px', 'n_alpha2_mancante_frac_px',
                'VWC_n_interpolati_frac_px', 'VWC_invalid_count_frac_px', 'rsrc_estesa', 'frac_px_NaN_stagione']


def plot_fraction_scatter(df, out_path, title, variables=SCATTER_VARS, metrics=('bias', 'r'), n_bins=5, ncol=6):
    """Quota di pixel con il flag (x) contro la metrica di accordo (y), un punto per campo.
    Linea: mediana della metrica per classi di quantili di x. In ogni pannello rho di Spearman.
    Una figura per metrica (out_path con suffisso _<metrica>)."""
    import matplotlib.pyplot as plt
    variables = [v for v in variables if v in df and df[v].nunique() > 2 and df[v].std() > 0]
    metrics = [m for m in metrics if m in df]
    if not variables or not metrics:
        return
    nrow = int(np.ceil(len(variables) / ncol))
    root, ext = os.path.splitext(out_path)
    for m in metrics:
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.7 * ncol, 2.6 * nrow + 0.6), squeeze=False, sharey=True)
        for ax, v in zip(axes.flat, variables):
            sub = df[[v, m]].dropna()
            ax.scatter(sub[v], sub[m], s=8, color='#257de0', alpha=.45, lw=0)
            if len(sub) >= 10:
                edges = np.unique(np.quantile(sub[v], np.linspace(0, 1, n_bins + 1)))
                if len(edges) > 2:
                    bins = pd.cut(sub[v], edges, include_lowest=True)
                    med = sub.groupby(bins, observed=True).agg(x=(v, 'median'), y=(m, 'median'))
                    ax.plot(med['x'], med['y'], '-o', color='#f47230', lw=2, ms=4)
                rho, p = spearmanr(sub[v], sub[m])
                ax.text(.03, .97, f'rho={rho:.2f}\np={p:.2g}', transform=ax.transAxes, va='top', fontsize=7,
                        bbox=dict(fc='white', ec='none', alpha=.7))
            if m == 'bias':
                ax.axhline(0, color='#999', lw=.8)
            ax.set_xlabel(v, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=.3)
        for ax in axes[:, 0]:
            ax.set_ylabel(METRIC_LABEL.get(m, m), fontsize=8)
        for ax in list(axes.flat)[len(variables):]:
            ax.set_axis_off()
        fig.suptitle(f'{title} - {METRIC_LABEL.get(m, m)}\nun punto per campo; linea: mediana per classi di quantili',
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(f'{root}_{m}{ext}', dpi=130, bbox_inches='tight')
        plt.close(fig)


def _heatmap(mat, star, out_path, title, xlabel=''):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.1 * mat.shape[1] + 4, 0.32 * mat.shape[0] + 1.8))
    im = ax.imshow(mat.values.astype(float), cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.grid(False)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index, fontsize=7)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}' + ('*' if star.iat[i, j] else ''), ha='center', va='center',
                        fontsize=6.5, color='white' if abs(v) > .6 else '#222')
    fig.colorbar(im, ax=ax, shrink=.6, label='rho di Spearman')
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_spearman_heatmap(sp, out_path, title, alpha=0.05):
    """Variabili x metriche, colore = rho; * = significativo dopo Holm. Solo le variabili con
    almeno un p (non corretto) < alpha, per leggibilità."""
    if sp is None or sp.empty:
        return
    keep = sp.loc[sp.p_value < alpha, 'variabile'].unique()
    if not len(keep):
        return
    s = sp[sp.variabile.isin(keep)]
    mat = s.pivot(index='variabile', columns='metrica', values='rho')
    star = s.assign(sig=s.p_holm < alpha).pivot(index='variabile', columns='metrica', values='sig').fillna(False)
    order = mat.abs().max(axis=1).sort_values(ascending=False).index
    _heatmap(mat.loc[order], star.loc[order], out_path,
             f'{title}\nvariabili con almeno un p < {alpha}; * = significativo dopo Holm')


def plot_runs_heatmap(runs, metric, out_path, title, alpha=0.05):
    """runs: lista di (etichetta, tabella spearman). Righe = variabili, colonne = run
    (anno, orbita, bpp); colore = rho per la metrica; * = significativo dopo Holm nel run."""
    parts = [sp.assign(run=lab) for lab, sp in runs if sp is not None and not sp.empty]
    if not parts:
        return None
    a = pd.concat(parts)
    a = a[a.metrica == metric]
    keep = a.loc[a.p_holm < alpha, 'variabile'].unique()
    if not len(keep):
        keep = a.loc[a.p_value < alpha, 'variabile'].unique()
    if not len(keep):
        return None
    a = a[a.variabile.isin(keep)]
    cols = list(dict.fromkeys(a['run']))
    mat = a.pivot(index='variabile', columns='run', values='rho').reindex(columns=cols)
    star = a.assign(sig=a.p_holm < alpha).pivot(index='variabile', columns='run', values='sig') \
        .reindex(columns=cols).fillna(False)
    order = mat.abs().mean(axis=1).sort_values(ascending=False).index
    _heatmap(mat.loc[order], star.loc[order], out_path,
             f'{title} - metrica: {METRIC_LABEL.get(metric, metric)}\n* = significativo dopo Holm nel run')
    return a
