"""
Supplementary analysis of field-scale VWC PEAKS.

For one site and one crop, over all available years:
  - for each field: peak date (and DOY) and peak value, for both the SAR VWC
    (Sentinel-1 or SAOCOM-1) and the optical VWC (Sentinel-2);
  - for the crop: mean and standard deviation of the peak date and of the peak value;
  - for each field: number of optical estimates compared to SAR estimates (and their mean);
  - SAR vs optical comparison on the same fields (differences, statistical tests).

The script does NOT recompute anything from the stacks: it reads the field-scale files
produced by the main script (same folders, same prefixes). Run it after the main script
for every year/RON/bpp you want to analyse.
"""
import os
import re
import sys
import traceback

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from utils import *            # load_fieldscale_group
from utils_analysis import *   # clean_and_order_df

try:
    from scipy import stats as sps
except ImportError:
    sps = None

############################################
# -------------- PARAMETERS ----------------
############################################
BASE_DIR = "/home/rossi/VWC"
SITO = "ApulianTav"
SENS = 'S1'                 # 'S1' or 'SAO1'
CROP = 'Tomato' #'Winter cereals'     # one crop at a time (same name used in the main script)
ANNI = None                 # None = all years found on disk; otherwise e.g. [2022, 2023, 2025]

if SENS == 'S1':
    RONs = ['A146', 'D124'] if SITO == 'ApulianTav' else ['A88', 'D139', 'D37']
    bpp_list = [0.1, 0.12]
else:
    RONs = ['AS4', 'AS3', 'DS4'] if SITO == 'ApulianTav' else ['AS4', 'AS3', 'DS4', 'DS3']
    bpp_list = [0.1]

ORBIT_S2 = "U"
TRACK_S2 = "0"
V = 11
version = f'_V{V}'
TYPE = 'merged'

MIN_OBS = 3                 # minimum number of valid estimates in a field to look for the peak
SMOOTH_WINDOW = None        # None = peak on raw data; e.g. 3 = rolling median over 3 dates
COMMON_FIELDS_ONLY = True   # SAR/optical comparison only on fields present in both
EXCLUDE_EDGE_PEAKS = False  # True = drop peaks on the first/last date (peak possibly outside the window)
ZERO_AS_NODATA = (SENS == 'SAO1')   # as in the main script

SENS_LABEL = {'S1': 'Sentinel-1', 'SAO1': 'SAOCOM-1'}

# Solid (non-faded) colours for the two sources, used in all plots
COLORS = {'SAR': '#0050B4', 'OPT': '#E8590C'}
YEAR_PALETTE = 'Set1'       # saturated palette to tell years apart in the scatter plots
crop_fn = CROP.replace(" ", "_")
OUT_DIR = f'{BASE_DIR}/{SITO}/peak_analysis_{crop_fn}_{SENS}{version}'


############################################
# ----------------- HELPERS ----------------
############################################
def parse_ron(ron, sens):
    if sens == 'S1':
        m = re.fullmatch(r"([a-zA-Z])(\d+)", ron)
    elif sens == 'SAO1':
        m = re.fullmatch(r"([AD])(\D\d)", ron)
    else:
        raise ValueError(f"Unsupported sensor: '{sens}'")
    if m is None:
        raise ValueError(f"Invalid RON format for {sens}: '{ron}'")
    return m.group(1), m.group(2)


def sar_dir(anno, orb, trk, bpp):
    return f'{BASE_DIR}/output_VWC{version}/{SITO}/fieldscale_{anno}_{SENS}_{orb}{trk}_{bpp}{version}'


def find_years(orb, trk, bpp):
    """Years for which the SAR VWC folder of this RON/bpp exists."""
    root = f'{BASE_DIR}/output_VWC{version}/{SITO}'
    if not os.path.isdir(root):
        return []
    pat = re.compile(rf'fieldscale_(\d{{4}})_{SENS}_{re.escape(orb + trk)}_{re.escape(str(bpp))}{version}$')
    return sorted(int(m.group(1)) for d in os.listdir(root) if (m := pat.match(d)))


def normalize_raster_id(df, col='RASTER_ID'):
    df = df.copy()
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=[col])
    df[col] = df[col].astype('int64')
    return df


def date_columns(df, exclude=('RASTER_ID', 'n_pixels')):
    return [c for c in df.columns
            if c not in exclude and pd.notna(pd.to_datetime(str(c), errors='coerce'))]


def load_mean(d, prefix, anno, orb, trk, df_pixels=None, what=''):
    """Field means (wide format) already computed by the main script."""
    if not os.path.isdir(d):
        print(f"  {what}: folder not found ({d})")
        return None
    try:
        g = load_fieldscale_group(d, prefix, anno, orb, trk)
    except Exception as e:
        print(f"  {what}: cannot read ({e})")
        return None
    mean = g['mean']
    pix = df_pixels if df_pixels is not None else mean[['RASTER_ID', 'n_pixels']].copy()
    df, _ = clean_and_order_df(mean, pix)
    return normalize_raster_id(df)


def to_matrix(df, zero_as_nodata=False):
    """Wide -> matrix RASTER_ID x dates (sorted datetimes). Multiple acquisitions on the
    same day are averaged."""
    cols = date_columns(df)
    m = df.set_index('RASTER_ID')[cols].apply(pd.to_numeric, errors='coerce')
    m.columns = pd.to_datetime([str(c) for c in cols])
    m = m.T.groupby(level=0).mean().T.sort_index(axis=1)
    if zero_as_nodata:
        m = m.mask(m == 0)
    return m


def field_peaks(mat, source):
    """For each field: number of valid estimates, peak date/DOY and peak value."""
    rows = []
    for rid, s in mat.iterrows():
        s = s.dropna()
        row = dict(RASTER_ID=int(rid), source=source, n_obs=len(s),
                   first_date=s.index.min() if len(s) else pd.NaT,
                   last_date=s.index.max() if len(s) else pd.NaT,
                   peak_date=pd.NaT, peak_doy=np.nan, peak_value=np.nan, edge_peak=np.nan)
        if len(s) >= MIN_OBS:
            ss = (s.rolling(SMOOTH_WINDOW, center=True, min_periods=1).median()
                  if SMOOTH_WINDOW else s)
            idx = ss.idxmax()
            row.update(peak_date=idx, peak_doy=idx.dayofyear, peak_value=ss.loc[idx],
                       edge_peak=bool(idx in (s.index[0], s.index[-1])))
        rows.append(row)
    return pd.DataFrame(rows)


def doy_to_ddmm(doy):
    """Mean DOY -> 'dd-mm' (non-leap reference year)."""
    if pd.isna(doy):
        return None
    return (pd.Timestamp(2023, 1, 1) + pd.Timedelta(days=float(doy) - 1)).strftime('%d-%m')


def summarize(df, by):
    """Mean and standard deviation of peak DOY and peak value per group."""
    d = df.dropna(subset=['peak_doy'])
    if EXCLUDE_EDGE_PEAKS:
        d = d[d['edge_peak'] != True]
    out = d.groupby(by).agg(
        n_fields=('RASTER_ID', 'size'),
        peak_doy_mean=('peak_doy', 'mean'), peak_doy_std=('peak_doy', 'std'),
        peak_value_mean=('peak_value', 'mean'), peak_value_std=('peak_value', 'std'),
        n_obs_mean=('n_obs', 'mean'), n_obs_std=('n_obs', 'std'),
        n_edge_peaks=('edge_peak', lambda x: int(np.nansum(x.astype(float))))).reset_index()
    out['peak_date_mean'] = out['peak_doy_mean'].apply(doy_to_ddmm)
    return out


def paired_tests(a, b):
    """a, b: paired values (same fields). Wilcoxon for the means, Levene for the variances."""
    res = dict(wilcoxon_p=np.nan, levene_p=np.nan)
    if sps is None:
        return res
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) >= 5:
        if np.any(a - b != 0):
            res['wilcoxon_p'] = sps.wilcoxon(a, b).pvalue
        res['levene_p'] = sps.levene(a, b).pvalue
    return res


def compare_paired(paired, by):
    """SAR vs optical comparison on the same fields."""
    rows = []
    for key, g in paired.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        g_pk = g.dropna(subset=['peak_doy_SAR', 'peak_doy_OPT'])
        if EXCLUDE_EDGE_PEAKS:
            g_pk = g_pk[(g_pk['edge_peak_SAR'] != True) & (g_pk['edge_peak_OPT'] != True)]
        row = dict(zip(by, key))
        row.update(
            n_fields=len(g),
            n_obs_SAR_mean=g['n_obs_SAR'].mean(), n_obs_OPT_mean=g['n_obs_OPT'].mean(),
            ratio_OPT_SAR_mean=g['ratio_OPT_SAR'].mean(), ratio_OPT_SAR_std=g['ratio_OPT_SAR'].std(),
            n_fields_peak=len(g_pk),
            peak_doy_SAR_mean=g_pk['peak_doy_SAR'].mean(), peak_doy_SAR_std=g_pk['peak_doy_SAR'].std(),
            peak_doy_OPT_mean=g_pk['peak_doy_OPT'].mean(), peak_doy_OPT_std=g_pk['peak_doy_OPT'].std(),
            delta_doy_mean=g_pk['delta_doy'].mean(), delta_doy_std=g_pk['delta_doy'].std(),
            peak_value_SAR_mean=g_pk['peak_value_SAR'].mean(), peak_value_SAR_std=g_pk['peak_value_SAR'].std(),
            peak_value_OPT_mean=g_pk['peak_value_OPT'].mean(), peak_value_OPT_std=g_pk['peak_value_OPT'].std(),
            delta_value_mean=g_pk['delta_value'].mean(), delta_value_std=g_pk['delta_value'].std(),
        )
        row['peak_date_SAR_mean'] = doy_to_ddmm(row['peak_doy_SAR_mean'])
        row['peak_date_OPT_mean'] = doy_to_ddmm(row['peak_doy_OPT_mean'])
        for what in ('doy', 'value'):
            t = paired_tests(g_pk[f'peak_{what}_SAR'], g_pk[f'peak_{what}_OPT'])
            row[f'{what}_wilcoxon_p'] = t['wilcoxon_p']
            row[f'{what}_levene_p'] = t['levene_p']
        rows.append(row)
    return pd.DataFrame(rows)


def source_label(src):
    return f'from {SENS_LABEL[SENS]}' if src == 'SAR' else 'from Sentinel-2'


def boxplot_peaks(per_field, ron, bpp, out_dir):
    d = per_field[(per_field['RON'] == ron) & (per_field['bpp'] == bpp)].dropna(subset=['peak_doy'])
    if EXCLUDE_EDGE_PEAKS:
        d = d[d['edge_peak'] != True]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, lab in [(axes[0], 'peak_doy', 'Peak DOY'),
                         (axes[1], 'peak_value', 'Peak VWC [kg/m^2]')]:
        sns.boxplot(data=d, x='anno', y=col, hue='source', ax=ax, showmeans=True,
                    palette=COLORS, hue_order=['SAR', 'OPT'], saturation=1,
                    linewidth=1.3, linecolor='black',
                    meanprops=dict(marker='D', markerfacecolor='white',
                                   markeredgecolor='black', markersize=6))
        ax.set_xlabel('Year')
        ax.set_ylabel(lab)
        h, _ = ax.get_legend_handles_labels()
        ax.legend(h, [source_label('SAR'), source_label('OPT')], title=None)
    fig.suptitle(f'Field-scale VWC peaks - {CROP} - {SITO} - {ron} - bpp={bpp}')
    fig.tight_layout()
    p = os.path.join(out_dir, f'peaks_boxplot_{crop_fn}_{ron}_bpp_{bpp}.png')
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"  Boxplot saved: {p}")


def barplot_peaks(sum_year, sum_all, ron, bpp, out_dir, sources=('SAR', 'OPT'), file_tag=''):
    """Bars = mean, whiskers = ± standard deviation, per year.
    sources: which sources to plot, e.g. ('SAR', 'OPT') side by side or ('SAR',) only.
    Panels: peak DOY and peak value."""
    sy = sum_year[(sum_year['RON'] == ron) & (sum_year['bpp'] == bpp)].copy()
    sa = sum_all[(sum_all['RON'] == ron) & (sum_all['bpp'] == bpp)].copy()
    if sy.empty:
        return
    sa['anno'] = 'All'
    d = pd.concat([sy, sa], ignore_index=True)
    groups = [str(a) for a in sorted(sy['anno'].unique())]
    d['anno'] = d['anno'].astype(str)

    panels = [('peak_doy', 'Peak Date (mean ± std)'),
              ('peak_value', 'Peak VWC [kg/m^2] (mean ± std)')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(groups))
    n_src = len(sources)
    w = 0.76 / n_src if n_src > 1 else 0.5
    offsets = (np.arange(n_src) - (n_src - 1) / 2) * w   # bars centred on each year
    for ax, (col, lab) in zip(axes, panels):
        lows = []
        for src, off in zip(sources, offsets):
            s = d[d['source'] == src].set_index('anno').reindex(groups)
            mean, std = s[f'{col}_mean'].values, s[f'{col}_std'].fillna(0).values
            ax.bar(x + off, mean, w, yerr=std, capsize=6, color=COLORS[src],
                   edgecolor='black', linewidth=1, label=source_label(src),
                   error_kw=dict(ecolor='black', elinewidth=1.4, capthick=1.4))
            for xi, m, sd in zip(x + off, mean, std):
                if np.isfinite(m):
                    txt = doy_to_ddmm(m) if col == 'peak_doy' else f'{m:.2f}' if col == 'peak_value' else f'{m:.1f}'
                    ax.text(xi, m + sd, txt, ha='center', va='bottom', fontsize=8, fontweight='bold')
            lows.append(np.nanmin(mean - std))
        if col == 'peak_doy':
            # Bars start from a DOY close to the data, otherwise differences of a few days
            # on values of ~100-200 would not be visible. Ticks shown as day-month.
            ymin = max(0, np.nanmin(lows) - 15)
            ax.set_ylim(bottom=ymin)
            ticks = ax.get_yticks()
            ax.set_yticks(ticks)
            ax.set_yticklabels([doy_to_ddmm(t) if t >= 1 else '' for t in ticks])
            ax.set_ylim(bottom=ymin)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_xlabel('Year')
        ax.set_title(lab, fontsize=11)
        ax.margins(y=0.12)
    fig.suptitle(f'VWC peaks - {CROP} - {SITO} - {ron} - bpp={bpp}', fontweight='bold')
    fig.tight_layout(rect=(0, 0.08, 1, 1))   # room at the bottom for the legend
    # Single legend below the plots, on one row
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels),
               bbox_to_anchor=(0.5, 0), frameon=False)
    p = os.path.join(out_dir, f'peaks_barplot{file_tag}_{crop_fn}_{ron}_bpp_{bpp}.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Barplot saved: {p}")


def scatter_peaks(paired, ron, bpp, out_dir):
    d = paired[(paired['RON'] == ron) & (paired['bpp'] == bpp)].dropna(
        subset=['peak_doy_SAR', 'peak_doy_OPT'])
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, what, lab in [(axes[0], 'doy', 'Peak DOY'), (axes[1], 'value', 'Peak VWC [kg/m^2]')]:
        x, y = d[f'peak_{what}_OPT'], d[f'peak_{what}_SAR']
        sns.scatterplot(x=x, y=y, hue=d['anno'].astype(str), ax=ax, alpha=0.9,
                        palette=YEAR_PALETTE, edgecolor='black', linewidth=0.5, s=45)
        lo, hi = np.nanmin([x.min(), y.min()]), np.nanmax([x.max(), y.max()])
        ax.plot([lo, hi], [lo, hi], 'r--', lw=1, label='1:1 line')
        ax.set_xlabel(f'{lab} - Sentinel-2')
        ax.set_ylabel(f'{lab} - {SENS_LABEL[SENS]}')
        ax.legend(title='Year')
    fig.suptitle(f'Field-scale peak, SAR vs optical - {CROP} - {ron} - bpp={bpp}')
    fig.tight_layout()
    p = os.path.join(out_dir, f'peaks_scatter_{crop_fn}_{ron}_bpp_{bpp}.png')
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"  Scatter saved: {p}")


############################################
# ----------------- MAIN -------------------
############################################
def main():
    sns.set_theme(style="whitegrid")
    os.makedirs(OUT_DIR, exist_ok=True)
    opt_dir = f'{BASE_DIR}/{SITO}/fieldscale_vwc_opt'
    opt_cache = {}   # optical VWC does not depend on RON/bpp: read once per year

    all_peaks, all_paired = [], []
    for RON in RONs:
        orb, trk = parse_ron(RON, SENS)
        for bpp in bpp_list:
            anni = ANNI if ANNI is not None else find_years(orb, trk, bpp)
            print(f"\n----- {CROP} | {RON} | bpp={bpp} | years: {anni} -----")
            for anno in anni:
                try:
                    # n_pixels from VV (as in the main script); if missing, from the VWC file itself
                    df_pixels = None
                    vv_dir = f'{BASE_DIR}/{SITO}/fieldscale_vv_{SENS}'
                    if os.path.isdir(vv_dir):
                        try:
                            vv_g = load_fieldscale_group(vv_dir, f'VV_{crop_fn}', anno, orb, trk)
                            df_pixels = vv_g['mean'][['RASTER_ID', 'n_pixels']].copy()
                        except Exception:
                            df_pixels = None

                    df_sar = load_mean(sar_dir(anno, orb, trk, bpp), f'VWC_{crop_fn}_bpp_{bpp}_{TYPE}',
                                       anno, orb, trk, df_pixels, what=f'[{anno}/{RON}/{bpp}] SAR VWC')
                    if anno not in opt_cache:
                        opt_cache[anno] = load_mean(opt_dir, f'VWC_opt_{crop_fn}', anno, ORBIT_S2, TRACK_S2,
                                                    df_pixels, what=f'[{anno}] optical VWC')
                    df_opt = opt_cache[anno]
                    if df_sar is None or df_sar.empty or df_opt is None or df_opt.empty:
                        print(f"  [{anno}/{RON}/{bpp}] missing data, year skipped.")
                        continue

                    m_sar = to_matrix(df_sar, zero_as_nodata=ZERO_AS_NODATA)
                    m_opt = to_matrix(df_opt)
                    # fields without any SAR estimate (outside coverage) are excluded
                    m_sar = m_sar[m_sar.notna().any(axis=1)]
                    if COMMON_FIELDS_ONLY:
                        common = m_sar.index.intersection(m_opt.index)
                        m_sar, m_opt = m_sar.loc[common], m_opt.loc[common]
                    print(f"  [{anno}/{RON}/{bpp}] fields: SAR {len(m_sar)} | optical {len(m_opt)} | "
                          f"dates: SAR {m_sar.shape[1]} | optical {m_opt.shape[1]}")

                    p_sar = field_peaks(m_sar, 'SAR')
                    p_opt = field_peaks(m_opt, 'OPT')
                    pk = pd.concat([p_sar, p_opt], ignore_index=True)
                    pk.insert(0, 'bpp', bpp)
                    pk.insert(0, 'RON', RON)
                    pk.insert(0, 'anno', anno)
                    all_peaks.append(pk)

                    pr = p_sar.drop(columns='source').merge(
                        p_opt.drop(columns='source'), on='RASTER_ID', suffixes=('_SAR', '_OPT'))
                    pr = pr[pr['n_obs_SAR'] > 0]
                    pr['ratio_OPT_SAR'] = pr['n_obs_OPT'] / pr['n_obs_SAR']
                    pr['diff_OPT_SAR'] = pr['n_obs_OPT'] - pr['n_obs_SAR']
                    pr['delta_doy'] = pr['peak_doy_SAR'] - pr['peak_doy_OPT']
                    pr['delta_value'] = pr['peak_value_SAR'] - pr['peak_value_OPT']
                    pr.insert(0, 'bpp', bpp)
                    pr.insert(0, 'RON', RON)
                    pr.insert(0, 'anno', anno)
                    all_paired.append(pr)
                except Exception as e:
                    print(f"ERROR [{anno}/{RON}/{bpp}]: {e}")
                    traceback.print_exc()

    if not all_peaks:
        print("No data found: check SITO, CROP, SENS, RONs, bpp_list and the paths.")
        return

    per_field = pd.concat(all_peaks, ignore_index=True)
    paired = pd.concat(all_paired, ignore_index=True)

    # NB: 'OPT' rows are repeated for each RON/bpp, because the common fields can change
    # from one orbit to another: always compare SAR and OPT of the same RON/bpp.
    sum_year = summarize(per_field, ['anno', 'RON', 'bpp', 'source'])
    sum_all = summarize(per_field, ['RON', 'bpp', 'source'])          # all years pooled
    cmp_year = compare_paired(paired, ['anno', 'RON', 'bpp'])
    cmp_all = compare_paired(paired, ['RON', 'bpp'])

    # Column 'anno' renamed to 'year' in the Excel output
    ren = {'anno': 'year'}
    out_xlsx = os.path.join(OUT_DIR, f'peak_analysis_{crop_fn}_{SENS}.xlsx')
    with pd.ExcelWriter(out_xlsx) as w:
        sum_year.rename(columns=ren).to_excel(w, sheet_name='summary_by_year', index=False)
        sum_all.to_excel(w, sheet_name='summary_all_years', index=False)
        cmp_year.rename(columns=ren).to_excel(w, sheet_name='SAR_vs_OPT_by_year', index=False)
        cmp_all.to_excel(w, sheet_name='SAR_vs_OPT_all_years', index=False)
        paired.rename(columns=ren).to_excel(w, sheet_name='per_field_paired', index=False)
        per_field.rename(columns=ren).to_excel(w, sheet_name='per_field', index=False)
        pd.DataFrame([dict(SITE=SITO, SENS=SENS, CROP=CROP, MIN_OBS=MIN_OBS,
                           SMOOTH_WINDOW=SMOOTH_WINDOW, COMMON_FIELDS_ONLY=COMMON_FIELDS_ONLY,
                           EXCLUDE_EDGE_PEAKS=EXCLUDE_EDGE_PEAKS, ZERO_AS_NODATA=ZERO_AS_NODATA,
                           version=version, TYPE=TYPE)]).to_excel(w, sheet_name='parameters', index=False)
    print(f"\nResults saved: {out_xlsx}")

    for (ron, bpp), _ in per_field.groupby(['RON', 'bpp']):
        barplot_peaks(sum_year, sum_all, ron, bpp, OUT_DIR)                                # SAR + optical
        barplot_peaks(sum_year, sum_all, ron, bpp, OUT_DIR, sources=('SAR',),
                      file_tag=f'_{SENS}_only')                                            # SAR only
        boxplot_peaks(per_field, ron, bpp, OUT_DIR)
        scatter_peaks(paired, ron, bpp, OUT_DIR)

    pd.set_option('display.width', 200)
    print("\n=== SAR vs optical comparison (all years) ===")
    print(cmp_all[['RON', 'bpp', 'n_fields_peak', 'peak_date_SAR_mean', 'peak_doy_SAR_std',
                   'peak_date_OPT_mean', 'peak_doy_OPT_std', 'delta_doy_mean',
                   'peak_value_SAR_mean', 'peak_value_OPT_mean', 'ratio_OPT_SAR_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
