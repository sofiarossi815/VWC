import os
import re
import sys
# Aggiunge la cartella radice del progetto al path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
import rasterio
import matplotlib.pyplot as plt
import numpy as np
from scripts_VWC_2D.Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from scripts_VWC_2D.Dobson import mv2alpha_Dobs
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress, spearmanr
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
import pandas as pd
from rasterio.enums import Resampling
import sqlite3
import geopandas as gpd
from utils import *
from utils_analysis import *
from datetime import datetime
from scipy.stats import pearsonr
import seaborn as sns
from scipy.stats import gaussian_kde, linregress
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import statistics
from statistics import StatisticsError
import calendar

#####################################
#----------- CONSTANTS --------------
#####################################

# Nomi dei mesi in inglese, indipendenti dal locale di sistema (calendar.month_abbr/month_name
# dipendono dalla configurazione regionale del server e potrebbero restituire nomi in italiano)
MONTH_ABBR_EN = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
MONTH_NAME_EN = ['', 'January', 'February', 'March', 'April', 'May', 'June',
                 'July', 'August', 'September', 'October', 'November', 'December']

#####################################
#----------- FUNCTIONS --------------
#####################################

def plot_accuracy_summary(all_results, out_dir):
    """
    all_results: lista di dict {'ANNO':..., 'ORBITA':..., 'TRACK':...,
                                 'recall_att':..., 'recall_vol':...}
    Mostra, per ogni run (anno-orbita-track), l'accuratezza (recall) ottenuta
    separatamente sulla classe 'attenuato' e sulla classe 'volume'.
    """
    df = pd.DataFrame(all_results)
    df['run'] = df['ANNO'].astype(str) + '_' + df['ORBITA'] + df['TRACK'].astype(str)
    df_melt = df.melt(id_vars='run', value_vars=['recall_att', 'recall_vol'],
                       var_name='classe', value_name='accuracy')
    df_melt['classe'] = df_melt['classe'].map({'recall_att': 'attenuato', 'recall_vol': 'volume'})

    plt.figure(figsize=(10, 5))
    sns.barplot(data=df_melt, x='run', y='accuracy', hue='classe',
                palette={'attenuato': 'orange', 'volume': 'steelblue'})
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.ylabel('Accuratezza (recall) per classe')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/accuracy_summary.png', dpi=200)
    plt.close()


def plot_accuracy_by_crop(df_result, out_dir, title, filename):
    df_result = df_result.copy()
    df_result['correct'] = df_result['true_class'] == df_result['predicted_class']
    acc_by_crop = df_result.groupby('CROP')['correct'].mean().sort_values()

    plt.figure(figsize=(8, max(4, len(acc_by_crop) * 0.3)))
    colors = ['crimson' if v < 0.7 else 'seagreen' for v in acc_by_crop.values]
    acc_by_crop.plot(kind='barh', color=colors)
    plt.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('Accuracy'); plt.title(title)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{filename}.png', dpi=200)
    plt.close()


def plot_recall_by_class(res_dict, crops_dict, df_dates, out_dir, title, filename, n_crops_display=2):
    """
    res_dict : uno dei due sotto-dizionari restituiti da evaluate_classification_accuracy,
               cioè res['pooled'] oppure res['per_field'] (deve contenere le chiavi
               'recall_att', 'recall_vol', 'balanced_accuracy').
    crops_dict : dizionario {'volume': [...], 'att': [...]} usato per etichettare le barre
                 con i primi 'n_crops_display' nomi di coltura di ciascuna classe.
    df_dates : DataFrame con colonna 'date' (formato 'YYYYMMDD') da cui derivare il periodo
               mostrato nel titolo. Passare sempre res['pooled']['df'].
    """
    def crop_label(class_name, crop_list):
        shown = ', '.join(crop_list[:n_crops_display])
        suffix = ', ...' if len(crop_list) > n_crops_display else ''
        return f"{class_name} ({shown}{suffix})"

    labels = [
        crop_label('Attenuated', crops_dict['att']),
        crop_label('Volume', crops_dict['volume']),
    ]
    values = [res_dict['recall_att'], res_dict['recall_vol']]

    recall_by_class = pd.Series(values, index=labels).sort_values()

    dates = pd.to_datetime(df_dates['date'], format='%Y%m%d')
    period_str = f"{dates.min().strftime('%b %Y')} \u2013 {dates.max().strftime('%b %Y')}"
    full_title = f"{title}"

    fig, ax = plt.subplots(figsize=(11, 4))
    colors = ['crimson' if v < 0.7 else 'seagreen' for v in recall_by_class.values]
    recall_by_class.plot(kind='barh', color=colors, ax=ax)
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Recall', fontweight='bold')
    ax.set_title(full_title, fontweight='bold')

    for label in ax.get_yticklabels():
        label.set_fontweight('bold')
    for label in ax.get_xticklabels():
        label.set_fontweight('bold')

    ax.text(
        0.98, 0.02, f"Balanced accuracy: {res_dict['balanced_accuracy']:.3f}",
        transform=ax.transAxes, ha='right', va='bottom',
        fontsize=10, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='gray', alpha=0.9)
    )

    fig.subplots_adjust(left=0.52, right=0.96, top=0.80, bottom=0.15)
    fig.savefig(f'{out_dir}/{filename}.png', dpi=200)
    plt.close(fig)


def plot_pct_vol_distribution(df_long, threshold, out_dir, filename):
    plt.figure(figsize=(7, 5))
    sns.histplot(data=df_long, x='pct_vol', hue='true_class',
                 bins=30, kde=True, stat='density', common_norm=False,
                 palette={'att': 'orange', 'volume': 'steelblue'})
    plt.axvline(threshold, color='red', linestyle='--', label=f'soglia={threshold}')
    plt.legend()
    plt.xlabel('% pixel classificati volume')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{filename}.png', dpi=200)
    plt.close()


def plot_pct_vol_timeseries(df_long, out_dir, filename, max_fields=20):
    fig, ax = plt.subplots(figsize=(10, 5))
    sample_ids = df_long['RASTER_ID'].drop_duplicates().sample(
        min(max_fields, df_long['RASTER_ID'].nunique()), random_state=0
    )
    for rid in sample_ids:
        sub = df_long[df_long['RASTER_ID'] == rid].sort_values('date')
        color = 'steelblue' if sub['true_class'].iloc[0] == 'volume' else 'orange'
        ax.plot(sub['date'], sub['pct_vol'], color=color, alpha=0.4)
    ax.axhline(0.5, color='red', linestyle='--')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{filename}.png', dpi=200)
    plt.close()


def evaluate_classification_accuracy(df_att, df_vol, crops_dict, out_dir, ANNO, ORBITA, TRACK,
                                      threshold=0.5, date_start=None, date_end=None):
    """
    df_att : dataframe prodotto da count_att_vol_pix_fast con param='mask_att'  (conteggi pixel==1)
    df_vol : dataframe prodotto da count_att_vol_pix_fast con param='mask_volume' (conteggi pixel==2)
    crops_dict : dizionario con chiavi 'volume' e 'att', liste di colture
    threshold : soglia percentuale (0-1) sopra la quale un campo-data viene classificato come 'volume'
    date_start, date_end : stringhe 'MM-DD' o 'YYYY-MM-DD' (opzionali) per filtrare le date incluse nell'analisi.
                            Se in formato 'MM-DD', il filtro viene applicato indipendentemente dall'anno.

    Restituisce None (con un messaggio informativo a video) se non ci sono date disponibili
    nell'intervallo scelto, o se non risultano osservazioni valide dopo il filtro
    (es. mese senza acquisizioni radar)  invece di sollevare un'eccezione.
    """

    # 1. Mappa CROP -> classe reale
    crop_to_true_class = {}
    for c in crops_dict['volume']:
        crop_to_true_class[c] = 'volume'
    for c in crops_dict['att']:
        crop_to_true_class[c] = 'att'

    # 2. Identifica le colonne data (escludendo quelle *_nan)
    meta_cols = ['FIELD_NAME', 'RASTER_ID', 'CROP', 'n_pixels']
    date_cols = [c for c in df_vol.columns if c not in meta_cols and not c.endswith('_nan')]

    # 2b. Filtro sulle date (se richiesto)
    if date_start is not None or date_end is not None:
        def in_range(date_str):
            d = pd.to_datetime(date_str, format='%Y%m%d')
            if date_start is not None:
                start = pd.to_datetime(f'{d.year}-{date_start}') if len(date_start) == 5 else pd.to_datetime(date_start)
                if d < start:
                    return False
            if date_end is not None:
                end = pd.to_datetime(f'{d.year}-{date_end}') if len(date_end) == 5 else pd.to_datetime(date_end)
                if d > end:
                    return False
            return True

        n_tot = len([c for c in df_vol.columns if c not in meta_cols and not c.endswith('_nan')])
        date_cols = [c for c in date_cols if in_range(c)]
        print(f"Date incluse dopo il filtro: {len(date_cols)} su {n_tot}")

        if len(date_cols) == 0:
            print(f"[{ANNO} {ORBITA}{TRACK}] Nessuna acquisizione nell'intervallo "
                  f"{date_start}\u2013{date_end}: analisi saltata.")
            return None

    # 3. Merge dei due dataframe su RASTER_ID (e CROP)
    merge_keys = [c for c in ['RASTER_ID', 'CROP'] if c in df_vol.columns]
    df_merged = df_vol[merge_keys + ['n_pixels'] + date_cols].merge(
        df_att[merge_keys + date_cols],
        on=merge_keys, suffixes=('_vol', '_att')
    )

    # 4. Costruzione formato long: una riga per campo-data
    records = []
    for _, row in df_merged.iterrows():
        raster_id = row['RASTER_ID']
        crop = row['CROP']
        true_class = crop_to_true_class.get(crop)
        if true_class is None or row['n_pixels'] == 0 or pd.isna(row['n_pixels']):
            continue
        for d in date_cols:
            vol_count = row[f'{d}_vol']
            att_count = row[f'{d}_att']
            if pd.isna(vol_count) or pd.isna(att_count):
                continue
            pct_vol = vol_count / row['n_pixels']
            predicted_class = 'volume' if pct_vol > threshold else 'att'
            records.append({
                'RASTER_ID': raster_id,
                'CROP': crop,
                'date': d,
                'true_class': true_class,
                'predicted_class': predicted_class,
                'pct_vol': pct_vol
            })

    df_long = pd.DataFrame(records)

    # 4b. Nessuna osservazione valida dopo il filtro (es. tutti NaN, o nessun campo con coltura valida)
    if df_long.empty:
        print(f"[{ANNO} {ORBITA}{TRACK}] Nessuna osservazione valida dopo il filtro "
              f"({date_start}\u2013{date_end}): analisi saltata.")
        return None

    labels = ['att', 'volume']

    def plot_and_save_cm(y_true, y_pred, title, filename):
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize='true')

        fig, ax = plt.subplots(figsize=(5, 4))
        annot = np.array([f'{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)' for i in range(2) for j in range(2)]).reshape(2, 2)
        sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel('Predetto')
        ax.set_ylabel('Reale')
        ax.set_title(title)
        plt.tight_layout()
        plt.savefig(filename, dpi=200)
        plt.close(fig)

        report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
        acc = accuracy_score(y_true, y_pred)  # accuratezza "pesata" per numero di campioni (standard)

        recall_att = report['att']['recall']
        recall_vol = report['volume']['recall']
        support_att = report['att']['support']
        support_vol = report['volume']['support']
        balanced_acc = (recall_att + recall_vol) / 2  # pari importanza alle due classi, indipendente dal numero di campioni

        return {
            'cm': cm, 'report': report, 'accuracy': acc,
            'recall_att': recall_att, 'recall_vol': recall_vol,
            'n_att': support_att, 'n_vol': support_vol,
            'balanced_accuracy': balanced_acc
        }

    results = {}

    # 5a. Versione POOLED: ogni campo-data come osservazione
    out_pooled = plot_and_save_cm(
        df_long['true_class'], df_long['predicted_class'],
        title=f'Confusion Matrix pooled - {ANNO} {ORBITA}{TRACK}',
        filename=f'{out_dir}/confmat_pooled_{ANNO}_{ORBITA}{TRACK}.png'
    )
    print(f"[POOLED] accuracy pesata={out_pooled['accuracy']:.3f} | balanced={out_pooled['balanced_accuracy']:.3f} "
          f"| recall att={out_pooled['recall_att']:.3f} (n={out_pooled['n_att']}) "
          f"| recall volume={out_pooled['recall_vol']:.3f} (n={out_pooled['n_vol']})")
    out_pooled['df'] = df_long
    results['pooled'] = out_pooled

    # 5b. Versione AGGREGATA PER CAMPO: moda della classe predetta nel tempo
    df_field_agg = (
        df_long.groupby(['RASTER_ID', 'CROP', 'true_class'])['predicted_class']
        .agg(lambda x: statistics.mode(x))
        .reset_index()
    )
    out_field = plot_and_save_cm(
        df_field_agg['true_class'], df_field_agg['predicted_class'],
        title=f'Confusion Matrix per campo (moda) - {ANNO} {ORBITA}{TRACK}',
        filename=f'{out_dir}/confmat_perfield_{ANNO}_{ORBITA}{TRACK}.png'
    )
    print(f"[PER CAMPO] accuracy pesata={out_field['accuracy']:.3f} | balanced={out_field['balanced_accuracy']:.3f} "
          f"| recall att={out_field['recall_att']:.3f} (n={out_field['n_att']}) "
          f"| recall volume={out_field['recall_vol']:.3f} (n={out_field['n_vol']})")
    out_field['df'] = df_field_agg
    results['per_field'] = out_field

    # 6. Salvataggio dettaglio in Excel
    with pd.ExcelWriter(f'{out_dir}/classification_detail_{ANNO}_{ORBITA}{TRACK}.xlsx') as writer:
        df_long.to_excel(writer, sheet_name='pooled_field_date', index=False)
        df_field_agg.to_excel(writer, sheet_name='per_field_mode', index=False)
        pd.DataFrame(results['pooled']['report']).T.to_excel(writer, sheet_name='report_pooled')
        pd.DataFrame(results['per_field']['report']).T.to_excel(writer, sheet_name='report_per_field')

        summary = pd.DataFrame([
            {'versione': 'pooled', 'accuracy_pesata': results['pooled']['accuracy'],
             'balanced_accuracy': results['pooled']['balanced_accuracy'],
             'recall_att': results['pooled']['recall_att'], 'n_att': results['pooled']['n_att'],
             'recall_volume': results['pooled']['recall_vol'], 'n_volume': results['pooled']['n_vol']},
            {'versione': 'per_campo', 'accuracy_pesata': results['per_field']['accuracy'],
             'balanced_accuracy': results['per_field']['balanced_accuracy'],
             'recall_att': results['per_field']['recall_att'], 'n_att': results['per_field']['n_att'],
             'recall_volume': results['per_field']['recall_vol'], 'n_volume': results['per_field']['n_vol']},
        ])
        summary.to_excel(writer, sheet_name='summary_metrics', index=False)

    return results


def get_stats(df_mean_VWC, filename):
    col_to_excl = ['RASTER_ID', 'CROP', 'n_pixels']
    col_VWC = df_mean_VWC.columns.drop(col_to_excl)
    if not df_mean_VWC.empty:
        stats = df_mean_VWC[col_VWC].agg(['mean', 'std', 'min', 'max'], axis=1)
        col_escluse = df_mean_VWC.columns.drop(col_VWC)
        df_completo = df_mean_VWC[col_escluse].join(stats)
        df_completo.to_excel(f'/home/rossi/VWC/{SITO}/stats_{filename}')
        return df_completo
    else:
        print("Avviso: il DataFrame 'df_mean_VWC' è vuoto in questa fase dell'esecuzione.")


def plot_recall_by_month(all_results_monthly, out_dir):
    """
    all_results_monthly: lista di dict {'ANNO':..., 'ORBITA':..., 'TRACK':..., 'MESE':...,
                                         'recall_att':..., 'recall_vol':...}
    Mostra l'andamento medio (± dev. standard) della recall per classe, mese per mese,
    aggregando su tutte le combinazioni Anno-Orbita-Track.
    """
    df = pd.DataFrame(all_results_monthly)
    agg = df.groupby('MESE')[['recall_att', 'recall_vol']].agg(['mean', 'std']).reset_index()
    agg.columns = ['MESE', 'att_mean', 'att_std', 'vol_mean', 'vol_std']

    month_names = [MONTH_ABBR_EN[m] for m in agg['MESE']]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(month_names, agg['att_mean'], yerr=agg['att_std'], marker='o', capsize=4,
                color='seagreen', label='Attenuated', linewidth=2)
    ax.errorbar(month_names, agg['vol_mean'], yerr=agg['vol_std'], marker='o', capsize=4,
                color='crimson', label='Volume', linewidth=2)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Recall (mean \u00b1 std across all runs)', fontweight='bold')
    ax.set_title('Seasonal recall trend by class', fontweight='bold')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{out_dir}/recall_by_month_seasonal.png', dpi=200)
    plt.close(fig)


def count_att_vol_pix_fast(field_indices, pixel_counts_dict, crop_shape, stack, out_dir, param, ANNO, ORBITA, TRACK):

    if param not in ('mask_volume', 'mask_att'):
        raise ValueError("param deve essere 'mask_volume' oppure 'mask_att'")

    target_value = 2 if param == 'mask_volume' else 1

    results = {'count': [], 'nan': []}
    dates = [pd.to_datetime(t).strftime('%Y%m%d') for t in stack.time.values]

    # 2. Iterazione sullo stack temporale
    for t in range(len(stack.time)):
        curr_raster = stack.isel(time=t).values
        d_count, d_nan = [], []

        for id_ in crop_shape['RASTER_ID']:
            idx = field_indices.get(id_)
            if idx is None:
                d_count.append(np.nan)
                d_nan.append(np.nan)
                continue

            field_vals = curr_raster[idx]
            is_nan = np.isnan(field_vals)

            d_count.append(np.sum(field_vals == target_value))
            d_nan.append(np.sum(is_nan))

        results['count'].append(d_count)
        results['nan'].append(d_nan)

    # 3. Colonna pixel totali
    total_pixels_series = crop_shape['RASTER_ID'].map(pixel_counts_dict).fillna(0).astype(int)

    cols_read = crop_shape.columns.intersection(['FIELD_NAME', 'RASTER_ID', 'CROP'])
    base_info = crop_shape[cols_read].reset_index(drop=True)

    # 4. Costruzione DataFrame finale
    df_count = pd.DataFrame(np.array(results['count']).T, columns=dates)
    df_nan = pd.DataFrame(np.array(results['nan']).T, columns=[f'{d}_nan' for d in dates])

    final_df = pd.concat([base_info, df_count, df_nan], axis=1)
    final_df.insert(len(base_info.columns), 'n_pixels', total_pixels_series.values)

    # 5. Salvataggio
    filename = f'{out_dir}/{param}_fieldscale_{str(ANNO)}_{ORBITA}{str(TRACK)}.xlsx'
    final_df.to_excel(filename, index=False)

    return final_df


def plot_recall_by_month_per_year(all_results_monthly, out_dir):
    """
    all_results_monthly: lista di dict {'ANNO':..., 'ORBITA':..., 'TRACK':..., 'MESE':...,
                                         'recall_att':..., 'recall_vol':...}
    Produce un grafico per ogni anno, con l'andamento mese per mese della recall di
    ciascuna classe (media ± dev. standard tra le diverse orbite/track disponibili).
    """
    df = pd.DataFrame(all_results_monthly)
    anni = sorted(df['ANNO'].unique())
    for anno in anni:
        sub = df[df['ANNO'] == anno]
        agg = sub.groupby('MESE')[['recall_att', 'recall_vol']].agg(['mean', 'std']).reset_index()
        agg.columns = ['MESE', 'att_mean', 'att_std', 'vol_mean', 'vol_std']
        month_names = [MONTH_ABBR_EN[m] for m in agg['MESE']]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.errorbar(month_names, agg['att_mean'], yerr=agg['att_std'], marker='o', capsize=4,
                    color='seagreen', label='Attenuated', linewidth=2)
        ax.errorbar(month_names, agg['vol_mean'], yerr=agg['vol_std'], marker='o', capsize=4,
                    color='crimson', label='Volume', linewidth=2)
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_ylim(0, 1)
        ax.set_ylabel('Recall (mean \u00b1 std across orbits/tracks)', fontweight='bold')
        ax.set_title(f'Monthly recall by class \u2014 {anno}', fontweight='bold')
        ax.legend()
        fig.tight_layout()
        fig.savefig(f'{out_dir}/recall_by_month_{anno}.png', dpi=200)
        plt.close(fig)


def plot_recall_by_month_grid(all_results_monthly, out_dir, ncols=3):
    """
    Come sopra, ma in un'unica immagine con un pannello per anno (griglia).
    """
    df = pd.DataFrame(all_results_monthly)
    anni = sorted(df['ANNO'].unique())
    nrows = int(np.ceil(len(anni) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), sharey=True)
    axes = np.array(axes).reshape(-1)

    for i, anno in enumerate(anni):
        ax = axes[i]
        sub = df[df['ANNO'] == anno]
        agg = sub.groupby('MESE')[['recall_att', 'recall_vol']].agg(['mean', 'std']).reset_index()
        agg.columns = ['MESE', 'att_mean', 'att_std', 'vol_mean', 'vol_std']
        month_names = [MONTH_ABBR_EN[m] for m in agg['MESE']]

        ax.errorbar(month_names, agg['att_mean'], yerr=agg['att_std'], marker='o', capsize=3,
                    color='seagreen', label='Attenuated')
        ax.errorbar(month_names, agg['vol_mean'], yerr=agg['vol_std'], marker='o', capsize=3,
                    color='crimson', label='Volume')
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_ylim(0, 1)
        ax.set_title(str(anno), fontweight='bold')
        ax.tick_params(axis='x', rotation=45)

    for j in range(len(anni), len(axes)):
        fig.delaxes(axes[j])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.04), fontsize=11)
    fig.suptitle('Recall by class per month \u2014 all years', fontweight='bold', y=1.08)
    fig.tight_layout()
    fig.savefig(f'{out_dir}/recall_by_month_grid.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


############################################
# -------------- PARAMETERS ----------------
############################################
DB_NAME = "/home/rossi/PySQLite/sentinel1_metadata.db"
SITO = "ApulianTav"
# ANNI = [2017, 2018, 2018, 2020, 2021, 2022, 2023, 2024, 2025]
M_INIZIO = 1
M_FINE = 12
date_start = '06-01'
date_end = '08-20'
SENS = 'S1'
if SITO == 'ApulianTav':
    RONs = ['A146', 'D124']
    ANNI = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

if SITO == 'Cologne':
    RONs = ['A88', 'D37']
    ANNI = [2021, 2022, 2023, 2024, 2025]
MASKED = 0  # 0 per file GTC originali, 1 per file già mascherati


#####################################
#-------------- MAIN ----------------
#####################################

all_results = []
all_results_monthly = []

for ANNO in ANNI:
    print(ANNO)
    df_shape, df_raster = get_crop_data(DB_NAME, SITO, ANNO)
    crop_shape_master = gpd.read_file(df_shape['filepath'].iloc[0])

    if SITO == 'ApulianTav':
        crop_shape_master['AREA'] = pd.to_numeric(crop_shape_master['AREA'], errors='coerce')
        crop_shape_master = crop_shape_master[crop_shape_master['AREA'] > 10000].copy()
        crops = ['Olive groves (oil)', 'Vineyard (wine)', 'Vineyard (table)', 'Tomato', 'Winter cereals',
                 'Mixed orchard (Olives - Vines)', 'Arboreto consociato (Oliveti Frutteto)', 'Fallow',
                 'Pomegranate trees', 'Asparagus', 'Artichoke', 'Noci', 'Chick peas',
                 'Irrigated horticultural crops', 'Early peach trees', 'Medicinal and aromatic plants',
                 'Broad beans', 'Eggplant', 'Foraggiere', 'Onions', 'Maize', 'Cherry trees', 'Peppers',
                 'Celery', 'Zucchini/Pumpkin', 'Anguria', 'Melon', 'Fruit trees', 'Sorgo', 'Spinacio',
                 'Almond trees', 'Broccoli/Cauliflower/Turnip', 'Erba medica/Trifoglio', 'Origano',
                 'Lenticchie', 'Lupino/Cicerchie']
        crops_dict = {'volume': ['Tomato'],
                      'att': ['Winter cereals']}
    elif SITO == 'Cologne':
        crop_shape_master = crop_shape_master[crop_shape_master['AREA_HA'] > 1].copy()
        crops = ["Winter soft wheat", "Potatoes", "Silage maize (as main fodder)", "Permanent grassland",
                 "Sugar beet", "Winter barley", "Arable grass", "Green bean / French bean", "Spring soft wheat",
                 "Winter oilseed rape", "Broad bean", "Green pea", "Alfalfa / Lucerne",
                 "Peas for grain production", "Asparagus", "Spring mixed cereals", "Winter rye", "Spring oats",
                 "Strawberries", "Clover grass", "Soybeans", "Maize (excl. sweet corn/silage maize)",
                 "Field bean / Broad bean / Horse bean", "Lupins", "Onions / Leeks", "Winter spelt",
                 "Winter oats", "Various clover varieties", "Berries / Soft fruit", "Winter mixed cereals",
                 "Carrots (incl. fodder carrots)", "Mixed crops in row cultivation", "Dill / Borage",
                 "Fodder beet", "Winter durum wheat", "Parsley", "Miscanthus / Elephant grass",
                 "Spring oilseed rape", "Clover-alfalfa mixture", "Pome fruit e.g., apples, pears",
                 "Mixed crops seed mixture", "Mixed legumes / cereals", "Alfalfa-grass mixture",
                 "Spring barley", "Asters (Summer aster)", "Sunflowers", "Chicory", "Parsnips",
                 "Stone fruit", "Celery / Celeriac", "Sorghum (Broomcorn / Sweet sorghum)", "Rhubarb",
                 "White mustard", "Grass seed multiplication", "Marigolds (Calendula)",
                 "Pumpkin/Squash (Zucchini, ornamental)", "Flax / Linseed", "Violets and Pansies",
                 "Spring rye", "Clover mixture (excl. fenugreek)", "Basil", "Tomatoes",
                 "Nurseries (excl. berries)", "Lettuce (Garden, Lollo Rosso)", "Tulips",
                 "Peonies (incl. tree peonies)", "Walnuts", "Mixed peas/beans", "Spinach",
                 "Chard, Beetroot", "Auberginen", "Spring durum wheat", "Hemp", "Winter turnip rape",
                 "Cucumber (incl. pickling cucumber)", "Phacelia", "Dahlias", "Safflower",
                 "Sudan grass, Sweet sorghum", "Vineyards", "Tall wheatgrass / Szarvasi grass",
                 "Turf / Sod", "Steinklee", "Turnip", "Coriander / Cilantro"]
        crops_dict = {'volume': ["Sugar beet"],
                      'att': ["Winter soft wheat", "Winter barley", "Spring soft wheat", "Spring mixed cereals",
                              "Winter rye", "Spring oats", "Winter spelt", "Winter oats", "Winter mixed cereals",
                              "Winter durum wheat", "Spring barley", "Spring rye", "Spring durum wheat"]}

    crop_tot = crops_dict['att'] + crops_dict['volume']
    crop_shape_filt = crop_shape_master[crop_shape_master['CROP'].isin(crop_tot)]
    crop_raster = open_raster(df_raster['filepath'].iloc[0])

    #field_indices, pixel_counts_dict = get_field_idx(df_raster, crop_shape_filt, crop_raster)

    for RON in RONs:
        match = re.match(r"([a-zA-Z])(\d+)", RON)
        ORBITA = match.group(1)
        TRACK = match.group(2)

        print(f"{RON}-> ORB : {ORBITA}, TRACK : {TRACK}")
        #df_ndvi = get_NDVI_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, SENS)
        #df_vv, df_vh, df_shape, df_raster, df_SSM, df_inc, df_text = get_filtered_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, MASKED, SENS)
        #df_vhvv = get_VHVV_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, 0, SENS)
        #df_mask = get_masking_data(DB_NAME, SITO, ANNO, M_INIZIO, M_FINE, ORBITA, TRACK, 1, SENS)

        #ndvi_stack = load_stack_from_df(df_ndvi, "NDVI")
        #vhvv_stack = load_stack_from_df(df_vhvv, "VHVV")
        #mask_stack = load_stack_from_df(df_mask, "mask")
        dir_masked_fieldscale = f'/home/rossi/VWC/{SITO}/fieldscale_masked'
        os.makedirs(dir_masked_fieldscale, exist_ok=True)
        dir_masked_fieldscale_plots = f'/home/rossi/VWC/{SITO}/fieldscale_masked/plots'
        os.makedirs(dir_masked_fieldscale_plots, exist_ok=True)
        dir_monthly_plots = f'{dir_masked_fieldscale_plots}/monthly'
        os.makedirs(dir_monthly_plots, exist_ok=True)

        #count_att_vol_pix_fast(field_indices, pixel_counts_dict, crop_shape_filt, mask_stack, dir_masked_fieldscale, 'mask_att', ANNO, ORBITA, TRACK)
        #count_att_vol_pix_fast(field_indices, pixel_counts_dict, crop_shape_filt, mask_stack, dir_masked_fieldscale, 'mask_volume', ANNO, ORBITA, TRACK)

        df_att = pd.read_excel(f'{dir_masked_fieldscale}/mask_att_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')
        df_vol = pd.read_excel(f'{dir_masked_fieldscale}/mask_volume_fieldscale_{ANNO}_{ORBITA}{TRACK}.xlsx')

        # 2. Valutazione classificazione + confusion matrix (intera stagione)
        res = evaluate_classification_accuracy(
            df_att, df_vol, crops_dict, dir_masked_fieldscale, ANNO, ORBITA, TRACK,
            threshold=0.5, date_start=date_start, date_end=date_end
        )

        if res is None:
            continue  # nessuna acquisizione/osservazione valida in questa run, si passa oltre

        df_long = res['pooled']['df']
        df_field_agg = res['per_field']['df']

        plot_pct_vol_distribution(
            df_long, threshold=0.5, out_dir=dir_masked_fieldscale_plots,
            filename=f'pct_vol_dist_{ANNO}_{ORBITA}{TRACK}'
        )
        plot_pct_vol_timeseries(
            df_long, out_dir=dir_masked_fieldscale_plots,
            filename=f'pct_vol_timeseries_{ANNO}_{ORBITA}{TRACK}'
        )
        plot_accuracy_by_crop(
            df_long, out_dir=dir_masked_fieldscale_plots,
            title=f'Accuracy per coltura (pooled) - {ANNO} {ORBITA}{TRACK}',
            filename=f'accuracy_by_crop_pooled_{ANNO}_{ORBITA}{TRACK}'
        )
        plot_accuracy_by_crop(
            df_field_agg, out_dir=dir_masked_fieldscale_plots,
            title=f'Accuracy per coltura (per campo) - {ANNO} {ORBITA}{TRACK}',
            filename=f'accuracy_by_crop_perfield_{ANNO}_{ORBITA}{TRACK}'
        )
        plot_recall_by_class(
            res['pooled'], crops_dict, res['pooled']['df'], out_dir=dir_masked_fieldscale_plots,
            title=f'Recall by class (pooled) - {ANNO} {ORBITA}{TRACK}',
            filename=f'recall_by_class_pooled_{ANNO}_{ORBITA}{TRACK}'
        )
        plot_recall_by_class(
            res['per_field'], crops_dict, res['pooled']['df'], out_dir=dir_masked_fieldscale_plots,
            title=f'Recall by class (per field) - {ANNO} {ORBITA}{TRACK}',
            filename=f'recall_by_class_perfield_{ANNO}_{ORBITA}{TRACK}'
        )

        # 4. Accumulo i risultati per il riepilogo finale (basato sulla versione per campo)
        all_results.append({
            'ANNO': ANNO, 'ORBITA': ORBITA, 'TRACK': TRACK,
            'recall_att': res['per_field']['recall_att'],
            'recall_vol': res['per_field']['recall_vol'],
        })

        # 5. Analisi mese per mese
        for mese in range(M_INIZIO, M_FINE + 1):
            last_day = calendar.monthrange(ANNO, mese)[1]
            m_start = f'{mese:02d}-01'
            m_end = f'{mese:02d}-{last_day:02d}'

            try:
                res_month = evaluate_classification_accuracy(
                    df_att, df_vol, crops_dict, dir_monthly_plots, ANNO, ORBITA, TRACK,
                    threshold=0.5, date_start=m_start, date_end=m_end
                )
            except StatisticsError as e:
                print(f"  [MESE {mese:02d}] errore nel calcolo della moda: {e}")
                continue

            if res_month is None:
                continue  # nessuna acquisizione/osservazione in questo mese, si passa oltre

            plot_recall_by_class(
                res_month['per_field'], crops_dict, res_month['pooled']['df'], out_dir=dir_monthly_plots,
                title=f'Recall by class - {ANNO} {ORBITA}{TRACK} - {MONTH_NAME_EN[mese]}',
                filename=f'recall_by_class_{ANNO}_{ORBITA}{TRACK}_m{mese:02d}'
            )

            all_results_monthly.append({
                'ANNO': ANNO, 'ORBITA': ORBITA, 'TRACK': TRACK, 'MESE': mese,
                'recall_att': res_month['per_field']['recall_att'],
                'recall_vol': res_month['per_field']['recall_vol'],
            })

# Dopo TUTTI i cicli (fuori da entrambi i for)
plot_accuracy_summary(all_results, out_dir=f'/home/rossi/VWC/{SITO}')
pd.DataFrame(all_results).to_excel(f'/home/rossi/VWC/{SITO}/accuracy_summary_all_runs.xlsx', index=False)

plot_recall_by_month(all_results_monthly, out_dir=f'/home/rossi/VWC/{SITO}')
plot_recall_by_month_per_year(all_results_monthly, out_dir=f'/home/rossi/VWC/{SITO}')
plot_recall_by_month_grid(all_results_monthly, out_dir=f'/home/rossi/VWC/{SITO}')
pd.DataFrame(all_results_monthly).to_excel(f'/home/rossi/VWC/{SITO}/accuracy_summary_monthly.xlsx', index=False)
