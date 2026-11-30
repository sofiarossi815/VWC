import os
import re
import pandas as pd
import numpy as np
from functools import reduce
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.stats import linregress
############################################
# -------------- PARAMETERS ----------------
############################################
band = 'C'
pol = 'VV'
label_run = 'N_4'

target_crops = ['wheat','rape','barley','beet','maize']
target_fields = ['230','250','450','440','140','101','102','460','222', '221', '110']
crop_df = pd.DataFrame({'wheat':pd.Series(['230','250','221']),
                        'barley':pd.Series(['450','440']),
                        'rape':pd.Series(['140','101','110']),
                        'beet':pd.Series(['102','460']),
                        'maize':pd.Series(['222'])})

# --- SUBSTITUTION MAPPING ---
ground_ref_map = {
    221: 230,
    110:101
}


# Input File Paths
base_path = "/home/rossi/VWC/scripts_VWC_2D/input_files"
input_file_SSM_gm = os.path.join(base_path, "file_list_SSM.txt")
input_file_VWC_gm = os.path.join(base_path, "file_list_VWC.txt")
input_file_sigma0_gm = os.path.join(base_path, "file_list_remsens.txt")
input_file_sigma0_L_gm = os.path.join(base_path, "file_list_remsens_L.txt")



############################################
# -------------- LOAD DATA -----------------
############################################

# Import precipitation info
prec_df = pd.read_excel('/home/rossi/VWC/AGRISAR/precipitations.xlsx')
prec_df['year'] = pd.to_datetime(prec_df['year'])
print(prec_df['year'])
startdate = datetime(2006, 4, 19)
enddate = datetime(2006, 8, 2)
prec_df = prec_df.loc[(prec_df['year'] >= startdate) & (prec_df['year'] <= enddate)]
dates1 = pd.to_datetime(prec_df['year']).dt.strftime('%Y-%m-%d')
date_objs1 = [datetime.strptime(date1, "%Y-%m-%d") for date1 in dates1]
doy1 = [date_obj1.timetuple().tm_yday for date_obj1 in date_objs1]

dir_out = '/home/rossi/VWC/AGRISAR/tables_deliverables_DEMMIN/'
os.makedirs(dir_out, exist_ok = True)

def read_list(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

file_lines_SSM_gm = read_list(input_file_SSM_gm)
file_lines_VWC_gm = read_list(input_file_VWC_gm)
file_lines_sigma0_gm = read_list(input_file_sigma0_gm)
file_lines_sigma0_L_gm = read_list(input_file_sigma0_L_gm)

global_data_df = pd.DataFrame()

for crop in target_crops:
    fields = crop_df[crop].values
    fields = [field for field in fields if field in target_fields]
    print(fields)
    for field in fields:

        field_str = field
        print(f'crop:{crop}\nfield:{field_str}')

        filename_sigma0_C_gm = [f for f in file_lines_sigma0_gm if crop in f and field in f][0]
        filename_sigma0_L_gm = [f for f in file_lines_sigma0_L_gm if crop in f and field in f][0]

        print(filename_sigma0_C_gm)
        print(filename_sigma0_L_gm)


        match = re.search(r'_(\d+\.?\d*)_\.xlsx$', filename_sigma0_C_gm)
        angle = float(match.group(1))
        angle_rad = np.deg2rad(float(angle))


        sigma0_C_gm_df = pd.read_excel(filename_sigma0_C_gm)
        sigma0_L_gm_df = pd.read_excel(filename_sigma0_L_gm)
        sigma0_C_gm_df = sigma0_C_gm_df.set_index('DOY').add_suffix('_C').reset_index()
        sigma0_C_gm_df['VHVV_dB_C'] = sigma0_C_gm_df['VH_dB_C'].values - sigma0_C_gm_df['VV_dB_C'].values
        sigma0_L_gm_df = sigma0_L_gm_df.set_index('DOY').add_suffix('_L').reset_index()
        sigma0_L_gm_df['VHVV_dB_L'] = sigma0_L_gm_df['VH_dB_L'].values - sigma0_L_gm_df['VV_dB_L'].values
        dataframes = [sigma0_C_gm_df[['DOY','date_C','VV_dB_C','HH_dB_C','VH_dB_C','HV_dB_C', 'VHVV_dB_C']], sigma0_L_gm_df[['DOY','VV_dB_L','HH_dB_L','VH_dB_L','HV_dB_L', 'VHVV_dB_L']]]
        df_merged = reduce(lambda left, right: pd.merge(left, right, on='DOY', how='outer'), dataframes)
        df_merged = df_merged.sort_values('DOY').reset_index(drop=True)
        df_merged['date_C'] = pd.to_datetime(df_merged['date_C'])
        df_merged['date_C'] = df_merged['date_C'].dt.strftime('%Y-%m-%d')

        ref_field = str(ground_ref_map.get(int(field), field))   # 221 -> 230, 110 -> 101
        if True:   # oppure togli l'if/else e de-indenta il blocco
            filename_SSM_gm = [f for f in file_lines_SSM_gm if crop in f and ref_field in f][0]
            filename_VWC_gm = [f for f in file_lines_VWC_gm if crop in f and ref_field in f][0]

            SSM_gm_df = pd.read_excel(filename_SSM_gm)
            VWC_gm_df = pd.read_excel(filename_VWC_gm)
            SSM_gm_df['0_5_cm'] = SSM_gm_df['0_5_cm'].values/100

            VWC_gm_df = VWC_gm_df.rename(columns={'VWC': '\u03BC_VWC (kg/m\u00B2)'})
            SSM_gm_df = SSM_gm_df.rename(columns={
            '0_5_cm': '\u03BC_SSM (m\u00B3/m\u00B3)',
            'std_0_5_cm': '\u03C3_SSM (m\u00B3/m\u00B3)'
            })

            colonne_ssm_desiderate = ['DOY', '\u03BC_SSM (m\u00B3/m\u00B3)', '\u03C3_SSM (m\u00B3/m\u00B3)']
            colonne_ssm_esistenti = [col for col in colonne_ssm_desiderate if col in SSM_gm_df.columns]

            colonne_vwc_desiderate = ['DOY','\u03BC_VWC (kg/m\u00B2)']
            colonne_vwc_esistenti = [col for col in colonne_vwc_desiderate if col in VWC_gm_df.columns]


            dataframes = [
            df_merged,
            SSM_gm_df[colonne_ssm_esistenti].sort_values('DOY'),
            VWC_gm_df[colonne_vwc_esistenti].sort_values('DOY')]

            merged_df_fin = reduce(
            lambda left, right: pd.merge_asof(left, right, on='DOY', direction='nearest', tolerance=1),dataframes)
        else:
            merged_df_fin = df_merged
        rinomina_radar = {
            'date_C':'DATE',
            'VV_dB_C': '\u03C30_VV_C',
            'HH_dB_C': '\u03C30_HH_C',
            'VH_dB_C': '\u03C30_VH_C',
            'HV_dB_C': '\u03C30_HV_C',

            'VV_dB_L': '\u03C30_VV_L',
            'HH_dB_L': '\u03C30_HH_L',
            'VH_dB_L': '\u03C30_VH_L',
            'HV_dB_L': '\u03C30_HV_L'}

        merged_df_fin = merged_df_fin.rename(columns=rinomina_radar)
        print(merged_df_fin)

        global_data_df = pd.concat([global_data_df, merged_df_fin])
        merged_df_fin.loc[merged_df_fin['\u03BC_SSM (m\u00B3/m\u00B3)'] <= 0, '\u03BC_SSM (m\u00B3/m\u00B3)'] = np.nan

        merged_df_fin.to_excel(f'{dir_out}{field}_{crop}_{angle}.xlsx')


n_SSM = global_data_df[(global_data_df['\u03BC_SSM (m\u00B3/m\u00B3)'] > 0) & (global_data_df['\u03BC_SSM (m\u00B3/m\u00B3)'].notna())].shape[0]
print(n_SSM)
n_VWC = global_data_df[(global_data_df['\u03BC_VWC (kg/m\u00B2)'] > 0) & (global_data_df['\u03BC_VWC (kg/m\u00B2)'].notna())].shape[0]
print(n_VWC)


# Calcolo delle correlazioni

def parse_name_file(filename):
    match = re.search('(\d{2}\.\d).xlsx', filename)
    return match.group(1)

'''
Funzione per la regressione lineare
'''
def calc_stats_std(x, y):
    """
    Calculates regression stats filtering outliers > 2 Standard Deviations.
    Includes Bias and ubRMSE.
    """
    x = np.array(x).flatten()
    y = np.array(y).flatten()
    maschera_valida = ~np.isnan(x) & ~np.isnan(y)

    x = x[maschera_valida]
    y = y[maschera_valida]
    empty_arr = np.array([])
    if len(x) < 2:
        return empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, ""

    # 1. First pass: Simple Linear Regression to identify outliers
    slope, intercept, _, _, _ = linregress(x, y)

    # Calculate residuals relative to the regression line for outlier filtering
    # (Note: This is different from the retrieval error)
    reg_residuals = y - (slope * x + intercept)
    std_resid = np.std(reg_residuals)
    mean_resid = np.mean(reg_residuals)

    # 2. Filter data (Keep points within +/- 3 std devs of the regression line)
    # You had 3*std_resid in your code despite the comment saying 2. Keeping it consistent.
    mask = np.abs(reg_residuals - mean_resid) <= (3 * std_resid)

    if np.sum(mask) < 2:
        return empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, empty_arr, "Not enough data"

    x_clean = x[mask]
    y_clean = y[mask]
    x_outliers = x[~mask]
    y_outliers = y[~mask]

    # 3. Second pass: Calculate Metrics on clean data

    # A. Linear Regression (Trend)
    slope, intercept, r_value, p_value, std_err = linregress(x_clean, y_clean)
    r2 = r_value**2

    # B. Error Metrics (Retrieval Accuracy)
    # Error = Retrieved (y) - Measured (x)
    error = y_clean - x_clean
    y_mean = np.mean(y_clean)
    x_mean = np.mean(x_clean)
    bias = y_mean - x_mean

    rmse = np.sqrt(np.mean((y_clean-x_clean)**2))


    ubrmse = np.sqrt(np.mean(((y_clean-y_mean)-(x_clean-x_mean))**2))

    abs_bias = np.sqrt(rmse**2-ubrmse**2)
    # 4. Generate Plotting Data
    x_range = np.linspace(min(x), max(x), 100)
    y_pred = slope * x_range + intercept

    sign = "+" if intercept >= 0 else "-"
    slope_val = float(slope)
    intercept_val = float(intercept)
    r2_val = float(r2)
    rmse_val = float(rmse)
    ubrmse_val = float(ubrmse)
    bias_val = float(bias)
    # Updated Text Box
    stats_text = (#f"y = {slope:.2f}x {sign} {abs(intercept):.2f}\n"
                  #f"R² = {r2:.2f}\n"
                  f"R = {r_value:.2f}\n"
                  #f"RMSE = {rmse:.2f}\n"
                  #f"ubRMSE = {ubrmse:.2f}\n"
                  #f"Bias abs = {abs_bias:.2f}\n"
                  f"n = {len(x_clean)}\n"
                  #f"<y> = {y_mean:.2f}\n"
                  #f"<x> = {x_mean:.2f}\n"
                  )

    return x_clean, y_clean, x_outliers, y_outliers, x_range, y_pred, stats_text

def scatter_angle(df, map_col, title=''):
    markers = ['o', 's', '^', 'v', 'D', 'P', 'X']
    unique_inc = sorted(df['inc'].unique(), key=float)

    fig, axes = plt.subplots(1, 2, figsize=[12, 6])
    for i, inc in enumerate(unique_inc):
        df_filt = df[df['inc'] == inc]
        color = f'C{i}'
        for ax, key in zip(axes, map_col.keys()):
            cols = map_col[key]
            x_vals = df_filt[cols[0]].values
            y_vals = df_filt[cols[1]].values

            x, y, x_out, y_out, x_line, y_line, stats_text = calc_stats_std(x_vals, y_vals)

            ax.scatter(x_vals, y_vals, s=80, marker=markers[i % len(markers)],
                       color=color, alpha=0.8, edgecolor='k', linewidth=0.8,
                       label=f'{inc}° {stats_text.replace(chr(10), " ")}')
            if len(x_line) > 0:
                ax.plot(x_line, y_line, '--', lw=3, alpha=0.7, color=color)
            if len(x_out) > 0:
                ax.scatter(x_out, y_out, color='red', marker='x', s=120,
                           linewidths=3, zorder=10)

            ax.set_title(key)
            ax.set_xlabel(cols[0])
            ax.set_ylabel(cols[1] + ' (dB)')

    for ax in axes:
        ax.legend(fontsize=9)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def scatter_angle_2(df, map_col, title='', xlim=None, ylim=None):
    markers = ['o', 's', '^', 'v', 'D', 'P', 'X']
    unique_inc = sorted(df['inc'].unique(), key=float)
    keys = list(map_col.keys())

    fig, axes = plt.subplots(1, len(keys), figsize=[13, 6], sharex=True, sharey=True)
    summary = []

    for i, inc in enumerate(unique_inc):
        df_filt = df[df['inc'] == inc]
        color, marker = f'C{i}', markers[i % len(markers)]

        for ax, key in zip(axes, keys):
            xcol, ycol = map_col[key]
            x_vals = df_filt[xcol].to_numpy(dtype=float)
            y_vals = df_filt[ycol].to_numpy(dtype=float)
            ok = ~np.isnan(x_vals) & ~np.isnan(y_vals)
            if ok.sum() == 0:
                continue

            x, y, x_out, y_out, x_line, y_line, _ = calc_stats_std(x_vals, y_vals)

            label = f'{inc}°'
            if len(x) >= 2:
                res = linregress(x, y)
                unit = xcol.split('(')[-1].rstrip(')')
                label += f'  R={res.rvalue:.2f} n={len(x)}'
                ax.plot(x_line, y_line, '--', lw=2, alpha=0.8, color=color)
                summary.append({'crop': title, 'band': key[-1], 'inc': float(inc),
                                'R': res.rvalue, 'slope': res.slope,
                                'intercept': res.intercept, 'n': len(x)})

            ax.scatter(x_vals[ok], y_vals[ok], s=70, marker=marker, color=color,
                       alpha=0.8, edgecolor='k', linewidth=0.7, label=label)
            if len(x_out) > 0:
                ax.scatter(x_out, y_out, color='red', marker='x', s=120,
                           linewidths=3, zorder=10)

    for ax, key in zip(axes, keys):
        xcol, ycol = map_col[key]
        ax.set_title(f'Banda {key[-1]}')
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc='best')
    if xlim: axes[0].set_xlim(xlim)
    if ylim: axes[0].set_ylim(ylim)     # sharex/sharey propaga all'altro pannello

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(os.path.join(dir_out, f'scatter_{title}_{meas}.png'), dpi=200)
    plt.show()
    return pd.DataFrame(summary)

ground_ref_map = []


list_tables = os.listdir(dir_out)
print(list_tables)
crops = ['wheat', 'rape', 'beet', 'maize','barley']
meas = 'VWC'

if meas == 'SSM':
    map_col = {'SSM_C':['\u03BC_SSM (m\u00B3/m\u00B3)', '\u03C30_VV_C'],
               'SSM_L':['\u03BC_SSM (m\u00B3/m\u00B3)', '\u03C30_VV_L']}
elif meas == 'VWC':
    map_col = {'VWC_C':['\u03BC_VWC (kg/m\u00B2)', 'VHVV_dB_C'],
               'VWC_L':['\u03BC_VWC (kg/m\u00B2)', 'VHVV_dB_L']}




for crop in crops:
    list_crop = [os.path.join(dir_out, f) for f in list_tables if crop in f and f.endswith('.xlsx')]
    print(list_crop)
    crop_df = pd.DataFrame()
    for file in list_crop:
        df = pd.read_excel(file)
        df['inc'] = parse_name_file(file)
        print(df)
        crop_df = pd.concat([crop_df, df])

    crop_df = pd.DataFrame(crop_df)
    scatter_angle_2(crop_df, map_col, title = f'{crop}')









