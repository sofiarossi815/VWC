import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import mean_squared_error
from scipy.stats import linregress
from datetime import datetime,date
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import statistics
import math
from functools import reduce
from Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from Dobson import mv2alpha_Dobs
from scipy.optimize import curve_fit

############################################
# -------------- FUNCTIONS -----------------
############################################

def calc_stats_std(x, y):
    """
    Calculates regression stats filtering outliers > 2 Standard Deviations.
    Includes Bias and ubRMSE.
    """
    x = np.array(x).flatten()
    y = np.array(y).flatten()
    if len(x) < 2:
        return np.array([]), np.array([]), ""

    # 1. First pass: Simple Linear Regression to identify outliers
    slope, intercept, _, _, _ = linregress(x, y)

    # Calculate residuals relative to the regression line for outlier filtering
    # (Note: This is different from the retrieval error)
    reg_residuals = y - (slope * x + intercept)
    std_resid = np.std(reg_residuals)
    mean_resid = np.mean(reg_residuals)

    # 2. Filter data (Keep points within +/- 3 std devs of the regression line)
    # You had 3*std_resid in your code despite the comment saying 2. Keeping it consistent.
    mask = np.abs(reg_residuals - mean_resid) <= (2 * std_resid)

    if np.sum(mask) < 2:
        return np.array([]), np.array([]), "Not enough data"

    x_clean = x[mask]
    y_clean = y[mask]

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
    stats_text = (f"y = {slope:.2f}x {sign} {abs(intercept):.2f}\n"
                  f"R² = {r2:.2f}\n"
                  f"R = {np.sqrt(r2):.2f}\n"
                  f"RMSE = {rmse:.3f}\n"
                  f"ubRMSE = {ubrmse:.3f}\n"
                  f"Bias abs = {abs_bias:.3f}\n"
                  f"n = {len(x_clean)}\n"
                  f"<y> = {y_mean:.3f}\n"
                  f"<x> = {x_mean:.3f}\n")

    return x_range, y_pred, stats_text


def ssm2alpha2_C(ssm_map, pol, sand_map, clay_map, theta_map):
    # - C -> Hallikainen
    freq = 5.3e9
    if pol == 'VV':
        alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[3]
    elif pol == 'HH':
        alpha = mv2alpha_Halli(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def ssm2alpha2_L(ssm_map,pol, sand_map, clay_map, theta_map):
    freq = 1.3e9
    if pol == 'VV':
        alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[3]
    elif pol == 'HH':
        alpha = mv2alpha_Dobs(ssm_map,freq,sand_map,clay_map,theta_map)[2]

    alpha2_map = alpha**2
    return alpha2_map

def roughness(sigma0, alpha2):
    roughness_map = sigma0/alpha2
    return roughness_map

def tau(sigma0, alpha2, roughness):
    tau2_map = np.sqrt(sigma0/(alpha2*roughness))
    return tau2_map

def VWC(tau,bb_pp,theta):
    VWC_map = np.log(1/tau)/(bb_pp * 1/np.cos(theta))
    return VWC_map

def dB2lin(dB):
    lin = 10**(dB/10)
    return lin

def forward_smoothing_temporal(df, cols, window_days='15D'):
    # 1. Ordiniamo e impostiamo l'indice temporale (se non fatto)
    df_temp = df.sort_index(ascending=False) # Invertiamo per simulare il "forward"

    # 2. Applichiamo il rolling basato sui giorni
    # '10D' significa "prendi tutto ciò che è capitato negli ultimi 10 giorni"
    smoothed = df_temp[cols].rolling(window=window_days, min_periods=1).mean()

    # 3. Riportiamo l'ordine originale
    return smoothed.sort_index(ascending=True)

############################################
# -------------- PARAMETERS ----------------
############################################
band = 'L'
pol = 'VV'
label_run = 'N_4'

target_crops = ['wheat','rape','barley','maize','beet']
#target_crops = ['rape']
target_fields = ['140','101','110','102','460', '222', '230','250','221','450','440']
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

dir_out = '/home/rossi/VWC/AGRISAR/plot_sigma0_VWC_in_situ/'
os.makedirs(dir_out, exist_ok = True)

def read_list(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

file_lines_SSM_gm = read_list(input_file_SSM_gm)
file_lines_VWC_gm = read_list(input_file_VWC_gm)
file_lines_sigma0_gm = read_list(input_file_sigma0_gm)
file_lines_sigma0_L_gm = read_list(input_file_sigma0_L_gm)

# lista delle correlazioni
corr_list = []


for crop in target_crops:
    fields = crop_df[crop].values
    fields = [field for field in fields if field in target_fields]
    print(fields)
    for field in fields:


        if field == '221':
            field_str = '230'
        elif field == '110':
            field_str = '101'
        else:
            field_str = field

        print(f'crop:{crop}\nfield:{field_str}')
        filename_SSM_gm = [f for f in file_lines_SSM_gm if crop in f and field_str in f][0]
        filename_VWC_gm = [f for f in file_lines_VWC_gm if crop in f and field_str in f][0]
        filename_sigma0_C_gm = [f for f in file_lines_sigma0_gm if crop in f and field in f][0]
        filename_sigma0_L_gm = [f for f in file_lines_sigma0_L_gm if crop in f and field in f][0]
        print(filename_sigma0_C_gm)
        print(filename_sigma0_L_gm)


        match = re.search(r'_(\d+\.?\d*)_\.xlsx$', filename_sigma0_C_gm)
        angle = float(match.group(1))
        angle_rad = np.deg2rad(float(angle))

        SSM_gm_df = pd.read_excel(filename_SSM_gm)
        VWC_gm_df = pd.read_excel(filename_VWC_gm)
        sigma0_C_gm_df = pd.read_excel(filename_sigma0_C_gm)
        sigma0_L_gm_df = pd.read_excel(filename_sigma0_L_gm)



        ########################################
        #-------- TEST VWC in situ data --------
        ########################################

        bb_HH_C=0.025
        bb_VV_C=0.08
        bb_HH_L=0.008
        bb_VV_L=0.025
        sa = 0.68
        ca = 0.07


        merged_df_C = reduce(lambda left, right: pd.merge_asof(left, right, on='DOY', direction='nearest', tolerance=1),[sigma0_C_gm_df,VWC_gm_df,SSM_gm_df])
        #print(merged_df_C)


        merged_df_L = reduce(lambda left, right: pd.merge_asof(left, right, on='DOY', direction='nearest', tolerance=1),[sigma0_L_gm_df,VWC_gm_df,SSM_gm_df])
        #print(merged_df_L)


        # Banda C
        alpha2_VV_C = ssm2alpha2_C(merged_df_C['0_5_cm'].values/100, 'VV', sa, ca, angle_rad)
        alpha2_HH_C = ssm2alpha2_C(merged_df_C['0_5_cm'].values/100, 'HH', sa, ca, angle_rad)

        rough_VV_C = roughness(dB2lin(merged_df_C['VV_dB'].iloc[0]), alpha2_VV_C[0])
        rough_HH_C = roughness(dB2lin(merged_df_C['HH_dB'].iloc[0]), alpha2_HH_C[0])

        tau_VV_C = tau(dB2lin(merged_df_C['VV_dB'].values), alpha2_VV_C, rough_VV_C)
        VWC_VV_C = VWC(tau_VV_C, bb_VV_C, angle_rad)
        b_VV_C_est = np.log(1/tau_VV_C)/(merged_df_C['VWC'].values*(1/np.cos(angle_rad)))
        print(b_VV_C_est)
        tau_HH_C = tau(dB2lin(merged_df_C['HH_dB'].values), alpha2_HH_C, rough_HH_C)
        VWC_HH_C = VWC(tau_HH_C, bb_HH_C, angle_rad)

        x_VWC_VV_C, y_VWC_VV_C, stats_text_VWC_VV_C = calc_stats_std(merged_df_C['VWC'].values,VWC_VV_C)
        x_VWC_HH_C, y_VWC_HH_C, stats_text_VWC_HH_C = calc_stats_std(merged_df_C['VWC'].values,VWC_HH_C)

        # Banda L
        alpha2_VV_L = ssm2alpha2_L(merged_df_L['0_5_cm'].values/100, 'VV', sa, ca, angle_rad)
        alpha2_HH_L = ssm2alpha2_L(merged_df_L['0_5_cm'].values/100, 'HH', sa, ca, angle_rad)
        rough_VV_L = roughness(dB2lin(merged_df_L['VV_dB'].iloc[0]), alpha2_VV_L[0])
        rough_HH_L = roughness(dB2lin(merged_df_L['HH_dB'].iloc[0]), alpha2_HH_L[0])

        tau_VV_L = tau(dB2lin(merged_df_L['VV_dB'].values), alpha2_VV_L, rough_VV_L)
        VWC_VV_L = VWC(tau_VV_L, bb_VV_L, angle_rad)

        tau_HH_L = tau(dB2lin(merged_df_L['HH_dB'].values), alpha2_HH_L, rough_HH_L)
        VWC_HH_L = VWC(tau_HH_L, bb_HH_L, angle_rad)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=[14, 6])

        # --- Grafico 1: alpha vs VWC in situ ---
        l1, = ax1.plot(alpha2_VV_C, color='tab:blue', linewidth=1.8, label='alpha')
        ax1.set_ylabel('alpha', color='tab:blue', fontsize=11)
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        ax1.set_xlabel('Tempo / indice osservazione', fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1t = ax1.twinx()
        l2, = ax1t.plot(VWC_VV_C, color='tab:red', linewidth=1.8, linestyle='--', label='VWC in situ')
        ax1t.set_ylabel('VWC in situ', color='tab:red', fontsize=11)
        ax1t.tick_params(axis='y', labelcolor='tab:red')

        ax1.legend(handles=[l1, l2], loc='upper right', fontsize=9, frameon=True)
        ax1.set_title('Andamento temporale', fontsize=12)

        # --- Grafico 2: scatter alpha vs sigma_VV ---
        ax2.scatter(alpha2_VV_C, dB2lin(merged_df_C['VV_dB'].values),
            color='tab:blue', edgecolor='k', linewidth=0.5, alpha=0.75, s=45)
        ax2.set_title('Scatter plot alpha da dati insitu e sigma_VV', fontsize=12)
        ax2.set_xlabel('alpha', fontsize=11)
        ax2.set_ylabel('sigma_VV', fontsize=11)
        ax2.grid(True, alpha=0.3)

        fig.suptitle(f'{crop} {field_str}', fontsize=14, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()


        # ==== Secondo grafico (banda L) ====
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=[14, 6])

        l1, = ax1.plot(alpha2_VV_L, color='tab:blue', linewidth=1.8, label='alpha')
        ax1.set_ylabel('alpha', color='tab:blue', fontsize=11)
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        ax1.set_xlabel('Tempo / indice osservazione', fontsize=11)
        ax1.grid(True, alpha=0.3)

        ax1t = ax1.twinx()
        l2, = ax1t.plot(VWC_VV_L, color='tab:red', linewidth=1.8, linestyle='--', label='VWC in situ')
        ax1t.set_ylabel('VWC in situ', color='tab:red', fontsize=11)
        ax1t.tick_params(axis='y', labelcolor='tab:red')

        ax1.legend(handles=[l1, l2], loc='upper right', fontsize=9, frameon=True)
        ax1.set_title('Andamento temporale', fontsize=12)

        ax2.scatter(alpha2_VV_L, dB2lin(merged_df_L['VV_dB'].values),
            color='tab:blue', edgecolor='k', linewidth=0.5, alpha=0.75, s=45)
        ax2.set_title('Scatter plot alpha da dati insitu e sigma_VV', fontsize=12)
        ax2.set_xlabel('alpha', fontsize=11)
        ax2.set_ylabel('sigma_VV', fontsize=11)
        ax2.grid(True, alpha=0.3)

        fig.suptitle(f'{crop} {field_str} banda {band}', fontsize=14, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

