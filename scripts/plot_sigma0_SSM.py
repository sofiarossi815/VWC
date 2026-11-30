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
from Halli import mv2alpha_Halli, alpha2mv_VV_Halli
from Dobson import mv2alpha_Dobs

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
    VWC_map = np.log10(1/tau)/(bb_pp * 1/np.cos(theta))
    return VWC_map

def dB2lin(dB):
    lin = 10**(dB/10)
    return lin



############################################
# -------------- PARAMETERS ----------------
############################################
band = 'C'
pol = 'VV'
label_run = 'N_4'
label_VWC = '_L'
target_crops = ['wheat','rape','barley']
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

results_path = f"/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/results_L_{pol}.xlsx"
dir_out_plots = f'/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/plots_combined'
os.makedirs(dir_out_plots, exist_ok=True)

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
        VH_VV_C = (10**(sigma0_C_gm_df['VH_dB'].values/10))/(10**(sigma0_C_gm_df['VV_dB'].values/10))
        VH_VV_L = (10**(sigma0_L_gm_df['VH_dB'].values/10))/(10**(sigma0_L_gm_df['VV_dB'].values/10))
        HH_VV_C = (10**(sigma0_C_gm_df['HH_dB'].values/10))/(10**(sigma0_C_gm_df['VV_dB'].values/10))
        HH_VV_L = (10**(sigma0_L_gm_df['HH_dB'].values/10))/(10**(sigma0_L_gm_df['VV_dB'].values/10))

        # plot  banda C
        fig1, ax1 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax1.flatten()
        axt1tw = axt1.twinx()
        axt1tw.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
        axt1tw.set_ylabel('[mm]', fontsize = 12,fontweight='bold',color = 'turquoise')
        axt1SSM = axt1.twinx()
        l5, = axt1SSM.plot(SSM_gm_df['DOY'].values,SSM_gm_df['0_5_cm'].values, linewidth=2, marker='s',color = 'b', label=r"$SSM$")
        axt1SSM.set_ylabel('[SSM]', fontsize = 12,fontweight='bold',color = 'b')
        l1, = axt1.plot(sigma0_C_gm_df['DOY'].values, sigma0_C_gm_df['VV_dB'].values, linewidth=3, marker='s', color='r',label=r"$\sigma_{VV}$")
        l2, = axt1.plot(sigma0_C_gm_df['DOY'].values, sigma0_C_gm_df['HH_dB'].values, linewidth=3, marker='s', color='c',label=r"$\sigma_{HH}$")
        l3, = axt1.plot(sigma0_C_gm_df['DOY'].values, sigma0_C_gm_df['VH_dB'].values, linewidth=3, marker='s', color='magenta',label=r"$\sigma_{VH}$")
        l4, = axt2.plot(sigma0_C_gm_df['DOY'].values, VH_VV_C, linewidth=3, marker='s',color = 'k', label=r"$\sigma_{VH}/\sigma_{VV}$")
        axt2HHVV = axt2.twinx()
        l7, = axt2HHVV.plot(sigma0_C_gm_df['DOY'].values, HH_VV_C, linewidth=3, marker='s',color = 'saddlebrown', label=r"$\sigma_{HH}/\sigma_{VV}$")
        axt2HHVV.set_ylabel('HH/VV', fontsize = 12,fontweight='bold', color = 'saddlebrown')
        axt2.set_ylabel('VH/VV', fontsize = 12,fontweight='bold', color = 'k')
        axt2VWC = axt2.twinx()
        l6, = axt2VWC.plot(VWC_gm_df['DOY'].values, VWC_gm_df['VWC'].values, linewidth=3, marker='s',color = 'g', label=r"$VWC$")
        axt2VWC.set_ylabel('[VWC]', fontsize = 12,fontweight='bold', color = 'g')

        handles = [l1, l2, l3, l4, l5, l6, l7]
        labels = [h.get_label() for h in handles]


        axt1.legend(handles, labels,
            loc='upper left',
            bbox_to_anchor=(1.3, 1.0),
            fontsize=14,            # Font più grande
            prop={'weight':'bold', 'size':14}, # Opzionale: per renderla grassetto
            frameon=True)


        axt1.set_ylabel('dB', fontsize = 12,fontweight='bold')
        axt1.set_xlabel('DOY', fontsize = 12,fontweight='bold')

        axt1SSM.spines['right'].set_position(('outward', 60))
        axt2VWC.spines['right'].set_position(('outward', 60))

        assi = [axt1, axt1tw, axt2, axt1SSM, axt2VWC, axt2HHVV]
        for ax in assi:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)
        fig1.suptitle(f'{crop} {field} {angle}° banda C', fontsize = 18,fontweight='bold')
        fig1.savefig(f'{dir_out}sigma_{crop}_{field}_{angle}_C.png', dpi = 300)


        # plot  banda L
        fig2, ax2 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax2.flatten()
        axt1tw = axt1.twinx()
        axt1tw.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
        axt1tw.set_ylabel('[mm]', fontsize = 12,fontweight='bold',color = 'turquoise')
        axt1SSM = axt1.twinx()
        l5, = axt1SSM.plot(SSM_gm_df['DOY'].values,SSM_gm_df['0_5_cm'].values, linewidth=2, marker='s',color = 'b', label=r"$SSM$")
        axt1SSM.set_ylabel('[SSM]', fontsize = 12,fontweight='bold',color = 'b')
        l1, = axt1.plot(sigma0_L_gm_df['DOY'].values, sigma0_L_gm_df['VV_dB'].values, linewidth=3, marker='s', color='r',label=r"$\sigma_{VV}$")
        l2, = axt1.plot(sigma0_L_gm_df['DOY'].values, sigma0_L_gm_df['HH_dB'].values, linewidth=3, marker='s', color='c',label=r"$\sigma_{HH}$")
        l3, = axt1.plot(sigma0_L_gm_df['DOY'].values, sigma0_L_gm_df['VH_dB'].values, linewidth=3, marker='s', color='magenta',label=r"$\sigma_{VH}$")
        l4, = axt2.plot(sigma0_L_gm_df['DOY'].values, VH_VV_L, linewidth=3, marker='s',color = 'k', label=r"$\sigma_{VH}/\sigma_{VV}$")
        axt2HHVV = axt2.twinx()
        l7, = axt2HHVV.plot(sigma0_L_gm_df['DOY'].values, HH_VV_L, linewidth=3, marker='s',color = 'saddlebrown', label=r"$\sigma_{HH}/\sigma_{VV}$")
        axt2HHVV.set_ylabel('HH/VV', fontsize = 16,fontweight='bold', color = 'saddlebrown')
        axt2.set_ylabel('VH/VV', fontsize = 16,fontweight='bold', color = 'k')
        axt2VWC = axt2.twinx()
        l6, = axt2VWC.plot(VWC_gm_df['DOY'].values, VWC_gm_df['VWC'].values, linewidth=3, marker='s',color = 'g', label=r"$VWC$")
        axt2VWC.set_ylabel('[VWC]', fontsize = 16,fontweight='bold', color = 'g')

        handles = [l1, l2, l3, l4, l5, l6, l7]
        labels = [h.get_label() for h in handles]


        axt1.legend(handles, labels,
            loc='upper right',
            bbox_to_anchor=(1.3, 1.0),
            fontsize=14,            # Font più grande
            prop={'weight':'bold', 'size':14}, # Opzionale: per renderla grassetto
            frameon=True)


        axt1.set_ylabel('dB', fontsize = 16,fontweight='bold')
        axt1.set_xlabel('DOY', fontsize = 16,fontweight='bold')

        axt1SSM.spines['right'].set_position(('outward', 60))
        axt2VWC.spines['right'].set_position(('outward', 60))
        assi = [axt1, axt1tw, axt2, axt1SSM, axt2VWC, axt2HHVV]
        for ax in assi:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)
        fig2.suptitle(f'{crop} {field} {angle}° banda L', fontsize = 18,fontweight='bold')
        fig2.savefig(f'{dir_out}sigma_{crop}_{field}_{angle}_L.png', dpi = 300)












