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

def double_logistic(t, v_base, v_amp, m1, t1, m2, t2):
    growth = 1 / (1 + np.exp(-m1 * (t - t1)))
    senescence = 1 / (1 + np.exp(-m2 * (t - t2)))
    return v_base + v_amp * (growth - senescence)

def double_logistic_fitting(df, col_doy, col_insitu, col_radar,
                                 p0_init=[0.2, 4.0, 0.1, 109, 0.1, 214],
                                 limiti_inf=[0.0, 0.1, 0.01, 100, 0.01, 190],
                                 limiti_sup=[2.0, 8.0, 0.3, 160, 0.3, 214],
                                 plot=True, save_path=None, title_suffix=""):

    doy = df[col_doy].values
    vwc_insitu = df[col_insitu].values
    vwc_radar = df[col_radar].values


    popt_insitu, _ = curve_fit(
        double_logistic, doy, vwc_insitu,
        p0=p0_init,
        bounds=(limiti_inf, limiti_sup)
    )

    v_base_in, v_amp_in, m1_in, t1_in, m2_in, t2_in = popt_insitu
    mask_radar_valida = (vwc_radar >= 0) & (vwc_radar < 10)
    doy_radar_pulito = doy[mask_radar_valida]
    vwc_radar_pulito = vwc_radar[mask_radar_valida]
    limiti_inf_radar = [
        0.0,              # Forza il valore di base a non scendere sotto lo zero
        0.1,              # Ampiezza minima
        0.01,             # m1 minimo
        50.0,             # t1 minimo
        m2_in * 0.95,     # BLOCCA m2 (tolleranza 5%)
        t2_in - 5.0       # BLOCCA t2 (tolleranza 5 giorni)
    ]

    limiti_sup_radar = [
        # 3. CORRETTO: Evita conflitti se v_base_in > 0.1
        max(0.2, v_base_in * 1.5),
        10.0,             # Ampiezza massima
        0.5,              # m1 massimo
        200.0,            # t1 massimo
        m2_in * 1.05,     # BLOCCA m2
        t2_in + 5.0       # BLOCCA t2
    ]

    # Fitting Radar
    popt_radar, _ = curve_fit(
        double_logistic, doy_radar_pulito, vwc_radar_pulito,
        p0=popt_insitu,
        bounds=(limiti_inf_radar, limiti_sup_radar),
        loss='soft_l1', f_scale=0.5)


    '''popt_radar, _ = curve_fit(
        double_logistic, doy_radar_pulito, vwc_radar_pulito,
        p0=popt_insitu,
        bounds=(limiti_inf, limiti_sup),
        loss='soft_l1', f_scale=0.5
    )'''


    curva_insitu = double_logistic(doy, *popt_insitu)
    curva_radar_corretta = double_logistic(doy, *popt_radar)


    if plot:
        fig, ax = plt.subplots(figsize=(12, 7))

        ax.plot(doy, vwc_insitu, 'go', label="Dati In Situ (Reali)", alpha=0.6)
        ax.plot(doy, vwc_radar, 'bs', label=f"Stima Radar ({col_radar})", alpha=0.4)

        ax.plot(doy, curva_insitu, 'g-', linewidth=3, label="Modello In Situ")
        ax.plot(doy, curva_radar_corretta, 'b-', linewidth=3, label="Modello Radar Corretto")

        ax.set_xlabel('DOY', fontweight='bold', fontsize=12)
        ax.set_ylabel('VWC [kg/m^2]', fontweight='bold', fontsize=12)
        ax.set_title(f'Doppia Logistica VWC {title_suffix}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)

        if save_path:
            fig.savefig(save_path, dpi=300)
            plt.close(fig) # Chiude la figura per liberare memoria se se ne generano molte
        else:
            plt.show()

    return popt_insitu, popt_radar, curva_radar_corretta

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
band = 'C'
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

        x_VWC_VV_L, y_VWC_VV_L, stats_text_VWC_VV_L = calc_stats_std(merged_df_L['VWC'].values,VWC_VV_L)
        x_VWC_HH_L, y_VWC_HH_L, stats_text_VWC_HH_L = calc_stats_std(merged_df_L['VWC'].values,VWC_HH_L)

        fig3, ax3 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax3.flatten()

        # Banda C
        axt1.plot(merged_df_C['DOY'].values,VWC_VV_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_C})")
        #axt1.plot(merged_df_C['DOY'].values,VWC_HH_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_C})")
        axt1.plot(merged_df_C['DOY'].values, merged_df_C['VWC'].values, linewidth=3, marker='s', label=r"$in situ VWC$")
        axt1.legend()
        axt1.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt1.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_title('C-band',fontsize = 12,fontweight='bold')

        # Banda L
        axt2.plot(merged_df_L['DOY'].values,VWC_VV_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_L})")
        #axt2.plot(merged_df_L['DOY'].values,VWC_HH_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_L})")
        axt2.plot(merged_df_L['DOY'].values, merged_df_L['VWC'].values, linewidth=3, marker='s', label=r"$in situ VWC$")
        axt2.legend()
        axt2.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt2.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_title('L-band',fontsize = 12,fontweight='bold')
        fig3.suptitle(f'VWC with in situ data {crop} {field} {angle}°', fontsize = 18,fontweight='bold')
        fig3.savefig(f'{dir_out}VWC_insitu_{crop}_{field}_{angle}.png', dpi = 300)


        # Scatter plot con regressione lineare
        fig4, ax4 = plt.subplots(2,2,figsize=(16,16), layout='constrained')
        axt1, axt2, axt3, axt4 = ax4.flatten()
        # Banda C VV
        axt1.scatter(merged_df_C['VWC'].values,VWC_VV_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_C})")
        axt1.plot(x_VWC_VV_C, y_VWC_VV_C, linewidth=3)
        axt1.legend()
        axt1.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_title('Band C VV',fontsize = 12,fontweight='bold')
        axt1.text(0.05, 0.95, stats_text_VWC_VV_C, transform=axt1.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda C HH
        axt2.scatter(merged_df_C['VWC'].values,VWC_HH_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_C})")
        axt2.plot(x_VWC_HH_C, y_VWC_HH_C, linewidth=3)
        axt2.legend()
        axt2.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_title('Band C HH',fontsize = 12,fontweight='bold')
        axt2.text(0.05, 0.95, stats_text_VWC_HH_C, transform=axt2.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda L VV
        axt3.scatter(merged_df_L['VWC'].values,VWC_VV_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_L})")
        axt3.plot(x_VWC_VV_L, y_VWC_VV_L, linewidth=3)
        axt3.legend()
        axt3.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt3.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt3.set_title('Band L VV',fontsize = 12,fontweight='bold')
        axt3.text(0.05, 0.95, stats_text_VWC_VV_L, transform=axt3.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda L HH
        axt4.scatter(merged_df_L['VWC'].values,VWC_HH_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_L})")
        axt4.plot(x_VWC_HH_L, y_VWC_HH_L, linewidth=3)
        axt4.legend()
        axt4.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt4.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt4.set_title('Band L HH',fontsize = 12,fontweight='bold')
        axt4.text(0.05, 0.95, stats_text_VWC_HH_L, transform=axt4.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        fig4.suptitle(f'VWC with in situ data {crop} {field} {angle}°', fontsize = 18,fontweight='bold')

        fig4.savefig(f'{dir_out}scatter_VWC_insitu_{crop}_{field}_{angle}.png', dpi = 300)


        ##########################################################################
        #-------- TEST VWC in situ data fitting a double logistic function -------
        ##########################################################################

        '''res_VWC_df = pd.DataFrame({'DOY':merged_df_C['DOY'].values,'VWC_VV_C':VWC_VV_C,'VWC_HH_C':VWC_HH_C,'VWC_VV_L':VWC_VV_L,'VWC_HH_L':VWC_HH_L,'VWC':merged_df_C['VWC'].values})

        p0_generico = [0.2, 4.0, 0.1, 109, 0.1, 214]
        popt_insitu, _ = curve_fit(double_logistic, res_VWC_df['DOY'].values, res_VWC_df['VWC'].values, p0=p0_generico)
        #popt_radar, _ = curve_fit(double_logistic, res_VWC_df['DOY'].values, res_VWC_df['VWC_VV_C'].values, p0=popt_insitu)
        mask_radar_valida = (res_VWC_df['VWC_VV_C'].values >= 0) & (res_VWC_df['VWC_VV_C'].values < 10)

        # Applichiamo la maschera sia all'asse X (DOY) che all'asse Y (VWC)
        doy_radar_pulito = res_VWC_df['DOY'].values[mask_radar_valida]
        vwc_radar_pulito = res_VWC_df['VWC_VV_C'].values[mask_radar_valida]

        # Analisi per la banda C (VV)
        p_in, p_rad_vv_c, curva_vv_c = double_logistic_fitting(
            df=res_VWC_df,
            col_doy = 'DOY',
            col_insitu = 'VWC',
            col_radar='VWC_VV_C',
            save_path=f'{dir_out}DL_VWC_{crop}_{field}_{angle}_VV_C.png',
            title_suffix=f"- {crop} {field} {angle} Banda C VV")

        # Analisi per la banda C (HH)
        p_in, p_rad_hh_c, curva_hh_c = double_logistic_fitting(
            df=res_VWC_df,
            col_doy = 'DOY',
            col_insitu = 'VWC',
            col_radar='VWC_HH_C',
            save_path=f'{dir_out}DL_VWC_{crop}_{field}_{angle}_HH_C.png',
            title_suffix=f"- {crop} {field} {angle} Banda C HH")

        # Analisi per la banda L (VV)
        p_in, p_rad_vv_L, curva_vv_L = double_logistic_fitting(
            df=res_VWC_df,
            col_doy = 'DOY',
            col_insitu = 'VWC',
            col_radar='VWC_VV_L',
            save_path=f'{dir_out}DL_VWC_{crop}_{field}_{angle}_VV_L.png',
            title_suffix=f"- {crop} {field} {angle} Banda L VV")

        # Analisi per la banda L (HH)
        p_in, p_rad_hh_l, curva_hh_l = double_logistic_fitting(
            df=res_VWC_df,
            col_doy = 'DOY',
            col_insitu = 'VWC',
            col_radar='VWC_HH_L',
            save_path=f'{dir_out}DL_VWC_{crop}_{field}_{angle}_HH_L.png',
            title_suffix=f"- {crop} {field} {angle} Banda L HH")'''

        #########################################################
        #-------- TEST VWC in situ data smoothing the VWC -------
        #########################################################
        N_VWC = 2 # Dimensione della finestra su cui mediamo i valori di VWC
        res_VWC_df = pd.DataFrame({'DOY':merged_df_C['DOY'].values,'VWC_VV_C':VWC_VV_C,'VWC_HH_C':VWC_HH_C,'VWC_VV_L':VWC_VV_L,'VWC_HH_L':VWC_HH_L})
        indexer_VWC = pd.api.indexers.FixedForwardWindowIndexer(window_size=N_VWC)
        res_VWC_df_smooth = res_VWC_df.copy()
        res_VWC_df_smooth[['VWC_VV_C','VWC_HH_C','VWC_VV_L','VWC_HH_L']] = res_VWC_df[['VWC_VV_C','VWC_HH_C','VWC_VV_L','VWC_HH_L']].rolling(window=indexer_VWC, min_periods=1).mean()

        # Regressione sui valori con smoothing
        x_VWC_VV_C, y_VWC_VV_C, stats_text_VWC_VV_C = calc_stats_std(merged_df_C['VWC'].values,res_VWC_df_smooth['VWC_VV_C'].values)
        x_VWC_HH_C, y_VWC_HH_C, stats_text_VWC_HH_C = calc_stats_std(merged_df_C['VWC'].values,res_VWC_df_smooth['VWC_HH_C'].values)

        x_VWC_VV_L, y_VWC_VV_L, stats_text_VWC_VV_L = calc_stats_std(merged_df_L['VWC'].values,res_VWC_df_smooth['VWC_VV_L'].values)
        x_VWC_HH_L, y_VWC_HH_L, stats_text_VWC_HH_L = calc_stats_std(merged_df_L['VWC'].values,res_VWC_df_smooth['VWC_HH_L'].values)


        fig8, ax8 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax8.flatten()

        # Banda C
        axt1.plot(merged_df_C['DOY'].values,res_VWC_df_smooth['VWC_VV_C'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_C})")
        #axt1.plot(merged_df_C['DOY'].values,res_VWC_df_smooth['VWC_HH_C'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_C})")
        axt1.plot(merged_df_C['DOY'].values, merged_df_C['VWC'].values, linewidth=3, marker='s', label=r"$in situ VWC$")
        axt1.legend()
        axt1.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt1.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_title('C-band',fontsize = 12,fontweight='bold')

        # Banda L
        axt2.plot(merged_df_L['DOY'].values,res_VWC_df_smooth['VWC_VV_L'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_L})")
        #axt2.plot(merged_df_L['DOY'].values,res_VWC_df_smooth['VWC_HH_L'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_L})")
        axt2.plot(merged_df_L['DOY'].values, merged_df_L['VWC'].values, linewidth=3, marker='s', label=r"$in situ VWC$")
        axt2.legend()
        axt2.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt2.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_title('L-band',fontsize = 12,fontweight='bold')
        fig8.suptitle(f'VWC smoothed with in situ data {crop} {field} {angle}°  N = {N_VWC}', fontsize = 18,fontweight='bold')
        fig8.savefig(f'{dir_out}VWC_output_smooth_insitu_{crop}_{field}_{angle}.png', dpi = 300)

        # Scatter plot con regressione lineare
        fig9, ax9 = plt.subplots(2,2,figsize=(16,16), layout='constrained')
        axt1, axt2, axt3, axt4 = ax9.flatten()
        # Banda C VV
        axt1.scatter(merged_df_C['VWC'].values,res_VWC_df_smooth['VWC_VV_C'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_C})")
        axt1.plot(x_VWC_VV_C, y_VWC_VV_C, linewidth=3)
        axt1.legend()
        axt1.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_title('Band C VV',fontsize = 12,fontweight='bold')
        axt1.text(0.05, 0.95, stats_text_VWC_VV_C, transform=axt1.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda C HH
        axt2.scatter(merged_df_C['VWC'].values,res_VWC_df_smooth['VWC_HH_C'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_C})")
        axt2.plot(x_VWC_HH_C, y_VWC_HH_C, linewidth=3)
        axt2.legend()
        axt2.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_title('Band C HH',fontsize = 12,fontweight='bold')
        axt2.text(0.05, 0.95, stats_text_VWC_HH_C, transform=axt2.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda L VV
        axt3.scatter(merged_df_L['VWC'].values,res_VWC_df_smooth['VWC_VV_L'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_L})")
        axt3.plot(x_VWC_VV_L, y_VWC_VV_L, linewidth=3)
        axt3.legend()
        axt3.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt3.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt3.set_title('Band L VV',fontsize = 12,fontweight='bold')
        axt3.text(0.05, 0.95, stats_text_VWC_VV_L, transform=axt3.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda L HH
        axt4.scatter(merged_df_L['VWC'].values,res_VWC_df_smooth['VWC_HH_L'].values, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_L})")
        axt4.plot(x_VWC_HH_L, y_VWC_HH_L, linewidth=3)
        axt4.legend()
        axt4.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt4.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt4.set_title('Band L HH',fontsize = 12,fontweight='bold')
        axt4.text(0.05, 0.95, stats_text_VWC_HH_L, transform=axt4.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        fig9.suptitle(f'VWC with in situ data {crop} {field} {angle}° N = {N_VWC}', fontsize = 18,fontweight='bold')

        fig9.savefig(f'{dir_out}scatter_VWC_insitu_output_smooth_{crop}_{field}_{angle}.png', dpi = 300)



        #########################################################
        #-------- TEST VWC in situ data sigma0 smoothing --------
        #########################################################

        N = 3 # Dimensione della finestra su cui calcoliamo la media

        # Smoothing dei valori di sigma0 su N date
        indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=N)
        merged_df_C = merged_df_C.reset_index(drop=True)
        merged_df_L = merged_df_L.reset_index(drop=True)
        merged_df_C['date'] = pd.to_datetime(merged_df_C['DOY'], unit='D', origin='2006-04-19')
        merged_df_C = merged_df_C.set_index('date')
        merged_df_L['date'] = pd.to_datetime(merged_df_L['DOY'], unit='D', origin='2006-04-19')
        merged_df_L = merged_df_L.set_index('date')
        merged_df_C_smooth = merged_df_C.copy()
        merged_df_L_smooth = merged_df_L.copy()
        #merged_df_C_smooth[['VV_dB','HH_dB','VH_dB','0_5_cm']] = merged_df_C[['VV_dB','HH_dB','VH_dB','0_5_cm']].rolling(window=indexer, min_periods=1).mean()
        #merged_df_L_smooth[['VV_dB','HH_dB','VH_dB','0_5_cm']] = merged_df_L[['VV_dB','HH_dB','VH_dB','0_5_cm']].rolling(window=indexer, min_periods=1).mean()
        #Smoothing adattivo nel tempo
        day_wind = '15D'
        cols = ['VV_dB','HH_dB','VH_dB']
        merged_df_C_smooth[cols] = forward_smoothing_temporal(merged_df_C, cols, window_days=day_wind)
        merged_df_L_smooth[cols] = forward_smoothing_temporal(merged_df_L, cols, window_days=day_wind)
        print(merged_df_C_smooth)



        ## -------------- Plot dei valori a cui si è applicato lo smoothing -----------------
        VH_VV_C = dB2lin(merged_df_C_smooth['VH_dB'].values)/dB2lin(merged_df_C_smooth['VV_dB'].values)
        VH_VV_L = dB2lin(merged_df_L_smooth['VH_dB'].values)/dB2lin(merged_df_L_smooth['VV_dB'].values)
        HH_VV_C = dB2lin(merged_df_C_smooth['HH_dB'].values)/dB2lin(merged_df_C_smooth['VV_dB'].values)
        HH_VV_L = dB2lin(merged_df_L_smooth['HH_dB'].values)/dB2lin(merged_df_L_smooth['VV_dB'].values)

        # plot  banda C
        fig1, ax1 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax1.flatten()
        axt1tw = axt1.twinx()
        axt1tw.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
        axt1tw.set_ylabel('[mm]', fontsize = 12,fontweight='bold',color = 'turquoise')
        axt1SSM = axt1.twinx()
        l5, = axt1SSM.plot(merged_df_C_smooth['DOY'].values,merged_df_C_smooth['0_5_cm'].values, linewidth=2, marker='s',color = 'b', label=r"$SSM$")
        axt1SSM.set_ylabel('[SSM]', fontsize = 12,fontweight='bold',color = 'b')
        l1, = axt1.plot(merged_df_C_smooth['DOY'].values, merged_df_C_smooth['VV_dB'].values, linewidth=3, marker='s', color='r',label=r"$\sigma_{VV}$")
        l2, = axt1.plot(merged_df_C_smooth['DOY'].values, merged_df_C_smooth['HH_dB'].values, linewidth=3, marker='s', color='c',label=r"$\sigma_{HH}$")
        l3, = axt1.plot(merged_df_C_smooth['DOY'].values, merged_df_C_smooth['VH_dB'].values, linewidth=3, marker='s', color='magenta',label=r"$\sigma_{VH}$")
        l4, = axt2.plot(merged_df_C_smooth['DOY'].values, VH_VV_C, linewidth=3, marker='s',color = 'k', label=r"$\sigma_{VH}/\sigma_{VV}$")
        axt2HHVV = axt2.twinx()
        l7, = axt2HHVV.plot(merged_df_C_smooth['DOY'].values, HH_VV_C, linewidth=3, marker='s',color = 'saddlebrown', label=r"$\sigma_{HH}/\sigma_{VV}$")
        axt2HHVV.set_ylabel('HH/VV', fontsize = 12,fontweight='bold', color = 'saddlebrown')
        axt2.set_ylabel('VH/VV', fontsize = 12,fontweight='bold', color = 'k')
        axt2VWC = axt2.twinx()
        l6, = axt2VWC.plot(merged_df_C_smooth['DOY'].values, merged_df_C_smooth['VWC'].values, linewidth=3, marker='s',color = 'g', label=r"$VWC$")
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
        fig1.suptitle(f'{crop} {field} {angle}° banda C N = {N}', fontsize = 18,fontweight='bold')
        fig1.savefig(f'{dir_out}sigma_smooth_{crop}_{field}_{angle}_C.png', dpi = 300)


        # plot  banda L
        fig2, ax2 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax2.flatten()
        axt1tw = axt1.twinx()
        axt1tw.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
        axt1tw.set_ylabel('[mm]', fontsize = 12,fontweight='bold',color = 'turquoise')
        axt1SSM = axt1.twinx()
        l5, = axt1SSM.plot(merged_df_L_smooth['DOY'].values,merged_df_L_smooth['0_5_cm'].values, linewidth=2, marker='s',color = 'b', label=r"$SSM$")
        axt1SSM.set_ylabel('[SSM]', fontsize = 12,fontweight='bold',color = 'b')
        l1, = axt1.plot(merged_df_L_smooth['DOY'].values, merged_df_L_smooth['VV_dB'].values, linewidth=3, marker='s', color='r',label=r"$\sigma_{VV}$")
        l2, = axt1.plot(merged_df_L_smooth['DOY'].values, merged_df_L_smooth['HH_dB'].values, linewidth=3, marker='s', color='c',label=r"$\sigma_{HH}$")
        l3, = axt1.plot(merged_df_L_smooth['DOY'].values, merged_df_L_smooth['VH_dB'].values, linewidth=3, marker='s', color='magenta',label=r"$\sigma_{VH}$")
        l4, = axt2.plot(merged_df_L_smooth['DOY'].values, VH_VV_L, linewidth=3, marker='s',color = 'k', label=r"$\sigma_{VH}/\sigma_{VV}$")
        axt2HHVV = axt2.twinx()
        l7, = axt2HHVV.plot(merged_df_L_smooth['DOY'].values, HH_VV_L, linewidth=3, marker='s',color = 'saddlebrown', label=r"$\sigma_{HH}/\sigma_{VV}$")
        axt2HHVV.set_ylabel('HH/VV', fontsize = 12,fontweight='bold', color = 'saddlebrown')
        axt2.set_ylabel('VH/VV', fontsize = 12,fontweight='bold', color = 'k')
        axt2VWC = axt2.twinx()
        l6, = axt2VWC.plot(merged_df_L_smooth['DOY'].values, merged_df_L_smooth['VWC'].values, linewidth=3, marker='s',color = 'g', label=r"$VWC$")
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
        fig2.suptitle(f'{crop} {field} {angle}° banda L  N = {N}', fontsize = 18,fontweight='bold')
        fig2.savefig(f'{dir_out}sigma_smooth_{crop}_{field}_{angle}_L.png', dpi = 300)



        #---------- plot to check the correlation between 1/sigma and the VWC ---------------
        mask = ~np.isnan(merged_df_C_smooth['VWC'].values)

        '''corr_C_VV = np.corrcoef(1/dB2lin(merged_df_C_smooth['VV_dB'].iloc[mask]),merged_df_C_smooth['VWC'].iloc[mask])[0,1]
        corr_C_HH = np.corrcoef(1/dB2lin(merged_df_C_smooth['HH_dB'].iloc[mask]),merged_df_C_smooth['VWC'].iloc[mask])[0,1]
        corr_L_VV = np.corrcoef(1/dB2lin(merged_df_L_smooth['VV_dB'].iloc[mask]),merged_df_L_smooth['VWC'].iloc[mask])[0,1]
        corr_L_HH = np.corrcoef(1/dB2lin(merged_df_L_smooth['HH_dB'].iloc[mask]),merged_df_L_smooth['VWC'].iloc[mask])[0,1]'''
        corr_C_VV_SSM = np.corrcoef(dB2lin(merged_df_C['VV_dB'].iloc[mask]),merged_df_C['0_5_cm'].iloc[mask])[0,1]
        corr_C_HH_SSM = np.corrcoef(dB2lin(merged_df_C['HH_dB'].iloc[mask]),merged_df_C['0_5_cm'].iloc[mask])[0,1]
        corr_L_VV_SSM = np.corrcoef(dB2lin(merged_df_L['VV_dB'].iloc[mask]),merged_df_L['0_5_cm'].iloc[mask])[0,1]
        corr_L_HH_SSM = np.corrcoef(dB2lin(merged_df_L['HH_dB'].iloc[mask]),merged_df_L['0_5_cm'].iloc[mask])[0,1]

        corr_C_VV = np.corrcoef(1/dB2lin(merged_df_C_smooth['VV_dB'].iloc[mask]),merged_df_C_smooth['VWC'].iloc[mask])[0,1]
        corr_C_HH = np.corrcoef(1/dB2lin(merged_df_C_smooth['HH_dB'].iloc[mask]),merged_df_C_smooth['VWC'].iloc[mask])[0,1]
        corr_L_VV = np.corrcoef(1/dB2lin(merged_df_L_smooth['VV_dB'].iloc[mask]),merged_df_L_smooth['VWC'].iloc[mask])[0,1]
        corr_L_HH = np.corrcoef(1/dB2lin(merged_df_L_smooth['HH_dB'].iloc[mask]),merged_df_L_smooth['VWC'].iloc[mask])[0,1]
        corr_C_VH = np.corrcoef(dB2lin(merged_df_C_smooth['VH_dB'].iloc[mask]),merged_df_C_smooth['VWC'].iloc[mask])[0,1]
        corr_L_VH = np.corrcoef(dB2lin(merged_df_L_smooth['VH_dB'].iloc[mask]),merged_df_L_smooth['VWC'].iloc[mask])[0,1]

        current_results = {'Crop': crop,
                           'Field': field_str,
                           'Angle': angle,
                           # Correlazioni Banda C
                           'R_C_VV_SSM': corr_C_VV_SSM,
                           'R_C_HH_SSM': corr_C_HH_SSM,
                           'R_C_VH_VWC': corr_C_VH,
                           'R_C_1VV_VWC': corr_C_VV,
                           'R_C_1HH_VWC': corr_C_HH,
                           # Correlazioni Banda L
                           'R_L_VV_SSM': corr_L_VV_SSM,
                           'R_L_HH_SSM': corr_L_HH_SSM,
                           'R_L_VH_VWC': corr_L_VH,
                           'R_L_1VV_VWC': corr_L_VV,
                           'R_L_1HH_VWC': corr_L_HH}
        corr_list.append(current_results)

        # plot  banda C
        fig10, ax10 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax10.flatten()
        axt1tw = axt1.twinx()
        axt1tw.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
        axt1tw.set_ylabel('[mm]', fontsize = 12,fontweight='bold',color = 'turquoise')
        axt1SSM = axt1.twinx()
        l5, = axt1SSM.plot(merged_df_C_smooth['DOY'].values,merged_df_C_smooth['0_5_cm'].values, linewidth=2, marker='s',color = 'b', label=r"$SSM$")
        axt1SSM.set_ylabel('[SSM]', fontsize = 12,fontweight='bold',color = 'b')
        l1, = axt1.plot(merged_df_C_smooth['DOY'].values, 1/dB2lin(merged_df_C_smooth['VV_dB'].values), linewidth=3, marker='s', color='r',label=r"$1/\sigma_{VV}$")
        l2, = axt1.plot(merged_df_C_smooth['DOY'].values, 1/dB2lin(merged_df_C_smooth['HH_dB'].values), linewidth=3, marker='s', color='c',label=r"$1/\sigma_{HH}$")
        l3, = axt1.plot(merged_df_C_smooth['DOY'].values, 1/dB2lin(merged_df_C_smooth['VH_dB'].values), linewidth=3, marker='s', color='magenta',label=r"$1/\sigma_{VH}$")
        l4, = axt2.plot(merged_df_C_smooth['DOY'].values, VH_VV_C, linewidth=3, marker='s',color = 'k', label=r"$\sigma_{VH}/\sigma_{VV}$")
        axt2HHVV = axt2.twinx()
        l7, = axt2HHVV.plot(merged_df_C_smooth['DOY'].values, HH_VV_C, linewidth=3, marker='s',color = 'saddlebrown', label=r"$\sigma_{HH}/\sigma_{VV}$")
        axt2HHVV.set_ylabel('HH/VV', fontsize = 12,fontweight='bold', color = 'saddlebrown')
        axt2.set_ylabel('VH/VV', fontsize = 12,fontweight='bold', color = 'k')
        axt2VWC = axt2.twinx()
        l6, = axt2VWC.plot(merged_df_C_smooth['DOY'].values, merged_df_C_smooth['VWC'].values, linewidth=3, marker='s',color = 'g', label=r"$VWC$")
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
        fig10.suptitle(f'{crop} {field} {angle}° banda C D = {day_wind}\nR(1/VV-VWC)={corr_C_VV:.2f} R(1/HH-VWC)={corr_C_HH:.2f} \n\nR(VV-SSM)={corr_C_VV_SSM:.2f} R(HH-SSM)={corr_C_HH_SSM:.2f}\n\nR(VH-VWC)={corr_C_VH:.2f}', fontsize = 18,fontweight='bold')
        fig10.savefig(f'{dir_out}sigma_smooth_correlation_{crop}_{field}_{angle}_C.png', dpi = 300)


        # plot  banda L
        fig11, ax11 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax11.flatten()
        axt1tw = axt1.twinx()
        axt1tw.bar(doy1,prec_df['prec_rate_mm_day'],color = 'turquoise',zorder=0)
        axt1tw.set_ylabel('[mm]', fontsize = 12,fontweight='bold',color = 'turquoise')
        axt1SSM = axt1.twinx()
        l5, = axt1SSM.plot(merged_df_L_smooth['DOY'].values,merged_df_L_smooth['0_5_cm'].values, linewidth=2, marker='s',color = 'b', label=r"$SSM$")
        axt1SSM.set_ylabel('[SSM]', fontsize = 12,fontweight='bold',color = 'b')
        l1, = axt1.plot(merged_df_L_smooth['DOY'].values, 1/dB2lin(merged_df_L_smooth['VV_dB'].values), linewidth=3, marker='s', color='r',label=r"$1/\sigma_{VV}$")
        l2, = axt1.plot(merged_df_L_smooth['DOY'].values, 1/dB2lin(merged_df_L_smooth['HH_dB'].values), linewidth=3, marker='s', color='c',label=r"$1/\sigma_{HH}$")
        l3, = axt1.plot(merged_df_L_smooth['DOY'].values, 1/dB2lin(merged_df_L_smooth['VH_dB'].values), linewidth=3, marker='s', color='magenta',label=r"$1/\sigma_{VH}$")
        l4, = axt2.plot(merged_df_L_smooth['DOY'].values, VH_VV_L, linewidth=3, marker='s',color = 'k', label=r"$\sigma_{VH}/\sigma_{VV}$")
        axt2HHVV = axt2.twinx()
        l7, = axt2HHVV.plot(merged_df_L_smooth['DOY'].values, HH_VV_L, linewidth=3, marker='s',color = 'saddlebrown', label=r"$\sigma_{HH}/\sigma_{VV}$")
        axt2HHVV.set_ylabel('HH/VV', fontsize = 12,fontweight='bold', color = 'saddlebrown')
        axt2.set_ylabel('VH/VV', fontsize = 12,fontweight='bold', color = 'k')
        axt2VWC = axt2.twinx()
        l6, = axt2VWC.plot(merged_df_L_smooth['DOY'].values, merged_df_L_smooth['VWC'].values, linewidth=3, marker='s',color = 'g', label=r"$VWC$")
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
        fig11.suptitle(f'{crop} {field} {angle}° banda L  D = {day_wind}\n\nR(1/VV-VWC)={corr_L_VV:.2f} R(1/HH-VWC)={corr_L_HH:.2f} \n\nR(VV-SSM)={corr_L_VV_SSM:.2f} R(HH-SSM)={corr_L_HH_SSM:.2f}\n\nR(VH-VWC)={corr_L_VH:.2f}', fontsize = 18,fontweight='bold')
        fig11.savefig(f'{dir_out}sigma_smooth_colleration_{crop}_{field}_{angle}_L.png', dpi = 300)







        # -----------------------------------------------------------------------------------

        # Banda C
        alpha2_VV_C = ssm2alpha2_C(merged_df_C_smooth['0_5_cm'].values/100, 'VV', sa, ca, angle_rad)
        alpha2_HH_C = ssm2alpha2_C(merged_df_C_smooth['0_5_cm'].values/100, 'HH', sa, ca, angle_rad)

        rough_VV_C = roughness(dB2lin(merged_df_C['VV_dB'].iloc[0]), alpha2_VV_C[0])
        rough_HH_C = roughness(dB2lin(merged_df_C['HH_dB'].iloc[0]), alpha2_HH_C[0])

        tau_VV_C = tau(dB2lin(merged_df_C_smooth['VV_dB'].values), alpha2_VV_C, rough_VV_C)
        VWC_VV_C = VWC(tau_VV_C, bb_VV_C, angle_rad)
        b_VV_C_est = np.log(1/tau_VV_C)/(merged_df_C_smooth['VWC'].values*(1/np.cos(angle_rad)))

        tau_HH_C = tau(dB2lin(merged_df_C_smooth['HH_dB'].values), alpha2_HH_C, rough_HH_C)
        VWC_HH_C = VWC(tau_HH_C, bb_HH_C, angle_rad)

        x_VWC_VV_C, y_VWC_VV_C, stats_text_VWC_VV_C = calc_stats_std(merged_df_C_smooth['VWC'].values,VWC_VV_C)
        x_VWC_HH_C, y_VWC_HH_C, stats_text_VWC_HH_C = calc_stats_std(merged_df_C_smooth['VWC'].values,VWC_HH_C)

        # Banda L
        alpha2_VV_L = ssm2alpha2_L(merged_df_L_smooth['0_5_cm'].values/100, 'VV', sa, ca, angle_rad)
        alpha2_HH_L = ssm2alpha2_L(merged_df_L_smooth['0_5_cm'].values/100, 'HH', sa, ca, angle_rad)
        rough_VV_L = roughness(dB2lin(merged_df_L['VV_dB'].iloc[0]), alpha2_VV_L[0])
        rough_HH_L = roughness(dB2lin(merged_df_L['HH_dB'].iloc[0]), alpha2_HH_L[0])

        tau_VV_L = tau(dB2lin(merged_df_L_smooth['VV_dB'].values), alpha2_VV_L, rough_VV_L)
        VWC_VV_L = VWC(tau_VV_L, bb_VV_L, angle_rad)

        tau_HH_L = tau(dB2lin(merged_df_L_smooth['HH_dB'].values), alpha2_HH_L, rough_HH_L)
        VWC_HH_L = VWC(tau_HH_L, bb_HH_L, angle_rad)

        x_VWC_VV_L, y_VWC_VV_L, stats_text_VWC_VV_L = calc_stats_std(merged_df_L_smooth['VWC'].values,VWC_VV_L)
        x_VWC_HH_L, y_VWC_HH_L, stats_text_VWC_HH_L = calc_stats_std(merged_df_L_smooth['VWC'].values,VWC_HH_L)

        fig5, ax5 = plt.subplots(1,2,figsize=(20,8), layout='constrained')
        axt1, axt2 = ax5.flatten()

        # Banda C
        axt1.plot(merged_df_C_smooth['DOY'].values,VWC_VV_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_C})")
        axt1.plot(merged_df_C_smooth['DOY'].values,VWC_HH_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_C})")
        axt1.plot(merged_df_C_smooth['DOY'].values, merged_df_C_smooth['VWC'].values, linewidth=3, marker='s', label=r"$in situ VWC$")
        axt1.legend()
        axt1.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt1.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_title('C-band',fontsize = 12,fontweight='bold')

        # Banda L
        axt2.plot(merged_df_L_smooth['DOY'].values,VWC_VV_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_L})")
        axt2.plot(merged_df_L_smooth['DOY'].values,VWC_HH_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_L})")
        axt2.plot(merged_df_L_smooth['DOY'].values, merged_df_L_smooth['VWC'].values, linewidth=3, marker='s', label=r"$in situ VWC$")
        axt2.legend()
        axt2.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt2.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_title('L-band',fontsize = 12,fontweight='bold')
        fig5.suptitle(f'VWC with in situ data {crop} {field} {angle}° D = {day_wind}', fontsize = 18,fontweight='bold')
        fig5.savefig(f'{dir_out}VWC_smooth_insitu_{crop}_{field}_{angle}.png', dpi = 300)


        # Scatter plot con regressione lineare
        fig6, ax6 = plt.subplots(2,2,figsize=(16,16), layout='constrained')
        axt1, axt2, axt3, axt4 = ax6.flatten()
        # Banda C VV
        axt1.scatter(merged_df_C_smooth['VWC'].values,VWC_VV_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_C})")
        axt1.plot(x_VWC_VV_C, y_VWC_VV_C, linewidth=3)
        axt1.legend()
        axt1.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_title('Band C VV',fontsize = 12,fontweight='bold')
        axt1.text(0.05, 0.95, stats_text_VWC_VV_C, transform=axt1.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda C HH
        axt2.scatter(merged_df_C_smooth['VWC'].values,VWC_HH_C, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_C})")
        axt2.plot(x_VWC_HH_C, y_VWC_HH_C, linewidth=3)
        axt2.legend()
        axt2.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_title('Band C HH',fontsize = 12,fontweight='bold')
        axt2.text(0.05, 0.95, stats_text_VWC_HH_C, transform=axt2.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda L VV
        axt3.scatter(merged_df_L_smooth['VWC'].values,VWC_VV_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{VV}}$ ({bb_VV_L})")
        axt3.plot(x_VWC_VV_L, y_VWC_VV_L, linewidth=3)
        axt3.legend()
        axt3.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt3.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt3.set_title('Band L VV',fontsize = 12,fontweight='bold')
        axt3.text(0.05, 0.95, stats_text_VWC_VV_L, transform=axt3.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        # Banda L HH
        axt4.scatter(merged_df_L_smooth['VWC'].values,VWC_HH_L, linewidth=3, marker='s', label=fr"$VWC \sigma_{{HH}}$ ({bb_HH_L})")
        axt4.plot(x_VWC_HH_L, y_VWC_HH_L, linewidth=3)
        axt4.legend()
        axt4.set_xlabel('in situ VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt4.set_ylabel('estimated VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt4.set_title('Band L HH',fontsize = 12,fontweight='bold')
        axt4.text(0.05, 0.95, stats_text_VWC_HH_L, transform=axt4.transAxes, fontsize=11,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        fig6.suptitle(f'VWC with in situ data {crop} {field} {angle}° D = {day_wind}', fontsize = 18,fontweight='bold')

        fig6.savefig(f'{dir_out}scatter_VWC_insitu_smooth_{crop}_{field}_{angle}.png', dpi = 300)


df_corr = pd.DataFrame(corr_list)
df_corr.to_excel(f'{dir_out}corr_table.xlsx')













