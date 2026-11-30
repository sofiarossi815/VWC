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
    VWC_map = np.log10(1/tau)/(bb_pp * 1/np.cos(theta))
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

def wcm_veg(x_data, A, C):
    vwc, theta_rad = x_data
    # Formula: A * VWC * cos(theta) * (1 - exp(-2 * C * VWC * sec(theta)))
    # Nota: sec(theta) = 1/cos(theta)
    term_att = 1 - np.exp(-2 * C * vwc / np.cos(theta_rad))
    sigma0_lin = A * vwc * np.cos(theta_rad) * term_att
    return sigma0_lin

############################################
# -------------- PARAMETERS ----------------
############################################
band = 'C'
pol = 'VV'
label_run = 'N_4'

target_crops = ['rape', 'beet', 'barley']
target_fields = ['140','101','110','102','460', '222']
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


global_C_df = pd.DataFrame()
global_C_smooth_df = pd.DataFrame()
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


        sa = 0.68
        ca = 0.07

        merged_df_C = reduce(lambda left, right: pd.merge_asof(left, right, on='DOY', direction='nearest', tolerance=1),[sigma0_C_gm_df,VWC_gm_df,SSM_gm_df])
        merged_df_L = reduce(lambda left, right: pd.merge_asof(left, right, on='DOY', direction='nearest', tolerance=1),[sigma0_L_gm_df,VWC_gm_df,SSM_gm_df])



        # Smoothing dei valori di sigma0 su N date
        days_wind = "20D"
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
        global_C_df = pd.concat([global_C_df,merged_df_C])
        global_C_smooth_df = pd.concat([global_C_smooth_df,merged_df_C_smooth])


        ####################################################
        # ---------- A and C parameter estimate ------------
        ####################################################

        # Salviamo l'angolo nel DataFrame prima di filtrare
        merged_df_C['inc_angle_rad'] = angle_rad
        merged_df_C_smooth['inc_angle_rad'] = angle_rad

        # --- 1. Calibrazione su dati RAW (Non Smoothed) ---
        df_raw_fit = merged_df_C.dropna(subset=['VWC']).copy()
        df_raw_fit = df_raw_fit[df_raw_fit['VWC'] > 3]

        if not df_raw_fit.empty:
            VWC_raw = df_raw_fit['VWC'].values
            angles_raw = df_raw_fit['inc_angle_rad'].values
            sig0_raw_lin = dB2lin(df_raw_fit['VH_dB'].values) # <--- Corretto qui

            popt_raw, _ = curve_fit(wcm_veg, (VWC_raw, angles_raw), sig0_raw_lin,
                                    p0=[0.01, 0.1], bounds=(0, [1, 8]), method='trf')
            A_raw, C_raw = popt_raw
            print(f"Campo {field} RAW - A: {A_raw:.6f}, C: {C_raw:.6f}")

            # Plot Raw
            fig1, ax1 = plt.subplots(figsize=(8, 6))
            ax1.scatter(VWC_raw, sig0_raw_lin, alpha=0.5, label='Osservazioni VH (Raw)')
            VWC_range = np.linspace(VWC_raw.min(), VWC_raw.max(), 100)
            ax1.plot(VWC_range, wcm_veg((VWC_range, angle_rad), *popt_raw), 'r-', lw=2, label='Fit Raw')
            ax1.set_title(f'Calibrazione WCM {crop} {field} {angle}° - RAW')
            ax1.set_xlabel('VWC [kg/m²]')
            ax1.set_ylabel('Sigma0 VH [lineare]')
            ax1.legend()

        # --- 2. Calibrazione su dati SMOOTHED ---
        df_smooth_fit = merged_df_C_smooth.dropna(subset=['VWC']).copy()
        df_smooth_fit = df_smooth_fit[df_smooth_fit['VWC'] > 2]

        if not df_smooth_fit.empty:
            VWC_sm = df_smooth_fit['VWC'].values
            angles_sm = df_smooth_fit['inc_angle_rad'].values
            sig0_sm_lin = dB2lin(df_smooth_fit['VH_dB'].values)

            popt_sm, _ = curve_fit(wcm_veg, (VWC_sm, angles_sm), sig0_sm_lin,
                                   p0=[0.01, 0.1], bounds=(0, [1, 8]), method='trf')
            A_sm, C_sm = popt_sm
            print(f"Campo {field} SMOOTH - A: {A_sm:.6f}, C: {C_sm:.6f}")

            # Plot Smooth
            fig2, ax2 = plt.subplots(figsize=(8, 6))
            ax2.scatter(VWC_sm, sig0_sm_lin, alpha=0.5, color='green', label='Osservazioni VH (Smooth)')
            VWC_range_sm = np.linspace(VWC_sm.min(), VWC_sm.max(), 100)
            ax2.plot(VWC_range_sm, wcm_veg((VWC_range_sm, angle_rad), *popt_sm), 'g-', lw=2, label='Fit Smooth')
            ax2.set_title(f'Calibrazione WCM {crop} {field} {angle}° - SMOOTH')
            ax2.set_xlabel('VWC [kg/m²]')
            ax2.set_ylabel('Sigma0 VH [lineare]')
            ax2.legend()

        # Concatenazione per il dataset globale (usiamo i dati raw o smooth a scelta, qui RAW)
        global_C_df = pd.concat([global_C_df, df_raw_fit])
plt.show()
# -----------------------------------------------------------
# CALIBRAZIONE GLOBALE (Fuori dai loop)
# -----------------------------------------------------------

# 1. Pulizia rigorosa: eliminiamo ogni riga che contenga NaN nelle colonne necessarie
cols_needed = ['VWC', 'inc_angle_rad', 'VH_dB']
global_C_df_clean = global_C_df.dropna(subset=cols_needed).copy()

# 2. Controllo Infini (a volte dB2lin può generare problemi se i dati sono corrotti)
global_C_df_clean = global_C_df_clean[np.isfinite(global_C_df_clean[cols_needed]).all(axis=1)]

if not global_C_df_clean.empty and len(global_C_df_clean) > 4:
    VWC_glob = global_C_df_clean['VWC'].values
    angle_glob = global_C_df_clean['inc_angle_rad'].values
    sig0_glob_lin = dB2lin(global_C_df_clean['VH_dB'].values)

    try:
        popt_g, _ = curve_fit(wcm_veg, (VWC_glob, angle_glob), sig0_glob_lin,
                              p0=[0.01, 0.1],
                              bounds=(0, [1, 2]),
                              method='trf')

        A_g, C_g = popt_g
        print(f"\nPARAMETRI GLOBALI OTTIMALI: A = {A_g:.6f}, C = {C_g:.6f}")
        fig_g, ax_g = plt.subplots(figsize=(8, 6))
        ax_g.scatter(VWC_glob, sig0_glob_lin, alpha=0.4, label='Dati Globali VH')

        # Per il plot globale usiamo l'angolo medio del dataset per la curva teorica
        VWC_range_g = np.linspace(VWC_glob.min(), VWC_glob.max(), 100)
        ax_g.plot(VWC_range_g, wcm_veg((VWC_range_g, np.mean(angle_glob)), *popt_g),
              'r-', lw=3, label=f'Global Fit (A={A_g:.4f}, C={C_g:.4f})')

        ax_g.set_xlabel('VWC [kg/m²]')
        ax_g.set_ylabel('Sigma0 VH [lineare]')
        ax_g.set_title('Calibrazione WCM Globale (Multi-Campo)')
        plt.legend()


    except Exception as e:
        print(f"Errore durante il fit globale: {e}")
else:
    print("Dataset globale vuoto o insufficiente dopo la pulizia dei NaN/Infs.")

plt.show()
