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
    stats_text = (f"y = {slope:.2f}x {sign} {abs(intercept):.2f}\n"
                  f"R² = {r2:.2f}\n"
                  f"R = {np.sqrt(r2):.2f}\n"
                  f"RMSE = {rmse:.3f}\n"
                  f"ubRMSE = {ubrmse:.3f}\n"
                  f"Bias abs = {abs_bias:.3f}\n"
                  f"n = {len(x_clean)}\n"
                  f"<y> = {y_mean:.3f}\n"
                  f"<x> = {x_mean:.3f}\n")

    return x_clean, y_clean, x_outliers, y_outliers, x_range, y_pred, stats_text

def double_sigmoid(t, base, amp, t1, t2, k1, k2):
    """
    Funzione matematica della doppia sigmoide per la fenologia.
    """
    growth = 1 / (1 + np.exp(-k1 * (t - t1)))
    senescence = 1 / (1 + np.exp(-k2 * (t - t2)))
    return base + amp * (growth - senescence)

def fit_phenology_sigmoid(df, time_col='DOY', val_col='VWC'):
    """
    Fitta una doppia sigmoide ai dati temporali per estrarre il ciclo fenologico.
    (Versione robusta contro dati anomali)
    """
    # 1. Pulizia e ordinamento
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    # Servono almeno 6 punti validi
    if len(df_clean) < 6:
        print(f"ATTENZIONE: Dati insufficienti per fittare {val_col}")
        return df[val_col]

    t = df_clean[time_col].values
    y = df_clean[val_col].values

    # Pre-filtraggio essenziale: se per caso il VWC iterativo è sceso sotto zero, lo azzeriamo
    # (fisicamente non ha senso un contenuto d'acqua negativo)
    y = np.maximum(y, 0.0)

    y_max = np.max(y)
    y_min = np.min(y)

    # Se la curva è praticamente piatta (o a zero), il fit è inutile e fallirebbe
    if y_max <= 0.01:
        print(f"ATTENZIONE: Valori y troppo bassi o nulli per {val_col}.")
        return df[val_col]

    # 2. Stime Iniziali Intelligenti e SICURE
    base_guess = max(0.01, y_min) # Forza base_guess ad essere > 0
    amp_guess = max(0.1, y_max - base_guess) # Forza amp_guess ad essere > 0

    t1_guess = np.percentile(t, 33)
    t2_guess = np.percentile(t, 66)

    k1_guess, k2_guess = 0.1, 0.1

    p0 = [base_guess, amp_guess, t1_guess, t2_guess, k1_guess, k2_guess]

    # 3. Impostiamo dei limiti FISICAMENTE sensati e infallibili matematicamente
    bounds = (
        # Min bounds: base, amp, t1, t2, k1, k2
        [0.0, 0.0, min(t)-20.0, min(t), 0.001, 0.001],
        # Max bounds: Forziamo y_max a essere almeno 1.0 per evitare conflitti se i dati sono microscopici
        [max(1.0, y_max*1.5), max(1.0, y_max*2.0), max(t), max(t)+20.0, 1.0, 1.0]
    )

    try:
        # 4. Ottimizzazione non lineare
        popt, pcov = curve_fit(double_sigmoid, t, y, p0=p0, bounds=bounds, maxfev=10000)

        df_temp = df.copy()
        df_temp['smoothed'] = double_sigmoid(df_temp[time_col].values, *popt)
        return df_temp['smoothed']

    except ValueError as ve:
        # Cattura l'errore "x0 is infeasible" se i limiti o i dati sono impazziti
        print(f"ATTENZIONE ValueError: {ve}. Fallimento limiti per {val_col}. y_max={y_max:.2f}")
        return df[val_col]
    except RuntimeError:
        # Cattura l'errore di non convergenza
        print(f"ATTENZIONE RuntimeError: Fit non convergente per {val_col}.")
        return df[val_col]



'''def VWC_iter(start_val,N,VV,VH,VWC_gm,tan2fi):
    VWC = np.zeros(N)

    for i in range(start_val,N):
        if i == start_val:
            VWC[i] = VWC_gm[i]
        elif i >= start_val+1:
            num = (np.log(VH[i]/VV[i])-np.log(tan2fi))
            den = (np.log(VH[i-1]/VV[i-1])-np.log(tan2fi))
            VWC[i] = (num/den)*VWC[i-1]
            #print(f'VWC[{i}]:{VWC_C[i]}')
            #print(f'num:{num}')
            #print(f'den:{den}')
    #print(VWC_C)
    return VWC'''



def VWC_iter(N, VV, VH, VWC_gm, tan2fi):
    VWC = np.zeros(N)
    # Trova il PRIMO indice numerico (non NaN)
    valid_idx = np.where(~np.isnan(VWC_gm))[0]

    if len(valid_idx) == 0: return VWC

    idx_ref = valid_idx[1]
    VWC[idx_ref] = VWC_gm[idx_ref]
    log_tan = np.log(tan2fi)

    for i in range(idx_ref + 1, N):
        num = np.log(VH[i]/VV[i]) - log_tan
        den = np.log(VH[i-1]/VV[i-1]) - log_tan

        # Evita il divide by zero e propaga il valore se il dato radar manca
        if den != 0 and np.isfinite(den):
            VWC[i] = (num / den) * VWC[i-1]
        else:
            VWC[i] = VWC[i-1]
    return VWC


def dB2lin(dB):
    lin = 10**(dB/10)
    return lin

############################################
# -------------- PARAMETERS ----------------
############################################
band = 'C'
pol = 'VV'
label_run = 'N_4'

target_crops = ['wheat','barley','rape','beet','maize']
#target_crops = ['wheat']
target_fields = ['221','230','250','450','440','140','101','110','102','460','222']
#target_fields = ['221']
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

dir_out = '/home/rossi/VWC/AGRISAR/plot_iter_VWC_1D/'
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

        dataframes_C = [sigma0_C_gm_df,SSM_gm_df,VWC_gm_df]
        dataframes_L = [sigma0_L_gm_df,SSM_gm_df,VWC_gm_df]
        merged_df_C = reduce(lambda left, right: pd.merge_asof(left, right, on='DOY', direction='nearest', tolerance=1),dataframes_C)
        merged_df_L = reduce(lambda left, right: pd.merge_asof(left, right, on='DOY', direction='nearest', tolerance=1),dataframes_L)
        print(merged_df_C)

        ########################################
        #---------- TEST VWC iterative ---------
        ########################################
        start_val = 0
        # Banda C
        VV_C = dB2lin(merged_df_C['VV_dB'].values)
        VH_C = dB2lin(merged_df_C['VH_dB'].values)
        tan2fi_C = VH_C[0]/VV_C[0]
        #tan2fi_C = 0.07
        print(tan2fi_C)
        VWC_C = VWC_iter(merged_df_C.shape[0],VV_C,VH_C,merged_df_C['VWC'].values,tan2fi_C)

        merged_df_C['VWC_C']=VWC_C

        # Banda L
        VV_L = dB2lin(merged_df_L['VV_dB'].values)
        VH_L = dB2lin(merged_df_L['VH_dB'].values)
        tan2fi_L = VH_L[0]/VV_L[0]
        print(tan2fi_L)
        VWC_L = VWC_iter(merged_df_L.shape[0],VV_L,VH_L,merged_df_L['VWC'].values,tan2fi_L)
        print(VWC_L)
        merged_df_L['VWC_L']=VWC_L

        # --- Smoothing con la doppia sigmoide ---
        merged_df_C['VWC_sigmoid_C'] = fit_phenology_sigmoid(merged_df_C, time_col='DOY', val_col='VWC_C')
        merged_df_L['VWC_sigmoid_L'] = fit_phenology_sigmoid(merged_df_L, time_col='DOY', val_col='VWC_L')

        # ==========================================
        # --- CALCOLO METRICHE (In Situ vs Radar) ---
        # ==========================================
        # Banda C: filtro i NaN per assicurarmi di avere array puliti
        mask_C = ~np.isnan(merged_df_C['VWC'].values) & ~np.isnan(merged_df_C['VWC_C'].values)
        x_c = merged_df_C['VWC'].values[mask_C]
        y_c = merged_df_C['VWC_sigmoid_C'].values[mask_C]
        x_clean_C, y_clean_C, x_outliers_C, y_outliers_C, x_range_C, y_pred_C, stats_text_C = calc_stats_std(x_c, y_c)

        # Banda L: filtro i NaN
        mask_L = ~np.isnan(merged_df_L['VWC'].values) & ~np.isnan(merged_df_L['VWC_L'].values)
        x_l = merged_df_L['VWC'].values[mask_L]
        y_l = merged_df_L['VWC_sigmoid_L'].values[mask_L]
        x_clean_L, y_clean_L, x_outliers_L, y_outliers_L, x_range_L, y_pred_L, stats_text_L = calc_stats_std(x_l, y_l)



        # -------- PLOT ----------

        fig1, ax1 = plt.subplots(1,2,figsize=(16,8))
        axt1, axt2 = ax1.flatten()
        props = dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray')

        # Banda C
        axt1.plot(merged_df_C['DOY'].values,merged_df_C['VWC_C'].values , linewidth=3, marker='s', label=fr"VWC C {tan2fi_C:.2f}")
        axt1.plot(merged_df_C['DOY'].values, merged_df_C['VWC'].values, linewidth=3, marker='s', label=r"in situ VWC$")
        axt1.plot(merged_df_C['DOY'].values, merged_df_C['VWC_sigmoid_C'].values, label='Double Sigmoid Fit', lw=3, color='purple', linestyle='-', zorder=10)

        axt1.legend()
        axt1.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt1.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt1.set_title('C-band',fontsize = 12,fontweight='bold')

        if stats_text_C != "Not enough data" and stats_text_C != "":
            axt1.text(0.05, 0.95, stats_text_C, transform=axt1.transAxes, fontsize=11,
                      verticalalignment='top', bbox=props, family='monospace')

        # Banda L
        axt2.plot(merged_df_L['DOY'].values,merged_df_L['VWC_L'].values , linewidth=3, marker='s', label=fr"VWC L {tan2fi_L:.2f}")
        axt2.plot(merged_df_L['DOY'].values, merged_df_L['VWC'].values, linewidth=3, marker='s', label=r"in situ VWC$")
        axt2.plot(merged_df_L['DOY'].values, merged_df_L['VWC_sigmoid_L'].values, label='Double Sigmoid Fit', lw=3, color='purple', linestyle='-', zorder=10)
        if stats_text_L != "Not enough data" and stats_text_L != "":
            axt2.text(0.05, 0.95, stats_text_L, transform=axt2.transAxes, fontsize=11,
                      verticalalignment='top', bbox=props, family='monospace')
        axt2.legend()
        axt2.set_xlabel('DOY',fontsize = 12,fontweight='bold')
        axt2.set_ylabel('VWC [kg/m^2]',fontsize = 12,fontweight='bold')
        axt2.set_title('L-band',fontsize = 12,fontweight='bold')
        fig1.suptitle(f'{crop} {field} {angle}°')

        fig1.savefig(f'{dir_out}VWC_iterative_{crop}_{field}_{angle}.png', dpi = 300)




















































































