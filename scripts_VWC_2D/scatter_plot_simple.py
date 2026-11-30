import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import mean_squared_error
from scipy.stats import linregress
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from datetime import datetime
from vwc_attribution import plot_vwc_attribution
############################################
# ----------- HELPER FUNCTION --------------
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
                  #f"R² = {r2:.2f}\n"
                  f"R = {np.sqrt(r2):.1f}\n"
                  #f"RMSE = {rmse:.2f}\n"
                  f"ubRMSE = {ubrmse:.2f}\n"
                  #f"Bias abs = {abs_bias:.2f}\n"
                  f"n = {len(x_clean)}"
                  #f"<y> = {y_mean:.2f}\n"
                  #f"<x> = {x_mean:.2f}\n"
                  )

    return x_clean, y_clean, x_outliers, y_outliers, x_range, y_pred, stats_text

def smooth_savgol(df, time_col='DOY', val_col='VWC', window=5, poly=2):
    """
    1. Filtro Savitzky-Golay (Gold Standard per serie temporali fenologiche).
    Preserva l'altezza dei picchi minimizzando lo shift temporale.
    """
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    # Protezione matematica: la finestra deve essere dispari e <= al numero di dati
    n_data = len(df_clean)
    if n_data < window:
        window = n_data if n_data % 2 != 0 else n_data - 1
    if window <= poly or window < 3:
        return df[val_col] # Dati insufficienti, restituisce l'originale

    smoothed_vals = savgol_filter(df_clean[val_col], window_length=window, polyorder=poly)

    # Riappiccica i valori allineandoli all'indice originale
    df_temp = df_clean.copy()
    df_temp['smoothed'] = smoothed_vals
    return df.join(df_temp['smoothed'])['smoothed']


def smooth_gaussian(df, time_col='DOY', val_col='VWC', window=5, std_dev=2):
    """
    2. Media Mobile Gaussiana Centrata.
    I dati vicini al giorno target pesano molto, quelli lontani sfumano dolcemente.
    Produce curve biologiche molto "morbide".
    """
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    # Usa il rolling nativo di pandas basato sul numero di osservazioni
    smoothed_vals = df_clean[val_col].rolling(
        window=window,
        win_type='gaussian',
        min_periods=1,
        center=True
    ).mean(std=std_dev)

    df_temp = df_clean.copy()
    df_temp['smoothed'] = smoothed_vals
    return df.join(df_temp['smoothed'])['smoothed']


def smooth_spline(df, time_col='DOY', val_col='VWC', smoothing_factor=0.5):
    """
    3. Univariate Spline.
    Crea una curva matematica continua che "tira un elastico" tra i punti.
    Ottima se i voli aerei sono molto distanziati e irregolari.
    """
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    # x deve essere strettamente crescente per la spline
    # Rimuoviamo eventuali DOY duplicati (se ci sono più misurazioni lo stesso giorno, fa la media)
    df_unique = df_clean.groupby(time_col)[val_col].mean().reset_index()

    if len(df_unique) < 4: # La spline richiede almeno qualche punto
        return df[val_col]

    x = df_unique[time_col].values
    y = df_unique[val_col].values

    # Calcola la funzione spline
    spline_func = UnivariateSpline(x, y, s=smoothing_factor)

    # Applica la funzione a tutti i DOY originali non-NaN
    df_temp = df_clean.copy()
    df_temp['smoothed'] = spline_func(df_temp[time_col])

    return df.join(df_temp['smoothed'])['smoothed']

def forward_smoothing_temporal(df, cols, window_days='15D'):
    # 1. Ordiniamo e impostiamo l'indice temporale (se non fatto)
    df_temp = df.sort_index(ascending=False) # Invertiamo per simulare il "forward"

    # 2. Applichiamo il rolling basato sui giorni
    # '10D' significa "prendi tutto ciò che è capitato negli ultimi 10 giorni"
    smoothed = df_temp[cols].rolling(window=window_days, min_periods=1).median()

    # 3. Riportiamo l'ordine originale
    return smoothed.sort_index(ascending=True)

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
    """
    # 1. Pulizia e ordinamento
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    # Servono almeno 6 punti validi per stimare 6 parametri
    if len(df_clean) < 6:
        print(f"Dati insufficienti per fittare {val_col}")
        return df[val_col]

    t = df_clean[time_col].values
    y = df_clean[val_col].values

    # 2. Stime Iniziali Intelligenti (Cruciale per non far fallire curve_fit)
    base_guess = np.min(y)
    amp_guess = np.max(y) - base_guess

    # Ipotizziamo che la crescita massima sia a 1/3 del tempo e la senescenza a 2/3
    t1_guess = np.percentile(t, 33)
    t2_guess = np.percentile(t, 66)

    # Rate di crescita standard
    k1_guess, k2_guess = 0.1, 0.1

    p0 = [base_guess, amp_guess, t1_guess, t2_guess, k1_guess, k2_guess]

    # 3. Impostiamo dei limiti (Bounds) per mantenere i parametri fisicamente sensati
    # t1 deve avvenire prima di t2, i tassi devono essere positivi
    bounds = (
        [0, 0, min(t)-20, min(t), 0.01, 0.01], # Limiti inferiori
        [np.max(y)*1.5, np.max(y)*2, max(t), max(t)+20, 1.0, 1.0] # Limiti superiori
    )

    try:
        # 4. Ottimizzazione non lineare
        popt, pcov = curve_fit(double_sigmoid, t, y, p0=p0, bounds=bounds, maxfev=10000)

        # 5. Generiamo la curva fittata per i DOY del DataFrame originale
        # Così possiamo riappiccicarla esattamente alle righe giuste
        df_temp = df.copy()
        df_temp['smoothed'] = double_sigmoid(df_temp[time_col].values, *popt)
        return df_temp['smoothed']

    except RuntimeError:
        print(f"ATTENZIONE: Fit della doppia sigmoide non convergente per {val_col}.")
        # Se fallisce per forme troppo strane, restituiamo i dati originali
        return df[val_col]





############################################
# -------------- PARAMETERS ----------------
############################################
band = 'L'
pol = 'VV'
pol_pp = 'HH'
label_run = 'N_4'
label_VWC = '_L'
target_crops = [ 'rape']

#target_fields = ['140','110','101','450','440','230','250','221','450','440','102','460','222','291','292','310','391','160']
target_fields = ['140']

#target_fields = ['221', '230','250','140','110','101','450','440','102','460','222']
#target_fields = ['230','250','221']
#target_fields = ['450','440']
#target_fields = ['102','460']
crop_df = pd.DataFrame({'wheat':pd.Series(['230','250','221','160','291','292','310','391']),
                        'barley':pd.Series(['450','440']),
                        'rape':pd.Series(['140','101','110','103','130']),
                        'beet':pd.Series(['102','460']),
                        'maize':pd.Series(['222'])})

# --- SUBSTITUTION MAPPING ---
ground_ref_map = {
    221: 230,
    160: 230,
    291: 230,
    292: 230,
    310: 230,
    391: 230,
    110:101,
    103:101,
    130:101
}


# Input File Paths
base_path = "/home/rossi/VWC/scripts_VWC_2D/input_files"
input_file_SSM_gm = os.path.join(base_path, "file_list_SSM.txt")
input_file_VWC_gm = os.path.join(base_path, "file_list_VWC.txt")
input_file_sigma0_gm = os.path.join(base_path, "file_list_remsens.txt")

if label_VWC == '':
    results_path = f"/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/results_C_L_{pol}.xlsx"
    results_path_pp = f"/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/results_C_L_{pol_pp}.xlsx"
elif label_VWC == '_L' or label_VWC == '_C':
    results_path = f"/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/results_{band}_{pol}.xlsx"
    results_path_pp = f"/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/results_{band}_{pol_pp}.xlsx"
dir_out_plots = f'/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/plots_combined_final'
os.makedirs(dir_out_plots, exist_ok=True)

############################################
# -------------- LOAD DATA -----------------
############################################

prec_df = pd.read_excel('/home/rossi/VWC/AGRISAR/precipitations.xlsx')
prec_df['year'] = pd.to_datetime(prec_df['year'])

# Filter by date range
startdate = datetime(2006, 4, 19)
enddate = datetime(2006, 8, 2)
prec_df = prec_df.loc[(prec_df['year'] >= startdate) & (prec_df['year'] <= enddate)].copy()

# Extract DOY using pandas .dt accessor (Vectorized)
prec_df['doy'] = prec_df['year'].dt.dayofyear

# If you still need them as standalone lists:
doy1 = prec_df['doy'].tolist()
date_objs1 = prec_df['year'].tolist()


def read_list(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

file_lines_SSM_gm = read_list(input_file_SSM_gm)
file_lines_VWC_gm = read_list(input_file_VWC_gm)
file_lines_sigma0_gm = read_list(input_file_sigma0_gm)

print(f"Loading results from: {results_path}")
result_df = pd.read_excel(results_path)
result_pp_df = pd.read_excel(results_path_pp)
print(result_df.head())


global_SSM_df = pd.DataFrame()
global_VWC_df = pd.DataFrame()
fig3, ax_sig = plt.subplots(1, 1, figsize=(6,6),layout='tight')
fig,axes = plt.subplots(1,2,figsize= (14,7))
ax1, ax2= axes.flatten()
for crop in target_crops:
    fields = crop_df[crop].values
    fields = [field for field in fields if field in target_fields]
    print(fields)
    for field in fields:
        fig1,axest = plt.subplots(2,2,figsize= (20,16))
        axt1, axt2, axt3, axt4= axest.flatten()

        sel_res_df = result_df[(result_df['crop']==crop) & (result_df['field_id'].astype(str) == str(field))]
        print(f"\n=== DEBUG field {field} ===")
        print(f"Righe totali in result_df con field_id=={field}: "
      f"{(result_df['field_id'].astype(str)==str(field)).sum()}")
        print(sel_res_df[['DOY','VWC_start_mean']].sort_values('DOY').to_string())
        print("DOY duplicati:", sel_res_df['DOY'].duplicated().sum())
        sel_res_pp_df = result_pp_df[(result_pp_df['crop']==crop) & (result_pp_df['field_id'].astype(str) == str(field))]
        sel_res_df = sel_res_df[['DOY', 'field_id', 'crop',
                         f'mean_sigma0_C_{pol}', f'mean_sigma0_L_{pol}',
                         'mean_sigma0_C_VH', 'mean_sigma0_L_VH',
                         'SSM_mean_C', 'SSM_std_C', 'SSM_mean_L', 'SSM_std_L',
                         f'alpha2_mean_{band}',        # <-- aggiunta
                         'VWC_start_mean', 'VWC_end_mean', 'theta_mean']]
        sel_res_pp_df = sel_res_pp_df[['DOY', 'field_id', 'crop',f'mean_sigma0_C_{pol_pp}',f'mean_sigma0_L_{pol_pp}']]
        #sel_res_df = sel_res_df[['DOY', 'field_id', 'crop',f'mean_sigma0_C_{pol}',f'mean_sigma0_L_{pol}','SSM_mean_C', 'SSM_std_C', 'SSM_mean_L', 'SSM_std_L','VWC_start_mean','VWC_end_mean']]
        if field in ['221','160','291','292','310','391']:
            field_str = '230'
        elif field in ['110','103','130']:
            field_str = '101'
        else:
            field_str = field

        print(f'crop:{crop}\nfield:{field}')
        filename_SSM_gm = [f for f in file_lines_SSM_gm if crop in f and field_str in f][0]
        filename_VWC_gm = [f for f in file_lines_VWC_gm if crop in f and field_str in f][0]
        filename_sigma0_gm = [f for f in file_lines_sigma0_gm if crop in f and field_str in f][0]

        match = re.search(r'_(\d+\.?\d*)_\.xlsx$', filename_sigma0_gm)
        #angle = float(match.group(1))
        angle = float(np.ceil(np.mean(sel_res_df['theta_mean'].values)))
        print(angle)

        SSM_gm_df = pd.read_excel(filename_SSM_gm)
        VWC_gm_df = pd.read_excel(filename_VWC_gm)
        sigma0_gm_df = pd.read_excel(filename_sigma0_gm)
        merged_SSM_df = pd.merge_asof(sel_res_df, SSM_gm_df, on='DOY', direction='nearest')
        merged_VWC_df = pd.merge_asof(sel_res_df, VWC_gm_df, on='DOY', direction='nearest')
        merged_VWC_df = merged_VWC_df.dropna(subset=['VWC'])
        merged_sigma0_step1_df = pd.merge_asof(sel_res_df, sel_res_pp_df, on='DOY', direction='nearest')
        merged_sigma0_df = pd.merge_asof(merged_sigma0_step1_df, sigma0_gm_df, on='DOY', direction='nearest')
        #print(merged_VWC_df[['DOY','VWC','VWC_start_mean','VWC_end_mean']])
        fig_attr, att_df = plot_vwc_attribution(
            merged_VWC_df,
            doy_col='DOY',
            sigma0_col=f'mean_sigma0_{band}_{pol}',
            alpha2_col=f'alpha2_mean_{band}',
            theta_col='theta_mean',
            b_pp=[0.08 if band =='C' else 0.025],                       # metti il valore vero se lo conosci
            vwc_measured_col='VWC',
            vwc_retrieved_col='VWC_start_mean',
            title=f'Attribuzione VWC {crop} {field} {angle}° {band}-{pol}',
            out_path=f'{dir_out_plots}/attribution_{crop}_{field}_{angle}_{pol}.png')
        plt.close(fig_attr)
        print(merged_VWC_df)
        ########### Plot nel tempo per ogni campo ####################

        # ASSE 1 plot nel tempo della SSM misurata e della SSM stimata
        l1, = axt1.plot(merged_SSM_df['DOY'].values, merged_SSM_df['0_5_cm'].values/100, label = 'measured SSM', lw = 3, marker = '^')
        l2, = axt1.plot(merged_SSM_df['DOY'].values, merged_SSM_df[f'SSM_mean_{band}'].values, label = 'SMOSAR C-band SSM', lw = 3, marker = '^')
        #axt1.plot(merged_SSM_df['DOY'].values, merged_SSM_df[f'SSM_mean_{band}'].values, label = 'SMOSAR L-band SSM', lw = 3, marker = '^')
        handles = [l1, l2]
        labels = [l1.get_label(),l2.get_label()]
        axt1.legend(handles, labels,
            prop={'weight': 'bold', 'size': 16},
            frameon=True,
            bbox_to_anchor=(0.5, -0.10),   # Centra la legenda orizzontalmente sotto l'asse X
            loc='upper center',            # Allinea la parte superiore della legenda alle coordinate specificate
            ncol=1                        # Opzionale: distribuisce le voci su più colonne per un layout orizzontale
            )

        axt1.set_ylabel(rf'SSM [$m^3/m^3$]', fontsize = 16,fontweight='bold')
        axt1.set_xlabel('DOY', fontsize = 16,fontweight='bold')

        for label in axt1.get_xticklabels() + axt1.get_yticklabels():
            label.set_fontsize(16)
            label.set_fontweight('bold')
        # Applica lo spessore a tutti i bordi di ogni asse
        for spine in axt1.spines.values():
            spine.set_linewidth(3)

        axt1.set_title(f'SSM {crop} {field} {angle}° \n {band}-band {pol}', fontsize = 16, fontweight = 'bold')

        # ASSE 2 plot nel tempo dell VWC stimato con la roughness iniziale finale e del VH/VV
        l1, = axt2.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC'].values,label = 'Measured VWC', lw = 3,color = 'darkgreen', marker = '^')
        l2, = axt2.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_start_mean'].values, label = 'Retrieved VWC',color = 'darkblue', lw = 3, marker = '^')
        #l3, = axt2.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_end_mean'].values, label = 'Retrieved VWC (F end)', lw = 3, marker = '^')
        #axt2.set_ylim([-0.2, 5])

        handles = [l1, l2]
        labels = [l1.get_label(),l2.get_label()]#, l3.get_label()]
        axt2.legend(handles, labels,
            prop={'weight': 'bold', 'size': 16},
            frameon=True,
            bbox_to_anchor=(0.5, -0.10),   # Centra la legenda orizzontalmente sotto l'asse X
            loc='upper center',            # Allinea la parte superiore della legenda alle coordinate specificate
            ncol=1                        # Opzionale: distribuisce le voci su più colonne per un layout orizzontale
            )

        axt2.set_ylabel(rf'VWC [$kg/m^2$]', fontsize = 16,fontweight='bold')
        axt2.set_xlabel('DOY', fontsize = 16,fontweight='bold')
        assi = [axt2]

        for ax in assi:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(16)
                label.set_fontweight('bold')
        for ax in assi:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)

        axt2.set_title(f'VWC {crop} {field} {angle}° \n {band}-band {pol}', fontsize = 16, fontweight = 'bold')



        # ASSE 3 backscatter SSM e piogge
        l1, = axt3.plot(merged_sigma0_df['DOY'].values, 10*np.log10(merged_sigma0_df[f'mean_sigma0_{band}_{pol}'].values), label = rf'$\sigma_{{{pol}}}$', lw = 3, marker = '^', color='k')
        l4, = axt3.plot(merged_sigma0_df['DOY'].values, 10*np.log10(merged_sigma0_df[f'mean_sigma0_{band}_{pol_pp}'].values), label = rf'$\sigma_{{{pol_pp}}}$', lw = 3, marker = '^', color='g')

        axt3ssm = axt3.twinx()


        l3, = axt3.plot(merged_sigma0_df['DOY'].values, 10*np.log10(merged_sigma0_df[f'mean_sigma0_{band}_VH'].values), label = rf' $\sigma_{{VH}}$', lw = 3, marker = '^',color='r')

        axt3rain = axt3.twinx()
        rain = axt3rain.bar(doy1,prec_df['prec_rate_mm_day'],color = 'teal',zorder=0)
        axt3rain.set_ylabel('Precipitation [mm/day]', fontsize = 16,fontweight='bold',color = 'teal')
        l2, = axt3ssm.plot(merged_SSM_df['DOY'].values, merged_SSM_df['0_5_cm'].values/100, label = rf'in situ SSM [$m^3/m^3$]', lw = 3, marker = 's', color='blue')
        axt3ssm.set_ylabel(r' SSM [$m^3/m^3$]', fontsize = 16,fontweight='bold',color = 'blue')
        handles = [l1,l4, l3, l2, rain]
        labels = [l1.get_label(), l4.get_label(), l3.get_label(), l2.get_label(), 'Precipitation']
        #handles = [l3, l2]
        #labels = [l3.get_label(), l2.get_label(), 'Precipitation']
        axt3.legend(handles, labels,
            prop={'weight': 'bold', 'size': 18},
            frameon=True,
            bbox_to_anchor=(0.5, -0.15),   # Centra la legenda orizzontalmente sotto l'asse X
            loc='upper center',            # Allinea la parte superiore della legenda alle coordinate specificate
            ncol=2                        # Opzionale: distribuisce le voci su più colonne per un layout orizzontale
)
        axt3.set_ylabel(rf'$\sigma_0$ [dB]', fontsize = 16,fontweight='bold')
        axt3.set_xlabel('DOY', fontsize = 16,fontweight='bold')
        axt3ssm.spines['right'].set_position(('outward', 90))
        assi = [axt1,axt2,axt3,axt3rain,axt3ssm]

        for ax in assi:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(16)
                label.set_fontweight('bold')
        for ax in assi:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)
        axt3.set_title(f'Backscatter {crop} {field} {angle}° \n {band}-band', fontsize = 16, fontweight = 'bold')

        # ASSE 4 VWC e VH/VV
        l1, = axt4.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC'].values,label = 'measured VWC', lw = 3,color = 'darkgreen', marker = '^')
        axt4vhvv = axt4.twinx()
        l2, = axt4vhvv.plot(merged_sigma0_df['DOY'].values, 10*np.log10(merged_sigma0_df[f'mean_sigma0_{band}_VH'].values/merged_sigma0_df[f'mean_sigma0_{band}_VV'].values), label = rf' $\sigma_{{VH}}/\sigma_{{VV}}$', lw = 3, marker = '^',color='r')
        handles = [l1, l2]
        labels = [l1.get_label(),l2.get_label()]
        axt4.legend(handles, labels,
            prop={'weight': 'bold', 'size': 16},
            frameon=True,
            bbox_to_anchor=(0.5, -0.10),   # Centra la legenda orizzontalmente sotto l'asse X
            loc='upper center',            # Allinea la parte superiore della legenda alle coordinate specificate
            ncol=1                        # Opzionale: distribuisce le voci su più colonne per un layout orizzontale
            )

        axt4.set_ylabel(rf'VWC [$kg/m^2$]', fontsize = 16,fontweight='bold')
        axt4vhvv.set_ylabel(rf'$\sigma_{{VH}}/\sigma_{{VV}}$', fontsize = 16,fontweight='bold')
        axt4.set_xlabel('DOY', fontsize = 16,fontweight='bold')
        assi = [axt4, axt4vhvv]

        for ax in assi:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(16)
                label.set_fontweight('bold')
        for ax in assi:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)

        axt4.set_title(f'VWC {crop} {field} {angle}° \n {band}-band', fontsize = 16, fontweight = 'bold')


        plt.subplots_adjust(wspace=0.6)
        plt.subplots_adjust(hspace=0.6)


        #print(np.corrcoef(merged_SSM_df['0_5_cm'].values/100,merged_sigma0_df[f'mean_sigma0_{band}_{pol}'].values)[1,0])
        #print(np.corrcoef(merged_VWC_df['VWC'].values,(merged_VWC_df[f'mean_sigma0_{band}_VH'].values/merged_VWC_df[f'mean_sigma0_{band}_VV'].values))[1,0])
        print(np.corrcoef(merged_VWC_df['VWC'].values,merged_VWC_df[f'mean_sigma0_{band}_VH'].values)[1,0])

        #fig1.suptitle(f'{crop} {field} {angle} {pol}',fontsize= 14, fontweight = 'bold')
        fig1.savefig(f'{dir_out_plots}/time_series_{crop}_{field}_{angle}_{pol}.png', bbox_inches='tight')
        ##############################################################


        ##########################################
        #-------------- sigma/alpha2 -------------
        ##########################################

        fig_a, ax_a = plt.subplots(1,1,figsize=[6,6])
        print(merged_sigma0_df[f'mean_sigma0_{band}_VV'].values)
        l1_a, = ax_a.plot(merged_SSM_df['DOY'].values, merged_sigma0_df[f'mean_sigma0_{band}_VV'].values/merged_sigma0_df[f'alpha2_mean_{band}'].values, label = r'$\frac{\sigma_{VV}}{\alpha}$', lw = 3, marker = '^')

        handles = [l1_a]
        labels = [l1_a]
        ax_a.legend(handles, labels,
            prop={'weight': 'bold', 'size': 16},
            frameon=True,
            bbox_to_anchor=(0.5, -0.10),   # Centra la legenda orizzontalmente sotto l'asse X
            loc='upper center',            # Allinea la parte superiore della legenda alle coordinate specificate
            ncol=1                        # Opzionale: distribuisce le voci su più colonne per un layout orizzontale
            )

        ax_a.set_ylabel(r'$\frac{\sigma_{VV}}{\alpha}$', fontsize = 16,fontweight='bold')
        ax_a.set_xlabel('DOY', fontsize = 16,fontweight='bold')

        for label in ax_a.get_xticklabels() + ax_a.get_yticklabels():
            label.set_fontsize(16)
            label.set_fontweight('bold')

        ax_a.set_title(f'SSM {crop} {field} {angle}° \n {band}-band {pol}', fontsize = 16, fontweight = 'bold')
        fig_a.savefig(f'{dir_out_plots}/time_series_sigmaalpha2ratio_{field}_{angle}_{pol}.png', bbox_inches='tight')

        ##########################################
        # -------- smooting VWC retrieved --------
        ##########################################

        merged_VWC_df = merged_VWC_df.reset_index(drop=True)
        #merged_VWC_df = merged_VWC_df[(merged_VWC_df['DOY']<=180)].copy()
        merged_SSM_df = merged_SSM_df[(merged_SSM_df['DOY']!=144)].copy()

        # Correzione Data: Assumendo che DOY sia il giorno dell'anno (1-365)
        merged_VWC_df['date'] = pd.to_datetime(merged_VWC_df['DOY'], unit='D', origin='2005-12-31')
        merged_VWC_df = merged_VWC_df.set_index('date')

        # 1. Savitzky-Golay e Spline
        merged_VWC_df['VWC_savgol_start'] = smooth_savgol(merged_VWC_df, time_col='DOY', val_col='VWC_start_mean', window=5, poly=2)
        merged_VWC_df['VWC_spline_start'] = smooth_spline(merged_VWC_df, time_col='DOY', val_col='VWC_start_mean', smoothing_factor=0.6)
        merged_VWC_df['VWC_gaussian_start'] = smooth_gaussian(merged_VWC_df, time_col='DOY', val_col='VWC_start_mean', window=5, std_dev=2)

        # 2. Forward Smoothing
        day_wind = '12D'
        forward_smoothed = forward_smoothing_temporal(merged_VWC_df, ['VWC_start_mean','VWC_end_mean'], window_days=day_wind)
        merged_VWC_df['VWC_forward_start'] = forward_smoothed['VWC_start_mean']
        merged_VWC_df['VWC_forward_end'] = forward_smoothed['VWC_end_mean']

        # 3. FIT FENOLOGICO: Doppia Sigmoide
        merged_VWC_df['VWC_sigmoid_start'] = fit_phenology_sigmoid(merged_VWC_df, time_col='DOY', val_col='VWC_start_mean')

        # 4. Creazione del Plot
        fig2, axt1 = plt.subplots(1, 1, figsize=(10, 8))

        # Plot Dati Grezzi (Originali)
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC'].values, label='Measured VWC (Ground)', lw=3, marker='^', color='black', zorder=5)
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_start_mean'].values, label='Raw Retrieved (Start)', lw=2, marker='o', color='green', alpha=0.7)

        # Plot Dati Smussati e Fittati (Confronto)
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_forward_start'].values, label=f'Forward Median ({day_wind})', lw=2, linestyle='-.')
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_savgol_start'].values, label='Savitzky-Golay', lw=2, linestyle='--')
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_spline_start'].values, label='Spline', lw=2, linestyle=':')
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_gaussian_start'].values, label='Gaussian', lw=2, linestyle=':')

        # Plot Doppia Sigmoide (in evidenza)
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_sigmoid_start'].values, label='Double Sigmoid Fit', lw=3, color='purple', linestyle='-', zorder=10)

        axt1.set_xlabel('Day of Year (DOY)')
        axt1.set_ylabel('Vegetation Water Content [kg/m²]')

        # Posizioniamo la legenda in modo che non copra i dati
        axt1.legend(loc='upper left', bbox_to_anchor=(1, 1))

        fig2.suptitle(f'Smoothing Comparison - {crop} (Field {field}) - {angle}° {pol}', fontsize=14, fontweight='bold')
        fig2.tight_layout() # Aggiunto per non tagliare la legenda esterna
        fig2.savefig(f'{dir_out_plots}/smoothed_time_series_{crop}_{field}_{angle}_{pol}.png')



        # ----- scatter plot per singoli campi ------------
        global_SSM_df = pd.concat([global_SSM_df,merged_SSM_df])
        global_VWC_df = pd.concat([global_VWC_df,merged_VWC_df[(merged_VWC_df['DOY']<=185)]])
        global_VWC_df = pd.concat([global_VWC_df,merged_VWC_df])
        # SSM C
        ax1.scatter(merged_SSM_df['0_5_cm'].values/100,merged_SSM_df[f'SSM_mean_{band}'].values,label= f'{crop} {field} {angle}°')
        ax1.set_xlim(0,0.6)
        ax1.set_ylim(0,0.6)
        ax1.plot([0,0.6],[0,0.6],'k--',alpha=0.5)
        ax1.set_ylabel(r'Retrieved SSM [$m^3/m^3$]', fontsize=16, fontweight='bold')
        ax1.set_xlabel(r'Measured SSM [$m^3/m^3$]', fontsize=16, fontweight='bold')
        ax1.set_title(f'SSM {band} band ({pol})')


        # SSM L
        '''ax2.scatter(merged_SSM_df['0_5_cm'].values/100,merged_SSM_df['SSM_mean_L'].values,label= f'{crop} {field} {angle}°')
        ax2.set_xlim(0,0.6)
        ax2.set_ylim(0,0.6)
        ax2.plot([0,0.6],[0,0.6],'k--',alpha=0.5)
        ax2.set_ylabel('Retrieved SSM [m^3/m^3]')
        ax2.set_xlabel('Measured SSM [m^3/m^3]')
        ax2.set_title(f'SSM L band ({pol})')'''


        # VWC start
        lim_VWC = 8
        ax2.scatter(merged_VWC_df['VWC'].values,merged_VWC_df['VWC_start_mean'].values,label= f'{crop} {field} {angle}°')
        ax2.set_xlim(0,lim_VWC)
        ax2.set_ylim(0,lim_VWC)
        ax2.plot([0,lim_VWC],[0,lim_VWC],'k--',alpha=0.5)
        ax2.set_ylabel(r'Retrieved VWC [$kg/m^2$]', fontsize=16, fontweight='bold')
        ax2.set_xlabel(r'Measured VWC [$kg/m^2$]', fontsize=16, fontweight='bold')
        ax2.set_title(f'VWC {band} ({pol})')


        # VWC end
        '''ax4.scatter(merged_VWC_df['VWC'].values,merged_VWC_df['VWC_end_mean'].values,label= f'{crop} {field} {angle}°')
        ax4.set_xlim(0,8)
        ax4.set_ylim(0,8)
        ax4.plot([0,8],[0,8],'k--',alpha=0.5)
        ax4.set_ylabel('Retrieved VWC [kg/m^2]')
        ax4.set_xlabel('Measured VWC [kg/m^2]')
        ax4.set_title(f'VWC end ({pol})')'''


        for ax in [ax1,ax2]:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(14)
                label.set_fontweight('bold')
        for ax in [ax1,ax2]:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)


        # --- Scatter plot for Sigmoid Fit ---
        ax_sig.scatter(merged_VWC_df['VWC'].values, merged_VWC_df['VWC_sigmoid_start'].values, label=f'{crop} {field} {angle}°')
        ax_sig.set_xlim(0, 8)
        ax_sig.set_ylim(0, 8)
        ax_sig.plot([0, 8], [0, 8], 'k--', alpha=0.5)
        ax_sig.set_ylabel('Retrieved VWC (Sigmoid Fit) [kg/m^2]')
        ax_sig.set_xlabel('Measured VWC [kg/m^2]')
        ax_sig.set_title(f'VWC Double Sigmoid start ({pol})')





        # -------------------------------------------




# Regressione lineare e Plot degli Outliers

# SSM C
x_cl, y_cl, x_out, y_out, x_line, y_line, stats_text_SSM_C = calc_stats_std(global_SSM_df['0_5_cm'].values/100, global_SSM_df[f'SSM_mean_{band}'].values)
ax1.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
if len(x_out) > 0:
    ax1.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10) # <-- Plotta gli outlier
ax1.text(0.6, 0.3, stats_text_SSM_C, transform=ax1.transAxes, fontsize=16,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# SSM L
'''x_cl, y_cl, x_out, y_out, x_line, y_line, stats_text_SSM_L = calc_stats_std(global_SSM_df['0_5_cm'].values/100, global_SSM_df['SSM_mean_L'].values)
ax2.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
if len(x_out) > 0:
    ax2.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
ax2.text(0.05, 0.95, stats_text_SSM_L, transform=ax2.transAxes, fontsize=11,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))'''

# VWC start
x_cl, y_cl, x_out, y_out, x_line, y_line, stats_text_VWC_s = calc_stats_std(global_VWC_df['VWC'].values, global_VWC_df['VWC_start_mean'].values)
ax2.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
if len(x_out) > 0:
    ax2.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
ax2.text(0.05, 0.95, stats_text_VWC_s, transform=ax2.transAxes, fontsize=14,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# VWC end
'''x_cl, y_cl, x_out, y_out, x_line, y_line, stats_text_VWC_e = calc_stats_std(global_VWC_df['VWC'].values, global_VWC_df['VWC_end_mean'].values)
ax4.plot(x_line, y_line, 'b--', alpha=0.5, lw=2)
if len(x_out) > 0:
    ax4.scatter(x_out, y_out, color='red', marker='x', s=50, label='Outliers (>2s)', zorder=10)
ax4.text(0.05, 0.95, stats_text_VWC_e, transform=ax4.transAxes, fontsize=11,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))'''


x_cl_sig, y_cl_sig, x_out_sig, y_out_sig, x_line_sig, y_line_sig, stats_text_VWC_sig = calc_stats_std(global_VWC_df['VWC'].values, global_VWC_df['VWC_sigmoid_start'].values)
ax_sig.plot(x_line_sig, y_line_sig, 'b--', alpha=0.5, lw=2)
if len(x_out_sig) > 0:
    ax_sig.scatter(x_out_sig, y_out_sig, color='red', marker='x', s=70, label='Outliers (>2s)', zorder=10)
ax_sig.text(0.75, 0.2, stats_text_VWC_sig, transform=ax_sig.transAxes, fontsize=14, verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

for ax in fig.axes:
    h, l = ax.get_legend_handles_labels()

    # Creiamo un dizionario per rimuovere eventuali duplicati e filtrare 'Regression'
    unique_legend = {label: handle for label, handle in zip(l, h) if label != 'Regression'}

    # Aggiungiamo la legenda all'asse corrente solo se ci sono elementi validi
    if unique_legend:
        ax.legend(unique_legend.values(), unique_legend.keys(),
                  bbox_to_anchor=(0.8, -0.12),
                  ncol=2,
                  fontsize=14)

fig.tight_layout()
#fig.suptitle(f'Risultati ottenuti con {label_run}')
fig.savefig(f'{dir_out_plots}/scatter_{target_crops}_{pol}.png', bbox_inches='tight')


handles_sig, labels_sig = ax_sig.get_legend_handles_labels()
unique_legend_sig = {l: h for l, h in zip(labels_sig, handles_sig) if l != 'Regression'}

ax_sig.legend(unique_legend_sig.values(), unique_legend_sig.keys(), loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)
fig3.tight_layout()
fig3.suptitle(f'Risultati Sigmoid Fit con {label_run}')
fig3.savefig(f'{dir_out_plots}/scatter_sigmoid_{target_crops}_{pol}.png')
plt.close(fig3) # Prevent memory leak







