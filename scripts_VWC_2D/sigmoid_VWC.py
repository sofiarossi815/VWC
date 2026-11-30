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

    # 2. Stime Iniziali
    base_guess = np.min(y)
    amp_guess = np.max(y) - base_guess

    # Ipotizziamo che la crescita massima sia a 1/3 del tempo e la senescenza a 2/3
    t1_guess = np.percentile(t, 33)
    t2_guess = np.percentile(t, 66)

    # Rate di crescita standard
    k1_guess, k2_guess = 0.1, 0.1

    p0 = [base_guess, amp_guess, t1_guess, t2_guess, k1_guess, k2_guess]

    # Impostiamo dei limiti (Bounds) per mantenere i parametri fisicamente sensati
    # t1 deve avvenire prima di t2, i tassi devono essere positivi
    bounds = (
        [0, 0, min(t)-20, min(t), 0.01, 0.01], # Limiti inferiori
        [np.max(y)*1.5, np.max(y)*2, max(t), max(t)+20, 1.0, 1.0] # Limiti superiori
    )

    try:
        # 4. Ottimizzazione non lineare
        popt, pcov = curve_fit(double_sigmoid, t, y, p0=p0, bounds=bounds, maxfev=10000)

        # Estrazione dei parametri specifici di senescenza
        t2_opt = popt[3]
        k2_opt = popt[5]

        # 5. Generiamo la curva fittata per i DOY del DataFrame originale
        df_temp = df.copy()
        df_temp['smoothed'] = double_sigmoid(df_temp[time_col].values, *popt)

        # Restituisce la colonna smussata e i due parametri richiesti
        return df_temp['smoothed'], t2_opt, k2_opt

    except RuntimeError:
        print(f"ATTENZIONE: Fit della doppia sigmoide non convergente per {val_col}.")
        # Se fallisce, restituisce i dati originali e NaN per indicare l'errore di ottimizzazione
        return df[val_col], np.nan, np.nan

def fit_vwc_constrained(df, fixed_t2, fixed_k2, time_col='DOY', val_col='VWC'):
    """
    Esegue il fitting del VWC mantenendo costanti i parametri di senescenza (t2, k2)
    estratti in precedenza dal rapporto VH/VV.
    """
    # 1. Pulizia e ordinamento
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    # Controllo di sicurezza: se il fit precedente (VH/VV) è fallito, t2 e k2 saranno NaN
    if len(df_clean) < 4 or np.isnan(fixed_t2) or np.isnan(fixed_k2):
        print(f"Dati o parametri insufficienti per eseguire il fit vincolato su {val_col}.")
        return df[val_col]

    t = df_clean[time_col].values
    y = df_clean[val_col].values

    # 2. Definizione della funzione wrapper
    # Questa funzione fa da ponte tra curve_fit (che cerca variabili libere)
    # e double_sigmoid (che richiede 6 parametri totali)
    def constrained_double_sigmoid(t_val, base, amp, t1, k1):
        return double_sigmoid(t_val, base, amp, t1, fixed_t2, k1, fixed_k2)

    # 3. Stime Iniziali (solo per i 4 parametri liberi: base, amp, t1, k1)
    base_guess = np.min(y)
    amp_guess = np.max(y) - base_guess
    t1_guess = np.percentile(t, 33)
    k1_guess = 0.1
    soglia_alta = np.percentile(y, 95)
    pesi_sigma = np.where(y > soglia_alta, 0.1, 1.0)

    p0 = [base_guess, amp_guess, t1_guess, k1_guess]

    # 4. Limiti (Bounds) ridimensionati per 4 parametri
    bounds = (
        [0, 0, min(t)-20, 0.01], # Limiti inferiori: base, amp, t1, k1
        [np.max(y)*1.5, np.max(y)*2, max(t), 1.0] # Limiti superiori
    )

    try:
        # 5. Ottimizzazione non lineare sui 4 parametri restanti
        popt, pcov = curve_fit(constrained_double_sigmoid, t, y, p0=p0, bounds=bounds,sigma=pesi_sigma, absolute_sigma=False, maxfev=10000)

        # 6. Ricostruzione della curva fittata
        df_temp = df.copy()
        df_temp['smoothed_VWC'] = constrained_double_sigmoid(df_temp[time_col].values, *popt)

        return df_temp['smoothed_VWC']

    except RuntimeError:
        print(f"ATTENZIONE: Fit vincolato non convergente per {val_col}.")
        return df[val_col]


def fit_vwc_soft_bounds(df, vh_t2, vh_k2, time_col='DOY', val_col='VWC'):
    """
    Fit del VWC utilizzando i parametri VH/VV come vincoli morbidi (prior)
    per mantenere la forma corretta della curva fenologica.
    """
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    if len(df_clean) < 6 or np.isnan(vh_t2) or np.isnan(vh_k2):
        print(f"Dati insufficienti o parametri VH/VV mancanti per {val_col}.")
        return df[val_col]

    t = df_clean[time_col].values
    y = df_clean[val_col].values.copy()

    # 1. Ancoraggio logico della base senza pesi estremi
    valore_base = np.mean(y[:2])
    y[0] = valore_base
    y[-1] = valore_base

    # Rimuoviamo i pesi distorcenti: diamo a tutti i punti uguale importanza
    # affinché l'algoritmo si concentri sulla FORMA complessiva
    #pesi_sigma = np.ones(len(y))

    soglia_alta = np.percentile(y, 95)
    pesi_sigma = np.where(y > soglia_alta, 0.1, 1.0)

    # 2. Stime iniziali (usiamo i valori VH/VV come punto di partenza ideale)
    base_guess = valore_base
    amp_guess = max(0.1, np.max(y) - base_guess)
    t1_guess = min(np.percentile(t, 33), vh_t2 - 15)
    k1_guess = 0.1

    p0 = [base_guess, amp_guess, t1_guess, vh_t2, k1_guess, vh_k2]

    # 3. Definizione del "recinto" (Tolleranza)
    tolleranza_giorni = 7   # Permettiamo alla senescenza di anticipare/ritardare max 7 giorni
    tolleranza_k = 0.05     # Permettiamo una lieve variazione della pendenza

    bounds = (
        # Limiti inferiori: base, amp, t1, t2, k1, k2
        [0.0, 0.01, min(t)-20, vh_t2 - tolleranza_giorni, 0.01, max(0.01, vh_k2 - tolleranza_k)],
        # Limiti superiori
        [np.max(y)*1.5, np.max(y)*3, vh_t2 - 5, vh_t2 + tolleranza_giorni, 1.0, vh_k2 + tolleranza_k]
    )

    try:
        # 4. Ottimizzazione sulla funzione originale a 6 parametri
        popt, pcov = curve_fit(
            double_sigmoid,
            t,
            y,
            p0=p0,
            bounds=bounds,
            sigma=pesi_sigma,
            maxfev=20000
        )

        df_temp = df.copy()
        df_temp['smoothed_VWC'] = double_sigmoid(df_temp[time_col].values, *popt)
        return df_temp['smoothed_VWC']

    except RuntimeError:
        print(f"ATTENZIONE: Fit morbido fallito per {val_col}.")
        return df[val_col]


def fit_vwc_forced_senescence(df, vh_t2, vh_k2, time_col='DOY', val_col='VWC'):
    """
    Fit del VWC progettato specificamente per ignorare il falso "rinverdimento" tardivo
    causato dal rumore del suolo, utilizzando i parametri radar come ancora fenologica.
    """
    df_clean = df.dropna(subset=[time_col, val_col]).sort_values(time_col)

    if len(df_clean) < 6 or np.isnan(vh_t2) or np.isnan(vh_k2):
        print(f"Dati insufficienti o parametri VH/VV mancanti per {val_col}.")
        return df[val_col]

    t = df_clean[time_col].values
    y = df_clean[val_col].values.copy()

    # 1. Recupero della base e forzatura finale (come discusso prima)
    valore_base = np.mean(y[:2])
    y[0] = valore_base
    y[-1] = valore_base

    # 2. STRATEGIA DI PONDERAZIONE AGGRESSIVA (Mascheramento del rumore)
    # Inizializziamo con incertezza standard (1.0)
    #pesi_sigma = np.ones(len(y))
    soglia_alta = np.percentile(y, 75)
    pesi_sigma = np.where(y > soglia_alta, 0.1, 1.0)

    # Identifichiamo un picco grezzo iniziale (prima del rumore autunnale atteso)
    # Heuristics: cerchiamo il max VWC prima del DOY vh_t2 (inizio senescenza strutturale)
    t_maschera = t < vh_t2
    if np.any(t_maschera):
        picco_grezzo = np.max(y[t_maschera])
    else:
        picco_grezzo = np.max(y)

    # Identifichiamo e IGNORIAMO i punti rumorosi:
    # Sono i punti temporali DOPO il vh_t2 che superano il picco grezzo
    condizione_rumore = (t >= vh_t2) & (y > picco_grezzo)

    # Assegniamo a questi punti un'incertezza enorme (sigma=100.0)
    # Questo dice all'algoritmo: "non cercare di fittare questi punti"
    pesi_sigma[condizione_rumore] = 100.0

    # Protezione del picco "reale" (prima del rumore)
    t_picco = t < (vh_t2 - 10)
    if np.any(t_picco):
        soglia_alta = np.percentile(y[t_picco], 80)
        condizione_picco = (t < (vh_t2 - 5)) & (y > soglia_alta)
        pesi_sigma[condizione_picco] = 0.5

    # Ancoraggio morbido ma fermo degli estremi
    pesi_sigma[0] = 0.1
    pesi_sigma[-1] = 0.1

    # 3. Parametri e Vincoli Morbidi (come prima)
    base_guess = valore_base
    amp_guess = max(0.1, np.max(y[t < vh_t2]) - base_guess)
    t1_guess = min(np.percentile(t[t < vh_t2], 50), vh_t2 - 20)
    k1_guess = 0.1

    p0 = [base_guess, amp_guess, t1_guess, vh_t2, k1_guess, vh_k2]

    tolleranza_giorni = 7   # Finestra di flessibilità
    tolleranza_k = 0.05

    bounds = (
        [0.0, 0.01, min(t)-20, vh_t2 - tolleranza_giorni, 0.01, max(0.01, vh_k2 - tolleranza_k)],
        [np.max(y)*1.5, np.max(y)*3, vh_t2 - 5, vh_t2 + tolleranza_giorni, 1.0, vh_k2 + tolleranza_k]
    )

    try:
        # 4. Ottimizzazione con la nuova matrice sigma di mascheramento
        popt, pcov = curve_fit(
            double_sigmoid,
            t,
            y,
            p0=p0,
            bounds=bounds,
            sigma=pesi_sigma,
            absolute_sigma=False,
            maxfev=20000
        )

        df_temp = df.copy()
        df_temp['smoothed_VWC'] = double_sigmoid(df_temp[time_col].values, *popt)
        return df_temp['smoothed_VWC']

    except RuntimeError:
        print(f"ATTENZIONE: Fit ponderato fallito per {val_col}. Mascheramento non efficace.")
        return df[val_col]


def forward_smoothing_temporal(df, cols, window_days='15D'):
    # 1. Ordiniamo e impostiamo l'indice temporale (se non fatto)
    df_temp = df.sort_index(ascending=False) # Invertiamo per simulare il "forward"

    # 2. Applichiamo il rolling basato sui giorni
    # '10D' significa "prendi tutto ciò che è capitato negli ultimi 10 giorni"
    smoothed = df_temp[cols].rolling(window=window_days, min_periods=1).median()

    # 3. Riportiamo l'ordine originale
    return smoothed.sort_index(ascending=True)



############################################
# -------------- PARAMETERS ----------------
############################################
band = 'C'
pol = 'VV'
pol_pp = 'HH'
label_run = 'N_4'
label_VWC = '_C'
target_crops = ['rape','wheat', 'barley','maize']

#target_fields = ['140','110','101','450','440','230','250','221','450','440','102','460','222','291','292','310','391','160']
#target_fields = ['140','110','101']
target_fields = ['221','230','250','140','110','101','450','440','102','460','222']
#target_fields = ['221']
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
elif label_VWC == '_iterative':
    results_path = f"/home/rossi/VWC/AGRISAR/run_{label_run}{label_VWC}/results_iterative_VV_{band}.xlsx"
    results_path_pp = f"/home/rossi/VWC/AGRISAR/run_{label_run}_{band}/results_{band}_{pol_pp}.xlsx"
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


for crop in target_crops:
    fields = crop_df[crop].values
    fields = [field for field in fields if field in target_fields]
    print(fields)
    for field in fields:
        sel_res_df = result_df[(result_df['crop']==crop) & (result_df['field_id'].astype(str) == str(field))]
        sel_res_pp_df = result_pp_df[(result_pp_df['crop']==crop) & (result_pp_df['field_id'].astype(str) == str(field))]
        sel_res_df = sel_res_df[['DOY', 'field_id', 'crop',f'mean_sigma0_C_{pol}',f'mean_sigma0_L_{pol}','mean_sigma0_C_VH','mean_sigma0_L_VH','SSM_mean_C', 'SSM_std_C', 'SSM_mean_L', 'SSM_std_L','VWC_start_mean','VWC_end_mean','theta_mean']]
        sel_res_pp_df = sel_res_pp_df[['DOY', 'field_id', 'crop',f'mean_sigma0_C_{pol_pp}',f'mean_sigma0_L_{pol_pp}']]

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

        SSM_gm_df = pd.read_excel(filename_SSM_gm)
        VWC_gm_df = pd.read_excel(filename_VWC_gm)
        sigma0_gm_df = pd.read_excel(filename_sigma0_gm)
        merged_SSM_df = pd.merge_asof(sel_res_df, SSM_gm_df, on='DOY', direction='nearest')
        merged_VWC_df = pd.merge_asof(sel_res_df, VWC_gm_df, on='DOY', direction='nearest')
        merged_VWC_df = merged_VWC_df.dropna(subset=['VWC'])
        merged_sigma0_step1_df = pd.merge_asof(sel_res_df, sel_res_pp_df, on='DOY', direction='nearest')
        merged_sigma0_df = pd.merge_asof(merged_sigma0_step1_df, sigma0_gm_df, on='DOY', direction='nearest')
        merged_sigma0_df['VH_VV'] = (merged_sigma0_df[f'mean_sigma0_C_VH'].values/merged_sigma0_df[f'mean_sigma0_C_VV'].values)



        ##########################################
        # -------- smooting VWC retrieved --------
        ##########################################
        merged_VWC_df = merged_VWC_df.reset_index(drop=True)
        #merged_VWC_df = merged_VWC_df[(merged_VWC_df['DOY']<=180)].copy()


        # Correzione Data: Assumendo che DOY sia il giorno dell'anno (1-365)
        merged_VWC_df['date'] = pd.to_datetime(merged_VWC_df['DOY'], unit='D', origin='2005-12-31')
        merged_VWC_df = merged_VWC_df.set_index('date')
        merged_sigma0_df['date'] = pd.to_datetime(merged_sigma0_df['DOY'], unit='D', origin='2005-12-31')
        merged_sigma0_df = merged_sigma0_df.set_index('date')


        # 3. FIT FENOLOGICO:
        #merged_VWC_df['VWC_sigmoid_start'], t2_VWC, k2_VWC = fit_phenology_sigmoid(merged_VWC_df, time_col='DOY', val_col='VWC_start_mean')
        merged_sigma0_df['VH_VV_sigmoid'], t2_VHVV, k2_VHVV = fit_phenology_sigmoid(merged_sigma0_df, time_col='DOY', val_col='VH_VV')
        merged_sigma0_df['VH_sigmoid'], t2_VH, k2_VH = fit_phenology_sigmoid(merged_sigma0_df, time_col='DOY', val_col='mean_sigma0_C_VH')

        merged_VWC_df['VWC_sigmoid_start'] = fit_vwc_forced_senescence(merged_VWC_df, t2_VHVV, k2_VHVV,  time_col='DOY', val_col='VWC_start_mean')

        # 4. Creazione del Plot
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        axt1, axt2 = ax.flatten()

        # Plot Dati Grezzi (Originali)
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC'].values, label='Measured VWC (Ground)', lw=3, marker='^', color='black', zorder=5)
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_start_mean'].values, label='Raw Retrieved ', lw=2, marker='o', color='green', alpha=0.7)

        # Plot Dati Smussati e Fittati (Confronto)
        #axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_forward_start'].values, label=f'Forward Median ({day_wind})', lw=2, linestyle='-.')

        # Plot Doppia Sigmoide (in evidenza)
        axt1.plot(merged_VWC_df['DOY'].values, merged_VWC_df['VWC_sigmoid_start'].values, label='Double Sigmoid Fit', lw=3, color='purple', linestyle='-', zorder=10)


        axt1.set_xlabel('DOY', fontsize= 14, fontweight = 'bold')
        axt1.set_ylabel('Vegetation Water Content [kg/m²]', fontsize= 14, fontweight = 'bold')

        # Posizioniamo la legenda in modo che non copra i dati
        axt1.legend(prop={'weight': 'bold', 'size': 12},
            frameon=True,
            bbox_to_anchor=(0.5, -0.10),
            loc='upper center',
            ncol=1
            )

        axt2.plot(merged_sigma0_df['DOY'].values, merged_sigma0_df['VH_VV'].values, label='VH/VV C- band', lw=3, color='red', linestyle='-', zorder=10)
        axt2.plot(merged_sigma0_df['DOY'].values, merged_sigma0_df['VH_VV_sigmoid'].values, label='VH/VV smoothed ', lw=2, color='blue', linestyle='--', zorder=10)

        axt2.set_xlabel('DOY', fontsize= 14, fontweight = 'bold')
        axt2.set_ylabel('VH/VV', fontsize= 14, fontweight = 'bold')

        axt2.legend(prop={'weight': 'bold', 'size': 12},
        frameon=True,
        bbox_to_anchor=(0.5, -0.10),
        loc='upper center',
        ncol=1)

        fig.suptitle(f'Smoothing Comparison - {crop} (Field {field}) - {angle}° {pol}', fontsize=14, fontweight='bold')
        fig.tight_layout()
        assi = [axt1, axt2]
        for ax in assi:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(14)
                label.set_fontweight('bold')
        for ax in assi:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)
        plt.subplots_adjust(hspace=0.6)
        plt.show()
        '''# ----- scatter plot per singoli campi ------------
        global_SSM_df = pd.concat([global_SSM_df,merged_SSM_df])
        #global_VWC_df = pd.concat([global_VWC_df,merged_VWC_df[(merged_VWC_df['DOY']<=160)]])
        global_VWC_df = pd.concat([global_VWC_df,merged_VWC_df])

        ax1.scatter(merged_SSM_df['0_5_cm'].values/100,merged_SSM_df[f'SSM_mean_{band}'].values,label= f'{crop} {field} {angle}°')
        ax1.set_xlim(0,0.6)
        ax1.set_ylim(0,0.6)
        ax1.plot([0,0.6],[0,0.6],'k--',alpha=0.5)
        ax1.set_ylabel(r'Retrieved SSM [$m^3/m^3$]', fontsize=16, fontweight='bold')
        ax1.set_xlabel(r'Measured SSM [$m^3/m^3$]', fontsize=16, fontweight='bold')
        ax1.set_title(f'SSM {band} band ({pol})')




        # VWC start
        lim_VWC = 8
        ax2.scatter(merged_VWC_df['VWC'].values,merged_VWC_df['VWC_start_mean'].values,label= f'{crop} {field} {angle}°')
        ax2.set_xlim(0,lim_VWC)
        ax2.set_ylim(0,lim_VWC)
        ax2.plot([0,lim_VWC],[0,lim_VWC],'k--',alpha=0.5)
        ax2.set_ylabel(r'Retrieved VWC [$kg/m^2$]', fontsize=16, fontweight='bold')
        ax2.set_xlabel(r'Measured VWC [$kg/m^2$]', fontsize=16, fontweight='bold')
        ax2.set_title(f'VWC {band} ({pol})')



        for ax in [ax1,ax2]:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(14)
                label.set_fontweight('bold')
        for ax in [ax1,ax2]:
            # Applica lo spessore a tutti i bordi di ogni asse
            for spine in ax.spines.values():
                spine.set_linewidth(3)

        '''


        '''# --- Scatter plot for Sigmoid Fit ---
        ax_sig.scatter(merged_VWC_df['VWC'].values, merged_VWC_df['VWC_sigmoid_start'].values, label=f'{crop} {field} {angle}°')
        ax_sig.set_xlim(0, 8)
        ax_sig.set_ylim(0, 8)
        ax_sig.plot([0, 8], [0, 8], 'k--', alpha=0.5)
        ax_sig.set_ylabel('Retrieved VWC (Sigmoid Fit) [kg/m^2]')
        ax_sig.set_xlabel('Measured VWC [kg/m^2]')
        ax_sig.set_title(f'VWC Double Sigmoid start ({pol})')'''



