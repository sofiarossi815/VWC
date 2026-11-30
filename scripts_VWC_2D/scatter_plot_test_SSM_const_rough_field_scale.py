import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import mean_squared_error
from scipy.stats import linregress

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
    mask = np.abs(reg_residuals - mean_resid) <= (1.5 * std_resid)
    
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
                  f"RMSE = {rmse:.3f}\n"
                  f"ubRMSE = {ubrmse:.3f}\n"
                  f"Bias = {bias:.3f}\n"
                  f"Bias abs = {abs_bias:.3f}\n"
                  f"n = {len(x_clean)}\n"
                  f"<y> = {y_mean:.3f}\n"
                  f"<x> = {x_mean:.3f}\n")
                  
    return x_range, y_pred, stats_text, rmse_val, r2_val, ubrmse_val

############################################
# -------------- PARAMETERS ----------------
############################################
band = 'C'
pol = 'VV'
time_rough = 'end'
target_crops = ['wheat','barley'] 
#target_crops = ['wheat']
# --- SUBSTITUTION MAPPING ---
ground_ref_map = {
    221: 230 
}

# Input File Paths
base_path = "/home/rossi/VWC/scripts_VWC_2D/input_files"
input_file_SSM_gm = os.path.join(base_path, "file_list_SSM.txt")
input_file_VWC_gm = os.path.join(base_path, "file_list_VWC.txt")
input_file_sigma0_gm = os.path.join(base_path, "file_list_remsens.txt")


############################################
# --------------- VWC LOOP -----------------
############################################


results_path = f"/home/rossi/VWC/AGRISAR/run_constant_rough_field_scale/results_C_L_{pol}_b_0055.xlsx"
dir_out_plots = f'/home/rossi/VWC/AGRISAR/run_constant_rough_field_scale/plots_combined'
os.makedirs(dir_out_plots, exist_ok=True)

############################################
# -------------- LOAD DATA -----------------
############################################

def read_list(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

file_lines_SSM_gm = read_list(input_file_SSM_gm)
file_lines_VWC_gm = read_list(input_file_VWC_gm)
file_lines_sigma0_gm = read_list(input_file_sigma0_gm)

print(f"Loading results from: {results_path}")
result_df = pd.read_excel(results_path)

############################################
# ----------------- LOOP -------------------
############################################

collected_ssm_data = []
collected_vwc_data = []
processed_fields = set() 

for line in file_lines_sigma0_gm:
    
    # --- Parse Filename ---
    full_path_sigma0 = line.strip()
    filename_sigma0 = os.path.basename(full_path_sigma0).strip()
    filename_no_ext = os.path.splitext(filename_sigma0)[0]
    fileparts = filename_no_ext.split('_')
    
    # Structure: Crop_Band_Field_Angle_...
    # Example: wheat_L_221_33_.xlsx
    crop = fileparts[0]
    
    if crop not in target_crops: continue
    try: field = int(fileparts[2])
    except ValueError: continue

    unique_id = f"{crop}_{field}"
    if unique_id in processed_fields: continue
    processed_fields.add(unique_id)

    print(f"Processing: {crop} - Field {field}")

    # --- NEW: Extract Angle from Filename ---
    # Assuming Angle is the component AFTER the field ID (Index 3)
    try:
        angle_val = float(fileparts[3])
        angle_str = f"({angle_val:.0f}°)" # e.g. (33°)
    except (IndexError, ValueError):
        angle_str = ""
        print(f"  -> Warning: Could not parse angle from filename {filename_sigma0}")

    # Satellite Data
    field_result_df = result_df[result_df['field_id'] == field].copy()
    if field_result_df.empty: continue
    field_result_df = field_result_df.sort_values('DOY')

    # Substitution Logic
    ground_id = ground_ref_map.get(field, field)
    if ground_id != field:
        print(f"  -> NOTICE: Using ground data from Field {ground_id} for Field {field}")

    # --- PART A: COLLECT SSM ---
    filename_SSM = next((f for f in file_lines_SSM_gm if str(ground_id) in f), None)
    if filename_SSM:
        try:
            SSM_df = pd.read_excel(filename_SSM).sort_values('DOY')
            merged_ssm = pd.merge_asof(field_result_df, SSM_df, on='DOY', direction='nearest', tolerance=2, suffixes=('_sat', '_ground'))
            
            # Label with Angle
            lbl = f"{crop} {field} {angle_str}"
            if ground_id != field: lbl += f" (Ref: {ground_id})"
            
            merged_ssm['plot_label'] = lbl
            collected_ssm_data.append(merged_ssm)
        except Exception as e: print(f"  -> Error SSM: {e}")

    # --- PART B: COLLECT VWC ---
    filename_VWC = next((f for f in file_lines_VWC_gm if str(ground_id) in f), None)
    if filename_VWC:
        try:
            VWC_df = pd.read_excel(filename_VWC).sort_values('DOY')
            merged_vwc = pd.merge_asof(field_result_df, VWC_df, on='DOY', direction='nearest', tolerance=1, suffixes=('_sat', '_ground'))
            
            # Label with Angle
            lbl = f"{crop} {field} {angle_str}"
            if ground_id != field: lbl += f" (Ref: {ground_id})"
            
            merged_vwc['plot_label'] = lbl
            collected_vwc_data.append(merged_vwc)
        except Exception as e: print(f"  -> Error VWC: {e}")

    ############################################
    # ----------- FINAL TRIPLE PLOT ------------
    ############################################

    if collected_ssm_data or collected_vwc_data:
        print("\nGenerating Triple-Panel Plot...")

        master_ssm = pd.concat(collected_ssm_data, ignore_index=True) if collected_ssm_data else pd.DataFrame()
        master_vwc = pd.concat(collected_vwc_data, ignore_index=True) if collected_vwc_data else pd.DataFrame()
        
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        (ax_c, ax_l, ax_vwc) = axes

        labels_s = master_ssm['plot_label'].unique() if not master_ssm.empty else []
        labels_v = master_vwc['plot_label'].unique() if not master_vwc.empty else []
        all_labels = sorted(list(set(labels_s) | set(labels_v)))
        
        # Generate Colors
        colors = cm.tab20(np.linspace(0, 1, len(all_labels)))
        color_map = {label: color for label, color in zip(all_labels, colors)}

        def plot_axis(ax, df, x_col, y_col, title, x_lbl, y_lbl, max_val, is_ssm=False):
            if df.empty:
                ax.text(0.5, 0.5, "No Data", ha='center'); return
            if x_col not in df.columns: 
                if 'Total_Water' in df.columns: x_col = 'Total_Water'
                else: ax.text(0.5, 0.5, f"Missing {x_col}", ha='center'); return
            if y_col not in df.columns:
                ax.text(0.5, 0.5, f"Missing {y_col}", ha='center'); return

            df_clean = df.dropna(subset=[x_col, y_col])
            x_vec = df_clean[x_col].values
            y_vec = df_clean[y_col].values

            # Unit Correction for SSM
            if is_ssm:
                if np.nanmean(x_vec) > 1.0: x_vec = x_vec / 100
                if np.nanmean(y_vec) > 1.0: y_vec = y_vec / 100

            # Scatter
            for label in all_labels:
                subset = df_clean[df_clean['plot_label'] == label]
                if subset.empty: continue
                
                sx = subset[x_col].values
                sy = subset[y_col].values
                
                if is_ssm:
                    if np.nanmean(sx) > 1.0: sx = sx / 100
                    if np.nanmean(sy) > 1.0: sy = sy / 100
                
                ax.scatter(sx, sy, color=color_map[label], label=label, s=50, alpha=1, edgecolors='w')

            # Regression (2 Std Dev)
            if len(x_vec) > 1:
                lx, ly, stats_str, rmse_val, r2_val, ubrmse_val = calc_stats_std(x_vec, y_vec)
                if len(lx) > 0:
                    ax.plot(lx, ly, 'r-', linewidth=2, label='Regression')
                    ax.text(0.05, 0.95, stats_str, transform=ax.transAxes, fontsize=11,
                            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
            
            '''if time_rough == 'end':
                roughness = roughness_end
            elif time_rough == 'start':
                roughness = roughness_start
            
            new_metrics = pd.DataFrame({'roughness':[roughness],
                                        'rmse':[rmse_val],
                                        'r2':[r2_val],
                                        'ubrmse': [ubrmse_val]})'''
            
            ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5)
            ax.set_title(title, fontsize=14)
            ax.set_xlabel(x_lbl, fontsize=12)
            ax.set_ylabel(y_lbl, fontsize=12)
            ax.set_xlim(0, max_val)
            ax.set_ylim(0, max_val)
            ax.grid(True, linestyle='--', alpha=0.5)
            

        # Plot Panels
        plot_axis(ax_c, master_ssm, '0_5_cm', 'SSM_mean_C', f'SSM C-Band ({pol})', 'Measured SSM', 'Retrieved SSM C', 0.5, is_ssm=True)
        plot_axis(ax_l, master_ssm, '0_5_cm', 'SSM_mean_L', f'SSM L-Band ({pol})', 'Measured SSM', 'Retrieved SSM L', 0.5, is_ssm=True)
        plot_axis(ax_vwc, master_vwc, 'VWC', f'VWC_{time_rough}_mean', f'VWC ({pol})', 'Measured VWC', 'Retrieved VWC', 7.0, is_ssm=False)
        #metrics_df = pd.concat([metrics_df,new_metrics])
        # Legend
        handles, labels = ax_c.get_legend_handles_labels()
        if not handles: handles, labels = ax_l.get_legend_handles_labels()
        
        unique_legend = dict(zip(labels, handles))
        if 'Regression' in unique_legend: del unique_legend['Regression']
        
        fig.legend(unique_legend.values(), unique_legend.keys(), loc='center right', title="Fields", bbox_to_anchor=(0.99, 0.5))
        
        plt.subplots_adjust(right=0.9, wspace=0.25)
        
        out_file = os.path.join(dir_out_plots, f"Combined_Triple_constant_rough_field_scale_{time_rough}_{pol}_{field}_b_0055.png")
        plt.savefig(out_file, dpi=300,bbox_inches='tight')
        plt.suptitle(f'VWC from F() {time_rough}')
        print(f"Saved plot to: {out_file}")
        plt.show()

    else:
        print("No valid data found.")


