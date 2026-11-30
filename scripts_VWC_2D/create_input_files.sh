#!/bin/bash

# --- Configuration ---
FILES_DIR="/home/rossi/VWC/scripts_VWC_2D/input_files"
mkdir -p "$FILES_DIR"
LABEL_RUN="N_4"

POL="VV"
POL_MIN="vv"
BAND="C"

# Base search folder
SEARCH_BASE="/home/rossi/mnt/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06"

# --- Execution ---

echo "Listing file paths for Band: $BAND, Pol: $POL..."

# Sigma0
# CHECK: Does your folder on disk end in '_10m' or not? I have included it here.
DIR_SIGMA="${SEARCH_BASE}/Images_ESAR/Demmin_${BAND}_band_dates_sigma0_v1_10m"

if [ -d "$DIR_SIGMA" ]; then
    # -name "*${POL}*" ensures we only list files containing "VV"
    find "$DIR_SIGMA" -name "*${POL}*.dat" -type f > "${FILES_DIR}/file_list_sigma0_${BAND}_${POL}.txt"
    echo "Created list for Sigma0."
else
    echo "ERROR: Could not find directory: $DIR_SIGMA"
fi

# Incidence angle [rad]
DIR_INC="${SEARCH_BASE}/Images_ESAR/Demmin_${BAND}_band_inc_ang_rad_10m"

if [ -d "$DIR_INC" ]; then
    find "$DIR_INC" -name "*${POL}*.dat" -type f > "${FILES_DIR}/file_list_inc_ang_rad_${BAND}_${POL}.txt"
    echo "Created list for Inc Angle."
else
    echo "ERROR: Could not find directory: $DIR_INC"
fi



DIR_SSM="${SEARCH_BASE}/Output_FD_SSM_maps/Demmin_${BAND}_band_dates_sigma0_v1_10m/STCD_run_${LABEL_RUN}"
ls "$DIR_SSM"
if [ -d "$DIR_SSM" ]; then
    find "$DIR_SSM" -name "*_${POL}_*.img" -type f > "${FILES_DIR}/file_list_SSM_${BAND}_${POL}_${LABEL_RUN}.txt"
    echo "Created list for SSM."
else
    echo "ERROR: Could not find directory: $DIR_SSM"
fi


# alpha2
DIR_ALPHA="${SEARCH_BASE}/Maps_Fields/DEMMIN_${BAND}_Band"

if [ -d "$DIR_ALPHA" ]; then
    find "$DIR_ALPHA" -name "*${POL_MIN}_Band_${BAND}_*.dat" -type f > "${FILES_DIR}/file_list_alpha2_${BAND}_${POL}_${LABEL_RUN}.txt"
    echo "Created list for alpha."
else
    echo "ERROR: Could not find directory: $DIR_ALPHA"
fi



# VWC start C+L
DIR_VEG_start="/home/rossi/VWC/AGRISAR/run_${LABEL_RUN}/VWC_outputs_start_C_L"

if [ -d "$DIR_VEG_start" ]; then
    find "$DIR_VEG_start" -name "*_${POL}_*.tif" -type f > "${FILES_DIR}/file_list_VWC_start_C_L_${POL}_${LABEL_RUN}.txt"
    echo "Created list for VWC start."
else
    echo "ERROR: Could not find directory: $DIR_VEG_start"
fi

# VWC end C+L
DIR_VEG_end="/home/rossi/VWC/AGRISAR/run_${LABEL_RUN}/VWC_outputs_end_C_L"

if [ -d "$DIR_VEG_end" ]; then
    find "$DIR_VEG_end" -name "*_${POL}_*.tif" -type f > "${FILES_DIR}/file_list_VWC_end_C_L_${POL}_${LABEL_RUN}.txt"
    echo "Created list for VWC end."
else
    echo "ERROR: Could not find directory: $DIR_VEG_end"
fi


