#!/bin/bash

# --- Configuration ---
FILES_DIR="/home/rossi/VWC/scripts_VWC_2D/input_files"
mkdir -p "$FILES_DIR"
LABEL_RUN="N_4"

POL="VV"
POL_MIN="vv"
BAND="L"

# Base search folder
SEARCH_BASE="/home/rossi/mnt/ocean/SMOSAR_v2/SMOSAR_v2_3_AGRISAR06"

# --- Execution ---

echo "Listing file paths for Band: $BAND, Pol: $POL..."

DIR_SSM="${SEARCH_BASE}/Output_FD_SSM_maps/Demmin_${BAND}_band_dates_sigma0_v1_10m/STCD_run_${LABEL_RUN}"
ls "$DIR_SSM"
if [ -d "$DIR_SSM" ]; then
    find "$DIR_SSM" -name "*_${POL}_*.img_mean" -type f > "${FILES_DIR}/file_list_SSM_mean_${BAND}_${POL}_${LABEL_RUN}.txt"
    echo "Created list for SSM."
else
    echo "ERROR: Could not find directory: $DIR_SSM"
fi


# VWC start
DIR_VEG_start="/home/rossi/VWC/AGRISAR/run_${LABEL_RUN}_${BAND}/VWC_outputs_start"

if [ -d "$DIR_VEG_start" ]; then
    find "$DIR_VEG_start" -name "*_${POL}_*.tif" -type f > "${FILES_DIR}/file_list_VWC_start_${POL}_${LABEL_RUN}_${BAND}.txt"
    echo "Created list for VWC start."
else
    echo "ERROR: Could not find directory: $DIR_VEG_start"
fi

# VWC end
DIR_VEG_end="/home/rossi/VWC/AGRISAR/run_${LABEL_RUN}_${BAND}/VWC_outputs_end"

if [ -d "$DIR_VEG_end" ]; then
    find "$DIR_VEG_end" -name "*_${POL}_*.tif" -type f > "${FILES_DIR}/file_list_VWC_end_${POL}_${LABEL_RUN}_${BAND}.txt"
    echo "Created list for VWC end."
else
    echo "ERROR: Could not find directory: $DIR_VEG_end"
fi
